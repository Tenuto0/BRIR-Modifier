"""A단계 재현 테스트: core.run_core 결과가 승인 WAV와 float32 비트 단위로 같은지 확인한다.

사용: python -B tests/test_repro.py <입력.wav> <기대출력.wav> [리포트.json]
인자를 생략하면 환경 변수 BRIR_REF_INPUT, BRIR_REF_EXPECTED, BRIR_REF_REPORT(선택)를 쓴다.
기준 파일은 읽기만 한다. 성공하면 exit 0, 불일치하면 exit 1, 사용법 오류는 exit 2.
"""
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "skill" / "brir-modifier" / "scripts"))

import numpy as np  # noqa: E402
import scipy  # noqa: E402
import soundfile as sf  # noqa: E402

from brir_modifier import core  # noqa: E402

USAGE = """사용법: python -B tests/test_repro.py <입력.wav> <기대출력.wav> [리포트.json]
인자를 생략하면 환경 변수를 씁니다.
  BRIR_REF_INPUT     입력 WAV (필수)
  BRIR_REF_EXPECTED  기대 출력 WAV (필수)
  BRIR_REF_REPORT    리포트 JSON (선택, 있으면 시드도 비교)"""
SEED_KEYS = ("late_seeds", "early_ap_seeds", "early_flatten_steps")
# t0 기준 ms 구간 (None은 파일 끝)
SEGMENTS_MS = [(None, 5), (5, 20), (20, 61.5), (61.5, 200), (200, 500), (500, None)]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def rel_db(diff, ref):
    """상대 잔차(dB): 차 에너지 / 기준 에너지."""
    num, den = float(np.sum(diff ** 2)), float(np.sum(ref ** 2))
    if num == 0:
        return float("-inf")
    return 10 * np.log10(num / den) if den > 0 else float("inf")


def report_mismatch(got, ref, t0s):
    """채널과 시간 구간별 최대 절대 차와 상대 잔차를 출력한다."""
    g, r = got.astype(np.float64), ref.astype(np.float64)
    d = g - r
    n, fs = len(r), core.FS
    peak = np.abs(d)
    i, j = np.unravel_index(int(np.argmax(peak)), peak.shape)
    print(f"불일치 샘플 {int(np.count_nonzero(got != ref))}개, 전체 상대 잔차 {rel_db(d, r):.1f} dB")
    print(f"최대 절대 차 {peak[i, j]:.6e}: {core.ORDER[j // 2]}-{'LR'[j % 2]}, 샘플 {i} ({i * 1000 / fs:.2f} ms)")
    for ci, c in enumerate(core.ORDER):
        cols = slice(2 * ci, 2 * ci + 2)
        if np.array_equal(got[:, cols], ref[:, cols]):
            continue
        t0 = t0s.get(c, 0)
        first = int(np.argmax(np.any(got[:, cols] != ref[:, cols], axis=1)))
        print(f"  {c}: 최대 차 {peak[:, cols].max():.3e}, 상대 잔차 {rel_db(d[:, cols], r[:, cols]):.1f} dB, "
              f"첫 불일치 t0{(first - t0) * 1000 / fs:+.2f} ms")
        for a_ms, b_ms in SEGMENTS_MS:
            a = 0 if a_ms is None else min(max(t0 + core.ms(a_ms), 0), n)
            b = n if b_ms is None else min(max(t0 + core.ms(b_ms), 0), n)
            seg = d[a:b, cols]
            if seg.size == 0 or not np.any(seg):
                continue
            label = f"{'처음' if a_ms is None else a_ms}~{'끝' if b_ms is None else b_ms} ms"
            print(f"      {label}: 최대 차 {np.abs(seg).max():.3e}, 상대 잔차 {rel_db(seg, r[a:b, cols]):.1f} dB")


def resolve_paths(argv):
    """(입력, 기대 출력, 리포트 또는 None). 사용법이 틀리면 None."""
    if len(argv) not in (0, 2, 3):
        return None
    names = ("BRIR_REF_INPUT", "BRIR_REF_EXPECTED", "BRIR_REF_REPORT")
    values = [argv[i] if i < len(argv) else os.environ.get(name) for i, name in enumerate(names)]
    if not values[0] or not values[1]:
        return None
    return Path(values[0]), Path(values[1]), Path(values[2]) if values[2] else None


def compare(input_path, expected_path, report_path):
    """실패 항목 목록을 반환한다."""
    report = None
    if report_path is not None:
        with open(report_path, encoding="utf-8") as fh:
            report = json.load(fh)

    info = sf.info(str(input_path))
    x, fs = sf.read(str(input_path), dtype="float64", always_2d=True)
    if fs != core.FS or x.shape != (core.N, 32) or info.subtype != "FLOAT":
        raise RuntimeError(f"입력 형식이 다름: {fs} Hz, {x.shape}, {info.subtype}")
    ref, ref_fs = sf.read(str(expected_path), dtype="float32", always_2d=True)
    if ref_fs != core.FS or ref.shape != (core.N, 32):
        raise RuntimeError(f"승인 WAV 형식이 다름: {ref_fs} Hz, {ref.shape}")

    started = time.time()
    result = core.run_core(x, progress=lambda message: print(message, flush=True))
    print(f"run_core 소요 {time.time() - started:.0f} s")

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "repro.wav")
        sf.write(path, result.out_f32, core.FS, subtype="FLOAT", format=info.format)
        got, got_fs = sf.read(path, dtype="float32", always_2d=True)

    failures = []
    if got_fs != core.FS or got.shape != ref.shape:
        failures.append("format")
        print(f"출력 형식이 다름: {got_fs} Hz, {got.shape}")
    elif np.array_equal(got, ref):
        print("비트 일치: np.array_equal(got_f32, ref_f32) = True")
    else:
        failures.append("array_equal")
        report_mismatch(got, ref, result.t0s)

    if report is None:
        print(f"리포트가 없어 WAV 비트 일치만 검증했습니다. SEED_KEYS({', '.join(SEED_KEYS)}) 비교는 건너뜁니다.")
        return failures
    for key in SEED_KEYS:
        have, want = getattr(result, key), report[key]
        if have == want:
            print(f"{key}: 일치")
            continue
        failures.append(key)
        diff = {c: (have.get(c), want.get(c)) for c in sorted(set(have) | set(want)) if have.get(c) != want.get(c)}
        print(f"{key}: 불일치 (채널: (결과, 기준)) {diff}")
    return failures


def main():
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    paths = resolve_paths(sys.argv[1:])
    if paths is None:
        print(USAGE, file=sys.stderr)
        return 2
    input_path, approved, report_path = paths
    print(f"numpy {np.__version__}, scipy {scipy.__version__}, soundfile {sf.__version__}")

    before = sha256(approved)
    print(f"승인 WAV SHA-256(전): {before}")
    try:
        failures = compare(input_path, approved, report_path)
    finally:
        after = sha256(approved)
        print(f"승인 WAV SHA-256(후): {after}")
        assert after == before, "승인 WAV가 변경되었습니다"

    if failures:
        print(f"실패: {failures}")
        return 1
    print("A단계 통과")
    return 0


if __name__ == "__main__":
    sys.exit(main())
