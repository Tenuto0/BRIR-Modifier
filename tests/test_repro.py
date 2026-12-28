"""A단계 재현 테스트: shape_file 출력이 기대 WAV와 float32 비트 단위로 같은지 확인한다.

사용: python -B tests/test_repro.py <입력.wav> <기대출력.wav> [리포트.json]
인자를 생략하면 환경 변수 BRIR_REF_INPUT, BRIR_REF_EXPECTED, BRIR_REF_REPORT(선택)를 쓴다.
리포트가 있으면 입력과 기대 출력의 SHA-256을 대조하고 리포트의 config로, 없으면 현재 기본값으로 실행한다.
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

import modify_brir  # noqa: E402
from brir_modifier import core  # noqa: E402

USAGE = """사용법: python -B tests/test_repro.py <입력.wav> <기대출력.wav> [리포트.json]
인자를 생략하면 환경 변수를 씁니다.
  BRIR_REF_INPUT     입력 WAV (필수)
  BRIR_REF_EXPECTED  기대 출력 WAV (필수)
  BRIR_REF_REPORT    리포트 JSON (선택, 있으면 SHA-256을 대조하고 그 config로 실행)"""


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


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
    failures = []
    if report_path is None:
        cfg = core.ShapeConfig()
        print("리포트가 없어 현재 기본값으로 실행하고 WAV 비트 일치만 검증합니다")
    else:
        with open(report_path, encoding="utf-8") as fh:
            report = json.load(fh)
        for key, path in (("input_sha256", input_path), ("output_sha256", expected_path)):
            have, want = sha256(path), report[key]
            if have == want:
                print(f"{key}: 일치")
            else:
                failures.append(key)
                print(f"{key}: 불일치 (파일 {have}, 리포트 {want})")
        cfg = modify_brir.build_config(loaded=report["config"])

    ref, ref_fs = sf.read(str(expected_path), dtype="float32", always_2d=True)
    started = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        tmp_out = os.path.join(tmp, "repro.wav")
        modify_brir.shape_file(str(input_path), tmp_out, config=cfg,
                               progress=lambda message: print(message, flush=True))
        got, got_fs = sf.read(tmp_out, dtype="float32", always_2d=True)
    print(f"shape_file 소요 {time.time() - started:.0f} s")

    # WAV의 PEAK 청크에는 저장 시각이 들어가므로 파일 해시가 아니라 배열을 비교한다
    if got_fs != ref_fs or got.shape != ref.shape:
        failures.append("format")
        print(f"출력 형식이 다름: {got_fs} Hz {got.shape}, 기대 {ref_fs} Hz {ref.shape}")
    elif np.array_equal(got, ref):
        print("비트 일치: np.array_equal(got, ref) = True")
    else:
        failures.append("array_equal")
        diff = np.abs(got.astype(np.float64) - ref.astype(np.float64))
        i, j = np.unravel_index(int(np.argmax(diff)), diff.shape)
        print(f"불일치 샘플 {int(np.count_nonzero(got != ref))}개, 최대 절대 차 {diff[i, j]:.6e} (트랙 {j}, 샘플 {i})")
    return failures


def main():
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    paths = resolve_paths(sys.argv[1:])
    if paths is None:
        print(USAGE, file=sys.stderr)
        return 2
    print(f"numpy {np.__version__}, scipy {scipy.__version__}, soundfile {sf.__version__}")
    failures = compare(*paths)
    if failures:
        print(f"실패: {failures}")
        return 1
    print("A단계 통과")
    return 0


if __name__ == "__main__":
    sys.exit(main())
