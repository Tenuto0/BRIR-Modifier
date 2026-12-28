"""두 BRIR을 비교하는 1인용 ABX 청취 WAV 생성과 채점.

사용: python tools/make_abx.py make <brir_a.wav> <brir_b.wav> <output.wav> [옵션]
      python tools/make_abx.py score <output.wav.key.json> <응답...>
make는 WAV, <output>.cue.txt(안내), <output>.key.json(정답)을 쓴다. 정답은 key.json에만 있다.
종료 코드: 0 성공, 1 오류.
"""
import argparse
import io
import json
import math
import os
import re
import secrets
import sys

# score는 표준 라이브러리만으로 동작해야 하므로 numpy, scipy, soundfile, brir_modifier는 make 경로에서만 import한다
SCRIPTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "skill", "brir-modifier", "scripts")
PEAK_DBFS = -3.0
CUE_DBFS = -18.0
FADE_S = 0.02
# 트라이얼 구성(초)
CHIME_S, CHIME_GAP_S, AB_GAP_S, TICK_S, TICK_GAP_S = 0.25, 0.15, 0.45, 0.08, 0.12
RESPONSE_S, TRIAL_GAP_S = 2.0, 0.5


def split_tokens(values):
    return [t for t in re.split(r"[\s,]+", " ".join(values)) if t]


# ---------------------------------------------------------------- make
def check_make_args(args):
    """무거운 계산 전에 옵션과 출력 경로를 검사한다. 반환: (스피커 이름 목록, 출력 경로 3개)."""
    names = split_tokens(args.pair)
    if len(names) not in (1, 2):
        raise ValueError(f"--pair는 스피커 1개 또는 2개여야 합니다: {names}")
    if len({n.upper() for n in names}) != len(names):
        raise ValueError(f"--pair에 같은 스피커가 두 번 있습니다: {names}")
    if args.trials < 5:
        raise ValueError(f"--trials는 5 이상이어야 합니다: {args.trials}")
    if args.seed is not None and args.seed < 0:
        raise ValueError("--seed는 0 이상이어야 합니다")
    if not (math.isfinite(args.start_sec) and args.start_sec >= 0.0):
        raise ValueError(f"--start-sec는 0 이상이어야 합니다: {args.start_sec}")
    if not (math.isfinite(args.clip_sec) and args.clip_sec >= 0.1):
        raise ValueError(f"--clip-sec는 0.1 이상이어야 합니다: {args.clip_sec}")
    if not args.output.lower().endswith(".wav"):
        raise ValueError("출력은 .wav 파일이어야 합니다")
    paths = (args.output, f"{args.output}.cue.txt", f"{args.output}.key.json")
    for path in paths:
        if os.path.lexists(path):
            raise FileExistsError(f"이미 있는 파일은 덮어쓰지 않습니다: {path}")
    parent = os.path.dirname(os.path.abspath(args.output))
    if not os.path.isdir(parent):
        raise ValueError(f"출력 폴더가 없습니다: {parent}")
    return names, paths


def pick_speakers(loaded, names):
    """이름에 맞는 활성 스피커. 정확히 같은 이름을 먼저 찾고, 없으면 대소문자를 무시한다."""
    active = loaded.layout.active_speakers(loaded.x)
    exact = {sp.name: sp for sp in active}
    folded = {sp.name.upper(): sp for sp in active}
    out = []
    for name in names:
        sp = exact.get(name) or folded.get(name.upper())
        if sp is None:
            available = ", ".join(exact) or "없음"
            hint = f" (예: --pair {active[0].name})" if active else ""
            raise ValueError(f"{loaded.name}: 스피커 {name}이(가) 없거나 무음입니다. "
                             f"사용 가능한 활성 스피커: {available}{hint}")
        out.append(sp)
    return out


def align_irs(loaded_a, loaded_b, names):
    """선택한 스피커의 IR을 시작 지연과 길이를 맞춰 돌려준다. 반환: (irs_a, irs_b, shift_a, shift_b, 길이)."""
    import numpy as np
    from brir_modifier import io as brir_io

    items = []
    for loaded in (loaded_a, loaded_b):
        speakers = pick_speakers(loaded, names)
        items.append((loaded.x, speakers, min(brir_io.speaker_t0(loaded.x, sp) for sp in speakers)))
    target_t0 = max(t0 for _, _, t0 in items)
    shifts = [int(target_t0 - t0) for _, _, t0 in items]
    aligned_len = max(len(x) + shift for (x, _, _), shift in zip(items, shifts))
    out = []
    for (x, speakers, _), shift in zip(items, shifts):
        irs = []
        for sp in speakers:  # 같은 shift를 써서 스피커 간 상대 지연을 보존한다
            ir = np.zeros((aligned_len, 2))
            ir[shift:shift + len(x)] = sp.pair(x)
            irs.append(ir)
        out.append(irs)
    return out[0], out[1], shifts[0], shifts[1], aligned_len


def fade_edges(x, n):
    """(len, ch) 신호의 양끝 n샘플에 raised-cosine 페이드를 건 사본."""
    import numpy as np

    x = np.array(x, dtype=np.float64)
    n = min(int(n), len(x) // 2)
    if n > 0:
        ramp = (0.5 - 0.5 * np.cos(np.pi * (np.arange(n) + 0.5) / n))[:, None]
        x[:n] *= ramp
        x[-n:] *= ramp[::-1]
    return x


def load_source(path, fs, start_sec, clip_sec):
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly

    name = os.path.basename(path)
    info = sf.info(path)
    fs_src = int(info.samplerate)
    if info.channels not in (1, 2):
        raise ValueError(f"{name}: 음원은 1채널 또는 2채널이어야 합니다: {info.channels}채널")
    start_frame = int(round(start_sec * fs_src))
    if start_frame >= info.frames:
        raise ValueError(f"{name}: 시작 위치 {start_sec}s가 음원 길이 {info.frames / fs_src:.2f}s를 넘습니다")
    want_frames = int(round(clip_sec * fs_src))
    src, _ = sf.read(path, start=start_frame, frames=want_frames, dtype="float64", always_2d=True)
    if not len(src) or not np.isfinite(src).all():
        raise ValueError(f"{name}: 선택한 구간이 비었거나 NaN/Inf가 있습니다")
    if np.max(np.abs(src)) == 0:
        raise ValueError(f"{name}: 선택한 구간이 무음입니다")
    if fs_src != fs:
        g = math.gcd(fs, fs_src)
        src = resample_poly(src, fs // g, fs_src // g, axis=0)
    return fade_edges(src, round(FADE_S * fs))


def builtin_source(fs):
    """항상 같은 약 4.5초 스테레오 자극: 핑크 잡음 버스트, 과도음, 150~400Hz 화음."""
    import numpy as np

    rng = np.random.default_rng(20261228)
    out = np.zeros((int(round(4.5 * fs)), 2))

    def add(start_s, sig, left, right):
        a = int(round(start_s * fs))
        out[a:a + len(sig), 0] += left * sig
        out[a:a + len(sig), 1] += right * sig

    def pink(seconds):
        n = int(round(seconds * fs))
        spec = np.fft.rfft(rng.standard_normal(n))
        f = np.fft.rfftfreq(n, 1 / fs)
        spec *= np.where((f >= 40) & (f <= 18000), 1 / np.sqrt(np.maximum(f, 1.0)), 0.0)
        sig = np.fft.irfft(spec, n)
        return fade_edges((sig / np.max(np.abs(sig)))[:, None], 0.01 * fs)[:, 0]

    for i, (left, right) in enumerate(((1.0, 0.3), (0.3, 1.0), (0.7, 0.7))):
        add(0.05 + 0.4 * i, pink(0.25), 0.6 * left, 0.6 * right)
    add(0.85, pink(0.25), 0.2, -0.2)  # 세 번째 버스트에 좌우 비상관 성분을 더한다

    t = np.arange(int(round(0.06 * fs))) / fs
    for i, (left, right) in enumerate(((0.8, 0.8), (0.9, 0.2), (0.2, 0.9), (0.8, 0.8))):
        add(1.35 + 0.25 * i, rng.standard_normal(len(t)) * np.exp(-t / 0.004) * 0.3, left, right)

    t = np.arange(int(round(0.9 * fs))) / fs
    attack = np.minimum(t / 0.005, 1.0)
    notes = ((2.4, 165.0, 0.9, 0.5), (2.4, 247.0, 0.5, 0.9), (2.4, 330.0, 0.7, 0.7),
             (2.95, 196.0, 0.4, 0.9), (2.95, 294.0, 0.9, 0.4), (2.95, 392.0, 0.7, 0.7),
             (3.5, 156.0, 0.8, 0.8), (3.5, 233.0, 0.9, 0.3), (3.5, 349.0, 0.3, 0.9))
    for start_s, f0, left, right in notes:
        tone = sum(np.sin(2 * np.pi * f0 * k * t) / k ** 2 for k in (1, 2, 3, 4))
        env = attack * np.exp(-t / 0.25)
        add(start_s, fade_edges((0.25 * tone * env)[:, None], FADE_S * fs / 4)[:, 0], left, right)
    return fade_edges(out, round(FADE_S * fs))


def render(src, irs):
    """자극을 스피커 1개 또는 2개의 IR로 컨볼루션한 (n, 2) 신호."""
    from scipy.signal import fftconvolve

    def conv(mono, ir):
        return fftconvolve(mono[:, None], ir, axes=0)

    stereo = src.shape[1] == 2
    if len(irs) == 2:
        if stereo:
            return conv(src[:, 0], irs[0]) + conv(src[:, 1], irs[1])
        return (conv(src[:, 0], irs[0]) + conv(src[:, 0], irs[1])) / math.sqrt(2.0)
    return conv((src[:, 0] + src[:, 1]) * 0.5 if stereo else src[:, 0], irs[0])


def match_levels(sig_a, sig_b, fs):
    """B를 A의 K-가중 에너지에 맞추고 공통 이득으로 피크를 정규화한다. 반환: (a, b, 정합 dB, 피크 이득 dB)."""
    import numpy as np
    from brir_modifier import verify
    from scipy.signal import resample_poly

    def k_energy(sig):  # K-가중 계수가 48kHz 기준이라 측정할 때만 변환한다
        if fs != 48000:
            g = math.gcd(48000, fs)
            sig = resample_poly(sig, 48000 // g, fs // g, axis=0)
        return float(verify._k_energy(sig))

    e_a, e_b = k_energy(sig_a), k_energy(sig_b)
    if not (math.isfinite(e_a) and math.isfinite(e_b) and e_a > 0 and e_b > 0):
        raise ValueError("렌더한 신호가 무음이어서 음량을 맞출 수 없습니다")
    sig_b = sig_b * math.sqrt(e_a / e_b)
    peak = max(float(np.max(np.abs(sig_a))), float(np.max(np.abs(sig_b))))
    peak_scale = 10 ** (PEAK_DBFS / 20.0) / peak
    return sig_a * peak_scale, sig_b * peak_scale, 10.0 * math.log10(e_a / e_b), 20.0 * math.log10(peak_scale)


def assemble(sig_a, sig_b, fs, answers):
    """트라이얼을 이어 붙인다. 정답과 무관하게 모든 구간의 위치와 길이가 같다. 반환: (audio, 트라이얼 기록)."""
    import numpy as np

    def tone(freq, seconds):
        t = np.arange(int(round(seconds * fs))) / fs
        sig = 10 ** (CUE_DBFS / 20.0) * np.sin(2 * np.pi * freq * t)
        return fade_edges(np.stack([sig, sig], 1), FADE_S * fs)

    def samples(seconds):
        return int(round(seconds * fs))

    chime = np.concatenate([tone(660.0, CHIME_S / 2), tone(990.0, CHIME_S / 2)])
    tick = tone(1500.0, TICK_S)
    clip_len = len(sig_a)
    a_off = len(chime) + samples(CHIME_GAP_S)
    b_off = a_off + clip_len + samples(AB_GAP_S)
    tick_off = b_off + clip_len + samples(AB_GAP_S)
    x_off = tick_off + len(tick) + samples(TICK_GAP_S)
    trial_len = x_off + clip_len + samples(RESPONSE_S)
    step = trial_len + samples(TRIAL_GAP_S)
    audio = np.zeros((step * len(answers) - samples(TRIAL_GAP_S), 2))
    trials = []
    for i, answer in enumerate(answers):
        start = i * step
        for off, sig in ((0, chime), (a_off, sig_a), (b_off, sig_b), (tick_off, tick),
                         (x_off, sig_a if answer == "A" else sig_b)):
            audio[start + off:start + off + len(sig)] = sig
        trials.append({"trial": i + 1, "start_s": start / fs, "a_start": start + a_off, "b_start": start + b_off,
                       "x_start": start + x_off, "clip_len": clip_len, "answer": answer})
    return audio, trials


def cue_text(trials):
    """청취 중에 봐도 되는 안내. 파일명, 라벨, 시드, 정답을 넣지 않는다."""
    lines = ["ABX 청취 안내",
             "순서: 시작음(2음) -> A -> B -> 틱 -> X -> 응답 시간(2초)",
             "X가 A와 같으면 A, B와 같으면 B를 적으세요. 모르겠으면 추측해서 적으세요.",
             "", "트라이얼  시작(mm:ss)"]
    for t in trials:
        minutes, seconds = divmod(int(t["start_s"]), 60)
        lines.append(f"{t['trial']:>8}  {minutes:02d}:{seconds:02d}")
    return "\n".join(lines) + "\n"


def write_outputs(paths, wav_bytes, cue, key):
    """세 파일을 새로 만든다. 실패하면 이번에 만든 파일만 지운다."""
    output_path, cue_path, key_path = paths
    created = []
    try:
        with open(output_path, "xb") as fh:
            created.append(output_path)
            fh.write(wav_bytes)
        with open(cue_path, "x", encoding="utf-8") as fh:
            created.append(cue_path)
            fh.write(cue)
        with open(key_path, "x", encoding="utf-8") as fh:
            created.append(key_path)
            json.dump(key, fh, ensure_ascii=False, indent=1, allow_nan=False)
    except BaseException:
        for path in reversed(created):
            try:
                os.remove(path)
            except OSError:
                pass
        raise


def run_make(args):
    names, paths = check_make_args(args)

    sys.path.insert(0, SCRIPTS_DIR)
    import numpy as np
    import soundfile as sf
    from brir_modifier import io as brir_io

    loaded_a = brir_io.load_input(args.brir_a, args.layout)
    loaded_b = brir_io.load_input(args.brir_b, args.layout)
    if loaded_a.fs != loaded_b.fs:
        raise ValueError(f"두 BRIR의 샘플레이트가 다릅니다: {loaded_a.fs} / {loaded_b.fs}")
    fs = loaded_a.fs
    irs_a, irs_b, shift_a, shift_b, aligned_len = align_irs(loaded_a, loaded_b, names)
    src = load_source(args.source, fs, args.start_sec, args.clip_sec) if args.source else builtin_source(fs)
    sig_a, sig_b, match_db, peak_scale_db = match_levels(render(src, irs_a), render(src, irs_b), fs)

    seed = secrets.randbits(32) if args.seed is None else args.seed
    rng = np.random.default_rng(seed)
    answers = ["AB"[int(rng.integers(0, 2))] for _ in range(args.trials)]
    audio, trials = assemble(sig_a, sig_b, fs, answers)
    buf = io.BytesIO()
    sf.write(buf, audio, fs, format="WAV", subtype="PCM_24")
    key = {"seed": seed, "label_a": args.label_a, "label_b": args.label_b,
           "brir_a": loaded_a.name, "brir_b": loaded_b.name, "pair": names, "sample_rate": fs,
           "t0_shift_a": shift_a, "t0_shift_b": shift_b, "aligned_brir_len": aligned_len,
           "match_gain_b_db": match_db, "peak_scale_db": peak_scale_db, "trials": trials}
    write_outputs(paths, buf.getvalue(), cue_text(trials), key)

    for path in paths:
        print(f"출력: {path}")
    print(f"트라이얼: {len(trials)}개")
    print(f"B 정합 게인: {match_db:+.2f} dB")
    print(f"피크: {20.0 * math.log10(float(np.max(np.abs(audio)))):.2f} dBFS")


# ---------------------------------------------------------------- score
def load_answers(path):
    with open(path, encoding="utf-8-sig") as fh:
        key = json.load(fh)
    trials = key.get("trials") if isinstance(key, dict) else None
    if not isinstance(trials, list) or not trials:
        raise ValueError(f"{os.path.basename(path)}: 트라이얼 목록이 없습니다")
    answers = [t.get("answer") if isinstance(t, dict) else None for t in trials]
    if any(a not in ("A", "B") for a in answers):
        raise ValueError(f"{os.path.basename(path)}: 정답 형식이 잘못되었습니다")
    return answers


def run_score(args):
    answers = load_answers(args.key)
    responses = [r.upper() for r in split_tokens(args.responses)]
    wrong = [r for r in responses if r not in ("A", "B")]
    if wrong:
        raise ValueError(f"응답은 A 또는 B여야 합니다: {wrong}")
    n = len(answers)
    if len(responses) != n:
        raise ValueError(f"응답 수({len(responses)})가 트라이얼 수({n})와 다릅니다")
    k = sum(r == a for r, a in zip(responses, answers))
    p = sum(math.comb(n, i) for i in range(k, n + 1)) / (2 ** n)
    print(f"정답: {k}/{n}")
    print(f"p-값(단측 이항): {p:.4f}")
    print("유의(p < 0.05)" if p < 0.05 else "구별했다는 증거 부족(동일하다는 뜻은 아님)")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="BRIR ABX 청취 WAV 생성과 채점")
    sub = p.add_subparsers(dest="command", required=True)
    m = sub.add_parser("make", help="ABX WAV, 안내, 정답 파일 생성")
    m.add_argument("brir_a")
    m.add_argument("brir_b")
    m.add_argument("output", help="출력 WAV(기존 파일은 덮어쓰지 않음)")
    m.add_argument("--source", help="1채널 또는 2채널 음원(생략하면 내장 자극)")
    m.add_argument("--start-sec", type=float, default=0.0, help="음원의 시작 위치(기본 0.0)")
    m.add_argument("--clip-sec", type=float, default=6.0, help="음원의 사용 길이(기본 6.0)")
    m.add_argument("--pair", nargs="+", default=["FL,FR"], help="스피커 1개 또는 2개(기본 FL,FR)")
    m.add_argument("--trials", type=int, default=8, help="5 이상(기본 8)")
    m.add_argument("--seed", type=int, help="생략하면 무작위. key.json에만 기록")
    m.add_argument("--layout", default="auto", help="auto, 프리셋 이름 또는 JSON 경로(두 BRIR에 함께 적용)")
    m.add_argument("--label-a", default="A", help="key.json에만 기록")
    m.add_argument("--label-b", default="B", help="key.json에만 기록")
    m.set_defaults(run=run_make)
    s = sub.add_parser("score", help="응답 채점")
    s.add_argument("key", help="<output>.key.json")
    s.add_argument("responses", nargs="+", help="A/B 응답(공백 또는 쉼표 구분)")
    s.set_defaults(run=run_score)
    return p.parse_args(argv)


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args(argv)
    try:
        args.run(args)
    except (ValueError, TypeError, OverflowError, RuntimeError, OSError) as exc:
        print(f"오류: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
