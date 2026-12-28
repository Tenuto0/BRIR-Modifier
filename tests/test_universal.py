"""C단계: 범용 레이어 자동 테스트.

사용: python -B tests/test_universal.py [테스트 이름 일부 ...]
기준 파일은 1, 2번 테스트만 읽으며, 환경 변수 BRIR_REF_INPUT이 없으면 두 테스트는 건너뛴다.
그 밖의 입력은 모두 여기에서 합성하고 임시 폴더에만 쓴다. 하나라도 실패하면 exit 1.
"""
import dataclasses
import functools
import hashlib
import itertools
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import time
import traceback
from unittest import SkipTest

builder_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(builder_root, "skill", "brir-modifier", "scripts"))

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
from scipy.signal import butter, lfilter, sosfiltfilt, sosfreqz  # noqa: E402
from scipy.special import eval_legendre, spherical_jn, spherical_yn  # noqa: E402

import modify_brir  # noqa: E402
from brir_modifier import __version__, acoustics, core, early_fallback, layouts, verify  # noqa: E402
from brir_modifier import io as brir_io  # noqa: E402
from brir_modifier.dsp import bp_sos  # noqa: E402

ABX_SCRIPT = os.path.join(builder_root, "tools", "make_abx.py")
FS = 48000
GROUND = ["FL", "FR", "FC", "BL", "BR", "SL", "SR", "WL", "WR"]
CEIL = ["TFL", "TFR", "TBL", "TBR"]
LAYOUT_51 = layouts.BUILTIN_LAYOUTS["5.1-12ch"]
# 빌드업과 공기 흡수가 없는 처리 경로용 설정(이전 기본값과 같은 음향 값)
NO_BUILDUP_CONFIG = core.ShapeConfig(
    early_db=-5.0, late_db=-6.0, low_rel_db=-12.0, plateau_ms=200.0, decay_t=0.72, itdg_ms=20.0,
    early_end_ms=50.0, buildup_end_ms=0.0, air_start_hz=4000.0, air_max_db=0.0, early_peak_rel_db=-8.5)


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def expect_error(fn, label, kind=ValueError):
    try:
        fn()
    except kind:
        return
    raise AssertionError(f"{label}: {kind.__name__}가 발생해야 합니다")


def quick_config(workers=1):
    """--preset fast(seed_pool=4)에 초기 시드와 대조군 수도 줄여 실행 시간을 낮춘다."""
    return modify_brir.build_config(preset="fast", early_ap_seed_pool=3, early_control_count=20, workers=workers)


def log(message):
    print(f"    {message.strip()}", flush=True)


# ---------------------------------------------------------------- 합성 BRIR
def direct_hrir(az, el, fs):
    """(n, 2) 직접음 커널. 음원 쪽 귀는 임펄스, 반대편 귀는 ITD 지연 + 3kHz 저역통과."""
    n = int(round(0.003 * fs))
    itd = int(round(0.00066 * abs(np.sin(np.radians(az)) * np.cos(np.radians(el))) * fs))
    ipsi = np.zeros(n)
    ipsi[0] = 1.0
    ipsi[int(round(0.0001 * fs))] += 0.25
    ipsi[int(round(0.00025 * fs))] -= 0.1
    if az % 180 == 0:
        return np.stack([ipsi, ipsi], 1)
    a = np.exp(-2 * np.pi * 3000 / fs)
    delayed = np.concatenate([np.zeros(itd), ipsi[:n - itd]])
    contra = lfilter([0.6 * (1 - a)], [1, -a], delayed)
    return np.stack([ipsi, contra] if az < 0 else [contra, ipsi], 1)


def make_brir(layout, fs=FS, t0_ms=10.0, seconds=1.0, rev_db=None, t60=0.5, mode60=0.0, seed=7):
    """rev_db가 있으면 t0+5ms부터 지수 감쇠 잡음(직접음 대비 에너지), mode60은 60Hz 방 모드 진폭."""
    n, t0 = int(round(seconds * fs)), int(round(t0_ms * fs / 1000))
    x = np.zeros((n, layout.n_channels))
    for sp in layout.speakers:
        if sp.role == "lfe":
            continue
        cols = [sp.left_idx, sp.right_idx]
        h = direct_hrir(sp.az_deg, sp.el_deg, fs)
        x[t0:t0 + len(h), cols] += h
        if rev_db is not None:
            start = t0 + int(round(0.005 * fs))
            t = np.arange(n - start) / fs
            rng = np.random.default_rng([seed, layouts.canonical_seed_id(sp.name)])
            noise = rng.standard_normal((len(t), 2)) * np.exp(-6.9078 * t / t60)[:, None]
            want = 10 ** (rev_db / 10) * np.max(np.sum(h ** 2, axis=0))
            x[start:, cols] += noise * np.sqrt(want / np.sum(noise ** 2, axis=0))
        if mode60:
            t = np.arange(n - t0) / fs
            fade = np.clip((1.5 - t) / 0.05, 0.0, 1.0)
            tone = mode60 * np.sin(2 * np.pi * 60 * t) * np.exp(-6.9078 * t / 3.0) * fade
            x[t0:, cols] += tone[:, None]
    return x


def write_wav(path, x, fs=FS):
    sf.write(path, x.astype(np.float32), fs, subtype="FLOAT")


def prepare_core(x, fs, layout):
    speakers = layout.active_speakers(x)
    t0s_orig = {sp.name: brir_io.speaker_t0(x, sp) for sp in speakers}
    noise_floor = brir_io.estimate_noise_floor(x, fs, speakers, t0s_orig)
    x_core, meta = brir_io.normalize_to_core(x, fs, layout, speakers)
    t0s = {sp.name: brir_io.speaker_t0(x_core, sp) for sp in speakers}
    early = early_fallback.classify_early_modes(x_core, speakers, t0s, noise_floor)
    return {"x": x_core, "meta": meta, "t0s": t0s, "noise_floor": noise_floor, "modes": early["modes"],
            "speakers": speakers, "layout": layout}


def run_prepared(prep, config=None):
    return core.run_core(
        prep["x"], prep["t0s"], quick_config() if config is None else config, log, layout=prep["layout"],
        early_modes=prep["modes"], noise_floor_info=prep["noise_floor"])


@functools.lru_cache(maxsize=None)
def base_51():
    """8, 9번 테스트가 함께 쓰는 잔향 5.1 (LFE = 0.5 * FC)."""
    x = make_brir(LAYOUT_51, rev_db=-3.0)
    x[:, 6:8] = 0.5 * x[:, 4:6]
    prep = prepare_core(x, FS, LAYOUT_51)
    return prep, run_prepared(prep)


def copy_meta(meta):
    return dataclasses.replace(meta, advisories=list(meta.advisories))


def onset_of(y, layout):
    return min(brir_io.speaker_t0(y, sp) for sp in layout.speakers if sp.role != "lfe")


def invariants_ok(verification):
    bad = [k for k, v in verification["checks"]["invariant"].items() if not v]
    check(not bad, f"invariant 실패: {bad}")


# ---------------------------------------------------------------- 테스트
def test_ref_early_classify():
    ref_input = os.environ.get("BRIR_REF_INPUT")
    if not ref_input:
        raise SkipTest("BRIR_REF_INPUT 미설정으로 건너뜀")
    prep = modify_brir.prepare(ref_input)
    modes = prep["early"]["modes"]
    check(sorted(modes) == sorted(GROUND + CEIL), f"활성 채널이 다름: {sorted(modes)}")
    wrong = {c: m for c, m in modes.items() if m != ("ceil" if c in CEIL else "shift")}
    check(not wrong, f"초기반사 판정이 다름: {wrong}")
    check(prep["meta"].is_exact_canonical, "is_exact_canonical이 거짓")
    check(prep["violations"] == [], f"트랙 뒤바뀜 오검출: {prep['violations']}")


def test_ref_profiles():
    ref_input = os.environ.get("BRIR_REF_INPUT")
    if not ref_input:
        raise SkipTest("BRIR_REF_INPUT 미설정으로 건너뜀")
    failed = {}
    workers = core.recommended_workers()
    configs = {"default": core.ShapeConfig(workers=workers),
               "no_buildup": dataclasses.replace(NO_BUILDUP_CONFIG, workers=workers),
               "expand": core.ShapeConfig(base_seed=20261226, workers=workers),
               "low_ild": core.ShapeConfig(low_ild=True, workers=workers)}
    with tempfile.TemporaryDirectory() as tmp:
        for name, cfg in configs.items():
            report, result = modify_brir.shape_file(ref_input, os.path.join(tmp, f"{name}.wav"), config=cfg,
                                                    progress=log)
            pools = [x["pool_evaluated"] for x in result.early_seed_selection if "selected_seeds" in x]
            if name in ("default", "low_ild"):  # 기본 시드는 지연 확장 없이 기존 선택을 유지한다
                check(pools and set(pools) == {12}, f"기본 시드의 pool_evaluated: {pools}")
            elif name == "expand":
                check(max(pools, default=0) > 12, f"지연 확장이 일어나지 않음: {pools}")
            if report["failures"]:
                failed[name] = report["failures"]
    check(not failed, f"기준 입력 검증 미달: {failed}")


def test_short_t0():
    for t0_ms in (0.0, 1.0, 10.0):
        x = make_brir(LAYOUT_51, t0_ms=t0_ms)
        t0 = int(round(t0_ms * FS / 1000))
        x_core, meta = brir_io.normalize_to_core(x, FS, LAYOUT_51, LAYOUT_51.active_speakers(x))
        check(x_core.shape == (core.N, 12) and onset_of(x_core, LAYOUT_51) == 1149, f"{t0_ms}ms 정규화 실패")
        check(meta.head_shift == 1149 - t0, f"{t0_ms}ms head_shift {meta.head_shift}")
        trim = brir_io.denormalize_from_core(x_core, copy_meta(meta), "trim")
        full = brir_io.denormalize_from_core(x_core, copy_meta(meta), "full")
        check(onset_of(trim, LAYOUT_51) == t0, f"{t0_ms}ms trim 후 t0 {onset_of(trim, LAYOUT_51)}")
        check(np.allclose(trim[:len(x)], x), f"{t0_ms}ms trim 라운드트립 값이 다름")
        check(onset_of(full, LAYOUT_51) == 1149 and len(full) - len(trim) == meta.head_shift,
              f"{t0_ms}ms full 길이 또는 t0가 다름")

    prep = prepare_core(make_brir(LAYOUT_51, t0_ms=0.0, rev_db=-3.0), FS, LAYOUT_51)
    result = run_prepared(prep)
    metas = {mode: copy_meta(prep["meta"]) for mode in ("trim", "full")}
    out = {mode: brir_io.denormalize_from_core(result.out_f64, metas[mode], mode) for mode in metas}
    check(all(np.isfinite(v).all() for v in out.values()), "출력에 NaN/Inf")
    kept = int(round(metas["trim"].kept_pre_ms * FS / 1000))
    check(0 <= kept <= 240, f"프리링 보호 길이 {kept}")
    check(len(out["full"]) - len(out["trim"]) == prep["meta"].head_shift - kept, "trim/full 길이 차가 다름")
    check(len(out["full"]) > len(out["trim"]), "full 출력이 더 길지 않음")
    check(abs(onset_of(out["trim"], LAYOUT_51) - kept) <= 2, "trim 출력의 t0가 다름")
    check(abs(onset_of(out["full"], LAYOUT_51) - 1149) <= 2, "full 출력의 t0가 다름")


def _response_db(column, fs, freqs=(500, 1000, 2000, 4000, 8000, 16000)):
    nz = np.nonzero(column)[0]
    n = np.arange(nz[0], nz[-1] + 1)
    return np.array([20 * np.log10(np.abs(np.sum(column[n] * np.exp(-2j * np.pi * f * n / fs)))) for f in freqs])


def _lag(a, b):
    """a에 대한 b의 지연(샘플)."""
    n = 1 << int(np.ceil(np.log2(len(a) + len(b))))
    r = np.fft.irfft(np.fft.rfft(b, n) * np.conj(np.fft.rfft(a, n)), n)
    k = int(np.argmax(r))
    return k if k < n // 2 else k - n


def test_resample_roundtrip():
    used = [c for sp in LAYOUT_51.speakers if sp.role != "lfe" for c in (sp.left_idx, sp.right_idx)]
    for fs in (44100, 96000):
        x = make_brir(LAYOUT_51, fs=fs)
        x_core, meta = brir_io.normalize_to_core(x, fs, LAYOUT_51, LAYOUT_51.active_speakers(x))
        check(x_core.shape == (core.N, 12) and onset_of(x_core, LAYOUT_51) == 1149, f"{fs} 정규화 실패")
        y = brir_io.denormalize_from_core(x_core, copy_meta(meta), "trim")
        lags = []
        for c in used:
            want = _response_db(x[:, c], fs)
            core_err = np.abs(_response_db(x_core[:, c], FS) - want).max()
            trip_err = np.abs(_response_db(y[:, c], fs) - want).max()
            check(core_err <= 0.1 and trip_err <= 0.1,
                  f"{fs} 트랙 {c} 이득 오차 48k {core_err:.3f} / 라운드트립 {trip_err:.3f} dB")
            lags.append(_lag(x[:, c], y[:, c]))
        check(max(lags) - min(lags) <= 1, f"{fs} 상대 지연이 달라짐: {lags}")
        check(max(abs(v) for v in lags) <= int(0.005 * fs) + 1, f"{fs} 시간축 이동이 큼: {lags}")

    with tempfile.TemporaryDirectory() as tmp:
        src, dst = os.path.join(tmp, "in.wav"), os.path.join(tmp, "out.wav")
        write_wav(src, make_brir(LAYOUT_51, fs=44100, rev_db=-3.0), 44100)
        modify_brir.shape_file(src, dst, layout_arg="5.1-12ch", config=quick_config(), progress=log)
        y, fs = sf.read(dst, always_2d=True)
        check(fs == 44100 and y.shape[1] == 12, f"출력 형식 {fs} Hz, {y.shape}")
        check(np.isfinite(y).all() and np.any(y), "출력이 무음이거나 NaN/Inf")
        check(os.path.isfile(dst + ".channels.txt"), "비표준 레이아웃의 사이드카가 없음")
        with open(dst + ".report.json", encoding="utf-8") as fh:
            text = fh.read()
        report = json.loads(text)
        check(report["sample_rate_in"] == 44100, "리포트 샘플레이트가 다름")
        check(os.path.basename(tmp) not in text, "리포트에 경로가 들어 있음")


def test_layouts():
    check(LAYOUT_51.n_channels == 12 and [s.name for s in LAYOUT_51.speakers]
          == ["FL", "FR", "FC", "LFE", "SL", "SR"], "5.1-12ch 구성이 다름")
    expect_error(lambda: layouts.resolve_layout(14, "5.1-12ch"), "트랙 수 불일치")

    h14 = layouts.BUILTIN_LAYOUTS["hesuvi-14ch"]
    want = {"FL": (0, 1), "SL": (2, 3), "BL": (4, 5), "FC": (6, 13), "FR": (8, 7), "SR": (10, 9), "BR": (12, 11)}
    check({s.name: (s.left_idx, s.right_idx) for s in h14.speakers} == want, "hesuvi-14ch 매핑이 다름")
    marked = np.tile(np.arange(1.0, 15.0), (4, 1))
    plan = core.ChannelPlan(h14, h14.active_speakers(marked))
    for name, (left, right) in want.items():
        check(np.array_equal(plan.pair(marked, name)[0], [left + 1, right + 1]), f"{name} 귀 순서가 다름")

    h30 = layouts.BUILTIN_LAYOUTS["hesuvi-30ch"]
    got = {s.name: (s.left_idx, s.right_idx) for s in h30.speakers}
    extra = ("WL", "WR", "TFL", "TFR", "TSL", "TSR", "TBL", "TBR")
    check(all(got[n] == (14 + 2 * i, 15 + 2 * i) for i, n in enumerate(extra))
          and all(got[n] == v for n, v in want.items()), "hesuvi-30ch 매핑이 다름")

    for n in (2, 12, 24):
        expect_error(lambda: layouts.resolve_layout(n), f"{n}ch 자동 인식")

    with tempfile.TemporaryDirectory() as tmp:
        for layout in (h14, h30):
            path = os.path.join(tmp, f"{layout.name}.wav")
            write_wav(path, make_brir(layout))
            loaded = brir_io.load_input(path)
            check(loaded.layout.name == layout.name, f"{layout.name} 자동 인식 실패")
            t0s = {s.name: brir_io.speaker_t0(loaded.x, s) for s in loaded.layout.active_speakers(loaded.x)}
            swapped = layouts.check_track_swap(loaded.x, loaded.fs, loaded.layout, t0s)
            check(swapped == [], f"{layout.name} 트랙 뒤바뀜 오검출: {swapped}")

        path = os.path.join(tmp, "stereo.wav")
        write_wav(path, make_brir(layouts.BUILTIN_LAYOUTS["stereo-2ch"]))
        stereo = brir_io.load_input(path, "stereo-2ch").layout
        check([(s.name, s.left_idx, s.right_idx, s.role) for s in stereo.speakers] == [("FL", 0, 1, "center")],
              "stereo-2ch 구성이 다름")

        path = os.path.join(tmp, "side.wav")
        write_wav(path, make_brir(LAYOUT_51))
        expect_error(lambda: brir_io.load_input(path), "사이드카 없는 12ch")
        layouts.write_channels_sidecar(path + ".channels.txt", LAYOUT_51)
        loaded = brir_io.load_input(path)
        check([(s.name, s.left_idx, s.right_idx, s.role) for s in loaded.layout.speakers]
              == [(s.name, s.left_idx, s.right_idx, s.role) for s in LAYOUT_51.speakers], "사이드카 해석이 다름")

        for layout, has_sidecar in ((h14, True), (layouts.BUILTIN_LAYOUTS["7.1-16ch"], False)):
            out = os.path.join(tmp, f"save-{layout.name}.wav")
            brir_io.save_output(out, np.zeros((16, layout.n_channels)), FS, layout)
            check(os.path.isfile(out + ".channels.txt") == has_sidecar, f"{layout.name} 사이드카 저장 규칙이 다름")


def test_synthetic_fallback():
    prep = prepare_core(make_brir(LAYOUT_51), FS, LAYOUT_51)
    check(set(prep["modes"].values()) == {"synthetic"}, f"synthetic이 아님: {prep['modes']}")
    result = run_prepared(prep)
    check(result.target_mode == "kernel_fallback", f"target_mode {result.target_mode}")
    check(np.isfinite(result.out_f64).all() and np.isfinite(result.out_f32).all(), "출력에 NaN/Inf")
    verification = verify.verify(result)
    invariants_ok(verification)
    for key in verify.SYNTHETIC_NA:
        check(key not in verification["checks"]["target"], f"{key}가 N/A 처리되지 않음")
        check(all(key in r["not_applicable"] for r in verification["channels"].values()), f"{key} 기록 누락")


def test_truncated_300ms():
    x = make_brir(LAYOUT_51, seconds=0.3, rev_db=0.0, t60=0.4)
    prep = prepare_core(x, FS, LAYOUT_51)
    nf = prep["noise_floor"]
    check(nf["status"] != "known", f"잘린 잔향을 잡음 바닥으로 인정함: {nf}")
    check("synthetic" not in prep["modes"].values(), f"synthetic 오판: {prep['modes']}")


def test_noise_floor_decay_and_flat():
    # 잘린 잔향은 느리게 감쇠해도 잡음 바닥으로 인정하지 않는다
    cases = [(t60, seconds) for t60 in (1.0, 1.5, 2.0, 2.5) for seconds in (0.25, 0.40, 0.60)] + [(1.5, 0.18)]
    for t60, seconds in cases:
        prep = prepare_core(make_brir(LAYOUT_51, seconds=seconds, rev_db=0.0, t60=t60), FS, LAYOUT_51)
        wrong = {c: v for c, v in prep["noise_floor"]["channels"].items() if v["rel_direct_per_ms"] is not None}
        check(not wrong, f"t60 {t60}, {seconds}s: 잔향을 잡음 바닥으로 인정함 {wrong}")
        check("synthetic" not in prep["modes"].values(), f"t60 {t60}, {seconds}s: synthetic 오판 {prep['modes']}")

    # 평탄한 잡음은 대부분 인정하고 밀도도 이론값과 맞는다
    sigma = 10 ** (-50 / 20)
    _, h = sosfreqz(bp_sos(500, 2000, FS), worN=4096, fs=FS)
    expected_density = sigma ** 2 * (FS / 1000.0) * float(np.mean(np.abs(h) ** 4))  # sosfiltfilt는 |H|^2를 곱한다
    base = make_brir(LAYOUT_51, seconds=1.6, rev_db=-3.0, t60=0.4)
    speakers = LAYOUT_51.active_speakers(base)
    cols = [i for sp in speakers for i in (sp.left_idx, sp.right_idx)]
    entries = []
    for seed in range(10):
        x = base.copy()
        x[:, cols] += sigma * np.random.default_rng([101, seed]).standard_normal((len(x), len(cols)))
        t0s = {sp.name: brir_io.speaker_t0(x, sp) for sp in speakers}
        entries += brir_io.estimate_noise_floor(x, FS, speakers, t0s)["channels"].values()
    known = [v["noise_floor_density_per_ms"] for v in entries if v["rel_direct_per_ms"] is not None]
    check(len(entries) == 50 and len(known) / len(entries) >= 0.80, f"평탄 잡음 인정 비율 {len(known)}/{len(entries)}")
    error = 10 * np.log10(np.median(known) / expected_density)
    print(f"    평탄 잡음 인정 {len(known)}/{len(entries)}, 밀도 중앙값 오차 {error:+.2f} dB")
    check(abs(error) <= 2.0, f"잡음 밀도 오차 {error:+.2f} dB")


def test_long_input_tail_preserved():
    x = make_brir(LAYOUT_51, seconds=3.0, t60=0.5, rev_db=-3.0)
    a, b, fade = int(round(2.055 * FS)), int(round(2.55 * FS)), core.ms(20)
    burst = 0.02 * np.sin(2 * np.pi * 80 * np.arange(b - a) / FS)
    ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(fade) / fade)
    burst[:fade] *= ramp
    burst[-fade:] *= ramp[::-1]
    for sp in LAYOUT_51.active_speakers(x):
        x[a:b, [sp.left_idx, sp.right_idx]] += burst[:, None]
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "long.wav")
        write_wav(path, x)
        prep = modify_brir.prepare(path, layout_arg="5.1-12ch",
                                   config=dataclasses.replace(quick_config(), decay_t=1.8))
        prep_std = modify_brir.prepare(path, layout_arg="5.1-12ch",
                                       config=dataclasses.replace(quick_config(), decay_t=1.0))
    check(len(prep_std["x_core"]) == core.N, f"STANDARD 입력 길이 {len(prep_std['x_core'])}")
    check(len(prep["x_core"]) == 131072, f"LONG 입력 길이 {len(prep['x_core'])}")

    def run(x_core):
        return core.run_core(
            x_core, prep["t0s"], prep["config"], log, layout=prep["loaded"].layout,
            early_modes=prep["early"]["modes"], noise_floor_info=prep["noise_floor"], lfe_info=prep["lfe_info"])

    full = run(prep["x_core"])
    applied = {c: full.lp_tail_info[c]["applied"] for c in full.plan.active}
    check(all(v is False for v in applied.values()), f"저역 꼬리 처리가 적용됨: {applied}")
    cut = run(prep["x_core"][:core.N])

    sos = butter(4, [60, 100], "bandpass", fs=FS, output="sos")
    lo, hi = int(round(2.1 * FS)), int(round(2.5 * FS))

    def burst_db(y, c):
        band = sosfiltfilt(sos, full.plan.pair(y, c), axis=0)[lo:hi]
        return 10 * np.log10(max(float(np.sum(band ** 2)), 1e-30))

    for c in full.plan.active:
        source, kept, lost = (burst_db(y, c) for y in (prep["x_core"], full.out_f64, cut.out_f64))
        print(f"    {c}: 80 Hz 꼬리 입력 대비 {kept - source:+.2f} dB, 절단 대조군 대비 {kept - lost:+.1f} dB")
        check(abs(kept - source) <= 1.0, f"{c}: 80 Hz 꼬리가 입력과 {kept - source:+.2f} dB 다름")
        check(kept - lost >= 20.0, f"{c}: 80 Hz 꼬리가 절단 대조군보다 {kept - lost:.1f} dB만 큼")
    invariants_ok(verify.verify(full))


def test_long_60hz_mode():
    prep = prepare_core(make_brir(LAYOUT_51, seconds=1.6, rev_db=-3.0, mode60=0.02), FS, LAYOUT_51)
    for name, cfg in (("현재 기본값", core.ShapeConfig()), ("빌드업 없음", NO_BUILDUP_CONFIG)):
        verification = verify.verify(run_prepared(prep, cfg))
        etc, adv = verification["etc_500ms_median_db"], verification["checks"]["advisory"]
        check(adv.get("etc_500ms_median_200hz") is True, f"{name}: 200Hz HPF ETC 미달: {etc}")
        check(adv.get("etc_500ms_median_broadband") is False, f"{name}: 광대역 ETC가 advisory 미달이 아님: {etc}")
        check(not any("broadband" in f for f in verification["failures"]), f"{name}: 광대역 ETC가 failures에 들어감")


def test_direct_preserved_tamper():
    """직접음 분해 결과가 원본과 한 샘플이라도 다르면 direct_preserved가 실패한다."""
    result = base_51()[1]
    check(verify.verify(result)["checks"]["invariant"]["direct_preserved"], "훼손 전 direct_preserved 실패")
    c = result.plan.active[0]
    dry_raw = result.dry_raw[c].copy()
    dry_raw[result.t0s[c], 0] += 1e-3
    tampered = dataclasses.replace(result, dry_raw={**result.dry_raw, c: dry_raw})  # 공유하는 원본은 바꾸지 않는다
    failures = verify.verify(tampered)["failures"]
    check("invariant:direct_preserved" in failures, f"{c} 훼손을 잡지 못함: {failures}")


def test_lfe_modes():
    prep, result = base_51()
    info = result.lfe_info
    check(info["lfe_mode"] == "scaled_fc_copy" and abs(info["scale"] - 0.5) < 1e-6, f"scaled 판정: {info}")
    check(np.allclose(result.out_f64[:, 6:8], 0.5 * result.out_f64[:, 4:6], rtol=0, atol=1e-9),
          "출력 LFE가 0.5 * FC가 아님")
    invariants_ok(verify.verify(result))

    x = prep["x"].copy()
    x[:, 6:8] = 0.0
    x[1149:6000, 6:8] = np.random.default_rng(11).standard_normal((6000 - 1149, 2)) * 0.1
    info = layouts.analyze_lfe(x, LAYOUT_51)
    check(info["lfe_mode"] == "passthrough", f"passthrough 판정: {info}")
    out = core.apply_lfe(result.out_f64.copy(), x, LAYOUT_51, info)
    check(np.array_equal(out[:, 6:8], x[:, 6:8]), "passthrough 값이 다름")
    check(np.array_equal(out[:, :6], result.out_f64[:, :6]), "LFE 처리가 다른 트랙을 바꿈")

    x[:, 6:8] = 0.0
    info = layouts.analyze_lfe(x, LAYOUT_51)
    check(info["lfe_mode"] == "silent", f"silent 판정: {info}")
    out = core.apply_lfe(result.out_f64.copy(), x, LAYOUT_51, info)
    check(not np.any(out[:, 6:8]), "silent 출력이 0이 아님")


def test_workers_determinism():
    prep, serial = base_51()
    check(serial.config.seed_pool == 4 and serial.config.workers == 1, "기준 설정이 다름")
    parallel = run_prepared(prep, quick_config(workers=2))
    check(serial.late_seeds == parallel.late_seeds, f"후기 시드: {serial.late_seeds} / {parallel.late_seeds}")
    check(serial.early_ap_seeds == parallel.early_ap_seeds, "초기 올패스 시드가 다름")
    diff = float(np.abs(serial.out_f64 - parallel.out_f64).max())
    check(np.array_equal(serial.out_f64, parallel.out_f64), f"workers 1/2 출력이 다름(최대 차 {diff:.3e})")


def test_param_extremes_and_guards():
    failed = []
    for e, late, p, t in itertools.product((-12.0, -2.0), (-15.0, -2.0), (80.0, 350.0), (0.35, 1.5)):
        cfg = core.ShapeConfig(early_db=e, late_db=late, plateau_ms=p, decay_t=t)
        try:
            tr = core.solve_transition(e, late, cfg)
        except RuntimeError as exc:
            failed.append((e, late, p, t, str(exc)[:80]))
            continue
        finite = all(np.isfinite(v).all() for v in tr.values())
        if not finite or tr["residual_db"] >= 1e-8:
            failed.append((e, late, p, t, f"residual {tr['residual_db']}"))
    check(not failed, f"solve_transition 실패 {len(failed)}건: {failed}")

    expect_error(lambda: core.ShapeConfig(itdg_ms=9.0), "itdg_ms=9")
    expect_error(lambda: core.ShapeConfig(early_db=6.5), "early_db 범위")

    with tempfile.TemporaryDirectory() as tmp:
        config_path = os.path.join(tmp, "config.json")
        with open(config_path, "w", encoding="utf-8") as fh:
            json.dump({"itdg_ms": 9}, fh)
        expect_error(lambda: modify_brir.build_config(config_path), "설정 JSON의 itdg_ms=9")

        x = make_brir(LAYOUT_51)
        columns = {"FL": (0, 1), "FR": (2, 3), "FC": (4, 5), "SL": (8, 9), "SR": (10, 11)}
        folder = os.path.join(tmp, "split")
        os.mkdir(folder)
        for name, (left, right) in columns.items():
            if name in ("FL", "SL"):
                write_wav(os.path.join(folder, f"{name}.wav"), x[:, [left, right]])
            else:
                write_wav(os.path.join(folder, f"{name}-left.wav"), x[:, left])
                write_wav(os.path.join(folder, f"{name}-right.wav"), x[:, right])
        loaded = brir_io.load_input(folder)
        check([s.name for s in loaded.layout.speakers] == list(columns), "폴더 입력의 채널 순서가 다름")
        for sp in loaded.layout.speakers:
            check(np.array_equal(loaded.x[:, [sp.left_idx, sp.right_idx]],
                                 x[:, list(columns[sp.name])].astype(np.float32)), f"{sp.name} 값이 다름")

        for seconds in (6.0, 11.0):
            path = os.path.join(tmp, f"sweep{int(seconds)}.wav")
            t = np.arange(int(seconds * FS)) / FS
            sweep = 0.5 * np.sin(2 * np.pi * (20 * t + (2000 - 20) / (2 * seconds) * t ** 2))
            write_wav(path, np.stack([sweep, sweep], 1))
            expect_error(lambda: brir_io.load_input(path, "stereo-2ch"), f"{seconds:.0f}s 스윕")

        t0s = {s.name: brir_io.speaker_t0(x, s) for s in LAYOUT_51.active_speakers(x)}
        check(layouts.check_track_swap(x, FS, LAYOUT_51, t0s) == [], "정상 트랙을 위반으로 판정")
        swapped = x.copy()
        swapped[:, [0, 1]] = x[:, [1, 0]]
        found = layouts.check_track_swap(swapped, FS, LAYOUT_51, t0s)
        check([v["channel"] for v in found] == ["FL"], f"뒤바뀐 FL 감지 실패: {found}")

        src = os.path.join(tmp, "swapped.wav")
        write_wav(src, swapped)
        expect_error(lambda: modify_brir.shape_file(src, os.path.join(tmp, "o.wav"), layout_arg="5.1-12ch"),
                     "CLI의 트랙 뒤바뀜 거부")
        expect_error(lambda: modify_brir.shape_file(src, src, layout_arg="5.1-12ch"), "입력 덮어쓰기 거부")


# ---------------------------------------------------------------- Impulcifer-pip313 출력물
# 기대 트랙 순서는 구현 상수를 쓰지 않고 여기에 따로 적는다
SPEAKERS_16 = ("FL", "FR", "FC", "LFE", "BL", "BR", "SL", "SR", "WL", "WR",
               "TFL", "TFR", "TSL", "TSR", "TBL", "TBR")
ORDER_11 = ("FL", "FR", "FC", "BL", "BR", "SL", "SR", "TFL", "TFR", "TBL", "TBR")
ORDER_13 = ("FL", "FR", "FC", "BL", "BR", "SL", "SR", "TFL", "TFR", "TSL", "TSR", "TBL", "TBR")
COMPACT = {14: ("FL", "FR", "FC", "SL", "SR", "BL", "BR"),
           16: ("FL", "FR", "SL", "SR", "BL", "BR", "TFL", "TFR")}


def ear_tracks(names):
    return tuple(f"{name}-{ear}" for name in names for ear in ("left", "right"))


HESUVI_TRACKS = (
    "FL-left", "FL-right", "SL-left", "SL-right", "BL-left", "BL-right", "FC-left",
    "FR-right", "FR-left", "SR-right", "SR-left", "BR-right", "BR-left", "FC-right",
) + ear_tracks(("WL", "WR", "TFL", "TFR", "TSL", "TSR", "TBL", "TBR"))


def layout_of(tracks):
    return layouts.layout_from_tracks("test", tracks)


def save_in(tmp, folder, filename, x):
    os.makedirs(os.path.join(tmp, folder), exist_ok=True)
    path = os.path.join(tmp, folder, filename)
    write_wav(path, x)
    return path


def check_filename_load(path, preset, tracks):
    loaded = brir_io.load_input(path)
    name = os.path.basename(path)
    check(loaded.layout.name == preset, f"{name}: {loaded.layout.name} != {preset}")
    check(loaded.layout.channel_labels == tracks, f"{name}: 트랙 매핑이 다름 {loaded.layout.channel_labels}")
    check(loaded.layout_source == "filename", f"{name}: layout_source {loaded.layout_source}")
    check(any(name.lower() in note for note in loaded.notes), f"{name}: notes에 파일명 안내가 없음 {loaded.notes}")
    return loaded


def check_impulcifer_names(tmp):
    for n in range(16, 33, 2):
        preset = {16: "7.1-16ch", 32: "standard-32ch"}.get(n, f"hrir-{n}ch")
        tracks = ear_tracks(SPEAKERS_16[:n // 2])
        check_filename_load(save_in(tmp, f"hrir{n}", "hrir.wav", make_brir(layout_of(tracks))), preset, tracks)
    for n in range(14, 31, 2):
        tracks = HESUVI_TRACKS[:n]
        path = save_in(tmp, f"hesuvi{n}", "hesuvi.wav", make_brir(layout_of(tracks)))
        check_filename_load(path, f"hesuvi-{n}ch", tracks)

    tracks = ear_tracks(("FL", "FR"))
    check_filename_load(save_in(tmp, "jdsp", "jamesdsp.wav", make_brir(layout_of(tracks))), "stereo-4ch", tracks)

    x = make_brir(layouts.BUILTIN_LAYOUTS["standard-32ch"])
    loaded = brir_io.load_input(save_in(tmp, "responses", "responses.wav", x))
    check(loaded.layout.name == "standard-32ch", f"responses.wav: {loaded.layout.name}")
    check(any("중간 파일" in note for note in loaded.notes), f"responses.wav 안내가 없음: {loaded.notes}")

    for filename in ("headphone-responses.wav", "room-responses.wav"):
        path = save_in(tmp, "measure", filename, x)
        expect_error(lambda: brir_io.load_input(path), f"{filename} auto 거부")
        check(brir_io.load_input(path, "standard-32ch").layout.name == "standard-32ch", f"{filename} 명시 우회 실패")


def check_compact_output(path, compact):
    name = os.path.basename(path)
    check(layouts.read_ichl_tracks(path, compact.n_channels) == compact.channel_labels, f"{name}: ICHL 보존 실패")
    side = layouts.parse_channels_sidecar(path + ".channels.txt", compact.n_channels)
    check(layouts.same_mapping(side, compact), f"{name}: 사이드카 매핑이 다름")
    loaded = brir_io.load_input(path)
    check(loaded.layout_source == "sidecar+ichl" and loaded.from_ichl, f"{name}: {loaded.layout_source}")
    check(layouts.same_mapping(loaded.layout, compact), f"{name}: 다시 읽은 매핑이 다름")


def check_ichl_roundtrip(tmp):
    for n, names in COMPACT.items():
        compact = layout_of(ear_tracks(names))
        x = make_brir(compact, rev_db=-3.0)
        src = save_in(tmp, f"compact{n}", "compact.wav", x)
        layouts.append_ichl_tracks(src, compact)
        loaded = brir_io.load_input(src)
        check(loaded.layout_source == "ichl" and loaded.from_ichl and loaded.notes, f"{n}ch: {loaded.layout_source}")
        check(loaded.layout.channel_labels == compact.channel_labels, f"{n}ch ICHL 매핑이 다름")
        standard = layouts.BUILTIN_LAYOUTS[layouts.AUTO_LAYOUTS[n]]
        check(not layouts.same_mapping(loaded.layout, standard), f"{n}ch 시험 배치가 표준 배치와 같음")

        saved = os.path.join(os.path.dirname(src), "saved.wav")
        brir_io.save_output(saved, loaded.x, loaded.fs, loaded.layout, embed_ichl=True)
        check_compact_output(saved, compact)

        shaped = os.path.join(os.path.dirname(src), "shaped.wav")
        report, _ = modify_brir.shape_file(src, shaped, config=quick_config(), progress=log)
        check_compact_output(shaped, compact)
        with open(shaped, "rb") as fh:
            digest = hashlib.sha256(fh.read()).hexdigest()
        with open(shaped + ".report.json", encoding="utf-8") as fh:
            stored = json.load(fh)
        check(report["output_sha256"] == stored["output_sha256"] == digest, f"{n}ch output_sha256 불일치")

        layouts.write_channels_sidecar(src + ".channels.txt", standard)
        expect_error(lambda: brir_io.load_input(src), f"{n}ch 사이드카/ICHL 불일치")

        path = save_in(tmp, f"priority{n}", "hrir.wav" if n == 16 else "hesuvi.wav", x)
        layouts.append_ichl_tracks(path, compact)
        check(brir_io.load_input(path).layout_source == "ichl", f"{n}ch ICHL이 파일명보다 우선하지 않음")


def riff_chunk(chunk_id, payload, size=None):
    size = len(payload) if size is None else size
    return chunk_id + struct.pack("<I", size) + payload + b"\0" * (len(payload) % 2)


def write_riff(path, data, fix_size=True):
    data = bytearray(data)
    if fix_size:
        struct.pack_into("<I", data, 4, len(data) - 8)
    with open(path, "wb") as fh:
        fh.write(data)


def check_ichl_broken(tmp):
    layout = layouts.BUILTIN_LAYOUTS["stereo-4ch"]
    with open(save_in(tmp, "broken", "plain.wav", make_brir(layout)), "rb") as fh:
        base = fh.read()
    tracks = list(layout.channel_labels)

    def body(names=tracks, version=1):
        return json.dumps({"version": version, "tracks": names}).encode("utf-8")

    path = os.path.join(tmp, "broken", "bad.wav")
    good = riff_chunk(b"ICHL", body())
    write_riff(path, base + good)
    check(layouts.read_ichl_tracks(path, 4) == tuple(tracks), "정상 ICHL을 읽지 못함")
    cases = {
        "중복": good + good,
        "잘림": riff_chunk(b"ICHL", body(), size=len(body()) + 100),
        "4096B 초과": riff_chunk(b"ICHL", body() + b" " * 4096),
        "잘못된 JSON": riff_chunk(b"ICHL", b"{not json"),
        "version 2": riff_chunk(b"ICHL", body(version=2)),
        "version true": riff_chunk(b"ICHL", body(version=True)),
        "트랙 수 불일치": riff_chunk(b"ICHL", body(tracks[:2])),
        "비표준 이름": riff_chunk(b"ICHL", body(["XX-left", "XX-right", *tracks[2:]])),
        "한쪽 귀": riff_chunk(b"ICHL", body([*tracks[:3], "FC-left"])),
    }
    for label, chunks in cases.items():
        write_riff(path, base + chunks)
        expect_error(lambda: layouts.read_ichl_tracks(path, 4), f"{label} read_ichl_tracks")
        expect_error(lambda: brir_io.load_input(path), f"{label} auto")
        check(brir_io.load_input(path, "stereo-4ch").layout.name == "stereo-4ch", f"{label}: --layout 우회 실패")

    # ICHL이 없으면 컨테이너가 이상해도 기존 soundfile 입력을 그대로 받는다
    with open(save_in(tmp, "broken", "plain16.wav", make_brir(layouts.BUILTIN_LAYOUTS["7.1-16ch"])), "rb") as fh:
        base = fh.read()
    compat = {
        "크기 초과 청크": (base + riff_chunk(b"JUNK", b"abcd", size=1000), True),
        "잘린 data 청크": (base[:-10], True),
        "RIFF 크기 불일치": (base[:-10], False),
    }
    for label, (data, fix_size) in compat.items():
        write_riff(path, data, fix_size)
        check(layouts.read_ichl_tracks(path, 16) is None, f"{label}: None이 아님")
        check(brir_io.load_input(path).layout.name == "7.1-16ch", f"{label}: 기존 입력 호환 실패")


def check_truehd(tmp):
    for filename, preset, order in (("truehd_11ch_11ch.wav", "truehd-7.0.4-22ch", ORDER_11),
                                    ("truehd_13ch_13ch.wav", "truehd-7.0.6-26ch", ORDER_13)):
        tracks = ear_tracks(order)
        check_filename_load(save_in(tmp, preset, filename, make_brir(layout_of(tracks))), preset, tracks)

    standard = layouts.BUILTIN_LAYOUTS["standard-32ch"]
    ears = {s.name: [s.left_idx, s.right_idx] for s in standard.speakers}
    full = make_brir(standard, rev_db=-3.0)
    full[:, ears["TSL"] + ears["TSR"]] = 0.0
    partial = full[:, [i for name in ORDER_11 for i in ears[name]]]
    save_in(tmp, "partial", "hrir.wav", full)
    path = save_in(tmp, "partial", "truehd_13ch_11ch.wav", partial)
    loaded = brir_io.load_input(path)
    check(loaded.layout_source == "truehd_sibling", f"부분 TrueHD: {loaded.layout_source}")
    check(loaded.layout.channel_labels == ear_tracks(ORDER_11), "부분 TrueHD 매핑이 다름")
    check(any("hrir.wav" in note for note in loaded.notes), f"형제 파일 안내가 없음: {loaded.notes}")

    changed = partial.copy()
    changed[2000, 0] += 0.1
    write_wav(path, changed)
    expect_error(lambda: brir_io.load_input(path), "샘플이 다른 부분 TrueHD")
    alone = save_in(tmp, "alone", "truehd_13ch_11ch.wav", partial)
    expect_error(lambda: brir_io.load_input(alone), "형제 없는 부분 TrueHD")

    for filename, count in (("truehd_11ch_8ch.wav", 8), ("truehd_11ch_9ch.wav", 10)):
        path = save_in(tmp, filename[:-4], filename, make_brir(layout_of(ear_tracks(ORDER_11[:count]))))
        expect_error(lambda: brir_io.load_input(path), f"{filename} ({2 * count}ch)")


def check_renamed(tmp):
    x = make_brir(layouts.BUILTIN_LAYOUTS["7.1.4-24ch"])
    path = save_in(tmp, "renamed", "renamed_room.wav", x)
    expect_error(lambda: brir_io.load_input(path), "이름을 바꾼 24ch")

    # LFE는 make_brir가 무음으로 두고 BL/SL에는 신호가 있다
    path = save_in(tmp, "renamed", "renamed_30.wav", make_brir(layout_of(ear_tracks(SPEAKERS_16[:15]))))
    try:
        modify_brir.prepare(path)
    except ValueError as exc:
        check(all(text in str(exc) for text in ("한쪽 귀", "입력은 30트랙입니다", "hrir-30ch")), f"안내가 다름: {exc}")
    else:
        raise AssertionError("이름을 바꾼 30ch HRIR: ValueError가 발생해야 합니다")

    path = save_in(tmp, "renamed", "renamed_16.wav", make_brir(layout_of(HESUVI_TRACKS[:16])))
    prep = modify_brir.prepare(path)
    check(prep["loaded"].layout.name == "7.1-16ch", f"renamed_16: {prep['loaded'].layout.name}")
    check(prep["violations"], "renamed_16: 좌우 검사에 걸리지 않음")
    check(prep["alternative_layouts"] == ["hesuvi-16ch"], f"대안이 다름: {prep['alternative_layouts']}")
    check(modify_brir.inspection(prep)["alternative_layouts"] == ["hesuvi-16ch"], "진단 JSON에 대안이 없음")


def test_impulcifer_outputs():
    with tempfile.TemporaryDirectory() as tmp:
        check_impulcifer_names(tmp)
        check_ichl_broken(tmp)
        check_truehd(tmp)
        check_renamed(tmp)
        check_ichl_roundtrip(tmp)


def test_window_corners():
    """허용 범위 모서리의 전이 풀이와 원본 반사 배치."""
    t0 = 1149
    t = np.arange(core.N - t0) / FS
    p = np.zeros((core.N, 2))
    p[t0:] = np.random.default_rng(5).standard_normal((len(t), 2)) * np.exp(-t / 0.08)[:, None]
    for a in (18.0, 25.0):
        for b in (max(45.0, a + 25.0), min(65.0, a + 40.0)):
            for build in (0.0, a + 10.0, b - 10.0):
                cfg = core.ShapeConfig(itdg_ms=a, early_end_ms=b, buildup_end_ms=build)
                label = f"a={a} b={b} build={build}"
                trans = core.solve_transition(cfg.early_db, cfg.late_db, cfg)
                check(trans["residual_db"] < 1e-8 and all(np.isfinite(v).all() for v in trans.values()),
                      f"{label}: solve_transition 실패")
                win = cfg.window
                for ceiling in (False, True):
                    er = core.shifted_original_early(p, t0, 0, 0.55, cfg.base_seed, 0, ceiling, 120, win)[0]
                    head, tail = t0 + core.ms(win.a), t0 + core.ms(win.full_end)
                    check(np.isfinite(er).all() and np.any(er[head:tail]), f"{label}: 초기반사가 비었거나 NaN")
                    check(not np.any(er[:head]) and not np.any(er[tail:]), f"{label}: 창 밖에 신호")

    for bad in ({"early_end_ms": 74.0, "itdg_ms": 18.0}, {"buildup_end_ms": 25.0}, {"buildup_end_ms": 55.0},
                {"plateau_ms": 80.0, "itdg_ms": 25.0, "early_end_ms": 65.0}):
        expect_error(lambda: core.ShapeConfig(**bad), f"{bad}")


def test_room_design_and_long_ir():
    # 설계값 왕복: 기본 공간은 기본 설정의 초기/후기 레벨에 가깝고, 모든 결과는 유효한 설정이다
    default = core.ShapeConfig()
    base = acoustics.design_room(19.0, 19.0, 7.6, 3.8, 1.0)["values"]
    check(abs(base["early_db"] - default.early_db) <= 0.2 and abs(base["late_db"] - default.late_db) <= 0.2,
          f"기본 공간 재현: {base}")
    for space in ((19.0, 19.0, 7.6, 3.8, 1.0), (3.0, 3.0, 2.2, 0.8, 0.25), (4.0, 5.0, 2.6, 1.5, 0.35),
                  (30.0, 40.0, 20.0, 15.0, 2.5), (19.0, 19.0, 7.6, 0.8, 1.0)):
        design = acoustics.design_room(*space, base_values={"low_rel_db": -9.0})
        cfg = core.ShapeConfig(**design["values"])
        check(cfg.low_rel_db == -9.0 and cfg.is_extended and not cfg.is_default_profile, f"{space}: 설정 판정")
        trans = core.solve_transition(cfg.early_db, cfg.late_db, cfg)
        check(trans["residual_db"] < 1e-8, f"{space}: 전이 풀이 실패")
        room = acoustics.estimate_room(cfg, trans)
        W, D, H = space[:3]
        alpha = 1.0 - np.exp(-24.0 * np.log(10.0) * W * D * H
                             / (343.0 * 2.0 * (W * D + W * H + D * H) * cfg.decay_t))
        check(room["room_explicit"] and (room["width_m"], room["depth_m"], room["height_m"]) == (W, D, H)
              and abs(room["alpha_bar"] - alpha) < 1e-12 and abs(design["alpha_bar"] - alpha) < 1e-12,
              f"{space}: 명시 치수의 Eyring 값 {room}")
        check(abs(room["dc_m"] - 0.057 * np.sqrt(2.5 * W * D * H / cfg.decay_t)) < 1e-12, f"{space}: dc_m")
    check(not acoustics.estimate_room(default)["room_explicit"], "기본 설정이 명시 치수로 판정됨")

    # 한쪽이 잘리면 남은 에너지를 다른 쪽에 싣고, 둘 다 잘리면 포화다
    space = (19.0, 19.0, 7.6, 3.8, 1.0)
    moved = acoustics.design_room(*space, early_bounds=(-18.0, -6.0))
    check(moved["values"]["early_db"] == -6.0 and moved["values"]["late_db"] > base["late_db"]
          and not moved["saturated"] and abs(moved["achieved_distance_m"] - 3.8) <= 0.15, f"에너지 재분배: {moved}")
    full = acoustics.design_room(*space, early_bounds=(-18.0, -12.0), late_bounds=(-20.0, -12.0))
    check(full["saturated"] and full["achieved_distance_m"] < 3.8 and full["notes"], f"포화: {full}")
    expect_error(lambda: acoustics.design_room(3.0, 3.0, 2.5, 4.5, 0.5), "대각선보다 먼 거리")
    expect_error(lambda: acoustics.design_room(19.0, 19.0, 7.6, 3.8, float("nan")), "NaN 잔향")
    expect_error(lambda: core.ShapeConfig(room_width_m=5.0), "치수 일부만 지정")

    # 대형 홀은 자동 설계 상한에 걸린다
    for space in ((30.0, 25.0, 12.0, 8.0, 1.8), (35.0, 35.0, 14.0, 10.0, 2.0)):
        values = acoustics.design_room(*space)["values"]
        check((values["itdg_ms"], values["early_end_ms"], values["buildup_end_ms"]) == (28.0, 80.0, 56.0),
              f"{space}: 자동 설계 상한 {values}")

    # 코너와 소형~대형 공간 x 잔향 격자: 창 불변식, 유효한 설정, 전이 풀이, 초기/후기 밀도 융기
    rooms = ((3.0, 3.0, 2.2, 0.8), (5.0, 4.0, 2.5, 1.5), (8.0, 6.0, 3.0, 2.5), (12.0, 10.0, 4.0, 3.0),
             (19.0, 19.0, 7.6, 3.8), (24.0, 20.0, 9.0, 5.0), (19.0, 19.0, 16.0, 4.0), (30.0, 25.0, 12.0, 8.0),
             (35.0, 35.0, 14.0, 10.0), (40.0, 40.0, 20.0, 15.0))
    grid = [room + (t,) for room in rooms for t in (0.25, 0.35, 0.5, 0.72, 1.0, 1.5, 1.8, 2.5)]
    corners = [(24.0, 20.0, 9.0, 5.0, 0.35), (19.0, 19.0, 16.0, 4.0, 0.25), (5.0, 4.0, 2.5, 1.5, 1.0)]
    for space in corners + grid:
        values = acoustics.design_room(*space)["values"]
        a, b, build = values["itdg_ms"], values["early_end_ms"], values["buildup_end_ms"]
        check(10.0 <= a <= acoustics.ITDG_MAX_MS and 30.0 <= b <= acoustics.EARLY_END_MAX_MS
              and a + 10.0 <= build <= b - 10.0 and build - a <= acoustics.BUILDUP_MAX_MS,
              f"{space}: 창 불변식 itdg={a} end={b} build={build}")
        cfg = core.ShapeConfig(**values)
        trans = core.solve_transition(cfg.early_db, cfg.late_db, cfg)
        check(trans["residual_db"] < 1e-8, f"{space}: 전이 풀이 잔차 {trans['residual_db']}")
        # 후기 시작 밀도 = 전이 구간 끝(trans_b)의 P_late. 풀이가 전이 보간의 끝점으로 쓰는 값이다
        late_start = np.interp(cfg.window.trans_b / 1000.0, trans["t"], trans["P_late"])
        bulge = 10.0 * np.log10(trans["P_early"] / late_start)
        check(bulge <= 13.0, f"{space}: 초기/후기 밀도 융기 {bulge:.2f} dB")

    # 잔향이 길어지면 초기-후기 레벨 차는 늘지 않는다. 범위에 잘린 점은 에너지 재분배 때문에 제외한다
    for room in ((5.0, 4.0, 2.5, 1.5), (19.0, 19.0, 7.6, 3.8), (24.0, 20.0, 9.0, 5.0), (30.0, 25.0, 12.0, 8.0)):
        diffs = []
        for t in np.linspace(0.25, 2.5, 46):
            design = acoustics.design_room(*room, float(t))
            early, late = design["values"]["early_db"], design["values"]["late_db"]
            if not design["saturated"] and -18.0 < early < 6.0 and -20.0 < late < 6.0:
                diffs.append(early - late)
        # 각 값은 0.1 dB로 반올림되므로 0.2 dB까지 허용한다. 누적 상승도 같은 한계다
        rise = max((d - min(diffs[:i + 1]) for i, d in enumerate(diffs)), default=0.0)
        check(len(diffs) >= 10 and rise <= 0.2 + 1e-9, f"{room}: early-late 단조성 n={len(diffs)} rise={rise:.2f}")

    # 확장 창의 원본 반사 배치와 100ms를 넘는 대조군 버퍼
    t0 = 1149
    p = np.zeros((core.N, 2))
    p[t0:] = np.random.default_rng(5).standard_normal((core.N - t0, 2)) * np.exp(-np.arange(core.N - t0) / FS / 0.08)[:, None]
    for a, b in ((10.0, 30.0), (10.0, 65.0), (35.0, 55.0), (35.0, 90.0)):
        win = core.ShapeConfig(itdg_ms=a, early_end_ms=b, buildup_end_ms=0.0, plateau_ms=150.0).window
        for ceiling in (False, True):
            er = core.shifted_original_early(p, t0, 0, 0.55, default.base_seed, 0, ceiling, 120, win)[0]
            head, tail = t0 + core.ms(a), t0 + core.ms(win.full_end)
            check(np.any(er[head:tail]) and not np.any(er[:head]) and not np.any(er[tail:]), f"a={a} b={b}: 배치")
        controls = core.early_controls(core.early_control_basis(er, t0, win), 0, default.base_seed, 0, 2, win)
        check(controls.shape == (2, core.ms(max(100.0, b + 11.5)), 2), f"a={a} b={b}: 대조군 {controls.shape}")

    # LONG IR 길이와 LONG -> STANDARD 캐시 격리
    prep, standard = base_51()
    long = run_prepared(prep, dataclasses.replace(quick_config(), decay_t=1.8))
    check((long.n_out, long.fade_b) == (131072, 128426) and long.out_f64.shape == (131072, 12),
          f"LONG 길이: {long.out_f64.shape}")
    check(np.isfinite(long.out_f64).all() and np.any(long.out_f64[core.N:]) and not np.any(long.out_f64[long.fade_b:, :6]),
          "LONG 꼬리")
    invariants_ok(verify.verify(long))
    again = run_prepared(prep)
    check((again.n_out, again.fade_b) == (core.N, 96000) and np.array_equal(again.out_f64, standard.out_f64),
          "LONG 뒤의 STANDARD 출력이 달라짐")


def extended_config(space, **kwargs):
    return dataclasses.replace(quick_config(), **acoustics.design_room(*space)["values"], **kwargs)


def test_near_low_calibration():
    """근거리 확장 설정: 저역 보정이 예측한 비와 실제 출력의 비가 같다(직접음 꼬리 에너지의 상쇄 오차 없음).

    합성 5.1은 상쇄 오차가 허용치보다 작아, 기준 입력이 있으면 그것으로 확인한다.
    """
    cfg = extended_config((19.0, 19.0, 7.6, 1.2, 1.0))
    ref_input = os.environ.get("BRIR_REF_INPUT")
    if ref_input:
        ref = modify_brir.prepare(ref_input, config=cfg)
        result = core.run_core(
            ref["x_core"], ref["t0s"], cfg, log, layout=ref["loaded"].layout, early_modes=ref["early"]["modes"],
            noise_floor_info=ref["noise_floor"], lfe_info=ref["lfe_info"])
    else:
        result = run_prepared(base_51()[0], cfg)
    cfg, y = result.config, result.out_f32.astype(np.float64)
    errors = {}
    for c in result.plan.active:
        info = result.synthesis_info[c]
        got = core.metrics(result.plan.pair(y, c), result.t0s[c], cfg.window,
                           fade_b=result.fade_b)["low_minus_mid_ratio_db"]
        errors[c] = round(got - (cfg.low_rel_db + info["err_low_db"] - info["err_50_plus_db"]), 3)
    print(f"    저역 비 실측 - 보정 예측(dB): {errors}")
    check(all(abs(v) <= 0.2 for v in errors.values()), f"저역 비 불일치: {errors}")


def test_low_clamp():
    """저역 이득이 물리 하한에 고정돼도 초기/후기 에너지는 그대로 맞는다."""
    prep = base_51()[0]
    result = run_prepared(prep, extended_config((6.0, 8.0, 3.0, 2.5, 0.6)))
    checks = verify.verify(result)
    clamped = [c for c in result.plan.active if result.synthesis_info[c]["low_clamped"]]
    check(clamped, "저역이 고정된 채널이 없음")
    free = [c for c in result.plan.active if result.synthesis_info[c]["limiter_reduction_db"] == 0.0]
    check(free, "리미터가 걸리지 않은 채널이 없음")
    errors = {c: (round(checks["channels"][c]["e_early_db"] - result.tg["e20_50_db"], 3),
                  round(checks["channels"][c]["e_late_db"] - result.tg["tail_50_plus_db"], 3)) for c in free}
    print(f"    고정 {clamped}, 초기/후기 오차(dB): {errors}")
    check(all(abs(v) <= 0.03 for pair in errors.values() for v in pair), f"초기/후기 오차: {errors}")


def test_profiles_and_legacy():
    default, plain = core.ShapeConfig(), NO_BUILDUP_CONFIG
    check(default.is_default_profile and not default.is_extended, "새 기본값의 판정이 다름")
    check(not plain.is_default_profile and not plain.is_extended, "빌드업 없는 설정의 판정이 다름")
    check((plain.window.effective_width_ms, default.window.effective_width_ms) == (30.0, 24.0), "유효 폭이 다름")
    check(plain.window == core.EarlyWindow(20.0, 50.0, 0.0) and core.air_e_db(plain) is None, "기존 창이 다름")

    five = {"early_db": -4.0, "late_db": -8.0, "low_rel_db": -9.0, "plateau_ms": 160.0, "decay_t": 0.9}
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "old.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(five, fh)
        old = modify_brir.build_config(path)
    check(old == core.ShapeConfig(**five) and not old.is_default_profile, "기존 5필드 설정의 판정이 다름")
    check((old.early_db, old.itdg_ms, old.early_end_ms, old.buildup_end_ms) == (-4.0, 22.0, 60.0, 50.0),
          "5필드가 새 기본값 위에 덮이지 않음")
    check(default.low_ild is False and old.low_ild is False, "low_ild 기본값이 False가 아님")
    for flags, want in (([], None), (["--low-ild"], True), (["--no-low-ild"], False)):
        got = modify_brir.parse_args(["in.wav", "out.wav", *flags]).low_ild
        check(got is want, f"{flags}: low_ild {got!r}")
    for bad in ("true", 1, 0.0):
        expect_error(lambda: modify_brir.build_config(low_ild=bad), f"low_ild={bad!r}", kind=TypeError)

    # 분류 목표 밀도는 유효 폭에 반비례한다
    x = make_brir(LAYOUT_51, rev_db=-3.0)
    speakers = LAYOUT_51.active_speakers(x)
    x_core, _ = brir_io.normalize_to_core(x, FS, LAYOUT_51, speakers)
    t0s = {sp.name: brir_io.speaker_t0(x_core, sp) for sp in speakers}
    need = [early_fallback.classify_early_modes(x_core, speakers, t0s, None, target_width_ms=w)["pairs"]["FC"]
            ["amp_need_db"] for w in (30.0, 24.0)]
    check(abs((need[1] - need[0]) - 10 * np.log10(30.0 / 24.0)) < 1e-9, f"유효 폭이 반영되지 않음: {need}")

    kernel = direct_hrir(0, 0, FS)
    for cfg, count in ((plain, 505), (default, 606)):
        info = early_fallback.synthetic_early(
            "FL", {"FL": kernel, "FR": kernel}, {}, ["FL", "FR"], {"FL": (-30, 0), "FR": (30, 0)}, 1149, 0,
            0.55, cfg.base_seed, cfg.window)[2]
        check(info["reflections_20_60"] == count, f"합성 반사 수 {info['reflections_20_60']} != {count}")


def test_large_hall_workers():
    prep = base_51()[0]

    hall = {"early_db": -3.5, "late_db": -5.6, "low_rel_db": -12.0, "plateau_ms": 200.0, "decay_t": 0.72,
            "itdg_ms": 22.0, "early_end_ms": 60.0, "buildup_end_ms": 50.0, "air_start_hz": 4000.0,
            "air_max_db": -3.0, "early_peak_rel_db": -8.0, "freq_decay": 1.0}

    def run(workers):
        return run_prepared(prep, modify_brir.build_config(
            preset="fast", seed_pool=2, early_ap_seed_pool=3, early_control_count=20, workers=workers, **hall))

    serial, parallel = run(1), run(2)
    check(serial.late_seeds == parallel.late_seeds and serial.early_ap_seeds == parallel.early_ap_seeds,
          "workers 1/2 시드가 다름")
    check(np.array_equal(serial.out_f64, parallel.out_f64), "workers 1/2 출력이 다름")
    check(abs(serial.peak_limit - (-11.5)) < 1e-12, f"정점 한계 {serial.peak_limit}")
    verification = verify.verify(serial)
    invariants_ok(verification)
    check("buildup" in verification["checks"]["target"], "buildup 검사가 없음")


def exact_sphere_ild(az, el, r, a=0.0875, c=343.0, orders=40):
    """scipy.special의 구면 Bessel 함수로 다시 계산한 Duda & Martens 150~400Hz 동측 ILD(dB)."""
    f = np.linspace(150.0, 400.0, 51)
    k = 2.0 * np.pi * f / c
    m = np.arange(orders)[:, None]
    h_r = spherical_jn(m, k * r) + 1j * spherical_yn(m, k * r)
    dh_a = spherical_jn(m, k * a, derivative=True) + 1j * spherical_yn(m, k * a, derivative=True)

    def power(mu):
        series = np.sum((2 * m + 1) * eval_legendre(m, mu) * h_r / dh_a, axis=0)
        return np.sum(np.abs(series / k) ** 2)

    mu = np.cos(np.radians(el)) * np.sin(np.radians(abs(az)))
    return 10 * np.log10(power(mu) / power(-mu))


def test_acoustics_and_rigid_sphere():
    base = acoustics.estimate_room(core.ShapeConfig())
    for key in ("early_db", "late_db"):
        rooms = [acoustics.estimate_room(core.ShapeConfig(**{key: v})) for v in (-12.0, -8.0, -5.0, -2.0)]
        for room in rooms:
            check(room["volume_m3"] - base["volume_m3"] == 0.0 and room["dc_m"] - base["dc_m"] == 0.0,
                  f"{key}가 volume_m3/dc_m을 바꿈")
        for name in ("r_over_dc", "distance_m"):
            values = [room[name] for room in rooms]
            check(all(b > a for a, b in zip(values, values[1:])), f"{key}: {name}가 단조 증가하지 않음 {values}")

    for r in (0.85, base["distance_m"], 5.0):
        ild = acoustics.rigid_sphere_ild_150_400
        fl = ild(-30.0, 0.0, r)
        check(fl > 0 and abs(fl - ild(-45.0, 45.0, r)) < 1e-9, f"r={r}: FL과 TFL이 다름")
        check(fl == ild(30.0, 0.0, r), f"r={r}: 좌우 대칭이 아님")
        check(ild(0.0, 0.0, r) == 0.0 and ild(180.0, 0.0, r) == 0.0, f"r={r}: 정중면 ILD가 0이 아님")
        for az, el in ((-30.0, 0.0), (90.0, 0.0), (-135.0, 0.0), (-45.0, 45.0)):
            got, want = ild(az, el, r), exact_sphere_ild(az, el, r)
            check(abs(got - want) <= 1e-5, f"r={r} az={az} el={el}: {got} != 정확 해 {want}")


def test_freq_decay_physics():
    prep, result = base_51()
    cfg = result.config
    check(cfg.freq_decay == 1.0, "기준 설정의 freq_decay가 1이 아님")
    measured = {}
    for f in (4000, 8000, 16000):
        sos = butter(4, [f * 2 ** (-1 / 12), f * 2 ** (1 / 12)], "bandpass", fs=FS, output="sos")
        power = 0.0
        for c in result.plan.active:
            a = result.t0s[c] + core.ms(250)
            y = sosfiltfilt(sos, result.plan.pair(result.out_f64, c), axis=0)[a:a + core.ms(1400)]
            power = power + np.sum(y ** 2, axis=1)
        edc = np.cumsum(power[::-1])[::-1]
        edc = 10 * np.log10(edc / edc[0])
        index = np.nonzero((edc <= -5.0) & (edc >= -25.0))[0]
        got = -60.0 / np.polyfit(index / FS, edc[index], 1)[0]
        want = acoustics.decay_time_at(f, cfg.decay_t, 1.0)
        measured[f] = (round(float(got), 3), round(want, 3), round(float(got / want - 1) * 100, 1))
    print(f"    감쇠 시간 {{Hz: (실측 s, 이론 s, 오차 %)}}: {measured}")
    check(all(abs(v[2]) <= 5.0 for v in measured.values()), f"협대역 감쇠 시간 오차 5% 초과: {measured}")

    t = np.arange(0.0, 1.5, 0.001)
    # (설정, ((이론 곡선 하한 dB, 허용 오차 dB), ...)). decay_t가 길수록 꼬리 끝의 대역 혼합 오차가 커진다
    cases = (("현재 기본값", cfg, ((-20.0, 1.0), (-30.0, 2.5))),
             ("빌드업 없음", NO_BUILDUP_CONFIG, ((-30.0, 2.0),)))
    for name, case, limits in cases:
        for f in (4000 * np.sqrt(2), 8000 * np.sqrt(2)):
            amp = core._decay_masks(np.array([f]))[:, 0] @ core._band_amplitudes(t, case)
            theory = core.envelope_db_for(t, case, acoustics.decay_time_at(f, case.decay_t, 1.0))
            for floor, limit in limits:
                use = theory >= floor
                error = float(np.abs(20 * np.log10(amp[use]) - theory[use]).max())
                print(f"    {name} 크로스오버 {f:.0f} Hz, {floor:.0f} dB까지 최대 오차 {error:.2f} dB (한계 {limit})")
                check(error <= limit, f"{name} {f:.0f} Hz 감쇠 곡선 오차 {error:.2f} dB ({floor:.0f} dB까지)")

    flat = dataclasses.replace(cfg, freq_decay=0.0)
    check(core.build_freq_decay_tables(None, flat, {}) == (None, None), "freq_decay=0인데 oct_rho/r_eq가 있음")
    hz = np.array([250.0, 1000.0, 4000.0, 8000.0, 16000.0])
    check(np.all(acoustics.decay_time_at(hz, flat.decay_t, 0.0) == flat.decay_t), "freq_decay=0 감쇠 시간이 다름")
    es = core._band_amplitudes(t, flat)
    check(np.array_equal(es, np.broadcast_to(es[0], es.shape)), "freq_decay=0 대역 포락선이 다름")
    check(run_prepared(prep, dataclasses.replace(cfg, freq_decay=0.0)).oct_rho is None, "결과에 oct_rho가 있음")


def ild_brir(layout, ild_db, mode60=0.0):
    """광대역 직접음만 있고 동측/반대측 에너지 비가 ild_db인 BRIR."""
    x = make_brir(layout, mode60=mode60)
    base = make_brir(layout)
    x -= base
    t0, itd = int(round(0.010 * FS)), 12
    for sp in layout.speakers:
        ipsi, contra = (sp.left_idx, sp.right_idx) if sp.az_deg < 0 else (sp.right_idx, sp.left_idx)
        x[t0, ipsi] += 1.0
        x[t0 + itd, contra] += 10 ** (-ild_db / 20)
    return x


def test_low_ild_edges():
    layout = layouts.BUILTIN_LAYOUTS["stereo-4ch"]
    # 60Hz 0.02는 잘린 직접음 창에서 150~400Hz로 새는 에너지를 FIR이 바꾸지 못해 4회 안에 수렴하지 않는다(무보정)
    for ild_db, mode60 in ((0.0, 0.0), (-3.0, 0.0), (6.0, 0.0), (6.0, 0.005), (6.0, 0.02)):
        result = run_prepared(prepare_core(ild_brir(layout, ild_db, mode60), FS, layout),
                              dataclasses.replace(quick_config(), low_ild=True))
        verification = verify.verify(result)
        fallback = mode60 == 0.02
        for c in result.plan.active:
            info, keys = result.low_ild_info[c], verification["channels"][c]["pass"]
            label = f"ILD {ild_db:+.0f} dB, 60Hz {mode60}, {c}: {info}"
            left = result.plan.az[c] < 0
            sign = 1 if left else -1
            check(info["eligible"] and info["target_db"] * sign > 0, f"목표 부호 {label}")
            if not mode60:
                check(abs(info["ild_before_db"] * sign - ild_db) <= 0.2, f"입력 ILD가 다름 {label}")
            check(info["converged"] != fallback and info["applied"] != fallback, f"수렴 상태 {label}")
            check(info["clamped"] == (ild_db != 0.0 and not fallback), f"클램핑 {label}")
            gains = (info["gain_l_db"], info["gain_r_db"])
            check(max(map(abs, gains)) <= core.ILD_MAX_DB, f"이득 상한 {label}")
            if fallback:
                check(gains == (0.0, 0.0) and info["ild_after_db"] == info["ild_before_db"]
                      and info["reason"] == "미수렴", f"무보정 복귀 {label}")
            want = info["ild_before_db"] + info["alpha"] * (info["target_db"] - info["ild_before_db"])
            check(abs(info["ild_after_db"] - want) <= 0.1, f"도달 값 {label}")
            for key in ("ild_itd", "ild_sum_energy", "ild_response", "gated_low"):
                check(keys[key], f"{key} 실패 {label}")
            reached = not info["clamped"] and info["converged"]
            check(("low_ild_target" in keys) == reached and keys.get("low_ild_target", True), f"low_ild_target {label}")
        check(verification["checks"]["advisory"].get("low_ild_clamped") == (False if ild_db != 0.0 else None),
              f"{ild_db}/{mode60}: low_ild_clamped advisory")
        check(not any("low_ild_clamped" in f for f in verification["failures"]), "advisory가 failures에 들어감")

    # 기본값(low_ild=False)은 보정하지 않고 원본 ILD를 보존한다
    for ild_db in (6.0, -3.0):
        result = run_prepared(prepare_core(ild_brir(layout, ild_db), FS, layout))
        verification = verify.verify(result)
        for c in result.plan.active:
            info, keys = result.low_ild_info[c], verification["channels"][c]["pass"]
            label = f"끔 ILD {ild_db:+.0f} dB, {c}: {info}"
            check(not info["applied"] and not info["eligible"] and info["reason"] == "비활성", f"비활성 상태 {label}")
            check((info["gain_l_db"], info["gain_r_db"]) == (0.0, 0.0), f"이득 {label}")
            check(info["ild_after_db"] == info["ild_before_db"], f"ILD 보존 {label}")
            check("low_ild_target" not in keys and keys["low_ild_preserve"], f"검증 항목 {label}")
        check("low_ild_clamped" not in verification["checks"]["advisory"], f"끔 {ild_db}: low_ild_clamped advisory")

    pair = ild_brir(layout, 6.0)[:, :2]
    pair = np.concatenate([pair, np.zeros((core.N - len(pair), 2))])
    for az, is_center in ((0.0, False), (180.0, False), (-30.0, True)):
        info, gains = core.correct_low_ild(pair, int(round(0.010 * FS)), az, 0.0, is_center, 2.75)
        check(not info["eligible"] and not info["applied"] and not np.any(gains), f"제외 조건 az={az}: {info}")


def test_freq_decay_corners():
    prep = base_51()[0]
    for plateau_ms, decay_t in ((80.0, 1.5), (350.0, 0.35)):
        failures = {}
        for freq_decay in (0.0, 1.0):
            cfg = dataclasses.replace(quick_config(), plateau_ms=plateau_ms, decay_t=decay_t, freq_decay=freq_decay)
            failures[freq_decay] = verify.verify(run_prepared(prep, cfg))["failures"]
        print(f"    plateau {plateau_ms} / T {decay_t}: 0.0 {failures[0.0]}, 1.0 {failures[1.0]}")
        new = set(failures[1.0]) - set(failures[0.0])
        check(new == set(), f"plateau {plateau_ms} / T {decay_t}: freq_decay의 새 실패 {sorted(new)}")


def test_report_version_and_config():
    prep, result = base_51()
    report = verify.build_report(
        result, verify.verify(result), input_name="in.wav", output_name="out.wav", input_sha256="a" * 64,
        output_sha256="b" * 64, sample_rate_in=FS, norm_meta=prep["meta"])
    check(report["version"] == __version__, f"version: {report['version']}")
    check(report["config"] == dataclasses.asdict(result.config), f"config: {report['config']}")
    dumped = json.dumps(report, ensure_ascii=False, allow_nan=False)
    check(modify_brir.build_config(loaded=json.loads(dumped)["config"]) == result.config,
          "리포트의 config로 설정을 복원할 수 없음")
    missing = {"early_window", "air_e_db", "low_ild", "room_metrics", "checks", "failures", "advisories",
               "recommended_gain"} - set(report)
    check(not missing, f"기존 키 누락: {sorted(missing)}")


def run_abx(*args, flags=()):
    return subprocess.run([sys.executable, "-B", *flags, ABX_SCRIPT, *map(str, args)],
                          capture_output=True, encoding="utf-8", timeout=300)


def test_abx_script():
    with tempfile.TemporaryDirectory() as tmp:
        def path(name):
            return os.path.join(tmp, name)

        def make(a, b, out, *extra):
            return run_abx("make", path(a), path(b), path(out), "--layout", "5.1-12ch", *extra)

        def rejected(done, label, text=""):
            check(done.returncode == 1 and done.stderr.startswith("오류:") and text in done.stderr,
                  f"{label}: 종료 코드 {done.returncode}, {done.stderr}")

        x_a = make_brir(LAYOUT_51, seconds=0.8, rev_db=-3.0)
        x_b = make_brir(LAYOUT_51, seconds=1.2, rev_db=-9.0)
        shift = core.ms(10)
        x_b = np.vstack([np.zeros((shift, x_b.shape[1])), x_b])
        write_wav(path("a.wav"), x_a)
        write_wav(path("b.wav"), x_b)
        silent = x_a.copy()
        silent[:, 2:4] = 0.0
        write_wav(path("silent.wav"), silent)

        def draw(seed):
            rng = np.random.default_rng(seed)
            return [int(rng.integers(0, 2)) for _ in range(6)]

        first = 20261
        second = next(s for s in itertools.count(first + 1) if draw(s) != draw(first))  # 정답열이 다른 시드
        audios, keys, cues = [], [], []
        for i, seed in enumerate((first, second)):
            out = path(f"abx-{i}.wav")
            done = make("a.wav", "b.wav", os.path.basename(out), "--trials", 6, "--seed", seed)
            check(done.returncode == 0, f"생성 실패: {done.stderr}")
            check(str(seed) not in done.stdout and "정답" not in done.stdout, f"콘솔에 정답 정보: {done.stdout}")
            info = sf.info(out)
            check((info.subtype, info.channels, info.samplerate) == ("PCM_24", 2, FS), f"WAV 형식: {info}")
            audios.append(sf.read(out, dtype="float64")[0])
            with open(f"{out}.cue.txt", encoding="utf-8") as fh:
                cues.append(fh.read())
            with open(f"{out}.key.json", encoding="utf-8") as fh:
                keys.append(json.load(fh))
        answers = [[t["answer"] for t in key["trials"]] for key in keys]
        check(cues[0] == cues[1], "시드에 따라 안내 파일이 다름")
        check(len(audios[0]) == len(audios[1]), "시드에 따라 WAV 길이가 다름")
        check(answers[0] != answers[1] and all(len(v) == 6 for v in answers), f"정답열: {answers}")
        for audio, key in zip(audios, keys):
            check((key["t0_shift_a"], key["t0_shift_b"], key["aligned_brir_len"]) == (shift, 0, len(x_b)),
                  f"정렬이 다름: {key['t0_shift_a']}, {key['t0_shift_b']}, {key['aligned_brir_len']}")
            peak_db = 20 * np.log10(np.max(np.abs(audio)))
            check(abs(peak_db + 3.0) <= 0.1, f"피크 {peak_db:.3f} dBFS")
            for t in key["trials"]:
                seg = {k: audio[t[f"{k.lower()}_start"]:t[f"{k.lower()}_start"] + t["clip_len"]] for k in "ABX"}
                check(all(len(v) == t["clip_len"] for v in seg.values()), f"구간이 파일을 벗어남: {t}")
                other = "B" if t["answer"] == "A" else "A"
                same = np.max(np.abs(seg["X"] - seg[t["answer"]]))
                diff = np.max(np.abs(seg["X"] - seg[other]))
                check(same <= 1e-6 and diff > 1e-4, f"X가 정답 구간과 다름: {t}, {same}, {diff}")
                level = 10 * np.log10(verify._k_energy(seg["A"]) / verify._k_energy(seg["B"]))
                check(abs(level) < 0.05, f"A/B 음량 차 {level:.4f} dB")

        key_path = path("abx-0.wav.key.json")
        flip = {"A": "B", "B": "A"}
        half = answers[0][:3] + [flip[v] for v in answers[0][3:]]
        p_half = sum(math.comb(6, i) for i in range(3, 7)) / 2 ** 6
        # -S는 site-packages를 빼므로 numpy 등이 없는 환경에서도 채점되는지 함께 본다
        for responses in ([",".join(half)], [v.lower() for v in half]):
            done = run_abx("score", key_path, *responses, flags=("-S",))
            check(done.returncode == 0 and "3/6" in done.stdout and f"{p_half:.4f}" in done.stdout
                  and "구별했다는 증거 부족" in done.stdout, f"채점 {responses}: {done.stdout}{done.stderr}")
        done = run_abx("score", key_path, *answers[0], flags=("-S",))
        check(done.returncode == 0 and "6/6" in done.stdout and "0.0156" in done.stdout
              and "유의(p < 0.05)" in done.stdout, f"전부 정답: {done.stdout}{done.stderr}")
        rejected(run_abx("score", key_path, "A,B"), "응답 수 불일치")
        rejected(run_abx("score", key_path, "A,B,A,B,A,C"), "잘못된 응답")

        before = sorted(os.listdir(tmp))
        rejected(make("silent.wav", "b.wav", "x.wav"), "무음 스피커", "FL, FC, SL, SR")
        rejected(make("a.wav", "b.wav", "x.wav", "--pair", "WL"), "없는 스피커", "FL, FR, FC, SL, SR")
        rejected(make("a.wav", "b.wav", "x.wav", "--pair", "FL,fl"), "중복 스피커")
        rejected(make("a.wav", "b.wav", "x.wav", "--trials", 4), "trials 부족")
        check(sorted(os.listdir(tmp)) == before, "거부한 실행이 파일을 남김")
        for i, suffix in enumerate(("", ".cue.txt", ".key.json")):
            taken = f"taken{i}.wav{suffix}"
            with open(path(taken), "x", encoding="utf-8") as fh:
                fh.write("keep")
            rejected(make("a.wav", "b.wav", f"taken{i}.wav"), f"기존 파일 {taken}")
            with open(path(taken), encoding="utf-8") as fh:
                check(fh.read() == "keep", f"{taken}을 덮어씀")
            check([f for f in os.listdir(tmp) if f.startswith(f"taken{i}")] == [taken], f"{taken}: 다른 파일이 생김")


TESTS = [test_ref_early_classify, test_ref_profiles, test_short_t0, test_resample_roundtrip, test_layouts,
         test_synthetic_fallback, test_truncated_300ms, test_noise_floor_decay_and_flat,
         test_long_input_tail_preserved, test_long_60hz_mode, test_lfe_modes,
         test_direct_preserved_tamper, test_workers_determinism, test_param_extremes_and_guards, test_window_corners, test_profiles_and_legacy,
         test_large_hall_workers, test_impulcifer_outputs, test_acoustics_and_rigid_sphere,
         test_freq_decay_physics, test_low_ild_edges, test_freq_decay_corners, test_room_design_and_long_ir,
         test_near_low_calibration, test_low_clamp, test_report_version_and_config, test_abx_script]


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    chosen = [t for t in TESTS if len(sys.argv) < 2 or any(a in t.__name__ for a in sys.argv[1:])]
    if not chosen:
        print("해당하는 테스트가 없습니다")
        return 1
    rows = []
    for test in chosen:
        print(f"[실행] {test.__name__}", flush=True)
        started = time.time()
        try:
            test()
            status, note = "PASS", ""
        except SkipTest as exc:
            status, note = "SKIP", str(exc)
        except Exception as exc:  # 한 항목이 실패해도 나머지를 계속 실행한다
            status, note = "FAIL", f"{type(exc).__name__}: {exc}"
            traceback.print_exc()
        rows.append((test.__name__, status, time.time() - started, note))
        print(f"[{status}] {test.__name__} ({rows[-1][2]:.1f} s) {note}", flush=True)

    print("\n요약")
    for name, status, seconds, note in rows:
        print(f"  {status}  {seconds:8.1f} s  {name}  {note}")
    passed, failed, skipped = (sum(r[1] == s for r in rows) for s in ("PASS", "FAIL", "SKIP"))
    print(f"{passed}/{len(rows)} 통과, 실패 {failed}, 건너뜀 {skipped}, 총 {sum(r[2] for r in rows):.0f} s")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
