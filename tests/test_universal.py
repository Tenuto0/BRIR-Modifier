"""C단계: 범용 레이어 자동 테스트.

사용: python -B tests/test_universal.py [테스트 이름 일부 ...]
기준 파일은 1번 테스트만 읽으며, 환경 변수 BRIR_REF_INPUT이 없으면 1번은 건너뛴다.
그 밖의 입력은 모두 여기에서 합성하고 임시 폴더에만 쓴다. 하나라도 실패하면 exit 1.
"""
import dataclasses
import functools
import itertools
import json
import os
import sys
import tempfile
import time
import traceback
from unittest import SkipTest

builder_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(builder_root, "skill", "brir-modifier", "scripts"))

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
from scipy.signal import lfilter  # noqa: E402

import modify_brir  # noqa: E402
from brir_modifier import core, early_fallback, layouts, verify  # noqa: E402
from brir_modifier import io as brir_io  # noqa: E402

FS = 48000
GROUND = ["FL", "FR", "FC", "BL", "BR", "SL", "SR", "WL", "WR"]
CEIL = ["TFL", "TFR", "TBL", "TBR"]
LAYOUT_51 = layouts.BUILTIN_LAYOUTS["5.1-12ch"]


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
        early_modes=prep["modes"], noise_floor_info=prep["noise_floor"],
        canonical_input=prep["meta"].is_exact_canonical)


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


def _response_db(column, fs, freqs=(500, 1000, 2000, 4000, 8000)):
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

        for layout, has_sidecar in ((h14, True), (layouts.BUILTIN_LAYOUTS["omniphony-16ch"], False)):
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


def test_long_60hz_mode():
    prep = prepare_core(make_brir(LAYOUT_51, seconds=1.6, rev_db=-3.0, mode60=0.02), FS, LAYOUT_51)
    result = run_prepared(prep)
    check(result.config.is_default_profile, "기본 프로필이 아님")
    verification = verify.verify(result)
    etc = verification["etc_500ms_median_db"]
    target, advisory = verification["checks"]["target"], verification["checks"]["advisory"]
    check(target.get("etc_500ms_median_200hz") is True, f"200Hz HPF ETC 미달: {etc}")
    check(advisory.get("etc_500ms_median_broadband") is False, f"광대역 ETC가 advisory 미달이 아님: {etc}")
    check(not any("broadband" in f for f in verification["failures"]), "광대역 ETC가 failures에 들어감")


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

    expect_error(lambda: core.ShapeConfig(itdg_ms=12.0), "itdg_ms=12")
    expect_error(lambda: core.ShapeConfig(early_db=-1.0), "early_db 범위")

    with tempfile.TemporaryDirectory() as tmp:
        config_path = os.path.join(tmp, "config.json")
        with open(config_path, "w", encoding="utf-8") as fh:
            json.dump({"itdg_ms": 12}, fh)
        expect_error(lambda: modify_brir.build_config(config_path), "설정 JSON의 itdg_ms=12")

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


TESTS = [test_ref_early_classify, test_short_t0, test_resample_roundtrip, test_layouts,
         test_synthetic_fallback, test_truncated_300ms, test_long_60hz_mode, test_lfe_modes,
         test_workers_determinism, test_param_extremes_and_guards]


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
