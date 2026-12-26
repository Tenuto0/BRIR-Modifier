"""run_core 결과(48kHz 코어 영역)의 3분류 검증과 개인정보 없는 리포트.

invariant: 반드시 지켜야 하는 형식/보존 조건, target: 음향 목표, advisory: 참고(합격에 영향 없음).
passed = all(invariant) and all(target)
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np
from scipy import fft as sfft
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, hilbert, sosfilt

from . import core
from .core import FS, db, ms
from .dsp import Pool, _sosfilt, fast_sosfiltfilt

K_SOS = np.array([
    [1.53512485958697, -2.69169618940638, 1.19839281085285, 1.0, -1.69065929318241, 0.73248077421585],
    [1.0, -2.0, 1.0, 1.0, -1.99004745483398, 0.99007225036621],
])

BASE_THRESHOLDS = {"drr": 1.2, "c50": 5.5, "c80": 6.2, "c80_4k": 5.0, "direct_over_5_50": 4.0,
                   "phantom_drr": -1.5, "phantom_c50": 4.0, "phantom_c80": 4.8}
# BASE_THRESHOLDS를 정한 이전 기본값
LEGACY_REF_CONFIG = core.ShapeConfig(
    early_db=-5.0, late_db=-6.0, low_rel_db=-12.0, plateau_ms=200.0, decay_t=0.72, itdg_ms=20.0,
    early_end_ms=50.0, buildup_end_ms=0.0, air_start_hz=4000.0, air_max_db=0.0, early_peak_rel_db=-8.5)
SYNTHETIC_NA = ("early_ap_lti_ild", "early_ap_lti_ic", "early_ic_preserve", "early_ild_preserve")
CONTROL_CHUNKS = (8, 16, 32, 64, 80)  # 대조군 지연 평가 단위(점진 확대)
MEASURE_NFFT = 1 << 16  # 초기반사 리플/ILD 판정의 해상도. 셰이핑이 쓰는 FFT 크기와 별개다
HP200 = butter(4, 200, "high", fs=FS, output="sos")


def _theory(trans):
    """설계 곡선의 고정 창(50/80ms) 적분으로 구한 DRR/C50/C80."""
    pre50, post50, post80 = trans["pre50"], trans["post50"], trans["post80"]
    return {"drr": -db(pre50 + post50), "c50": db((1.0 + pre50) / max(post50, 1e-30)),
            "c80": db((1.0 + pre50 + post50 - post80) / max(post80, 1e-30))}


def thresholds(cfg, trans):
    """DRR/C50/C80 하한. 이전 기본값이 아니면 이론값 차이만큼 하한을 옮긴다."""
    out = dict(BASE_THRESHOLDS)
    if cfg.is_legacy_default:
        return out
    ref_cfg = LEGACY_REF_CONFIG
    ref = _theory(core.solve_transition(ref_cfg.early_db, ref_cfg.late_db, ref_cfg))
    now = _theory(trans)
    delta = {k: now[k] - ref[k] for k in now}
    for key, kind in (("drr", "drr"), ("phantom_drr", "drr"), ("c50", "c50"), ("phantom_c50", "c50"),
                      ("c80", "c80"), ("c80_4k", "c80"), ("phantom_c80", "c80")):
        out[key] += delta[kind]
    out["direct_over_5_50"] = -cfg.early_db - 1.0
    return out


def early_checks(plan, cfg, c, rendered, dry, t0, win):
    """최종 초기반사의 자기상관, dry와의 상호상관, 올패스 전후 IC/ILD.

    대조군은 CONTROL_CHUNKS 크기로 나눠 만들고, 두 값이 모두 지금까지의 최댓값 이하가 되면 멈춘다(판정은 전체를 본 것과 같다).
    control_max는 평가한 controls_evaluated개의 최댓값이다.
    """
    final, noap, info = rendered["early_final"], rendered["noap_final"], rendered["info"]["early"]
    dry_f = core.bp(dry[:t0 + ms(60)], "xc")
    ac = core.early_autocorr_max(final, t0, win=win)
    xc = core.early_xcorr_max(dry_f, final, t0, win)
    basis = core.early_control_basis(final, t0, win)
    ac_max, xc_max, seen = -math.inf, -math.inf, 0
    for k, seen in core.chunk_spans(CONTROL_CHUNKS, cfg.early_control_count):
        controls = core.early_controls(basis, plan.seed_id[c], cfg.base_seed, k, seen, win)
        ac_max = max(ac_max, float(np.max(core.early_autocorr_batch(controls))))
        xc_max = max(xc_max, float(np.max(core.early_xcorr_batch(dry_f, controls, t0, win))))
        if ac <= ac_max and xc <= xc_max:
            break
    win_sl = slice(t0 + ms(win.a), t0 + ms(win.mask_end))
    ic_final = core.broad_ic(core.bp(final, "mid")[win_sl])
    ild_f = core.third_ild(final[win_sl], core.ILD_EARLY_C, MEASURE_NFFT)
    diff_noap = ild_f - core.third_ild(noap[win_sl], core.ILD_EARLY_C, MEASURE_NFFT)
    return {
        "lti_ild_max_db": info["lti_ild_max_db"], "lti_ic_diff": info["lti_ic_diff"],
        "autocorr": ac, "autocorr_control_max": ac_max,
        "xcorr_15ms": xc, "xcorr_15ms_control_max": xc_max, "controls_evaluated": seen,
        "ic_change_vs_no_ap": float(abs(ic_final - core.broad_ic(core.bp(noap, "mid")[win_sl]))),
        "ild_rms_change_vs_no_ap_500_8k_db": float(np.sqrt(np.mean(diff_noap ** 2))),
        "ild_max_change_vs_no_ap_500_8k_db": float(np.abs(diff_noap).max()),
    }


def _mid_residual(dry, t0, win):
    """직접음의 t0+5ms~win.a 중역 에너지 / t0+5ms까지의 에너지."""
    m = core.bp(dry[:t0 + ms(win.a) + ms(40)], "mid")
    return core.energy(m, t0 + ms(5), t0 + ms(win.a)) / max(core.energy(m, 0, t0 + ms(5)), 1e-30)


def _residual_shift(theory, residual):
    """이론 반사 에너지 theory(직접음 대비)에 직접음 잔류가 더해질 때 직접음 대 반사 비가 낮아지는 양(dB)."""
    return db((theory + residual) / max(theory, 1e-30))


def _channel(result, y, c, th, scale_eff):
    """채널 1개의 지표와 합격 여부. 반환: (기록, 판정 dict, 내부 배열)."""
    plan, cfg, x = result.plan, result.config, result.x_core
    t0, trans, tg = result.t0s[c], result.trans, result.tg
    win = cfg.window
    r, az = result.rendered[c], plan.az[c]
    xi, yi = plan.pair(x, c), plan.pair(y, c)
    mid = core.bp(yi, "mid")  # 지표, 플래토, 밀도, 전이, 총 ILD가 함께 쓴다
    head, end = t0 + ms(5), t0 + ms(win.a)  # 직접음 보존 판정은 초기반사 시작 전까지만 읽는다
    exp = core.to32(result.dry[c][:end] * core.FADE[:end])
    diff = float(np.abs(yi[:head] - exp[:head]).max())
    added = yi[:end] - exp
    prot = db(np.sum(added[head:] ** 2) / np.sum(exp[:head] ** 2))
    m = core.metrics(yi, t0, win, mid, result.fade_b)
    drr_min, over_min = th["drr"], th["direct_over_5_50"]
    if cfg.is_extended:  # 게이트 전 직접음에 남은 중역 에너지도 반사로 잡히므로 하한에 반영한다
        residual = _mid_residual(result.dry[c], t0, win)
        drr_min -= _residual_shift(trans["pre50"] + trans["post50"], residual)
        over_min -= _residual_shift(core.lin(cfg.early_db), residual)
    peak = core.peak_20_50(yi, t0, result.dref[c], win)
    ev = core.plateau_eval(yi, t0, trans["P_target"], win, mid, oct_rho=result.oct_rho)
    cached = result.input_stats or {}  # 입력만의 값. 출력 지표는 모두 여기서 새로 계산한다

    def of_input(key, compute):
        value = cached.get(key, {}).get(c)
        return compute(xi) if value is None else value

    e0 = of_input("e20_100", core.energy_20_100)
    S_yi = sfft.rfft(yi.astype(np.float32), core.NFFT_AN, axis=0)  # 20~100Hz 에너지와 스펙트럼이 함께 쓴다
    dry_low = db(core.energy_20_100(result.dry[c]) / e0)
    out_low = db(core._energy_20_100_spec(S_yi) / e0)
    ic_comp = core.late_ic(r["unit"], t0)  # 정규화 상관이라 g_l 배율과 무관하다
    comp_seg = None
    if plan.has_front_pair and c in ("FL", "FR"):  # 팬텀 late_ic가 읽는 t0+100~900ms만 남긴다
        start_ph = min(result.t0s["FL"], result.t0s["FR"])
        comp_seg = r["g_l"] * r["unit"][start_ph + ms(100):start_ph + ms(900)]
    ground = c in plan.ground  # K-가중 에너지는 지상 채널만 쓴다
    e1 = r["info"]["e1"]
    final_ripple = float(np.std(core.common_spectrum_dev(r["early_final"], MEASURE_NFFT)))
    ec = early_checks(plan, cfg, c, r, result.dry[c], t0, win)

    sources = (result.dry_raw[c], result.dry_low[c], result.dry[c])
    signals = tuple(s[:t0 + ms(60)] for s in sources)
    measured = {}  # 중역 보정이 없는 채널은 dry_low와 dry가 같은 객체라 한 번만 잰다
    for source, s in zip(sources, signals):
        if id(source) not in measured:
            measured[id(source)] = (core.band_power(core.direct_window(s, t0)), core.ear_mid(s, 0, head))
    (p_raw, m_raw), (p_low, m_low), (p_fin, m_fin) = (measured[id(source)] for source in sources)
    i = core.ipsi_index(az)
    gain_mid = 10 * np.log10(m_fin / m_low)
    fir = core.ild_fir_combined(result.low_gains[c], result.mid_gains[c])
    nfft = 1 << 14
    f_ax = np.fft.rfftfreq(nfft, 1 / FS)
    H = np.abs(20 * np.log10(np.abs(np.fft.rfft(fir, nfft, axis=0)) + 1e-30))
    itd = [abs(core.itd_us(core.direct_window(signals[2], t0), k) - core.itd_us(core.direct_window(signals[0], t0), k))
           for k in ("ild", "itd_mid")]
    contra = 0.0 if plan.is_center(c) else float(gain_mid[1 - i])
    reduction = core.side_ild(m_low, az) - core.side_ild(m_fin, az)

    ok = {
        "protect_5_20": prot <= -25,
        "ild_response": H[f_ax <= 100].max() <= 0.1 and H[f_ax >= 3000].max() <= 0.1,
        "ild_sum_energy": (abs(db(p_fin.sum() / p_raw.sum())) <= 0.1 and abs(db(m_fin.sum() / m_raw.sum())) <= 0.1),
        "ild_itd": max(itd) <= 5.0,
        "low_ild_preserve": abs(db(p_fin[i] / p_fin[1 - i]) - db(p_low[i] / p_low[1 - i])) <= 0.2,
        "direct_mid_ild_limit": reduction <= core.MID_ILD_RED_MAX_DB and contra <= core.MID_CONTRA_MAX_DB,
        "early_ap_lti_ild": ec["lti_ild_max_db"] <= 0.1,
        "early_ap_lti_ic": ec["lti_ic_diff"] <= 0.01,
        "early_autocorr": ec["autocorr"] <= ec["autocorr_control_max"],
        "early_xcorr_15ms": ec["xcorr_15ms"] <= ec["xcorr_15ms_control_max"],
        "early_ic_preserve": ec["ic_change_vs_no_ap"] <= 0.10,
        "early_ild_preserve": (ec["ild_rms_change_vs_no_ap_500_8k_db"] <= 1.0
                               and ec["ild_max_change_vs_no_ap_500_8k_db"] <= 2.0),
        "gated_low": abs(dry_low) <= 0.3,
        "low_ratio": cfg.low_rel_db - 1.0 <= m["low_minus_mid_ratio_db"] <= cfg.low_rel_db + 1.0,
        "seg_20_50": abs(m["e_early_db"] - tg["e20_50_db"]) <= 0.2,  # 항목 이름은 유지, 창은 win
        "seg_50_plus": abs(m["e_late_db"] - tg["tail_50_plus_db"]) <= 0.2,
        "seg_50_160": abs(m["e_late_160_db"] - trans["e50_160_expected_db"]) <= 0.7 * scale_eff,
        "seg_80_250": abs(m["e80_250_db"] - trans["e80_250_expected_db"]) <= 0.7 * scale_eff,
        "seg_500_plus": m["e500_plus_db"] <= (-33.0 if cfg.is_legacy_default
                                              else trans["e500_plus_expected_db"] + 3.0),
        "direct_over_5_50": m["direct_over_5_50_db" if cfg.is_legacy_default else "direct_over_e_early_db"]
                            >= over_min,
        "ch_drr": m["drr_db"] >= drr_min,
        "ch_c50": m["c50_db"] >= th["c50"],
        "ch_c80": m["c80_db"] >= th["c80"],
        "c80_4k": m["c80_4k_db"] >= th["c80_4k"],
        "peak": peak <= result.peak_limit,
        "limiter": r["info"]["limiter_reduction_db"] <= 1.5,
        "smooth_60_400_channel": ev["smooth_60_400_db"] <= 2.5,
        "early_e1_ripple": final_ripple <= core.E1_RIPPLE_PASS,
        "early_e1_ild": e1["ild_max_change_db"] <= 0.5,
        "early_e1_ic": e1["early_ic_change"] <= 0.05,
    }
    if plan.is_center(c):
        ok["fc_low"] = abs(out_low) <= 0.3
    li = result.low_ild_info[c]
    if li["eligible"] and not li["clamped"] and li["converged"]:
        ok["low_ild_target"] = abs(db(p_low[0] / p_low[1]) - li["target_db"]) <= 0.1
    na = []
    if result.early_modes[c] == "synthetic":
        na = [k for k in SYNTHETIC_NA if ok.pop(k, None) is not None]

    # 저역 이득이 물리 하한에 고정된 채널은 +3dB까지 target에서 빼고 참고로 남긴다
    low_clamped = bool(cfg.is_extended and r["info"].get("low_clamped")
                       and cfg.low_rel_db + 1.0 < m["low_minus_mid_ratio_db"] <= cfg.low_rel_db + 3.0)
    if low_clamped:
        del ok["low_ratio"]

    record = dict(m)
    if low_clamped:
        record["low_ratio_clamped"] = True
    record.update(t0_samples=t0, early_mode=result.early_modes[c], direct_max_abs_diff=diff,
                  added_5_20ms_rel_direct_db=prot, peak_20_50_db=peak, early=ec, not_applicable=na,
                  gated_direct_20_100_delta_db=dry_low, output_20_100_delta_db=out_low,
                  early_e1_final_ripple_db=final_ripple, direct_mid_ild_final_db=core.side_ild(m_fin, az),
                  direct_mid_ild_low_only_db=core.side_ild(m_low, az))
    record["pass"] = {k: bool(v) for k, v in ok.items()}
    start = t0 + ms(40)  # 첨도 구간(t0+100ms~1.9s) 앞 60ms는 필터 여유
    unit = r["unit"][start:int(1.9 * FS) + ms(60)]
    late = slice(ms(60), int(1.9 * FS) - start)
    internal = {"ev": ev, "comp_seg": comp_seg, "ic_comp": ic_comp, "dens": core.density20(yi, mid),
                "spec_out": core._spectrum_of(S_yi), "spec_in": of_input("spectrum", core.spectrum), "diff": diff,
                "mid": mid, "ear_out": np.sum(mid ** 2, axis=0), "ear_in": of_input("ear_mid", core.ear_mid),
                "etc_hp": _etc_500(yi, t0, HP200), "etc_bb": _etc_500(yi, t0),
                "k_out": _k_energy(yi) if ground else None, "k_in": _k_energy(xi) if ground else None,
                "kurt_hi": _kurtosis(core.bp(unit, "hi")[late]).tolist(),
                "kurt_250": _kurtosis(fast_sosfiltfilt(core.OCT_SOS[250], unit)[late]).tolist()}
    return record, record["pass"], internal


def _etc_500(y, t0, sos=None):
    """500ms의 10ms 창 Hilbert RMS / 직접음 피크(dB). t0+600ms까지만 읽는다."""
    y = y[:t0 + ms(600)]
    s = y if sos is None else fast_sosfiltfilt(sos, y)
    a = np.abs(hilbert(s.astype(np.float32), N=sfft.next_fast_len(len(s)), axis=0)[:len(s)])
    peak = float(a[:t0 + ms(5)].max())
    win = slice(t0 + ms(500) - ms(5), t0 + ms(500) + ms(5))
    return db(np.mean(a[win] ** 2) / peak ** 2)


def _k_energy(sig):
    """K-가중 필터를 건 (n, 2) 신호의 에너지 합."""
    if _sosfilt is None:
        return np.sum(sosfilt(K_SOS, sig, axis=0) ** 2)
    buf = np.array(sig.T, np.float64, order="C")  # 커널이 제자리에서 고치므로 반드시 복사한다
    _sosfilt(K_SOS, buf, np.zeros((len(buf), len(K_SOS), 2)))
    return np.sum(buf ** 2)


def _box5(v):
    """길이 5의 1 버스트와의 컨볼루션(누적합)."""
    v = v.astype(np.float32, copy=False)
    c = np.concatenate([np.zeros((1, v.shape[1]), np.float32), np.cumsum(v, axis=0)])
    i = np.arange(len(v) + 4)
    return c[np.minimum(i + 1, len(v))] - c[np.maximum(i - 4, 0)]


def _burst_ok(result, y, pool, gain_db=0.0):
    """반환: (합격, 원 레벨이 직접음 정점의 2배 미만인지).

    확장 설정에서 gain_db가 음수면 권장 게인을 적용한 레벨로 합격을 판정한다.
    """
    plan = result.plan
    rng = np.random.default_rng(result.config.base_seed)
    t = np.arange(int(0.15 * FS)) / FS
    noise = (rng.standard_normal(len(t)) * np.exp(-t / 0.035)
             + np.sin(2 * np.pi * 190 * t) * np.exp(-t / 0.05))[:, None]
    cases = [[c] for c in plan.active] + [list(plan.active)]
    if plan.has_front_pair:
        cases.append(["FL", "FR"])
    def noise_convolver(length):
        """길이 length 이하의 신호에 잡음을 컨볼루션한다. 잡음 스펙트럼은 한 번만 구한다."""
        nfft = sfft.next_fast_len(length + len(noise) - 1, True)
        noise_spec = sfft.rfft(noise.astype(np.float32), nfft, axis=0)

        def run(v):
            spec = sfft.rfft(v.astype(np.float32), nfft, axis=0) * noise_spec
            return sfft.irfft(spec, nfft, axis=0)[:len(v) + len(noise) - 1]

        return run

    long_conv = noise_convolver(result.fade_b)
    dry_conv = noise_convolver(max(result.t0s[c] for c in plan.active) + ms(5))  # 직접음은 짧다

    def peaks(chs):
        """조합의 (버스트 정점, 직접음 버스트 정점). 컨볼루션이 선형이라 먼저 합산하고 한 번만 건다."""
        body = plan.pair(y, chs[0])[:result.fade_b]  # fade_b 뒤는 0이다
        for c in chs[1:]:
            body = body + plan.pair(y, c)[:result.fade_b]
        direct = np.zeros((max(result.t0s[c] for c in chs) + ms(5), 2))
        for c in chs:
            end = result.t0s[c] + ms(5)
            direct[:end] += result.dry[c][:end]
        out = []
        for conv, conv_dry in ((_box5, _box5), (long_conv, dry_conv)):
            for v in (conv(body), conv_dry(direct)):
                out.append(float(np.maximum(v.max(), -v.min())))  # NaN은 그대로 전파된다
        return out

    gain_lin = 10.0 ** (gain_db / 20.0) if result.config.is_extended and gain_db < 0 else 1.0
    ok, raw_ok = True, True
    for got in pool.map(peaks, cases):
        for max_full, max_d in (got[:2], got[2:]):
            valid = bool(np.isfinite(max_full) and max_d > 0)
            ok &= bool(valid and max_full * gain_lin * (0.5 / max_d) < 1.0)
            raw_ok &= bool(valid and max_full * (0.5 / max_d) < 1.0)
    return ok, raw_ok


def _kurtosis(x):
    x = x - x.mean(0)
    return np.mean(x ** 4, 0) / np.mean(x ** 2, 0) ** 2


def verify(result, progress=None):
    log = progress if progress is not None else (lambda message: None)
    plan, cfg, x, trans = result.plan, result.config, result.x_core, result.trans
    y = result.out_f32.astype(np.float64)
    layout, active, t0s = plan.layout, plan.active, result.t0s
    win = cfg.window
    M = len(active)
    scale = max(1.0, math.sqrt(13.0 / max(M, 1)))
    th = thresholds(cfg, trans)
    inv, tgt, adv = {}, {}, {}
    extended, notes = cfg.is_extended, []
    # 후기의 유효 길이가 기본 설정보다 짧으면 통계 요동이 커지므로 그만큼 리플과 구간 비의 허용치를 넓힌다
    scale_eff, short_tail = 1.0, False
    if extended:
        ref = core.ShapeConfig()
        ref_eff = core.late_eff_len_s(ref, core.solve_transition(ref.early_db, ref.late_db, ref))
        scale_eff = min(2.2, max(1.0, math.sqrt(ref_eff / max(core.late_eff_len_s(cfg, trans), 1e-6))))
        short_tail = bool(core.envelope_db_for(0.5, cfg) < -60.0)  # 500ms에는 잔향이 남지 않는다

    # ---- invariant
    inv["format"] = y.shape == (result.n_out, layout.n_channels)
    inv["finite"] = bool(np.isfinite(y).all())
    used = {i for c in active for i in (plan.spk[c].left_idx, plan.spk[c].right_idx)}
    lfe = layout.lfe_speaker()
    silent = [i for sp in layout.speakers if sp.role != "lfe"
              for i in (sp.left_idx, sp.right_idx) if i not in used]
    inv["silent_zero"] = not np.any(y[:, silent])
    inv["tail_zero"] = not np.any(y[result.fade_b:, sorted(used)])
    lfe_ok = True
    if lfe is not None:
        cols = [lfe.left_idx, lfe.right_idx]
        mode = result.lfe_info["lfe_mode"]
        if mode == "silent":
            lfe_ok = not np.any(y[:, cols])
        elif mode == "passthrough":
            lfe_ok = np.array_equal(y[:, cols], core.to32(x[:, cols]))
        else:
            fc = next(s for s in layout.speakers if s.name == "FC")
            want = result.out_f64[:, [fc.left_idx, fc.right_idx]] * result.lfe_info["scale"]
            lfe_ok = np.array_equal(y[:, cols], core.to32(want))
    inv["lfe_consistency"] = bool(lfe_ok)
    mapped = {i for sp in layout.speakers for i in (sp.left_idx, sp.right_idx)}
    unmapped = [i for i in range(layout.n_channels) if i not in mapped]
    inv["unmapped_passthrough"] = np.array_equal(y[:, unmapped], core.to32(x[:, unmapped]))

    # ---- 채널별
    channels, inner = {}, {}
    for c in active:
        log(f"  검증 {c}")
    with Pool(cfg.workers) as pool:
        for c, (record, _, internal) in zip(
                active, pool.map(lambda c: _channel(result, y, c, th, scale_eff), active)):
            channels[c], inner[c] = record, internal
        log("  클릭/스네어, 게인 검증")
        level_in, level_out = (db(np.mean([inner[c][key] for c in plan.ground])) for key in ("k_in", "k_out"))
        gain = {"raw_convolver_gain_db": level_in - level_out}
        burst, burst_raw = _burst_ok(result, y, pool, gain_db=gain["raw_convolver_gain_db"])
    inv["direct_preserved"] = all(inner[c]["diff"] <= 1e-6 for c in active)
    for key in sorted({k for c in active for k in channels[c]["pass"]}):
        tgt[key] = all(channels[c]["pass"].get(key, True) for c in active)
    if any(channels[c].get("low_ratio_clamped") for c in active):
        adv["low_ratio_clamped"] = False
        notes.append("일부 채널의 저역 잔향이 물리 하한에 걸림")

    # ---- 채널 간 균일성, 플래토
    if M >= 2:
        tgt["span_20_50"] = float(np.ptp([channels[c]["e_early_db"] for c in active])) <= 0.4
        tgt["span_50_plus"] = float(np.ptp([channels[c]["e_late_db"] for c in active])) <= 0.4
    length = result.n_out - max(t0s.values())
    mean_dens = np.mean([inner[c]["dens"][t0s[c]:t0s[c] + length] / result.D[c] for c in active], axis=0)
    tgt["smooth_60_400_mean"] = core.smooth_dev(mean_dens, 0, trans["P_target"], win) <= min(2.5, 1.0 * scale)
    plat = {c: inner[c]["ev"] for c in active}
    first = plat[active[0]]
    for f in core.PLAT_OCT_F:
        limit_ch = core.SEG_CH_TOL[f]
        tgt[f"seg_ratio_ch_{f}"] = all(abs(plat[c]["seg_dev_db"][f]) <= limit_ch * scale_eff for c in active)
        seg = db(np.mean([plat[c]["seg_ratio_lin"][f] for c in active])) - first["th_seg_db"][f]
        taper = db(np.mean([plat[c]["taper_ratio_lin"][f] for c in active])) - first["th_taper_db"][f]
        tgt[f"seg_ratio_mean_{f}"] = abs(seg) <= min(limit_ch, core.SEG_MEAN_TOL[f] * scale) * scale_eff
        tgt[f"taper_ratio_mean_{f}"] = abs(taper) <= min(2.5, core.TAPER_MEAN_TOL[f] * scale) * scale_eff
    cut = db(np.mean([plat[c]["rel_500_lin"] for c in active])) - db(first["th_500_lin"])
    tgt["cutoff_500ms_rel_mean"] = abs(cut) <= 1.5
    tgt["ripple_hi_mean"] = float(np.mean([plat[c]["ripple_hi_ears"] for c in active])) <= 1.5 * scale_eff
    tgt["ripple_hi_max"] = float(np.max([plat[c]["ripple_hi_ears"] for c in active])) <= 2.0 * scale_eff
    if short_tail:
        for key in ("cutoff_500ms_rel_mean", "seg_500_plus",
                    *(f"taper_ratio_mean_{f}" for f in core.PLAT_OCT_F)):
            if key in tgt:
                adv[key] = tgt.pop(key)

    # ---- ETC 500ms
    etc_hp = float(np.median([inner[c]["etc_hp"] for c in active]))
    etc_bb = float(np.median([inner[c]["etc_bb"] for c in active]))
    (tgt if cfg.is_legacy_default else adv)["etc_500ms_median_200hz"] = etc_hp <= -60.0
    adv["etc_500ms_median_broadband"] = etc_bb <= -60.0

    # ---- 전이(기본 40~65ms)와 빌드업
    e = np.mean([np.mean(inner[c]["mid"] ** 2, axis=1)[t0s[c]:t0s[c] + length] / result.D[c] for c in active], axis=0)
    def smooth_db(v):
        return 10 * np.log10(np.maximum(uniform_filter1d(v, ms(5), mode="constant"), 0.0) + 1e-30)

    got_db, want_db = smooth_db(e), smooth_db(trans["P_target"] / FS)

    def density_dev(start_ms, stop_ms):
        a, b = ms(start_ms), ms(stop_ms)
        return float(np.abs(got_db[a:b] - want_db[a:b]).max())

    tgt["transition_40_65"] = density_dev(win.transition_eval_a, win.transition_eval_b) <= min(2.0, 1.0 * scale)
    if cfg.buildup_end_ms > 0.0:
        tgt["buildup"] = density_dev(win.a + 4.0, win.build_end) <= min(3.0, 1.5 * scale)

    # ---- 음색 스펙트럼
    So = np.mean([inner[c]["spec_out"] for c in plan.ground], 0)
    Si = np.mean([inner[c]["spec_in"] for c in plan.ground], 0)
    dev = core.mid_rel(So) - core.mid_rel(Si)
    main_band = (core.EQ_C >= 245) & (core.EQ_C <= 8100)
    low_band = (core.EQ_C >= 60) & (core.EQ_C <= 205)
    group = adv if any(result.early_modes[c] == "synthetic" for c in plan.ground) else tgt
    if extended:
        # 250Hz~8kHz는 의도한 공기 흡수와 고역 감쇠를 뺀 편차로 본다
        dev_main = dev - core.ground_expected_dev(cfg, result.eq_info, trans)
        group["spectrum_250_8k"] = bool(np.all(np.abs(dev_main[main_band]) <= 1.5))
        # 63~100Hz는 잔향이 늘어난 만큼 중역 기준이 올라가므로 절대 레벨로 본다
        sub = low_band & (core.EQ_C <= 105)
        upper = low_band & (core.EQ_C > 105)
        abs_dev = 10 * np.log10(So) - 10 * np.log10(Si)
        group["spectrum_63_200"] = bool(-0.5 <= np.mean(abs_dev[sub]) <= 2.5
                                        and np.all((abs_dev[sub] >= -1.0) & (abs_dev[sub] <= 3.0)))
        adv["spectrum_125_200"] = bool(np.all((dev[upper] >= -0.5) & (dev[upper] <= 2.5)))
        thinnest = float(dev[sub].min())
        if thinnest < -1.5:
            notes.append(f"저역이 약 {abs(thinnest):.1f} dB 얇아짐")
    else:
        group["spectrum_250_8k"] = bool(np.all(np.abs(dev[main_band]) <= 1.5))
        group["spectrum_63_200"] = bool(np.all((dev[low_band] >= -0.5) & (dev[low_band] <= 2.5)))

    # ---- 좌우 쌍의 총 ILD와 직접음 ILD 순서
    clamped = set(result.order_clamped or [])
    tot, tot_clamped, tot_detail = [], [], {}
    # 확장 설정에서 잔향이 조금(1dB 이하) 늘면, 확산 에너지가 더해져 총 ILD가 줄어드는 만큼 지상 쌍의 하한을 내린다
    diffuse = extended and 0.0 < result.drr_delta_db <= 1.0
    for left, right in plan.lr_pairs:
        devs, preds = [], []
        for c in (left, right):
            az = plan.az[c]
            devs.append(core.side_ild(inner[c]["ear_out"], az) - core.side_ild(inner[c]["ear_in"], az))
            if diffuse:
                in_ear, i = inner[c]["ear_in"], core.ipsi_index(az)
                e_diff = max((float(np.sum(inner[c]["ear_out"])) - float(np.sum(in_ear))) / 2.0, 0.0)
                preds.append(db((in_ear[i] + e_diff) / (in_ear[1 - i] + e_diff)) - db(in_ear[i] / in_ear[1 - i]))
        mean = float(np.mean(devs))
        if plan.role[left] == "ceiling":
            ok = mean <= 0.6 and max(devs) <= 1.0
        elif diffuse:
            ok = (float(np.mean(preds)) - 0.6 <= mean <= 0.6
                  and all(p - 1.0 <= d <= 1.0 for d, p in zip(devs, preds)))
        else:
            ok = abs(mean) <= 0.6 and max(abs(v) for v in devs) <= 1.0
        key = f"{left}/{right}"
        tot_detail[key] = {"pair_mean_dev_db": mean, "channel_dev_db": devs, "pass": bool(ok),
                           "clamped_by_order": key in clamped}
        (tot_clamped if key in clamped else tot).append(bool(ok))
    if tot:  # DRR이 크게 바뀌는 확장 설정에서는 총 ILD가 원본과 달라지는 것이 정상이다
        (adv if extended and abs(result.drr_delta_db) > 1.0 else tgt)["tot_ild_pair"] = all(tot)
    if tot_clamped:
        adv["tot_ild_pair_clamped"] = all(tot_clamped)
    side = plan.mid_pair_order()[1]
    if len(side) >= 2:
        def pair_value(pair, key):
            return float(np.mean([channels[c][key] for c in pair]))
        ordered = sorted(side, key=lambda p: pair_value(p, "direct_mid_ild_low_only_db"))
        finals = [pair_value(p, "direct_mid_ild_final_db") for p in ordered]
        tgt["direct_ild_order"] = all(hi >= lo - 0.05 for lo, hi in zip(finals, finals[1:]))

    # ---- 후기 IC, 팬텀
    tic = core.ic_of(result.target)
    mean_ic = np.mean([inner[c]["ic_comp"] for c in active], 0)
    tgt["late_ic_hi"] = float(np.abs(mean_ic - tic)[core.IC_HI].max()) <= 0.10
    tgt["late_ic_lo"] = float(np.abs(mean_ic - tic)[core.IC_LO].max()) <= 0.20
    if plan.has_front_pair:
        t0 = min(t0s["FL"], t0s["FR"])
        s = plan.pair(y, "FL") + plan.pair(y, "FR")
        sx = plan.pair(x, "FL") + plan.pair(x, "FR")
        pm = core.metrics(s, t0, win, inner["FL"]["mid"] + inner["FR"]["mid"], result.fade_b)
        early_ic = core.broad_ic(core.bp(s[:t0 + ms(win.b) + ms(100)], "ic")[t0 + ms(win.a):t0 + ms(win.b)])

        def lr(v):
            return db(np.sum(v[:, 0] ** 2) / np.sum(v[:, 1] ** 2))

        pic = core.late_ic(inner["FL"]["comp_seg"] + inner["FR"]["comp_seg"], -ms(100))  # 잘라 둔 구간 기준 t0
        phantom_min = th["phantom_drr"]
        if extended:
            residual = _mid_residual(result.dry["FL"] + result.dry["FR"], t0, win)
            phantom_min -= _residual_shift(trans["pre50"] + trans["post50"], residual)
        tgt["phantom_drr"] = pm["drr_db"] >= phantom_min
        tgt["phantom_c50"] = pm["c50_db"] >= th["phantom_c50"]
        tgt["phantom_c80"] = pm["c80_db"] >= th["phantom_c80"]
        tgt["phantom_lr"] = abs(lr(s) - lr(sx)) <= 0.3
        tgt["phantom_late_ic"] = float(np.abs(pic - tic)[core.IC_HI].max()) <= 0.15
        tgt["phantom_early_ic"] = early_ic < 0.75

    # ---- 저역 ILD 목표를 이득 상한 때문에 다 채우지 못한 채널(참고)
    if any(i["eligible"] and (i["clamped"] or not i["converged"])
           for i in (result.low_ild_info[c] for c in active)):
        adv["low_ild_clamped"] = False

    # ---- 첨도(참고), 클릭/스네어, 권장 게인
    k_hi = [v for c in active for v in inner[c]["kurt_hi"]]
    k_250 = [v for c in active for v in inner[c]["kurt_250"]]
    adv["kurtosis_hi"] = bool(np.all(np.abs(np.array(k_hi) - 3.0) <= 0.4))
    adv["kurtosis_250_mean"] = abs(float(np.mean(k_250)) - 3.0) <= 0.4

    tgt["burst_no_clip"] = burst
    if burst and not burst_raw:  # 확장 설정에서 권장 게인을 적용해야만 통과한 경우
        notes.append("권장 게인을 적용하세요")

    checks = {name: {k: bool(v) for k, v in group.items()}
              for name, group in (("invariant", inv), ("target", tgt), ("advisory", adv))}
    failures = [f"{name}:{k}" for name in ("invariant", "target") for k, v in checks[name].items() if not v]
    return {"checks": checks, "passed": not failures, "failures": failures,
            "advisories": [k for k, v in checks["advisory"].items() if not v] + notes,
            "recommended_gain": gain, "channels": channels, "tot_ild": tot_detail,
            "etc_500ms_median_db": {"hp200": etc_hp, "broadband": etc_bb}}


def clean(o):
    """JSON용: numpy 값 변환, NaN/Inf는 null."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    if isinstance(o, np.generic):
        o = o.item()
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return o


def build_report(result, verification, *, input_name, output_name, input_sha256, output_sha256, sample_rate_in,
                 norm_meta, extra_advisories=()):
    """절대 경로와 채널별 원자료를 담지 않는 리포트. 파일 이름은 basename만 받는다."""
    cfg = result.config
    return clean({
        "early_window": {"itdg_ms": cfg.itdg_ms, "early_end_ms": cfg.early_end_ms,
                         "buildup_end_ms": cfg.buildup_end_ms},
        "air_e_db": {"applied": cfg.air_max_db < 0.0, "start_hz": cfg.air_start_hz, "max_db": cfg.air_max_db},
        "low_ild": {"enabled": cfg.low_ild},
        "input_name": input_name, "output_name": output_name,
        "input_sha256": input_sha256, "output_sha256": output_sha256,
        "sample_rate_in": sample_rate_in,
        "layout": result.plan.layout.describe(),
        "target_mode": result.target_mode,
        "room_metrics": result.room_metrics,
        "early_modes": result.early_modes,
        "lfe_info": result.lfe_info,
        "norm_meta": dataclasses.asdict(norm_meta),
        "recommended_gain": verification["recommended_gain"],
        "checks": verification["checks"],
        "failures": verification["failures"],
        "advisories": list(verification["advisories"]) + list(extra_advisories),
    })
