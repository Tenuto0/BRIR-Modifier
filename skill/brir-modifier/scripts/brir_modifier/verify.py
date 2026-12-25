"""run_core 결과(48kHz 코어 영역)의 3분류 검증과 개인정보 없는 리포트.

invariant: 반드시 지켜야 하는 형식/보존 조건, target: 음향 목표, advisory: 참고(합격에 영향 없음).
passed = all(invariant) and all(target)
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, fftconvolve, hilbert, sosfilt, sosfiltfilt

from . import core
from .core import FS, N, db, lin, ms

K_SOS = np.array([
    [1.53512485958697, -2.69169618940638, 1.19839281085285, 1.0, -1.69065929318241, 0.73248077421585],
    [1.0, -2.0, 1.0, 1.0, -1.99004745483398, 0.99007225036621],
])

BASE_THRESHOLDS = {"drr": 1.2, "c50": 5.5, "c80": 6.2, "c80_4k": 5.0, "direct_over_5_50": 4.0,
                   "phantom_drr": -1.5, "phantom_c50": 4.0, "phantom_c80": 4.8}
SYNTHETIC_NA = ("early_ap_lti_ild", "early_ap_lti_ic", "early_ic_preserve", "early_ild_preserve")


def _theory(trans):
    """설계 곡선의 고정 창(50/80ms) 적분으로 구한 DRR/C50/C80."""
    pre50, post50, post80 = trans["pre50"], trans["post50"], trans["post80"]
    return {"drr": -db(pre50 + post50), "c50": db((1.0 + pre50) / max(post50, 1e-30)),
            "c80": db((1.0 + pre50 + post50 - post80) / max(post80, 1e-30))}


def thresholds(cfg, trans):
    """DRR/C50/C80 하한. 커스텀 프로필은 이론값 차이만큼 기본 하한을 옮긴다."""
    out = dict(BASE_THRESHOLDS)
    if cfg.is_default_profile:
        return out
    ref_cfg = core.ShapeConfig()
    ref = _theory(core.solve_transition(ref_cfg.early_db, ref_cfg.late_db, ref_cfg))
    now = _theory(trans)
    delta = {k: now[k] - ref[k] for k in now}
    for key, kind in (("drr", "drr"), ("phantom_drr", "drr"), ("c50", "c50"), ("phantom_c50", "c50"),
                      ("c80", "c80"), ("c80_4k", "c80"), ("phantom_c80", "c80")):
        out[key] += delta[kind]
    out["direct_over_5_50"] = -cfg.early_db - 1.0
    return out


def early_checks(plan, cfg, c, rendered, dry, orig, t0, win):
    """최종 초기반사의 자기상관, dry와의 상호상관, 올패스 전후 IC/ILD."""
    final, noap, info = rendered["early_final"], rendered["noap_final"], rendered["info"]["early"]
    controls = core.early_controls(final, t0, plan.seed_id[c], cfg.base_seed, cfg.early_control_count, win)
    dry_f = core.bp(dry, "xc")
    win_sl = slice(t0 + ms(win.a), t0 + ms(win.mask_end))
    src_end = 45.0 + (win.mask_end - 60.0) - (win.a - 20.0)  # 원본 비교 구간은 초기 창과 같은 길이
    src = slice(t0 + ms(5), t0 + ms(src_end))
    ic_final = core.broad_ic(core.bp(final, "mid")[win_sl])
    ild_f = core.third_ild(final[win_sl], core.ILD_EARLY_C)
    diff_noap = ild_f - core.third_ild(noap[win_sl], core.ILD_EARLY_C)
    diff_orig = ild_f - core.third_ild(orig[src], core.ILD_EARLY_C)
    return {
        "lti_ild_max_db": info["lti_ild_max_db"], "lti_ic_diff": info["lti_ic_diff"],
        "autocorr": core.early_autocorr_max(final, t0),
        "autocorr_control_max": max(core.early_autocorr_max(s, t0, True) for s in controls),
        "xcorr_15ms": core.early_xcorr_max(dry_f, final, t0, win),
        "xcorr_15ms_control_max": max(core.early_xcorr_max(dry_f, s, t0, win, True) for s in controls),
        "ic_change_vs_no_ap": float(abs(ic_final - core.broad_ic(core.bp(noap, "mid")[win_sl]))),
        "ild_rms_change_vs_no_ap_500_8k_db": float(np.sqrt(np.mean(diff_noap ** 2))),
        "ild_max_change_vs_no_ap_500_8k_db": float(np.abs(diff_noap).max()),
        "ild_rms_change_vs_original_500_8k_db": float(np.sqrt(np.mean(diff_orig ** 2))),
    }


def _channel(result, y, c, th):
    """채널 1개의 지표와 합격 여부. 반환: (기록, 판정 dict, 내부 배열)."""
    plan, cfg, x = result.plan, result.config, result.x_core
    t0, trans, tg = result.t0s[c], result.trans, result.tg
    win = cfg.window
    r, az = result.rendered[c], plan.az[c]
    xi, yi = plan.pair(x, c), plan.pair(y, c)
    exp = core.to32(result.dry[c] * core.FADE)
    head = t0 + ms(5)
    diff = float(np.abs(yi[:head] - exp[:head]).max())
    added = yi - exp
    prot = db(np.sum(added[head:t0 + ms(win.a)] ** 2) / np.sum(exp[:head] ** 2))
    m = core.metrics(yi, t0, win)
    peak = core.peak_20_50(yi, t0, result.dref[c], win)
    ev = core.plateau_eval(yi, t0, trans["P_target"], win)
    e0 = core.energy_20_100(xi)
    dry_low = db(core.energy_20_100(result.dry[c]) / e0)
    out_low = db(core.energy_20_100(yi) / e0)
    comp = r["g_l"] * r["unit"]
    ic_comp = core.late_ic(comp, t0)
    e1 = r["info"]["e1"]
    final_ripple = float(np.std(core.common_spectrum_dev(r["early_final"])))
    ec = early_checks(plan, cfg, c, r, result.dry[c], xi, t0, win)

    signals = (result.dry_raw[c], result.dry_low[c], result.dry[c])
    p_raw, p_low, p_fin = (core.band_power(core.direct_window(s, t0)) for s in signals)
    m_raw, m_low, m_fin = (core.ear_mid(s, 0, head) for s in signals)
    i = core.ipsi_index(az)
    gain_mid = 10 * np.log10(m_fin / m_low)
    fir = core.ild_fir_combined(result.low_gains[c], result.mid_gains[c])
    nfft = 1 << 18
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
        "seg_50_160": abs(m["e_late_160_db"] - trans["e50_160_expected_db"]) <= 0.7,
        "seg_80_250": abs(m["e80_250_db"] - trans["e80_250_expected_db"]) <= 0.7,
        "seg_500_plus": m["e500_plus_db"] <= (-33.0 if cfg.is_default_profile
                                              else trans["e500_plus_expected_db"] + 3.0),
        "direct_over_5_50": m["direct_over_5_50_db" if cfg.is_default_profile else "direct_over_e_early_db"]
                            >= th["direct_over_5_50"],
        "ch_drr": m["drr_db"] >= th["drr"],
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
    na = []
    if result.early_modes[c] == "synthetic":
        na = [k for k in SYNTHETIC_NA if ok.pop(k, None) is not None]

    record = dict(m)
    record.update(t0_samples=t0, early_mode=result.early_modes[c], direct_max_abs_diff=diff,
                  added_5_20ms_rel_direct_db=prot, peak_20_50_db=peak, early=ec, not_applicable=na,
                  gated_direct_20_100_delta_db=dry_low, output_20_100_delta_db=out_low,
                  early_e1_final_ripple_db=final_ripple, direct_mid_ild_final_db=core.side_ild(m_fin, az),
                  direct_mid_ild_low_only_db=core.side_ild(m_low, az))
    record["pass"] = {k: bool(v) for k, v in ok.items()}
    internal = {"ev": ev, "comp": comp, "ic_comp": ic_comp, "dens": core.density20(yi),
                "spec_out": core.spectrum(yi), "spec_in": core.spectrum(xi), "diff": diff}
    return record, record["pass"], internal


def _etc_500(y, t0, sos=None):
    """500ms의 10ms 창 Hilbert RMS / 직접음 피크(dB)."""
    s = y if sos is None else sosfiltfilt(sos, y, axis=0)
    a = np.abs(hilbert(s, axis=0))
    peak = float(a[:t0 + ms(5)].max())
    win = slice(t0 + ms(500) - ms(5), t0 + ms(500) + ms(5))
    return db(np.mean(a[win] ** 2) / peak ** 2)


def _burst_ok(result, y):
    plan = result.plan
    rng = np.random.default_rng(result.config.base_seed)
    t = np.arange(int(0.15 * FS)) / FS
    signals = (np.ones(5), rng.standard_normal(len(t)) * np.exp(-t / 0.035)
               + np.sin(2 * np.pi * 190 * t) * np.exp(-t / 0.05))
    cases = [[c] for c in plan.active] + [list(plan.active)]
    if plan.has_front_pair:
        cases.append(["FL", "FR"])
    ok = True
    for sig in signals:
        for chs in cases:
            h = sum(plan.pair(y, c) for c in chs)
            hd = sum(result.dry[c] * (np.arange(N) < result.t0s[c] + ms(5))[:, None] for c in chs)
            d = fftconvolve(hd, sig[:, None], axes=0)
            full = fftconvolve(h, sig[:, None], axes=0)
            ok &= bool(np.isfinite(full).all() and float(np.abs(full * (0.5 / np.abs(d).max())).max()) < 1.0)
    return ok


def _k_level_db(plan, y):
    return db(np.mean([np.sum(sosfilt(K_SOS, plan.pair(y, c), axis=0) ** 2) for c in plan.ground]))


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

    # ---- invariant
    inv["format"] = y.shape == (N, layout.n_channels)
    inv["finite"] = bool(np.isfinite(y).all())
    used = {i for c in active for i in (plan.spk[c].left_idx, plan.spk[c].right_idx)}
    lfe = layout.lfe_speaker()
    silent = [i for sp in layout.speakers if sp.role != "lfe"
              for i in (sp.left_idx, sp.right_idx) if i not in used]
    inv["silent_zero"] = not np.any(y[:, silent])
    inv["tail_zero"] = not np.any(y[core.FADE_B:, sorted(used)])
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
            lfe_ok = np.abs(y[:, cols] - want).max() <= 1e-6
    inv["lfe_consistency"] = bool(lfe_ok)

    # ---- 채널별
    channels, inner = {}, {}
    for c in active:
        log(f"  검증 {c}")
        channels[c], _, inner[c] = _channel(result, y, c, th)
    inv["direct_preserved"] = all(inner[c]["diff"] <= 1e-6 for c in active)
    for key in sorted({k for c in active for k in channels[c]["pass"]}):
        tgt[key] = all(channels[c]["pass"].get(key, True) for c in active)

    # ---- 채널 간 균일성, 플래토
    if M >= 2:
        tgt["span_20_50"] = float(np.ptp([channels[c]["e_early_db"] for c in active])) <= 0.4
        tgt["span_50_plus"] = float(np.ptp([channels[c]["e_late_db"] for c in active])) <= 0.4
    length = N - max(t0s.values())
    mean_dens = np.mean([inner[c]["dens"][t0s[c]:t0s[c] + length] / result.D[c] for c in active], axis=0)
    tgt["smooth_60_400_mean"] = core.smooth_dev(mean_dens, 0, trans["P_target"], win) <= min(2.5, 1.0 * scale)
    plat = {c: inner[c]["ev"] for c in active}
    first = plat[active[0]]
    for f in core.PLAT_OCT_F:
        limit_ch = core.SEG_CH_TOL[f]
        tgt[f"seg_ratio_ch_{f}"] = all(abs(plat[c]["seg_dev_db"][f]) <= limit_ch for c in active)
        seg = db(np.mean([plat[c]["seg_ratio_lin"][f] for c in active])) - first["th_seg_db"][f]
        taper = db(np.mean([plat[c]["taper_ratio_lin"][f] for c in active])) - first["th_taper_db"][f]
        tgt[f"seg_ratio_mean_{f}"] = abs(seg) <= min(limit_ch, core.SEG_MEAN_TOL[f] * scale)
        tgt[f"taper_ratio_mean_{f}"] = abs(taper) <= min(2.5, core.TAPER_MEAN_TOL[f] * scale)
    cut = db(np.mean([plat[c]["rel_500_lin"] for c in active])) - db(first["th_500_lin"])
    tgt["cutoff_500ms_rel_mean"] = abs(cut) <= 1.5
    tgt["ripple_hi_mean"] = float(np.mean([plat[c]["ripple_hi_ears"] for c in active])) <= 1.5
    tgt["ripple_hi_max"] = float(np.max([plat[c]["ripple_hi_ears"] for c in active])) <= 2.0

    # ---- ETC 500ms
    hp200 = butter(4, 200, "high", fs=FS, output="sos")
    etc_hp = float(np.median([_etc_500(plan.pair(y, c), t0s[c], hp200) for c in active]))
    etc_bb = float(np.median([_etc_500(plan.pair(y, c), t0s[c]) for c in active]))
    (tgt if cfg.is_default_profile else adv)["etc_500ms_median_200hz"] = etc_hp <= -60.0
    adv["etc_500ms_median_broadband"] = etc_bb <= -60.0

    # ---- 전이(기본 40~65ms)와 빌드업
    e = np.mean([np.mean(core.bp(plan.pair(y, c), "mid") ** 2, axis=1)[t0s[c]:t0s[c] + length] / result.D[c]
                 for c in active], axis=0)
    got_db = 10 * np.log10(uniform_filter1d(e, ms(5), mode="constant") + 1e-30)
    want_db = 10 * np.log10(uniform_filter1d(trans["P_target"] / FS, ms(5), mode="constant") + 1e-30)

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
    group["spectrum_250_8k"] = bool(np.all(np.abs(dev[main_band]) <= 1.5))
    group["spectrum_63_200"] = bool(np.all((dev[low_band] >= -0.5) & (dev[low_band] <= 2.5)))

    # ---- 좌우 쌍의 총 ILD와 직접음 ILD 순서
    clamped = set(result.order_clamped or [])
    tot, tot_clamped, tot_detail = [], [], {}
    for left, right in plan.lr_pairs:
        devs = []
        for c in (left, right):
            az = plan.az[c]
            devs.append(core.side_ild(core.ear_mid(plan.pair(y, c)), az)
                        - core.side_ild(core.ear_mid(plan.pair(x, c)), az))
        mean = float(np.mean(devs))
        if plan.role[left] == "ceiling":
            ok = mean <= 0.6 and max(devs) <= 1.0
        else:
            ok = abs(mean) <= 0.6 and max(abs(v) for v in devs) <= 1.0
        key = f"{left}/{right}"
        tot_detail[key] = {"pair_mean_dev_db": mean, "channel_dev_db": devs, "pass": bool(ok),
                           "clamped_by_order": key in clamped}
        (tot_clamped if key in clamped else tot).append(bool(ok))
    if tot:
        tgt["tot_ild_pair"] = all(tot)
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
        pm = core.metrics(s, t0, win)
        early_ic = core.broad_ic(core.bp(s, "ic")[t0 + ms(win.a):t0 + ms(win.b)])

        def lr(v):
            return db(np.sum(v[:, 0] ** 2) / np.sum(v[:, 1] ** 2))

        pic = core.late_ic(inner["FL"]["comp"] + inner["FR"]["comp"], t0)
        tgt["phantom_drr"] = pm["drr_db"] >= th["phantom_drr"]
        tgt["phantom_c50"] = pm["c50_db"] >= th["phantom_c50"]
        tgt["phantom_c80"] = pm["c80_db"] >= th["phantom_c80"]
        tgt["phantom_lr"] = abs(lr(s) - lr(sx)) <= 0.3
        tgt["phantom_late_ic"] = float(np.abs(pic - tic)[core.IC_HI].max()) <= 0.15
        tgt["phantom_early_ic"] = early_ic < 0.75

    # ---- 첨도(참고), 클릭/스네어, 권장 게인
    k_hi, k_250 = [], []
    for c in active:
        t0, unit = t0s[c], result.rendered[c]["unit"]
        late = slice(t0 + ms(100), int(1.9 * FS))
        k_hi.extend(_kurtosis(core.bp(unit, "hi")[late]).tolist())
        k_250.extend(_kurtosis(sosfiltfilt(core.OCT_SOS[250], unit, axis=0)[late]).tolist())
    adv["kurtosis_hi"] = bool(np.all(np.abs(np.array(k_hi) - 3.0) <= 0.4))
    adv["kurtosis_250_mean"] = abs(float(np.mean(k_250)) - 3.0) <= 0.4

    log("  클릭/스네어, 게인 검증")
    tgt["burst_no_clip"] = _burst_ok(result, y)
    level_in, level_out = _k_level_db(plan, x), _k_level_db(plan, y)
    gain = {"raw_convolver_gain_db": level_in - level_out}

    checks = {name: {k: bool(v) for k, v in group.items()}
              for name, group in (("invariant", inv), ("target", tgt), ("advisory", adv))}
    failures = [f"{name}:{k}" for name in ("invariant", "target") for k, v in checks[name].items() if not v]
    return {"checks": checks, "passed": not failures, "failures": failures,
            "advisories": [k for k, v in checks["advisory"].items() if not v],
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
        "input_name": input_name, "output_name": output_name,
        "input_sha256": input_sha256, "output_sha256": output_sha256,
        "sample_rate_in": sample_rate_in,
        "layout": result.plan.layout.describe(),
        "target_mode": result.target_mode,
        "early_modes": result.early_modes,
        "lfe_info": result.lfe_info,
        "norm_meta": dataclasses.asdict(norm_meta),
        "recommended_gain": verification["recommended_gain"],
        "checks": verification["checks"],
        "failures": verification["failures"],
        "advisories": list(verification["advisories"]) + list(extra_advisories),
    })
