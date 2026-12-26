"""초기반사 방식 자동 판정과 무향/초-드라이 입력용 합성 초기반사."""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, fftconvolve, lfilter

from . import core, layouts
from .dsp import density_flatten

MODES = ("shift", "ceil", "synthetic")
AMP_NEED_MAX_DB = 12.0
SNR_5_30_MIN_DB, SNR_30_45_MIN_DB = 15.0, 10.0
DENSITY_RATIO_CEIL_DB = -7.3

REFLECTION_COUNT = 505  # 40 ms 구간(20~60 ms)당 반사 수
LEFT_NAMES = ("FL", "WL", "SL", "BL", "TFL", "TBL")
LEFT_PROBS = (.1, .2, .25, .2, .1, .15)
REAR_SIDE_BIAS = 0.05  # 반대편 귀 방향 에너지 비율 - 0.5 (전방 3채널은 0)


def classify_early_modes(x_48, active_speakers, t0s, noise_floor_info, target_early_db=-5.0, forced_mode="auto",
                         *, target_width_ms=30.0):
    """좌우 쌍 단위로 shift / ceil / synthetic을 정한다. 반환: {"modes": 채널별, "pairs": 진단}."""
    if forced_mode not in ("auto",) + MODES:
        raise ValueError(f"early mode는 auto, shift, ceil, synthetic 중 하나여야 합니다: {forced_mode}")
    nf = (noise_floor_info or {}).get("channels", {})
    modes, report = {}, {}
    for group in layouts.group_pairs(active_speakers):
        rows = []
        for sp in group:
            t0 = t0s[sp.name]
            m = core.bp(sp.pair(x_48)[:t0 + core.ms(100)], "mid")  # t0+45ms까지만 읽는다
            direct = max(core.energy(m, 0, t0 + core.ms(5)), 1e-30)
            d_5_30 = core.energy(m, t0 + core.ms(5), t0 + core.ms(30)) / 25.0
            d_30_45 = core.energy(m, t0 + core.ms(30), t0 + core.ms(45)) / 15.0
            target_d = core.lin(target_early_db) * direct / target_width_ms
            rel = nf.get(sp.name, {}).get("rel_direct_per_ms")
            rows.append({
                "amp_need_db": core.db(target_d / max(d_5_30, 1e-30)),
                "density_ratio_30_45_vs_5_30_db": core.db(d_30_45 / max(d_5_30, 1e-30)),
                "snr_5_30_db": None if rel is None else core.db(d_5_30 / direct / rel),
                "snr_30_45_db": None if rel is None else core.db(d_30_45 / direct / rel),
            })

        def mean(key):
            values = [r[key] for r in rows]
            return None if any(v is None for v in values) else float(np.mean(values))

        entry = {k: mean(k) for k in rows[0]}
        known = entry["snr_5_30_db"] is not None
        if forced_mode != "auto":
            mode = forced_mode
        elif entry["amp_need_db"] > AMP_NEED_MAX_DB or (known and entry["snr_5_30_db"] < SNR_5_30_MIN_DB):
            mode = "synthetic"
        elif (entry["density_ratio_30_45_vs_5_30_db"] < DENSITY_RATIO_CEIL_DB
              or (known and entry["snr_30_45_db"] < SNR_30_45_MIN_DB)):
            mode = "ceil"
        else:
            mode = "shift"
        entry["mode"] = mode
        report["/".join(sp.name for sp in group)] = entry
        for sp in group:
            modes[sp.name] = mode
    return {"modes": modes, "pairs": report}


def _angle(a, b):
    """두 (az, el) 방향 사이의 구면 각거리(rad)."""
    az1, el1, az2, el2 = np.radians([a[0], a[1], b[0], b[1]])
    c = np.sin(el1) * np.sin(el2) + np.cos(el1) * np.cos(el2) * np.cos(az1 - az2)
    return float(np.arccos(np.clip(c, -1.0, 1.0)))


def _map_direction(name, active_names, speaker_dirs, hrtf_weights):
    """가상 방향 -> 각거리가 가장 작은 활성 방향. 같으면 HRTF 가중치가 큰 쪽."""
    if name in active_names:
        return name
    want = layouts.DEFAULT_DIRS[name]
    return min(active_names, key=lambda c: (round(_angle(want, speaker_dirs[c]), 6),
                                             -hrtf_weights.get(c, 0.0), layouts.canonical_seed_id(c)))


def synthetic_early(ch_name, kernels, hrtf_weights, active_names, speaker_dirs, t0, ap_seed, flatten_beta,
                    base_seed, win):
    """win.a~win.mask_end(기본 20~60ms) 이산 반사 12방향 + 채널 올패스 + 밀도 평탄화. 반환: (er_raw, ref_raw, info).

    er_raw와 ref_raw는 원본 반사 방식과 같은 앞부분 길이(core.early_length)다.
    """
    ms = core.ms
    n_len = core.early_length(t0, win)
    work = min(core.N, n_len + core.AP_LEN)  # 올패스 지연 보상이 읽는 여유
    idx = layouts.canonical_seed_id(ch_name)
    rng = np.random.default_rng([base_seed, ap_seed, 3, idx])
    az, el = speaker_dirs[ch_name]
    bias = 0.0 if abs(az) <= 30 and el == 0 else REAR_SIDE_BIAS
    frac_l = 0.5 if az % 180 == 0 else (0.5 - bias if az < 0 else 0.5 + bias)
    n = int(round(REFLECTION_COUNT * (win.mask_end - win.a) / 40.0))
    times = win.a + (np.arange(n) + rng.uniform(0.1, 0.9, n)) * (win.mask_end - win.a) / n
    amps = rng.uniform(0.7, 1.2, n)

    # 반사별 난수를 한 번에 만든다. 반사 i의 확산 펄스는 diffs[offsets[i]:offsets[i] + lengths[i]]
    names = rng.choice(len(LEFT_NAMES), n, p=np.array(LEFT_PROBS))
    lengths = rng.integers(ms(2), ms(4) + 1, n)
    taps = np.maximum(8, (lengths * 8 / ms(1)).astype(int))
    first = np.cumsum(taps) - taps
    pos = ((np.arange(taps.sum()) - np.repeat(first, taps) + rng.uniform(0.1, 0.9, taps.sum()))
           * np.repeat(lengths / taps, taps)).astype(int)
    pos[first] = 0
    signs = rng.choice([-1.0, 1.0], len(pos))
    offsets = np.cumsum(lengths) - lengths
    diffs = np.zeros(lengths.sum())
    np.add.at(diffs, np.repeat(offsets, taps) + pos, signs * np.exp(-1.5 * pos / np.repeat(lengths, taps)))
    diffs /= np.repeat(np.sqrt(np.add.reduceat(diffs ** 2, offsets)), lengths)

    starts = t0 + (times * core.FS / 1000).astype(int) - ms(1)  # 커널의 직접음이 tau에 오도록 1ms 앞
    lo, hi = int(starts.min()), int((starts + lengths).max())
    trains, acc, mapping = {}, [0.0, 0.0], {}
    for i, amp in enumerate(amps):
        total = acc[0] + acc[1] + amp ** 2
        side = 0 if frac_l * total - acc[0] >= (1 - frac_l) * total - acc[1] else 1
        acc[side] += amp ** 2
        name = LEFT_NAMES[names[i]]
        if side == 1:
            name = name[:-1] + "R"
        if name not in mapping:
            mapping[name] = _map_direction(name, active_names, speaker_dirs, hrtf_weights)
        s = starts[i] - lo
        trains.setdefault(mapping[name], np.zeros(hi - lo))[s:s + lengths[i]] += amp * diffs[offsets[i]:offsets[i] + lengths[i]]

    mix = np.zeros((work, 2))
    for name, train in trains.items():  # 반사가 있는 구간만 컨볼루션한다
        wet = fftconvolve(kernels[name], train[:, None], axes=0)[:work - lo]
        mix[lo:lo + len(wet)] += wet
    air_b, air_a = butter(1, 8000, "low", fs=core.FS)
    mix = lfilter(air_b, air_a, mix, axis=0)
    h, delay = core.make_allpass(np.random.default_rng([base_seed, ap_seed, 5, idx]))
    mix = core.allpass_aligned(mix, h, delay, n_len)
    mix = core.hp_causal(mix, 170 if az == 0 and el == 0 else 120)

    mask = core.mask_20_60(t0, win, n_len)
    ref = mix * mask
    flat, g_env = density_flatten(ref, t0, win.level_a, win.level_b, flatten_beta)
    er = flat * mask

    span = g_env[t0 + ms(win.level_a):t0 + ms(win.level_b), 0]
    info = {"ap_seed": ap_seed, "flatten": flatten_beta, "allpass_delay_samples": delay,
            "density_gain_23_55_min_max": [float(span.min()), float(span.max())],
            "is_synthetic": True, "lti_ild_max_db": 0.0, "lti_ic_diff": 0.0,
            "reflections_20_60": n, "left_direction_fraction": float(acc[0] / (acc[0] + acc[1])),
            "bias": bias, "direction_map": mapping}
    return er, er, info
