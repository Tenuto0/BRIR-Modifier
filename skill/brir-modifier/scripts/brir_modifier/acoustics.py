"""공기 흡수, 등가 공간 추정, 강체 구 ILD. math와 numpy만 쓴다(core, scipy를 가져오지 않는다)."""
from __future__ import annotations

import math

import numpy as np

ROOM_RANGES = {
    "width_m": (3.0, 40.0),
    "depth_m": (3.0, 40.0),
    "height_m": (2.2, 20.0),
    "distance_m": (0.8, 15.0),
    "reverb_s": (0.25, 2.5),
}
# 경험적 보정 상수(실측 물리 상수가 아님; 기본 19x19x7.6m / 3.8m / 1.0s를 약 0.1~0.2 dB 안으로 재현)
ITDG_WALL_FACTOR = 0.80
MIX_TIME_FACTOR = 1.10
EARLY_LATE_DENSITY_K = 5.9
ITDG_MAX_MS = 28.0       # 자동 설계 ITDG 상한(수동 설정 범위 10~35ms는 유지)
EARLY_END_MAX_MS = 80.0  # 자동 설계 초기 반사 끝 상한(C80 경계; 수동 범위 30~90ms는 유지)
BUILDUP_MAX_MS = 28.0    # 심리음향적 상승 완충 구간 상한(기본값 50-22=28ms 기준, t^2 밀도 법칙 아님)
EQ_TOP_HZ = 1000.0 * 2.0 ** (11 / 3)  # EQ가 실제로 제어하는 최고 대역


def iso9613_alpha_db_per_m(f_hz, temp_c=20.0, rh=50.0, p_kpa=101.325):
    """ISO 9613-1 순음 공기 흡수 계수(dB/m). 스칼라면 float, 배열이면 ndarray."""
    f2 = np.asarray(f_hz, dtype=np.float64) ** 2
    t = temp_c + 273.15
    tr = t / 293.15
    pr = p_kpa / 101.325
    h = rh * 10.0 ** (-6.8346 * (273.16 / t) ** 1.261 + 4.6151) / pr
    fr_o = pr * (24.0 + 4.04e4 * h * (0.02 + h) / (0.391 + h))
    fr_n = pr * tr ** -0.5 * (9.0 + 280.0 * h * math.exp(-4.170 * (tr ** (-1.0 / 3.0) - 1.0)))
    alpha = 8.686 * f2 * (1.84e-11 / pr * tr ** 0.5 + tr ** -2.5 * (
        0.01275 * math.exp(-2239.1 / t) / (fr_o + f2 / fr_o)
        + 0.1068 * math.exp(-3352.0 / t) / (fr_n + f2 / fr_n)))
    return float(alpha) if np.ndim(f_hz) == 0 else alpha


def decay_time_at(f_hz, decay_t, freq_decay=1.0):
    """주파수별 감쇠 시간(s). 표면 흡음은 전대역에서 같다고 보고 1kHz 대비 공기 흡수만 더한다."""
    da = np.maximum(iso9613_alpha_db_per_m(f_hz) - iso9613_alpha_db_per_m(1000.0), 0.0)
    rate_auto = 1.0 / decay_t + 343.0 * da / 60.0
    rate = (1.0 - freq_decay) / decay_t + freq_decay * rate_auto
    out = np.where(da > 0.0, 1.0 / rate, decay_t)  # 1kHz 이하는 decay_t와 정확히 같다
    return float(out) if np.ndim(f_hz) == 0 else out


def _finite(value):
    """JSON(allow_nan=False)용: 유한하지 않은 float는 None."""
    if isinstance(value, dict):
        return {k: _finite(v) for k, v in value.items()}
    if isinstance(value, float):
        return float(value) if math.isfinite(value) else None
    return value


def _t30(p_target, fs):
    """직접음(에너지 1)과 목표 밀도의 역적분 EDC에서 -5~-35dB 회귀 감쇠 시간. 구할 수 없으면 None."""
    e = np.concatenate([[1.0], np.asarray(p_target, float) / fs])
    c = np.cumsum(e[::-1])[::-1]
    if not (math.isfinite(c[0]) and c[0] > 0.0):
        return None
    edc = 10.0 * np.log10(np.maximum(c / c[0], 1e-30))
    index = np.nonzero((edc <= -5.0) & (edc >= -35.0))[0]
    if len(index) < 16:
        return None
    slope = float(np.polyfit(index / fs, edc[index], 1)[0])
    return -60.0 / slope if math.isfinite(slope) and slope < 0.0 else None


def estimate_room(cfg, trans=None, fs=48000):
    """설정(과 전이 풀이 결과)에서 잔향 이론량과 등가 공간 크기, 음원 거리를 추정한다.

    등가 공간(V)과 임계 거리(d_c)는 early_db, late_db에 의존하지 않는다.
    """
    rev_ratio = float((trans["pre50"] + trans["post50"]) if trans is not None
                      else (10.0 ** (cfg.early_db / 10.0) + 10.0 ** (cfg.late_db / 10.0)))
    drr_db = -10.0 * math.log10(max(rev_ratio, 1e-30))
    r_over_dc = math.sqrt(max(rev_ratio, 0.0))
    if r_over_dc < 0.55:
        dc_label = "근접 (직접음 강세)"
    elif r_over_dc <= 0.90:
        dc_label = "직접음 우세"
    else:
        dc_label = "임계 거리 부근·잔향 우세"

    rw = getattr(cfg, "room_width_m", 0.0)
    rd = getattr(cfg, "room_depth_m", 0.0)
    rh = getattr(cfg, "room_height_m", 0.0)
    room_explicit = rw > 0.0 and rd > 0.0 and rh > 0.0
    if room_explicit:
        width, depth, height = float(rw), float(rd), float(rh)
        volume = width * depth * height
        surface = 2.0 * (width * depth + width * height + depth * height)
        alpha_bar = 1.0 - math.exp(-24.0 * math.log(10.0) * volume / (343.0 * surface * cfg.decay_t))
        dc_m = 0.057 * math.sqrt(2.5 * volume / cfg.decay_t)
        distance = dc_m * r_over_dc
        ceil_diff = math.hypot(distance, 2.0 * max(height - 1.2, 0.3)) - distance
        side_diff = math.hypot(distance, min(width, depth)) - distance
        ceiling_itdg_ms = min(ceil_diff, side_diff) / 343.0 * 1000.0
        aspect_ratio = f"1:{depth / width:.2g}:{height / width:.2g}"
    else:
        # Lindau et al. 2012의 t_mp = 20 V/S + 12와 1:1:0.4 형상(V/S = W/9), Eyring(a0 = 0.30)의 기하 평균
        w_mix = 0.45 * (cfg.early_end_ms - 12.0)
        w_t = 55.9 * 0.30 * cfg.decay_t
        width = math.sqrt(w_mix * w_t)
        height = 0.4 * width
        volume = 0.4 * width ** 3
        dc_m = 0.057 * math.sqrt(2.5 * volume / cfg.decay_t)
        distance = dc_m * r_over_dc
        floor_path = 2.0 * max(height - 1.2, 0.1)  # 귀 높이 1.2m 가정
        depth = width
        alpha_bar = 1.0 - math.exp(-width / (55.9 * cfg.decay_t))
        ceiling_itdg_ms = (math.sqrt(distance ** 2 + floor_path ** 2) - distance) / 343.0 * 1000.0
        aspect_ratio = "1:1:0.4"
    return _finite({
        "width_m": width, "depth_m": depth, "height_m": height, "volume_m3": volume,
        "distance_m": distance, "dc_m": dc_m, "r_over_dc": r_over_dc, "dc_label": dc_label, "drr_db": drr_db,
        "t30_eff_s": None if trans is None else _t30(trans["P_target"], fs),
        "alpha_bar": alpha_bar,
        "ceiling_itdg_ms": ceiling_itdg_ms,
        "decay_by_hz": {str(f): float(decay_time_at(f, cfg.decay_t, cfg.freq_decay))
                        for f in (1000, 4000, 8000, 16000)},
        "q_assumed": 2.5, "aspect_ratio": aspect_ratio,
        "ir_duration_s": (128426 / fs) if cfg.decay_t > 1.5 else (96000 / fs),  # core.IRSpec의 fade_b / fs
        "room_explicit": room_explicit,
    })


def _round_half(x):
    """0.5ms 단위(이진 부동소수점에서 정확하다)."""
    return round(x * 2.0) / 2.0


def design_room(width_m, depth_m, height_m, distance_m, reverb_s, *, base_values=None,
                early_bounds=(-18.0, 6.0), late_bounds=(-20.0, 6.0)):
    """직육면체 공간, 음원 거리, 잔향 시간에서 ShapeConfig 값을 유도한다.

    반환: {"values", "achieved_distance_m", "saturated", "notes", "alpha_bar", "dc_m"}.
    """
    inputs = {"width_m": width_m, "depth_m": depth_m, "height_m": height_m, "distance_m": distance_m,
              "reverb_s": reverb_s}
    for name, value in inputs.items():
        lo, hi = ROOM_RANGES[name]
        if not (math.isfinite(value) and lo <= value <= hi):
            raise ValueError(f"{name}은(는) {lo} ~ {hi} 범위여야 합니다: {value}")
    W, D, H, r = float(width_m), float(depth_m), float(height_m), float(distance_m)
    if r > math.hypot(W, D):
        raise ValueError(f"distance_m은 바닥 대각선({math.hypot(W, D):.2f} m) 이하여야 합니다: {r}")

    decay_t = round(float(reverb_s), 2)
    V = W * D * H
    S = 2.0 * (W * D + W * H + D * H)
    alpha_bar = 1.0 - math.exp(-24.0 * math.log(10.0) * V / (343.0 * S * decay_t))
    d_c = 0.057 * math.sqrt(2.5 * V / decay_t)
    E_rev = (r / d_c) ** 2
    itdg_raw = ITDG_WALL_FACTOR * min(math.hypot(r, 2.0 * max(H - 1.2, 0.3)) - r,
                                      math.hypot(r, min(W, D)) - r) / 343.0 * 1000.0
    itdg_ms = _round_half(max(10.0, min(ITDG_MAX_MS, itdg_raw)))
    t_mp = 20.0 * (V / S) + 12.0
    early_end_ms = _round_half(max(max(30.0, itdg_ms + 20.0),
                                   min(min(EARLY_END_MAX_MS, itdg_ms + 55.0), MIX_TIME_FACTOR * t_mp)))
    w_er = early_end_ms - itdg_ms
    buildup_end_ms = _round_half(min(early_end_ms - 10.0, itdg_ms + BUILDUP_MAX_MS))
    plateau_ms = float(round(max(early_end_ms + 20.0,
                                 min(350.0, early_end_ms + 20.0 + 0.55 * max(early_end_ms - 25.0, 0.0)))))
    L_early = 343.0 * (itdg_ms + early_end_ms) / 2000.0
    da = iso9613_alpha_db_per_m(EQ_TOP_HZ) - iso9613_alpha_db_per_m(4000.0)
    air_max_db = round(max(-6.0, min(0.0, -da * L_early)), 1)
    tau_eff_ms = w_er - 0.5 * (buildup_end_ms - itdg_ms)
    early_peak_rel_db = round(max(-12.0, min(-6.0, 5.8 - 10.0 * math.log10(tau_eff_ms))), 1)
    tau_early = tau_eff_ms / 1000.0
    tau_late = (plateau_ms - early_end_ms) / 1000.0 + decay_t / (6.0 * math.log(10.0))
    f_density = (EARLY_LATE_DENSITY_K * tau_early) / (EARLY_LATE_DENSITY_K * tau_early + tau_late)
    f_decay = 1.0 - math.exp(-6.0 * math.log(10.0) * (early_end_ms / 1000.0) / decay_t)
    f_early = min(f_decay, f_density)

    e_lo, e_hi = early_bounds
    l_lo, l_hi = late_bounds
    early_db = 10.0 * math.log10(max(E_rev * f_early, 1e-30))
    late_db = 10.0 * math.log10(max(E_rev * (1.0 - f_early), 1e-30))
    early_clamped = max(e_lo, min(e_hi, early_db))
    late_clamped = max(l_lo, min(l_hi, late_db))
    if early_clamped != early_db:  # 잘린 쪽에서 남은 에너지를 다른 쪽에 싣는다
        rem = E_rev - 10.0 ** (early_clamped / 10.0)
        if rem > 0.0:
            late_db = 10.0 * math.log10(rem)
    elif late_clamped != late_db:
        rem = E_rev - 10.0 ** (late_clamped / 10.0)
        if rem > 0.0:
            early_db = 10.0 * math.log10(rem)
    early_db = round(max(e_lo, min(e_hi, early_db)), 1)
    late_db = round(max(l_lo, min(l_hi, late_db)), 1)
    achieved = d_c * math.sqrt(10.0 ** (early_db / 10.0) + 10.0 ** (late_db / 10.0))
    saturated = ((early_db <= e_lo and late_db <= l_lo) or (early_db >= e_hi and late_db >= l_hi)
                 or abs(achieved - r) > max(0.15, 0.08 * r))

    notes = []
    if saturated:
        notes.append(f"요청 거리 {r:.1f} m가 DSP 잔향 범위를 넘어 약 {achieved:.1f} m 수준으로 제한되었습니다")
    if r > 0.45 * math.hypot(W, D):
        notes.append("음원 거리가 공간 크기 대비 멉니다(벽면 인접 가정)")
    if alpha_bar < 0.03:
        notes.append(f"등가 흡음률이 매우 낮습니다(ᾱ={alpha_bar:.2f})")
    if alpha_bar > 0.85:
        notes.append(f"등가 흡음률이 매우 높습니다(ᾱ={alpha_bar:.2f})")
    if decay_t > 1.5:
        notes.append(f"긴 잔향(T={decay_t:.2f} s)을 담기 위해 IR 길이를 2.68 s로 자동 연장합니다")

    values = dict(base_values or {})
    values.update(early_db=early_db, late_db=late_db, decay_t=decay_t, itdg_ms=itdg_ms, early_end_ms=early_end_ms,
                  buildup_end_ms=buildup_end_ms, plateau_ms=plateau_ms, air_start_hz=4000.0, air_max_db=air_max_db,
                  early_peak_rel_db=early_peak_rel_db, room_width_m=W, room_depth_m=D, room_height_m=H)
    return {"values": values, "achieved_distance_m": achieved, "saturated": bool(saturated), "notes": notes,
            "alpha_bar": alpha_bar, "dc_m": d_c}


def format_room_summary(metrics):
    """프로필 카드와 CLI 요약에 쓰는 문구."""
    t30 = metrics["t30_eff_s"]
    return {
        "room_size": f"약 {round(metrics['width_m'])} × {round(metrics['depth_m'])} × "
                     f"{round(metrics['height_m'])} m",
        "distance": f"약 {metrics['distance_m']:.1f} m",
        "reverb_time": f"T {metrics['decay_by_hz']['1000']:.2f} s" if t30 is None else f"T30 {t30:.2f} s",
    }


def rigid_sphere_ild_150_400(az_deg, el_deg, r_m, a=0.0875, c=343.0):
    """Duda & Martens(1998) 강체 구 전달함수의 150~400Hz 동측 ILD(dB, 대역 에너지 비)."""
    cos_ipsi = math.cos(math.radians(el_deg)) * math.sin(math.radians(abs(az_deg)))
    if abs(cos_ipsi) < 0.05:
        return 0.0
    freqs = np.linspace(150.0, 400.0, 51)
    ka = 2.0 * np.pi * freqs * a / c
    kr = 2.0 * np.pi * freqs * r_m / c
    orders = 16

    def hankel2(x):
        """h_m^(2)(x), m = 0..orders-1. 상향 재귀의 j_m 오차는 |y_m|에 비해 무시할 수 있다."""
        j = [np.sin(x) / x, np.sin(x) / x ** 2 - np.cos(x) / x]
        y = [-np.cos(x) / x, -np.cos(x) / x ** 2 - np.sin(x) / x]
        for m in range(1, orders - 1):
            j.append((2 * m + 1) / x * j[m] - j[m - 1])
            y.append((2 * m + 1) / x * y[m] - y[m - 1])
        return np.array(j) - 1j * np.array(y)

    h_r, h_a = hankel2(kr), hankel2(ka)
    dh_a = np.empty_like(h_a)
    dh_a[0] = -h_a[1]
    for m in range(1, orders):
        dh_a[m] = h_a[m - 1] - (m + 1) / ka * h_a[m]

    def power(mu):
        p = [1.0, mu]
        for m in range(1, orders - 1):
            p.append(((2 * m + 1) * mu * p[m] - m * p[m - 1]) / (m + 1))
        weight = ((2 * np.arange(orders) + 1) * np.array(p))[:, None]
        series = np.sum(weight * h_r / dh_a, axis=0)
        return float(np.sum(np.abs(r_m / (2.0 * np.pi * freqs / c * a ** 2) * series) ** 2))

    return 10.0 * math.log10(power(cos_ipsi) / power(-cos_ipsi))
