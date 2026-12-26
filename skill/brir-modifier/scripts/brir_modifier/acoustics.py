"""공기 흡수, 등가 공간 추정, 강체 구 ILD. math와 numpy만 쓴다(core, scipy를 가져오지 않는다)."""
from __future__ import annotations

import math

import numpy as np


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

    # Lindau et al. 2012의 t_mp = 20 V/S + 12와 1:1:0.4 형상(V/S = W/9), Eyring(a0 = 0.30)의 기하 평균
    w_mix = 0.45 * (cfg.early_end_ms - 12.0)
    w_t = 55.9 * 0.30 * cfg.decay_t
    width = math.sqrt(w_mix * w_t)
    height = 0.4 * width
    volume = 0.4 * width ** 3
    dc_m = 0.057 * math.sqrt(2.5 * volume / cfg.decay_t)
    distance = dc_m * r_over_dc
    floor_path = 2.0 * max(height - 1.2, 0.1)  # 귀 높이 1.2m 가정
    return _finite({
        "width_m": width, "depth_m": width, "height_m": height, "volume_m3": volume,
        "distance_m": distance, "dc_m": dc_m, "r_over_dc": r_over_dc, "dc_label": dc_label, "drr_db": drr_db,
        "t30_eff_s": None if trans is None else _t30(trans["P_target"], fs),
        "alpha_bar": 1.0 - math.exp(-width / (55.9 * cfg.decay_t)),
        "ceiling_itdg_ms": (math.sqrt(distance ** 2 + floor_path ** 2) - distance) / 343.0 * 1000.0,
        "decay_by_hz": {str(f): float(decay_time_at(f, cfg.decay_t, cfg.freq_decay))
                        for f in (1000, 4000, 8000, 16000)},
        "q_assumed": 2.5, "aspect_ratio": "1:1:0.4",
    })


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
