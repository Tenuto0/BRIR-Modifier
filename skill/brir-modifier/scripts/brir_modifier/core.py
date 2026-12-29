"""9.1.4 BRIR 외부화·공간감 셰이핑 코어(순수 메모리 연산, 파일 입출력 없음).

시간은 채널별 직접음 도착 t0 기준이다. 결과는 시드와 설정만으로 결정되며 workers(스레드 수)와
무관하다. 스레드 작업은 공유 상태를 바꾸지 않고(같은 값을 만드는 캐시 제외) 메인 스레드가
채널·시드 순서로 결과를 합친다. 난수 키와 연산 순서를 바꾸면 결과가 달라진다.
"""
from __future__ import annotations

import functools
import math
import os
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy import fft as sfft
from scipy.ndimage import gaussian_filter1d, minimum_filter1d, uniform_filter1d
from scipy.optimize import minimize, root
from scipy.signal import butter, fftconvolve, lfilter, sosfilt, sosfreqz
from scipy.signal.windows import tukey

from . import acoustics, layouts
from .dsp import (FS, N, Pool, bp_sos, bp_zi, db, density_flatten, fast_sosfiltfilt, istft_circular,
                  itd_from_filtered, lin, ms, onset, stft_circular, warp_phase,
                  warp_plan)

# 확장 전의 허용 범위. 벗어난 설정만 ShapeConfig.is_extended다
LEGACY_CONFIG_RANGES = {"early_db": (-12.0, -2.0), "late_db": (-15.0, -2.0), "low_rel_db": (-12.0, -2.0),
                 "plateau_ms": (80.0, 350.0), "decay_t": (0.35, 1.5),
                 "itdg_ms": (18.0, 25.0), "early_end_ms": (45.0, 65.0),
                 "air_start_hz": (2000.0, 12000.0), "air_max_db": (-3.0, 0.0),
                 "early_peak_rel_db": (-12.0, -6.0), "freq_decay": (0.0, 1.0),
                 "side_comp": (0.0, 0.0), "front_comp": (0.0, 0.0)}
# 허용 범위 (ShapeConfig). buildup_end_ms는 조건부 범위라 __post_init__에서 검사
CONFIG_RANGES = {"early_db": (-18.0, 6.0), "late_db": (-20.0, 6.0), "low_rel_db": (-12.0, -2.0),
                 "plateau_ms": (50.0, 350.0), "decay_t": (0.25, 2.5),
                 "itdg_ms": (10.0, 35.0), "early_end_ms": (30.0, 90.0),
                 "air_start_hz": (2000.0, 12000.0), "air_max_db": (-6.0, 0.0),
                 "early_peak_rel_db": (-12.0, -6.0), "freq_decay": (0.0, 1.0),
                 "side_comp": (0.0, 1.0), "front_comp": (0.0, 1.0)}


# ShapeConfig 중 소리를 정하는 필드. 시드와 workers 같은 계산 설정은 넣지 않는다
SHAPE_KEYS = ("early_db", "late_db", "low_rel_db", "plateau_ms", "decay_t", "itdg_ms", "early_end_ms",
              "buildup_end_ms", "air_start_hz", "air_max_db", "early_peak_rel_db", "freq_decay", "low_ild",
              "side_comp", "front_comp")
# 명시 공간 치수(m). 셋 다 0이면 설정에서 추정한다
ROOM_KEYS = ("room_width_m", "room_depth_m", "room_height_m")


def recommended_workers() -> int:
    """CLI와 GUI가 workers를 지정받지 않았을 때 쓰는 값. ShapeConfig의 기본값(1)과는 별개다."""
    return max(1, min(8, (os.cpu_count() or 1) // 2))


@dataclass(frozen=True)
class EarlyWindow:
    """초기반사 창(t0 기준 ms). a=itdg_ms, b=early_end_ms, build_end=buildup_end_ms(0이면 미사용)."""

    a: float
    b: float
    build_end: float

    @property
    def mask_end(self) -> float:
        return self.b + 10.0

    @property
    def full_end(self) -> float:
        return self.b + 11.5

    @property
    def trans_a(self) -> float:
        return self.b - 10.0

    @property
    def trans_b(self) -> float:
        return self.b + 8.0

    @property
    def fin_a(self) -> float:
        return self.b - 8.0

    @property
    def fin_b(self) -> float:
        return self.b + 8.0

    @property
    def late_eval_a(self) -> float:
        return self.b + 10.0

    @property
    def plat_65(self) -> float:
        return self.b + 15.0

    @property
    def level_a(self) -> float:
        return self.a + 3.0

    @property
    def level_b(self) -> float:
        return self.b + 5.0

    @property
    def xcorr_lo(self) -> float:
        return self.a - 8.0

    @property
    def xcorr_hi(self) -> float:
        return self.a - 2.0

    @property
    def transition_eval_a(self) -> float:
        return self.b - 10.0

    @property
    def transition_eval_b(self) -> float:
        return self.b + 15.0

    @property
    def effective_width_ms(self) -> float:
        return self.b - self.a - (0.5 * (self.build_end - self.a) if self.build_end > 0.0 else 0.0)


@dataclass(frozen=True)
class ShapeConfig:
    """셰이핑 설정."""

    early_db: float = -4.5
    late_db: float = -5.5
    low_rel_db: float = -12.0
    plateau_ms: float = 100.0
    decay_t: float = 1.0
    itdg_ms: float = 22.0
    base_seed: int = 20261220
    seed_pool: int = 12  # 후기 시드의 상한. 필요할 때만 더 평가한다
    early_ap_seed_pool: int = 12
    early_control_count: int = 200
    workers: int = 1  # 2 이상이면 스레드로 병렬 실행한다. 결과는 같다
    early_end_ms: float = 60.0
    buildup_end_ms: float = 50.0
    air_start_hz: float = 4000.0
    air_max_db: float = -3.0
    early_peak_rel_db: float = -8.0
    freq_decay: float = 1.0  # 공기 흡수 기반 고역 감쇠(0=전대역 동일)
    room_width_m: float = 0.0
    room_depth_m: float = 0.0
    room_height_m: float = 0.0
    low_ild: bool = False  # 150~400Hz 직접음 저역 ILD 보정(기본 끔)
    side_comp: float = 0.0  # 측면/후방 채널의 가까운 귀 DRR 보정(0=끔)
    front_comp: float = 0.0  # 전면 채널의 가까운 귀 DRR 보정(0=끔)

    def __post_init__(self):
        if not isinstance(self.low_ild, bool):
            raise TypeError(f"low_ild는 불리언이어야 합니다: {self.low_ild!r}")
        for key, (lo, hi) in CONFIG_RANGES.items():
            if not lo <= getattr(self, key) <= hi:
                raise ValueError(f"{key}는 {lo} ~ {hi} 범위여야 합니다: {getattr(self, key)}")
        if not 20.0 <= self.early_end_ms - self.itdg_ms <= 55.0:
            raise ValueError(f"early_end_ms - itdg_ms는 20 ~ 55 ms여야 합니다: {self.early_end_ms - self.itdg_ms}")
        room = [getattr(self, key) for key in ROOM_KEYS]
        if not all(v == 0.0 for v in room):
            for key, value in zip(ROOM_KEYS, room):
                lo, hi = acoustics.ROOM_RANGES[key.removeprefix("room_")]
                if not lo <= value <= hi:
                    raise ValueError(f"{key}는 셋 다 0이거나 {lo} ~ {hi} 범위여야 합니다: {value}")
        if not (self.buildup_end_ms == 0.0
                or self.itdg_ms + 10.0 <= self.buildup_end_ms <= self.early_end_ms - 10.0):
            raise ValueError(f"buildup_end_ms는 0 또는 {self.itdg_ms + 10.0} ~ {self.early_end_ms - 10.0} 범위여야 "
                             f"합니다: {self.buildup_end_ms}")
        if not self.plateau_ms >= self.early_end_ms + 20.0:
            raise ValueError(f"plateau_ms는 early_end_ms + 20 이상이어야 합니다: {self.plateau_ms}")
        for key in ("workers", "seed_pool", "early_ap_seed_pool", "early_control_count"):
            if getattr(self, key) < 1:
                raise ValueError(f"{key}는 1 이상이어야 합니다: {getattr(self, key)}")

    @property
    def window(self) -> EarlyWindow:
        return EarlyWindow(self.itdg_ms, self.early_end_ms, self.buildup_end_ms)

    @property
    def is_default_profile(self) -> bool:
        """음향 설정이 현재 기본값과 같은지."""
        default = ShapeConfig()
        return all(getattr(self, k) == getattr(default, k) for k in SHAPE_KEYS + ROOM_KEYS)

    @property
    def is_extended(self) -> bool:
        """확장 전에는 만들 수 없던 설정인지. 참일 때만 처리와 검증의 확장 규칙을 쓴다."""
        if any(getattr(self, k) > 0.0 for k in ROOM_KEYS):
            return True
        for key, (lo, hi) in LEGACY_CONFIG_RANGES.items():
            if not lo <= getattr(self, key) <= hi:
                return True
        return not (25.0 <= self.early_end_ms - self.itdg_ms <= 40.0)


@dataclass
class CoreResult:
    """run_core의 결과. rendered는 채널별 렌더 결과 dict다(early_final, noap_final은 앞부분만 담는다)."""

    out_f64: np.ndarray
    out_f32: np.ndarray
    t0s: dict
    late_seeds: dict
    early_ap_seeds: dict
    early_flatten_steps: dict
    seed_info: dict
    seed_research: dict
    e1_seed_fix_log: list
    early_seed_selection: list
    mid_ild_log: list
    eq_info: dict
    target: list
    hrtf_weights: dict
    synthesis_info: dict
    dry: dict
    dry_raw: dict
    dry_low: dict
    low_gains: dict
    mid_gains: dict
    low_ild_info: dict
    lp_tail_info: dict
    mid_target: dict
    proj_info: dict
    trans: dict
    tg: dict
    rendered: dict
    config: object = None
    plan: object = None
    x_core: np.ndarray = None
    D: dict = None
    dref: dict = None
    early_modes: dict = None
    target_mode: str = "ground"
    low_repr_used: float = 1.7
    low_repr_mode: str = "default"
    low_repr_estimate: float = None
    lfe_info: dict = None
    order_clamped: list = None
    peak_limit: float = -13.5
    input_stats: dict = None  # 처리 중에 구한 입력(x)만의 통계. verify가 다시 계산하지 않는다
    oct_rho: dict = None  # 옥타브별 이론 밀도 보정(freq_decay=0이면 None)
    room_metrics: dict = None
    n_out: int = N
    fade_a: int = 91200
    fade_b: int = 96000
    drr_delta_db: float = 0.0  # 입력 DRR - 목표 DRR의 근사(dB). 양수면 잔향 증가(DRR 감소), 음수면 그 반대
    channel_k_db: dict | None = None  # 채널별 가까운 귀 에너지 쏠림(dB, 좌우 쌍은 평균)
    channel_delta_db: dict | None = None  # 채널별 반사 목표 상승(dB)
    channel_scale: dict | None = None  # 채널별 출력 배율(총 음량 보존)


# ---------------------------------------------------------------- 상수
FADE_A, FADE_B = 91200, 96000
ORDER = list(layouts.STANDARD_ORDER)

# 초기 반사
GATE_FADE_MS = 1.5
EARLY_FLATTENS = [0.30, 0.55, 0.75, 0.90, 1.00]
EARLY_AP_EXPAND_MAX = 48  # 올패스 시드 지연 확장의 상한


def _ap_seed_limit(pool_size: int) -> int:
    return max(pool_size, min(4 * pool_size, EARLY_AP_EXPAND_MAX))
T0_REF = 1150
E1_ITERS, E1_RIPPLE_GOAL, E1_MIN_GAIN = 6, 3.0, 0.03
E1_BAND, E1_MAX_DB = (200.0, 4000.0), 4.0
E1_RIPPLE_PASS = 3.1
E1_ILD_MAX_DB, E1_IC_MAX = 0.5, 0.05
TRANSITION_TRIGGER_DB, TRANSITION_GOAL_DB = 0.90, 0.85  # 검증 한계(1.0dB) 안쪽의 여유
TRANSITION_MAX_DB = 1.0  # 전이 구간 합성 성분에 거는 공통 이득의 한계
E1_CONTROL_CHUNKS = (4, 8, 16, 32, 64, 76)  # 자기상관 대조군 지연 평가 단위(점진 확대)
NOISE_CACHE_K = 8     # 이 번호 아래의 대조군 잡음 스펙트럼만 캐시한다
AP_DELAYS = [5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53]
AP_LEN = 1024  # 올패스 임펄스 응답 길이. 짧으면 꼬리가 잘려 LTI ILD가 남는다

# 직접음
ILD_MAX_DB = 1.0
MID_ILD_MARGIN_DB, MID_CONTRA_MAX_DB, MID_ILD_RED_MAX_DB = 0.45, 2.0, 2.0
MID_CAP_SAFETY = 0.01  # FIR 맞춤 잔차가 상한을 넘지 않게 상한보다 약간 안쪽을 목표로 한다
MID_DEADBAND_DB = 0.05  # 이보다 작은 추가 보정은 다시 렌더하지 않는다
LP_T_LIMIT, LP_T_DONE, LP_20_100_LIMIT, LP_SLOPE_MAX = 0.75, 0.80, 0.28, 200.0

# EQ와 시드
EQ_EARLY_MAX, EQ_LATE_MAX, EARLY_CAP_DB = 4.0, 1.0, 2.0
EQ_SOLVE_ITERS = 4  # 근사 스펙트럼으로 EQ를 미리 수렴시키는 해석적 반복 수
LIMIT_SLACK = 1.005  # 리미터 목표(peak - 0.1dB)를 0.02dB까지 넘으면 반복을 멈춘다
ABORT_LIM_DB = 1.55  # 다음 flatten 단계가 남아 있으면 리미터 감쇠가 이보다 큰 후보는 더 맞추지 않는다
EQ_STOP_DB = 0.25  # EQ 변화가 이보다 작으면 다시 렌더하지 않는다
EQ_SAFE_MAIN_DB = 1.05  # 실측 안전망: 250Hz~8kHz 편차 한계(검증 ±1.5dB보다 안쪽)
EQ_SAFE_LOW_DB = (-0.1, 2.1)  # 실측 안전망: 63~200Hz 편차 범위(검증 -0.5~+2.5dB보다 안쪽)
EQ_LATE_KEEP_DB = 0.08  # 후기 EQ 변화가 이보다 작으면 유지해 LateBasis를 다시 만들지 않는다
PHANTOM_IC_GOAL = 0.13
MAX_EXTRA_PROJECTIONS = 6  # 위반 재시도, FL/FR 추가, 평균 조건 교체가 함께 쓰는 예산
MEAN_CHECK_RATIO = 0.8  # 채널 평균 조건은 검증 허용치의 80%를 목표로 한다
RESEARCH_SEEDS = 3  # 재탐색 1회에서 채널당 시험하는 시드 수
LOW_REPR = 1.7      # 시드 평가용 g_lo / g_l
COMP_MAX_DB = 3.0   # 가까운 귀 보정으로 반사를 올리는 상한

# 후기 투영
STAT_N = 98304  # 원형 정상 상태 신호의 주기(= 3 * 2^15). N보다 342샘플 짧아 주기 연장한다
STFT_WINDOWS = (4096, 16384)
BRENT_MAX = 2048  # 위상 워핑 계수를 풀 때 대역당 표본 수 상한
CHECK_NFFT = 1 << 15  # 투영 반복의 IC/리플 판정 FFT(구간 앞 0.68초)
_NFFT_IR = 1 << 17  # 분석 FFT(NFFT_AN). 두 IR 길이가 함께 쓴다


@dataclass(frozen=True)
class IRSpec:
    """출력 IR 길이와 그에 딸린 값."""

    name: str
    n_out: int
    fade_a: int
    fade_b: int
    stat_n: int       # 원형 정상 상태 신호의 주기
    nfft_an: int
    direct_nfft: int  # 직접음 영위상 필터의 FFT


STANDARD_IR = IRSpec("standard", N, FADE_A, FADE_B, STAT_N, _NFFT_IR, sfft.next_fast_len(N + 16384, True))
LONG_IR = IRSpec("long", 131072, 123626, 128426, 131072, _NFFT_IR, sfft.next_fast_len(131072 + 16384, True))


def ir_spec(cfg):
    return LONG_IR if cfg.decay_t > 1.5 else STANDARD_IR

# 옥타브 대역
OCT_F = [125, 250, 500, 1000, 2000, 4000, 8000, 16000]

# 플래토/테이퍼 판정
PLAT_OCT_F = [250, 500, 1000, 2000, 4000, 8000, 16000]
SEG_CH_TOL = {250: 2.5, 500: 2.0, 1000: 1.5, 2000: 1.5, 4000: 1.5, 8000: 1.5, 16000: 1.5}
SEG_MEAN_TOL = {250: 0.8, 500: 0.6, 1000: 0.5, 2000: 0.5, 4000: 0.5, 8000: 0.5, 16000: 0.5}
TAPER_MEAN_TOL = {250: 1.5, 500: 1.0, 1000: 1.0, 2000: 1.0, 4000: 1.0, 8000: 1.0, 16000: 1.0}
LO_CENTERS = 157.5 + 15.0 * np.arange(23)


def to32(a):
    """float32 파일에 저장했을 때의 값."""
    return a.astype(np.float32).astype(np.float64)


# ---------------------------------------------------------------- 필터
_BANDS = {
    "mid": (500, 2000), "peak": (500, 4000), "low": (120, 250),
    "k4": (4000 / np.sqrt(2), 4000 * np.sqrt(2)),
    "ic": (250, 8000), "ild": (150, 400), "hi": (500, 8000),
    "xc": (150, 700), "itd_mid": (500, 1500),
}
_OCT_BANDS = {f: (f / np.sqrt(2), min(f * np.sqrt(2), FS * 0.48)) for f in OCT_F}
SOS = {k: bp_sos(*v) for k, v in _BANDS.items()}
OCT_SOS = {f: bp_sos(*v) for f, v in _OCT_BANDS.items()}
_BP_ZI = {k: bp_zi(*v) for k, v in _BANDS.items()}
_OCT_ZI = {f: bp_zi(*v) for f, v in _OCT_BANDS.items()}


def bp(x, key):
    return fast_sosfiltfilt(SOS[key], x, _BP_ZI[key])


def energy(filtered, a, b):
    """양귀 에너지 평균."""
    return float(np.sum(filtered[a:b] ** 2) / filtered.shape[1])


@functools.lru_cache(maxsize=None)
def _hp_sos(fc):
    sos = butter(2, fc, "high", fs=FS, output="sos")
    return np.vstack([sos, sos])  # LR4


def hp_causal(x, fc):
    return sosfilt(_hp_sos(fc), x, axis=0)


def ramp(f, a, b, log=False):
    """a 아래 0, b 위 1인 raised-cosine."""
    if log:
        u = np.log(np.maximum(f, 1e-9) / a) / np.log(b / a)
    else:
        u = (f - a) / (b - a)
    return 0.5 - 0.5 * np.cos(np.pi * np.clip(u, 0, 1))


def rel_ms(t0, n=N):
    return (np.arange(n) - t0) * 1000 / FS


def gate_from(t0, win, n=N):
    """t0+win.a 전은 정확히 0인 합성 성분 게이트."""
    return ramp(rel_ms(t0, n), win.a, win.a + GATE_FADE_MS)[:, None]


def gate_cosine(t0, start_ms, stop_ms, n=N):
    """start_ms까지 1, stop_ms부터 0."""
    return (1.0 - ramp(rel_ms(t0, n), start_ms, stop_ms))[:, None]


def fin_of(t0, win, n=N):
    """후기 성분의 페이드인(기본 창에서 42~58ms)."""
    return np.sin(np.pi / 2.0 * np.clip((rel_ms(t0, n) - win.fin_a) / (win.fin_b - win.fin_a), 0.0, 1.0))[:, None]


def envelope_db_for(t, cfg, decay_t=None):
    """t0 기준 초. plateau_ms까지 평탄(±20ms C2 전이), 이후 T=decay_t(생략 시 cfg.decay_t)의 일정 지수 감쇠."""
    plateau = cfg.plateau_ms / 1000.0
    w = 0.040  # plateau_ms >= early_end_ms + 20이므로 전이 시작이 초기 끝보다 앞서지 않는다
    u = np.clip((t - (plateau - 0.5 * w)) / w, 0.0, 1.0)
    hinge = w * (0.5 * u - np.sin(np.pi * u) / (2.0 * np.pi)) + np.maximum(t - (plateau + 0.5 * w), 0.0)
    return -(60.0 / (cfg.decay_t if decay_t is None else decay_t)) * hinge


@functools.lru_cache(maxsize=64)
def late_mask(t0, cfg):
    """후기 성분에 맨 마지막에 곱하는 진폭 포락선 * 페이드인. 캐시된 배열이므로 고치지 말 것."""
    n_out = ir_spec(cfg).n_out
    env = np.zeros(n_out)
    env[t0:] = 10.0 ** (np.maximum(envelope_db_for(np.arange(n_out - t0) / FS, cfg), -300.0) / 20.0)
    return env[:, None] * fin_of(t0, cfg.window, n_out)


@functools.lru_cache(maxsize=4)
def out_fade(spec=STANDARD_IR):
    """출력 끝 페이드. 캐시된 배열이므로 고치지 말 것."""
    g = np.ones(spec.n_out)
    n = spec.fade_b - spec.fade_a
    g[spec.fade_a:spec.fade_b] = 0.5 + 0.5 * np.cos(np.pi * np.arange(n) / n)
    g[spec.fade_b:] = 0
    return g[:, None]


FADE = out_fade()


# ---------------------------------------------------------------- 분석
def centers(k0, k1):
    return 1000 * 2 ** (np.arange(k0, k1 + 1) / 3)


AN_C = centers(-7, 12)     # 약 200Hz~16kHz
EQ_C = centers(-12, 11)    # 약 63Hz~12.5kHz
PROJ_C = centers(-9, 12)   # 125Hz~16kHz, 22개
EQ_MID = (EQ_C > 490) & (EQ_C < 2050)
NFFT_AN = _NFFT_IR
IC_HI = (AN_C >= 490) & (AN_C <= 8100)
IC_LO = (AN_C >= 245) & (AN_C < 490)
PROJ_IC_SEL = (PROJ_C >= 245) & (PROJ_C <= 8100)


@functools.lru_cache(maxsize=64)
def _band_bins(centers_key, nfft):
    f = np.fft.rfftfreq(nfft, 1 / FS)
    cs = np.frombuffer(centers_key)
    lo = np.searchsorted(f, cs / 2 ** (1 / 6))
    hi = np.searchsorted(f, cs * 2 ** (1 / 6))
    return lo, hi, int(lo.min()), int(hi.max())


def band_stats(seg, cs=AN_C, nfft=NFFT_AN):
    """(n, 2) 구간의 1/3옥타브 PL, PR, 교차(실수부)."""
    return _band_stats_spec(sfft.rfft(seg.astype(np.float32, copy=False), nfft, axis=0), cs, nfft)


def _band_stats_spec(S, cs, nfft):
    """band_stats의 본체. S = rfft(seg, nfft, axis=0)."""
    lo, hi, i0, i1 = _band_bins(cs.tobytes(), nfft)
    sub = S[i0:i1]
    lr, li, rr, ri = sub[:, 0].real, sub[:, 0].imag, sub[:, 1].real, sub[:, 1].imag
    total = np.empty((3, len(sub) + 1))
    total[:, 0] = 0
    total[0, 1:] = lr * lr + li * li
    total[1, 1:] = rr * rr + ri * ri
    total[2, 1:] = lr * rr + li * ri
    np.cumsum(total[:, 1:], axis=1, out=total[:, 1:])
    pl, pr, x = total[:, hi - i0] - total[:, lo - i0]
    return pl, pr, x


def spectrum(seg):
    pl, pr, _ = band_stats(seg, EQ_C)
    return (pl + pr) / 2 + 1e-30


def _spectrum_of(S):
    """spectrum(seg)를 이미 구한 rfft(seg, NFFT_AN)에서 계산한다."""
    pl, pr, _ = _band_stats_spec(S, EQ_C, NFFT_AN)
    return (pl + pr) / 2 + 1e-30


def mid_rel(p):
    """500Hz~2kHz dB 평균을 0으로 한 스펙트럼(dB)."""
    d = 10 * np.log10(p)
    return d - d[EQ_MID].mean()


def segment(y, a, b, fade=ms(5)):
    s = y[a:b].copy()
    w = 0.5 - 0.5 * np.cos(np.pi * np.arange(fade) / fade)
    s[:fade] *= w[:, None]
    s[-fade:] *= w[::-1][:, None]
    return s


def ic_of(stats):
    pl, pr, x = stats
    return x / np.sqrt(pl * pr + 1e-30)


def broad_ic(seg):
    return float(np.sum(seg[:, 0] * seg[:, 1]) / np.sqrt(np.sum(seg[:, 0] ** 2) * np.sum(seg[:, 1] ** 2) + 1e-30))


def late_ic(sig, t0):
    """100~900ms IC, 4kHz 이상은 100~600ms."""
    long = ic_of(band_stats(segment(sig, t0 + ms(100), t0 + ms(900))))
    short = ic_of(band_stats(segment(sig, t0 + ms(100), t0 + ms(600))))
    return np.where(AN_C >= 3999, short, long)


def fine_grid(lo, hi):
    k0 = int(np.ceil(24 * np.log2(lo / 1000) - 1e-9))
    k1 = int(np.floor(24 * np.log2(hi / 1000) + 1e-9))
    return 1000 * 2 ** (np.arange(k0, k1 + 1) / 24)


def fine_db(x, fc, nfft):
    """(n, ch) 신호의 1/24옥타브 대역 평균 전력(dB). 반환 (대역, ch)."""
    return _fine_db_power(np.abs(sfft.rfft(x, nfft, axis=0)) ** 2, fc, nfft)


def _fine_db_power(P, fc, nfft):
    """fine_db의 본체. P = |rfft(x, nfft, axis=0)|^2."""
    df = FS / nfft
    lo = np.ceil(fc * 2 ** (-1 / 48) / df).astype(int)
    hi = np.maximum(np.ceil(fc * 2 ** (1 / 48) / df).astype(int), lo + 1)
    return _band_mean_db(P, lo, hi)


def _band_mean_db(P, lo, hi):
    """전력 (빈, ch)의 [lo, hi) 빈 평균(dB). 반환 (대역, ch)."""
    cs = np.vstack([np.zeros((1, P.shape[1])), np.cumsum(P[:int(hi.max())], axis=0, dtype=np.float64)])
    return 10 * np.log10(np.maximum((cs[hi] - cs[lo]) / (hi - lo)[:, None], 0) + 1e-30)


def _smooth(d, width):
    """(대역, ch)의 width점(홀수) 이동평균(edge 패딩)."""
    p = np.pad(d, ((width // 2, width // 2), (0, 0)), mode="edge")
    return np.mean([p[i:i + len(d)] for i in range(width)], axis=0)


def _ripple_of(d):
    """1/24옥타브 리플 표준편차(dB), 양귀 평균."""
    return float(np.mean(np.std(d - _smooth(d, 9), axis=0)))


def edc_time(e, a_ms=180, b_ms=500):
    """t0부터의 에너지 열에서 a~b ms 회귀 감쇠 시간."""
    c = np.cumsum(e[::-1])[::-1]
    edc = 10 * np.log10(c / (c[0] + 1e-30) + 1e-30)
    idx = np.arange(ms(a_ms), ms(b_ms))
    slope = np.polyfit(idx / FS, edc[idx], 1)[0]
    return float(-60 / slope) if slope < 0 else float("nan")


def octave_energy(y, t0, f):
    return np.sum(fast_sosfiltfilt(OCT_SOS[f], y, _OCT_ZI[f])[t0:] ** 2, axis=1)


def peak_20_50(y, t0, dref, win):
    """초기 창의 1ms 정점(dB). 필터는 창 앞뒤 35ms만 거른다(극점 감쇠 30ms에서 약 1e-12)."""
    lo, hi = max(0, t0 + ms(win.a) - ms(35)), min(len(y), t0 + ms(win.b) + ms(35))
    e = uniform_filter1d(bp(y[lo:hi], "peak") ** 2, ms(1), axis=0, mode="constant") * ms(1) / dref
    return db(e[t0 + ms(win.a) - lo:t0 + ms(win.b) - lo].max())


def density20(y, filtered=None):
    m = bp(y, "mid") if filtered is None else filtered
    return np.maximum(uniform_filter1d(np.mean(m ** 2, axis=1), ms(20), mode="constant"), 0.0)


def smooth_dev(e, t0, theory, win):
    """late_eval_a(기본 60)~400ms 20ms 평활 밀도와 같은 평활의 이론 곡선 차(dB, 평균 레벨 맞춤)."""
    got = e[t0 + ms(win.late_eval_a):t0 + ms(400)]
    th = _smoothed_theory(theory[:ms(450)])[ms(win.late_eval_a):ms(400)]
    d = 10 * np.log10(got + 1e-30) - 10 * np.log10(th + 1e-30) - db(np.mean(got) / np.mean(th))
    return float(np.max(np.abs(d)))


def _smoothed_theory(theory):
    return uniform_filter1d(theory, ms(20), mode="constant")


def tukey_win(n, alpha=0.25):
    return tukey(n, alpha)


def _fixed_band_power(P, centers_hz, half_bw, nfft):
    """고정 폭 대역 평균 전력(dB). P = |rfft(x, nfft, axis=0)|^2. 반환 (대역, ch)."""
    df = FS / nfft
    lo = np.ceil((centers_hz - half_bw) / df).astype(int)
    hi = np.maximum(np.ceil((centers_hz + half_bw) / df).astype(int), lo + 1)
    return _band_mean_db(P, lo, hi)


def _ear_power(seg, nfft):
    """(n, 2) 신호의 float32 |rfft|^2 (빈, 2)."""
    S = sfft.rfft(seg.astype(np.float32, copy=False), nfft, axis=0)
    return S.real * S.real + S.imag * S.imag


def ripple_lo_ears(seg_win, nfft=1 << 16, P=None):
    P = _ear_power(seg_win, nfft) if P is None else P
    d = _fixed_band_power(P, LO_CENTERS, 7.5, nfft)
    return np.std(d - _smooth(d, 5), axis=0)


def ripple_hi_ears(seg_win, nfft=1 << 16, P=None):
    P = _ear_power(seg_win, nfft) if P is None else P
    d = _fine_db_power(P, fine_grid(500, 8000), nfft)
    return np.std(d - _smooth(d, 9), axis=0)


PLAT_WIN_B = ms(400)
PLAT_SPAN_MS = 620  # 플래토 평가는 550ms까지만 읽는다. 그 뒤 70ms는 필터 여유


@functools.lru_cache(maxsize=None)
def _plat_window(win):
    """(플래토 평가 시작 샘플, Tukey 창)."""
    start = ms(win.late_eval_a)
    return start, tukey_win(PLAT_WIN_B - start, 0.25)


@functools.lru_cache(maxsize=8)
def _octave_gains(nfft):
    """PLAT_OCT_F별 영위상(sosfiltfilt) 크기 응답 |H_oct|^2 (옥타브, 빈, 1)."""
    f = np.fft.rfftfreq(nfft, 1 / FS)
    return np.stack([np.abs(sosfreqz(OCT_SOS[c], worN=f, fs=FS)[1]) ** 2 for c in PLAT_OCT_F]).astype(np.float32)[:, :, None]


def _plateau_energies(sig, t0, early, fast):
    """옥타브별 (e_65_200, e_200_350, e_350_550).

    fast면 rfft 한 번과 옥타브 일괄 역변환으로 거른다. sosfiltfilt와는 신호 끝의 확장 방식만 다르다.
    """
    edges = ((early, ms(200)), (ms(200), ms(350)), (ms(350), ms(550)))
    if fast:
        nfft = sfft.next_fast_len(len(sig) + ms(50), True)  # 순환 겹침을 피하는 여유
        S = sfft.rfft(sig.astype(np.float32, copy=False), nfft, axis=0)
        y = sfft.irfft(S[None] * _octave_gains(nfft), nfft, axis=1)[:, t0:t0 + edges[-1][1]]
        power = np.sum(y * y, axis=2)
        parts = [np.sum(power[:, a:b], axis=1, dtype=np.float64) for a, b in edges]
        return {f: tuple(float(p[i]) for p in parts) for i, f in enumerate(PLAT_OCT_F)}
    out = {}
    for f in PLAT_OCT_F:
        e = octave_energy(sig, t0, f)
        out[f] = tuple(float(np.sum(e[a:b])) for a, b in edges)
    return out


def plateau_eval(sig, t0, theory, win, mid=None, fast_oct=False, oct_rho=None):
    """시드 점수, 재탐색, 검증이 함께 쓰는 평가. sig: (n, 2), theory: t0부터의 밀도 이론 곡선.

    sig는 t0+PLAT_SPAN_MS까지만 쓴다. mid는 sig를 이미 500Hz~2kHz로 거른 배열(선택)이다.
    반환의 dens는 mid 밴드의 20ms 평활 밀도(t0+PLAT_SPAN_MS까지)다.
    oct_rho가 있으면 옥타브별 이론 곡선에 그 비율을 곱한다.
    """
    sig = sig[:t0 + ms(PLAT_SPAN_MS)]
    start, taper = _plat_window(win)
    early = ms(win.plat_65)
    seg = sig[t0 + start:t0 + PLAT_WIN_B] * taper[:, None]
    P = _ear_power(seg, 1 << 16)
    r_hi, r_lo = ripple_hi_ears(seg, P=P), ripple_lo_ears(seg, P=P)
    energies = _plateau_energies(sig, t0, early, fast_oct)

    seg_lin, taper_lin, seg_dev, taper_dev = {}, {}, {}, {}
    th_seg_db, th_taper_db = {}, {}
    for f in PLAT_OCT_F:
        e_65_200, e_200_350, e_350_550 = energies[f]
        e_65_350 = e_65_200 + e_200_350
        s_lin = e_200_350 / max(e_65_200, 1e-30)
        t_lin = e_350_550 / max(e_65_350, 1e-30)
        th = theory if oct_rho is None else theory[:len(oct_rho[f])] * oct_rho[f]
        th_s_lin = float(np.sum(th[ms(200):ms(350)]) / max(np.sum(th[early:ms(200)]), 1e-30))
        th_t_lin = float(np.sum(th[ms(350):ms(550)]) / max(np.sum(th[early:ms(350)]), 1e-30))
        seg_lin[f], taper_lin[f] = s_lin, t_lin
        th_seg_db[f], th_taper_db[f] = db(th_s_lin), db(th_t_lin)
        seg_dev[f] = db(s_lin) - db(th_s_lin)
        taper_dev[f] = db(t_lin) - db(th_t_lin)

    filtered = bp(sig, "mid") if mid is None else mid[:len(sig)]
    mid_power = np.mean(filtered ** 2, axis=1)
    m_t = mid_power[t0:]
    rel_500_lin = float(np.mean(m_t[ms(495):ms(505)]) / max(np.mean(m_t[early:ms(350)]), 1e-30))
    th_500_lin = float(np.mean(theory[ms(495):ms(505)]) / max(np.mean(theory[early:ms(350)]), 1e-30))
    dens = np.maximum(uniform_filter1d(mid_power, ms(20), mode="constant"), 0.0)
    return {
        "ripple_hi_ears": r_hi, "ripple_hi_mean": float(np.mean(r_hi)), "ripple_hi_max": float(np.max(r_hi)),
        "ripple_lo_mean": float(np.mean(r_lo)),
        "seg_ratio_lin": seg_lin, "taper_ratio_lin": taper_lin,
        "seg_dev_db": seg_dev, "taper_dev_db": taper_dev,
        "th_seg_db": th_seg_db, "th_taper_db": th_taper_db,
        "smooth_60_400_db": smooth_dev(dens, t0, theory, win),
        "rel_500_lin": rel_500_lin, "th_500_lin": th_500_lin, "dens": dens,
    }


def metrics(y, t0, win, mid=None, fade_b=FADE_B):
    """고정 창 지표와 모델 창(win) 지표(e_early, e_late, direct_over_e_early, 저역 비).

    mid는 y를 이미 500Hz~2kHz로 거른 배열(선택)이다.
    """
    m = bp(y, "mid") if mid is None else mid
    k = bp(y[:fade_b + ms(10)], "k4")  # fade_b 뒤는 0이다
    lo = bp(y, "low")
    n = len(y)  # 처리 출력의 길이(IRSpec.n_out)
    d = energy(m, 0, t0 + ms(5))
    seg = lambda a, b: energy(m, a, b)
    low_ratio = db(energy(lo, t0 + ms(win.b), n) / energy(lo, 0, t0 + ms(min(15.0, win.a))))
    late_ratio = db(seg(t0 + ms(win.b), n) / d)
    return {
        "e_early_db": db(seg(t0 + ms(win.a), t0 + ms(win.b)) / d),
        "e_late_db": late_ratio,
        "direct_over_e_early_db": db(d / seg(t0 + ms(5), t0 + ms(win.b))),
        "e_late_160_db": db(seg(t0 + ms(win.b), t0 + ms(160)) / d),
        "drr_db": db(d / seg(t0 + ms(5), n)),
        "c50_db": db(seg(0, t0 + ms(50)) / seg(t0 + ms(50), n)),
        "c80_db": db(seg(0, t0 + ms(80)) / seg(t0 + ms(80), n)),
        "c80_4k_db": db(energy(k, 0, t0 + ms(80)) / energy(k, t0 + ms(80), n)),
        "e80_250_db": db(seg(t0 + ms(80), t0 + ms(250)) / d),
        "e500_plus_db": db(seg(t0 + ms(500), n) / d),
        "low_minus_mid_ratio_db": low_ratio - late_ratio,
    }


@functools.lru_cache(maxsize=4)
def _bins_20_100(nfft):
    f = np.fft.rfftfreq(nfft, 1 / FS)
    index = np.nonzero((f >= 20) & (f <= 100))[0]
    return slice(int(index[0]), int(index[-1]) + 1)


def _energy_20_100_spec(S, nfft=NFFT_AN):
    s = S[_bins_20_100(nfft)]
    return float(np.sum(s.real * s.real + s.imag * s.imag, dtype=np.float64))


def energy_20_100(y):
    return _energy_20_100_spec(sfft.rfft(y.astype(np.float32, copy=False), NFFT_AN, axis=0))


# ---------------------------------------------------------------- 직접음 분해, 저역 ILD 보정, 재분할, 꼬리 감쇠
def _direct_nfft(n):
    """길이 n 신호의 직접음 영위상 필터 FFT 크기."""
    return LONG_IR.direct_nfft if n > STANDARD_IR.n_out else STANDARD_IR.direct_nfft


@functools.lru_cache(maxsize=4)
def _direct_masks(nfft):
    """(250Hz 저역, 700Hz 고역, 150Hz 저역) float32 마스크 (빈, 1)."""
    f = np.fft.rfftfreq(nfft, 1 / FS)
    masks = (1 - ramp(f, 120, 250), ramp(f, 400, 700), 1.0 - ramp(f, 120.0, 150.0))
    return tuple(m[:, None].astype(np.float32) for m in masks)


def _zero_phase(spec, mask, n=N):
    return sfft.irfft(spec * mask, _direct_nfft(n), axis=0)[:n]


def split_direct(x, t0, win=None):
    """반환: (dry, x - 저역(250Hz), (초기반사용 120Hz 위 성분, 그중 700Hz 위 성분)).

    중역 직접음 게이트는 t0+15ms(초기 창이 더 이르면 win.a)에서 끝난다.
    """
    n = len(x)
    nfft = _direct_nfft(n)
    lp250, hp700, lp150_mask = _direct_masks(nfft)
    X = sfft.rfft(x.astype(np.float32), nfft, axis=0)
    # 세 영위상 필터를 6열 float32 역변환 한 번으로 푼다
    bands = sfft.irfft(np.concatenate([X * lp250, X * hp700, X * lp150_mask], axis=1), nfft,
                       axis=0, overwrite_x=True)[:n]
    lp, hi, lp150 = (np.ascontiguousarray(bands[:, i:i + 2], np.float64) for i in (0, 2, 4))
    mid = x - lp - hi

    def gate(end_ms, stop_ms):
        g = np.zeros(n)
        a, b = t0 + ms(end_ms), t0 + ms(stop_ms)
        g[:a] = 1
        g[a:b] = 0.5 + 0.5 * np.cos(np.pi * np.arange(b - a) / (b - a))
        return g[:, None]

    mid_b = 15.0 if win is None else min(15.0, win.a)
    dry = lp + mid * gate(mid_b - 3.0, mid_b) + hi * gate(5, 7)
    dry[:t0 + ms(5)] = x[:t0 + ms(5)]  # 직접음 앞부분은 float64 원본 그대로 둔다
    return dry, x - lp, (x - lp150, hi)


def direct_window(sig, t0):
    """t0+12ms까지만 남긴 직접음. 길이는 t0+12ms(뒤는 모두 0이라 잘라낸다)."""
    a, b = t0 + ms(10), t0 + ms(12)
    g = np.ones(b)
    g[a:b] = 0.5 + 0.5 * np.cos(np.pi * np.arange(b - a) / (b - a))
    return sig[:b] * g[:, None]


def band_power(seg, lo=150, hi=400, nfft=1 << 15):
    f = np.fft.rfftfreq(nfft, 1 / FS)
    S = sfft.rfft(seg, nfft, axis=0)[(f >= lo) & (f <= hi)]
    return np.sum(np.abs(S) ** 2, axis=0)


ILD_M = ms(20)
ILD_NFFT = 1 << 13  # FIR 길이(1921)의 4배 이상
_ILD_F = np.fft.rfftfreq(ILD_NFFT, 1 / FS)
_ILD_SHAPE_LO = ramp(_ILD_F, 120.0, 150.0) * (1.0 - ramp(_ILD_F, 400.0, 500.0))
_ILD_SHAPE_MID = ramp(_ILD_F, 450.0, 600.0) * (1.0 - ramp(_ILD_F, 2000.0, 2800.0))


def ild_fir_combined(low_gains_db, mid_gains_db):
    """저역+중역 보정을 합친 귀별 영위상 FIR (2M+1, 2). 보정분(h - delta)에만 ±20ms Hann 창."""
    win = np.hanning(2 * ILD_M + 3)[1:-1]
    gain = (np.multiply.outer(_ILD_SHAPE_LO, np.asarray(low_gains_db, float))
            + np.multiply.outer(_ILD_SHAPE_MID, np.asarray(mid_gains_db, float)))
    h = sfft.irfft(10.0 ** (gain / 20.0), ILD_NFFT, axis=0)
    s = np.concatenate([h[-ILD_M:], h[:ILD_M + 1]])
    s[ILD_M] -= 1
    s *= win[:, None]
    s[ILD_M] += 1
    return s


def apply_fir_zero_phase(x, fir, n=None):
    """x의 앞 n샘플(생략 시 전체) 결과. x는 n + ILD_M 이상이어야 뒤쪽이 정확하다."""
    n = len(x) if n is None else n
    return fftconvolve(x[:n + ILD_M], fir, axes=0)[ILD_M:ILD_M + n]


def ild_fir(gains_db):
    """저역 보정만 있는 FIR."""
    return ild_fir_combined(gains_db, np.zeros(2))


def itd_us(seg, key="ild", nfft=1 << 14):
    return itd_from_filtered(bp(seg, key), FS, nfft)


def correct_low_ild(dry, t0, az, el, is_center, r_m, enabled=True):
    """150~400Hz 직접음 ILD를 거리 r_m의 강체 구 목표로 옮긴다(양귀 합 에너지 유지). 반환: (기록, 귀별 이득).

    이득이 ILD_MAX_DB를 넘으면 목표를 현재 값 쪽으로 당긴다(clamped). alpha는 현재 값에서 목표까지 간 비율이다.
    """
    n = t0 + ms(32)
    local = dry[:n + ILD_M]
    p = band_power(direct_window(local, t0))
    cur_db = db(p[0] / p[1])
    eligible = enabled and (not is_center) and abs(np.cos(np.radians(el)) * np.sin(np.radians(abs(az)))) >= 0.05

    def solve(goal_lr_db):
        """좌우 ILD가 goal_lr_db가 되는 귀별 이득. 반환: (이득, 결과 대역 에너지, 귀별 잔차 dB)."""
        r = lin(goal_lr_db - cur_db)
        gr2 = (p[0] + p[1]) / (r * p[0] + p[1])
        want = np.array([r * gr2 * p[0], gr2 * p[1]])
        g = np.array([db(r * gr2), db(gr2)])
        for _ in range(10):
            y = apply_fir_zero_phase(local, ild_fir(g), n)
            got = band_power(direct_window(y, t0))
            err = 10 * np.log10(want / got)
            if np.abs(err).max() < 0.01 or np.abs(g).max() > 2 * ILD_MAX_DB:
                break
            g = g + err
        y = apply_fir_zero_phase(local, ild_fir(g), n)  # 마지막 갱신을 반영해 다시 잰다
        q = band_power(direct_window(y, t0))
        return g, q, 10 * np.log10(want / q)

    gains, q, alpha = np.zeros(2), p, 0.0
    target_db, applied, clamped, converged = None, False, False, True
    reason = None if enabled else "비활성"
    if eligible:
        side = acoustics.rigid_sphere_ild_150_400(az, el, r_m)
        target_db = side if az < 0 else -side
        converged, lam = False, 1.0
        for _ in range(4):
            g, got, err = solve(cur_db + lam * (target_db - cur_db))
            gmax = float(np.abs(g).max())
            if gmax <= ILD_MAX_DB and float(np.abs(err).max()) < 0.05:
                gains, q, alpha = g, got, float(lam)
                applied, converged, clamped = gmax > 1e-4, True, lam < 1.0 - 1e-9
                break
            lam *= 0.98 / gmax if gmax > ILD_MAX_DB else 0.5
        if not converged:
            reason = "미수렴"

    info = {
        "applied": bool(applied), "eligible": bool(eligible),
        "ild_before_db": cur_db, "ild_after_db": db(q[0] / q[1]), "alpha": alpha,
        "gain_l_db": float(gains[0]), "gain_r_db": float(gains[1]),
        "target_db": None if target_db is None else float(target_db), "target_distance_m": float(r_m),
        "clamped": bool(clamped), "converged": bool(converged),
    }
    if reason is not None:
        info["reason"] = reason
    return info, np.array(gains, dtype=float)


def ear_mid(sig, a=0, b=None):
    """500Hz~2kHz 귀별 에너지."""
    return np.sum(bp(sig, "mid")[a:b] ** 2, axis=0)


def ear_mid_head(sig, end):
    """ear_mid(sig, 0, end)를 앞부분만 걸러 계산한다(end 뒤 40ms 여유)."""
    return np.sum(bp(sig[:end + ms(40)], "mid")[:end] ** 2, axis=0)


def ipsi_index(az):
    return 0 if az < 0 else 1


def side_ild(e, az):
    """귀별 에너지 (L, R) -> 음원 쪽 / 반대편 (dB)."""
    i = ipsi_index(az)
    return db(e[i] / max(e[1 - i], 1e-30))


def resplit_120(dry_ild, t0, win=None):
    """120~150Hz 경계에서 다시 나눠 위쪽은 t0+15~45ms(초기 창이 더 일찍 끝나면 win.b)에 0으로 줄인다."""
    # t0+15ms 뒤의 저역 분리만 float32로 구한다. 앞부분은 아래에서 원본 값을 그대로 둔다
    n = len(dry_ild)
    nfft = _direct_nfft(n)
    spec = sfft.rfft(dry_ild.astype(np.float32), nfft, axis=0)
    spec *= _direct_masks(nfft)[2]
    lo120 = sfft.irfft(spec, nfft, axis=0, overwrite_x=True)[:n]
    up120 = dry_ild - lo120
    stop_ms = 45.0 if win is None else min(45.0, win.b)
    dry_re = lo120 + up120 * gate_cosine(t0, 15.0, stop_ms, n)
    dry_re[:t0 + ms(15)] = dry_ild[:t0 + ms(15)]
    return dry_re


_LP_DECIMATE = 32  # 꼬리 변화분(150Hz 아래)의 20~100Hz 스펙트럼을 구할 때의 솎음 비율


def damp_lp_tail(c, dry_re, dry_ild, orig_pair, t0, e_orig=None):
    """t0+120ms 뒤를 감쇠한다. 반환: (dry_damped, 기록).

    dry_re는 resplit_120에서 t0+45ms 뒤가 lo120 성분만 남았으므로 다시 저역 분리하지 않고 이득을 바로 곱한다.
    20~100Hz 판정은 dry_re의 스펙트럼을 한 번만 구하고, t0+120ms에서 0으로 시작하는 변화분
    dry_re * (gain - 1)만 솎아서 더한다(변화분은 대역이 좁아 에일리어싱이 없다).
    """
    def t125(y):
        return edc_time(octave_energy(y[:t0 + ms(760)], t0, 125))  # 회귀는 500ms까지만 읽는다

    def record(out, slope, t_before, t_after, iterations=0, limited=False):
        return out, {"channel": c, "applied": bool(slope > 0), "before_T125_s": t_before,
                     "after_T125_s": t_after, "slope_db_per_s": float(slope), "iterations": iterations,
                     "limited_by_20_100": limited}

    if not np.any(dry_re[t0 + ms(120):]):  # 감쇠할 꼬리가 없다
        return record(dry_re.copy(), 0.0, None, None)
    t_orig = t125(dry_re)
    if np.isfinite(t_orig) and t_orig <= LP_T_LIMIT:
        return record(dry_re.copy(), 0.0, t_orig, t_orig)

    cum_t = np.cumsum(ramp((np.arange(len(dry_re)) - t0) / FS, 0.120, 0.140)) / FS  # t0+120ms까지 정확히 0
    band = _bins_20_100(NFFT_AN)
    spec_re = sfft.rfft(dry_re.astype(np.float32), NFFT_AN, axis=0)[band]
    e_orig = energy_20_100(orig_pair) if e_orig is None else e_orig
    e_ild = energy_20_100(dry_ild)
    re_small, cum_small = dry_re[::_LP_DECIMATE], cum_t[::_LP_DECIMATE]

    def apply(slope):
        return dry_re * (10.0 ** (-slope * cum_t / 20.0))[:, None]

    def within(slope):
        delta = re_small * (10.0 ** (-slope * cum_small / 20.0) - 1.0)[:, None]
        spec = spec_re + sfft.rfft(delta, NFFT_AN // _LP_DECIMATE, axis=0)[band] * _LP_DECIMATE
        e = float(np.sum(np.abs(spec) ** 2))
        return max(abs(db(e / e_orig)), abs(db(e / e_ild))) <= LP_20_100_LIMIT

    slope, iterations = 60.0 / LP_T_LIMIT - (60.0 / t_orig if np.isfinite(t_orig) else 0.0), 0
    while True:
        if not within(slope):
            lo, hi = 0.0, slope
            for _ in range(30):
                half = (lo + hi) / 2
                lo, hi = (half, hi) if within(half) else (lo, half)
            out = apply(lo)
            return record(out, lo, t_orig, t125(out), iterations, True)
        out = apply(slope)
        t_now = t125(out)
        if (np.isfinite(t_now) and t_now <= LP_T_DONE) or iterations >= 3 or slope >= LP_SLOPE_MAX:
            return record(out, slope, t_orig, t_now, iterations)
        if np.isfinite(t_now):
            slope += max(max(60.0 / LP_T_LIMIT - 60.0 / t_now, 0.0), 10.0)
        else:
            slope += 20.0
        slope = min(slope, LP_SLOPE_MAX)
        iterations += 1


# ---------------------------------------------------------------- HRTF 기저
def kernel_of(xhp, t0):
    k = xhp[t0 - ms(1):t0 + ms(6)].copy()
    n = ms(1)
    k[-n:] *= (0.5 + 0.5 * np.cos(np.pi * np.arange(n) / n))[:, None]
    k[:8] *= (0.5 - 0.5 * np.cos(np.pi * np.arange(8) / 8))[:, None]
    return k / np.sqrt(np.sum(k ** 2) / 2)


def area_weights(plan):
    n = 20000
    z = 1 - 2 * (np.arange(n) + 0.5) / n
    ph = np.arange(n) * np.pi * (3 - np.sqrt(5))
    pts = np.stack([np.sqrt(1 - z ** 2) * np.cos(ph), np.sqrt(1 - z ** 2) * np.sin(ph), z], 1)
    az = np.radians([plan.az[c] for c in plan.active])
    el = np.radians([plan.el[c] for c in plan.active])
    v = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], 1)
    cnt = np.bincount(np.argmax(pts @ v.T, 1), minlength=len(plan.active)) / n
    return np.array([np.mean([cnt[plan.active.index(c)] for c in p]) for p in plan.fit_groups])


def fit_weights(kernels, target, plan):
    active = plan.active
    if len(active) <= 2:
        w = np.full(len(active), 1.0 / len(active))
        share = float(sum(w[i] for i, c in enumerate(active) if plan.role[c] == "ceiling"))
        return w, {"weights": dict(zip(active, w.tolist())), "ceiling_share": share, "optimizer": "uniform"}
    stats = [band_stats(kernels[c], nfft=8192) for c in active]
    P = [np.array([s[i] for s in stats]).T for i in range(3)]  # (대역, 방향)
    M = np.array([[1.0 if c in p else 0.0 for p in plan.fit_groups] for c in active])
    size = M.sum(0)
    ceil = np.array([len(p) if plan.role[p[0]] == "ceiling" else 0 for p in plan.fit_groups], float)
    v0 = area_weights(plan)
    v0 = v0 / (v0 @ size)
    sel = AN_C <= 8500
    tl, tr, _ = target
    tic = ic_of(target)[sel]
    tsl, tsr = 10 * np.log10(tl[sel]), 10 * np.log10(tr[sel])

    def cost(v):
        w = M @ v
        pl, pr, x = P[0] @ w, P[1] @ w, P[2] @ w
        ic = x[sel] / np.sqrt(pl[sel] * pr[sel] + 1e-30)
        dl = 10 * np.log10(pl[sel] + 1e-30) - tsl
        dr = 10 * np.log10(pr[sel] + 1e-30) - tsr
        off = np.mean(np.r_[dl, dr])
        return (np.mean((ic - tic) ** 2) / 0.1 ** 2 + np.mean(np.r_[dl - off, dr - off] ** 2) / 4 ** 2
                + 20 * np.sum((v - v0) ** 2))

    constraints = [{"type": "eq", "fun": lambda v: v @ size - 1}]
    if 0 < ceil.sum() < len(active):  # 지상과 천장이 모두 있을 때만 천장 비중 25~35%
        constraints += [{"type": "ineq", "fun": lambda v: v @ ceil - 0.25},
                        {"type": "ineq", "fun": lambda v: 0.35 - v @ ceil}]
    res = minimize(cost, v0, method="SLSQP", bounds=[(0, 1)] * len(plan.fit_groups), constraints=constraints,
                   options={"maxiter": 500})
    w = np.maximum(M @ res.x, 0)
    return w, {"weights": dict(zip(active, w.tolist())), "ceiling_share": float(res.x @ ceil),
               "optimizer": res.message}


# ---------------------------------------------------------------- 후기 잔향: 원시 잡음과 크기, 위상차 동시 투영
@functools.lru_cache(maxsize=4)
def _stat_tables(stat_n):
    """(f, shelf_low, shelf_main, mid_slice, mid_w). 원형 주기 stat_n의 주파수 격자에서 만든다.

    shelf_*는 shelf_hp의 영위상 셸프 마스크, mid_*는 main의 500Hz~2kHz 정상 상태 전력을 Parseval로 구하는
    구간(200~4000Hz)과 |H_mid|^4다.
    """
    f = np.fft.rfftfreq(stat_n, 1 / FS)
    shelf_low = (1.0 - ramp(f, 180.0, 280.0, log=True)) * ramp(f, 120.0, 150.0)
    shelf_main = ramp(f, 180.0, 280.0, log=True)
    mid = slice(int(np.searchsorted(f, 200.0)), int(np.searchsorted(f, 4000.0, "right")))
    mid_w = np.abs(sosfreqz(SOS["mid"], worN=f[mid], fs=FS)[1]) ** 4
    return f, shelf_low, shelf_main, mid, mid_w


@functools.lru_cache(maxsize=None)
def _hp_response(stat_n, fc):
    return sosfreqz(_hp_sos(fc), worN=_stat_tables(stat_n)[0], fs=FS)[1]


@functools.lru_cache(maxsize=16)
def _shelf_masks(stat_n, hpf, fir_bytes):
    """(main, low) 마스크에 HPF와 EQ 응답을 곱한 값(complex64). fir_bytes는 float64 FIR의 바이트열(선택)이다."""
    response = _hp_response(stat_n, hpf)
    if fir_bytes is not None:
        response = response * sfft.rfft(np.frombuffer(fir_bytes), stat_n)
    _, shelf_low, shelf_main, _, _ = _stat_tables(stat_n)
    return (shelf_main * response).astype(np.complex64), (shelf_low * response).astype(np.complex64)


def _periodic(y, n_out=N):
    """원형 신호 (2, stat_n) -> (n_out, 2) float64. stat_n을 넘는 끝부분은 주기 연장이다."""
    stat_n = y.shape[1]
    if n_out <= stat_n:
        return np.ascontiguousarray(y[:, :n_out].T, dtype=np.float64)
    out = np.empty((n_out, 2))
    out[:stat_n] = y.T
    out[stat_n:] = y[:, :n_out - stat_n].T
    return out


# ---------------------------------------------------------------- 고역 감쇠(freq_decay): 영위상 상보 대역별 포락선 차분
_DECAY_HZ = (4000, 8000, 16000)


def _decay_masks(f):
    """(M0, M4, M8, M16). 1옥타브 폭 raised-cosine이며 합은 1이다."""
    r24 = ramp(f, 2000.0, 4000.0, log=True)
    r48 = ramp(f, 4000.0, 8000.0, log=True)
    r816 = ramp(f, 8000.0, 16000.0, log=True)
    return np.stack([1.0 - r24, r24 * (1.0 - r48), r48 * (1.0 - r816), r816])


@functools.lru_cache(maxsize=4)
def _stat_decay_masks(stat_n):
    return tuple(m.astype(np.float32) for m in _decay_masks(_stat_tables(stat_n)[0])[1:])


def _band_amplitudes(t_s, cfg):
    """t0 기준 초에서의 진폭 포락선 (4, len(t_s)). 첫 행은 decay_t, 나머지는 4/8/16kHz."""
    times = [cfg.decay_t] + [acoustics.decay_time_at(f, cfg.decay_t, cfg.freq_decay) for f in _DECAY_HZ]
    return np.stack([10.0 ** (np.maximum(envelope_db_for(t_s, cfg, T), -300.0) / 20.0) for T in times])


@functools.lru_cache(maxsize=64)
def _late_delta_envelopes(t0, cfg):
    """(start, 4/8/16kHz의 (e_k - e0) * 페이드). start 앞은 e_k == e0이다. 캐시된 배열이므로 고치지 말 것."""
    spec = ir_spec(cfg)
    start = t0 + ms(max(0.0, cfg.plateau_ms - 20.0))
    e = _band_amplitudes((np.arange(start, spec.fade_b) - t0) / FS, cfg)
    tail = fin_of(t0, cfg.window, spec.n_out)[start:spec.fade_b, 0] * out_fade(spec)[start:spec.fade_b, 0]
    return (start, *(((e[k] - e[0]) * tail).astype(np.float32) for k in (1, 2, 3)))


def build_freq_decay_tables(projector, cfg, trans):
    """(oct_rho, r_eq). freq_decay가 0이면 (None, None).

    oct_rho[f]는 플래토 옥타브 f의 이론 밀도에 곱할 비율(t0부터 PLAT_SPAN_MS), r_eq는 EQ_C 대역별
    후기 에너지 비율이다. 둘 다 목표 크기 스펙트럼으로 가중한다.
    """
    if cfg.freq_decay == 0.0:
        return None, None
    f = np.fft.rfftfreq(4096, 1 / FS)
    lf = np.log2(np.maximum(f, 1.0))
    mag2 = (np.interp(lf, np.log2(AN_C), projector.mag_l) ** 2
            + np.interp(lf, np.log2(AN_C), projector.mag_r) ** 2)
    masks = _decay_masks(f)

    es = _band_amplitudes(np.arange(PLAT_SPAN_MS + 1) / 1000.0, cfg)
    power = (es.T @ masks) ** 2
    e0sq = np.maximum(es[0] ** 2, 1e-30)
    knots = np.arange(PLAT_SPAN_MS + 1) * (FS / 1000.0)
    samples = np.arange(ms(PLAT_SPAN_MS))
    oct_rho = {}
    for fo in PLAT_OCT_F:
        w = np.abs(sosfreqz(OCT_SOS[fo], worN=f, fs=FS)[1]) ** 4 * mag2
        rho = np.where(es[0] ** 2 > 1e-30, (power @ (w / w.sum())) / e0sq, 1.0)
        oct_rho[fo] = np.interp(samples, knots, rho)

    t2 = np.arange(0, ir_spec(cfg).fade_b, ms(2)) / FS
    p_late = np.interp(t2, trans["t"], trans["P_late"])
    es = _band_amplitudes(t2, cfg)
    ratio = (es[1:] - es[0]) / np.maximum(es[0], 1e-15)  # amp / e0 - 1 = sum M_k (e_k / e0 - 1)
    gain = (1.0 + ratio.T @ masks[1:]) ** 2
    mean_gain = (p_late @ gain) / p_late.sum()
    r_eq = np.ones(len(EQ_C))
    for i, c in enumerate(EQ_C):
        sel = (f >= c / 2 ** (1 / 6)) & (f < c * 2 ** (1 / 6))
        total = mag2[sel].sum()
        if total > 0:
            r_eq[i] = float(mean_gain[sel] @ mag2[sel] / total)
    return oct_rho, r_eq


class Projector:
    """1/3옥타브 크기 목표와 IC 목표. 창 길이별 표는 한 번만 만든다."""

    def __init__(self, target, stat_n=STAT_N):
        self.stat_n = stat_n
        bw = AN_C * (2 ** (1 / 6) - 2 ** (-1 / 6))
        sc = np.sqrt(np.mean(target[0] / bw + target[1] / bw) / 2)
        self.mag_l = np.sqrt(target[0] / bw) / sc
        self.mag_r = np.sqrt(target[1] / bw) / sc
        tic = np.interp(np.log2(PROJ_C), np.log2(AN_C), ic_of(target))
        r = ramp(PROJ_C, 180, 280, log=True)
        self.tic = np.clip((1 - r) * np.sinc(2 * PROJ_C * 0.18 / 343) + r * tic, -0.95, 0.95)
        self.tables = {}
        for n in STFT_WINDOWS:
            f = np.fft.rfftfreq(n, 1 / FS)
            lf = np.log2(np.maximum(f, 1.0))
            ml = np.interp(lf, np.log2(AN_C), self.mag_l).astype(np.float32)
            mr = np.interp(lf, np.log2(AN_C), self.mag_r).astype(np.float32)
            bins = [(int(np.searchsorted(f, c / 2 ** (1 / 6))), int(np.searchsorted(f, c * 2 ** (1 / 6))))
                    for c in PROJ_C]
            used = np.array([i1 > i0 for i0, i1 in bins])
            mag_lr = np.stack([ml, mr])[:, None, :]
            window = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)).astype(np.float32)
            plan = warp_plan([b for b in bins if b[1] > b[0]], stat_n // (n // 4), len(f), BRENT_MAX)
            self.tables[n] = (window, mag_lr, plan, used)

    def one_window(self, s, n, ic_cmd):
        """s: (2, self.stat_n) float32."""
        window, mag_lr, plan, used = self.tables[n]
        Z = stft_circular(s, window, n // 4)
        warp_phase(Z, mag_lr, plan, ic_cmd[used])
        return istft_circular(Z, window, n // 4)

    def project(self, comb):
        """comb: (2, self.stat_n). 반환: (정상 상태 신호의 스펙트럼 (2, self.stat_n // 2 + 1), 기록).

        IC 오차가 첫 회에 0.03 이하거나 2회째에 0.075 이하면 끝내고, 아니면 3회째를 실행한다.
        결과는 판정한 반복 중 (IC 오차 > 0.075, 리플)이 가장 작은 것이다.
        """
        s = comb
        ic_cmd = self.tic.copy()
        a = ms(100)
        best = None
        for it in range(3):
            for n in STFT_WINDOWS:
                s = self.one_window(s, n, ic_cmd)
            S = sfft.rfft(s[:, a:a + CHECK_NFFT].T, CHECK_NFFT, axis=0)  # float32. IC와 리플이 함께 쓴다
            got = ic_of(_band_stats_spec(S, PROJ_C, CHECK_NFFT))
            err = float(np.abs(got - self.tic)[PROJ_IC_SEL].max())
            if it or err <= 0.03:
                rip = _ripple_of(_fine_db_power(S.real * S.real + S.imag * S.imag, fine_grid(150, 8000), CHECK_NFFT))
                key = (err > 0.075, rip)
                if best is None or key < best[0]:
                    best = (key, s, {"outer_iters": it + 1, "ripple_db": rip, "ic_max_err_250_8k": err})
                if (it == 0 and err <= 0.03) or (it == 1 and err <= 0.075):
                    break
            ic_cmd = np.clip(ic_cmd + 0.8 * (self.tic - got), -0.97, 0.97)
        return sfft.rfft(best[1]), best[2]


# ---------------------------------------------------------------- 초기 반사
XFADE = ms(2)


def early_length(t0, win):
    """초기반사를 다루는 앞부분 길이. 마스크 끝, 100ms 자기상관 구간, 올패스 꼬리를 모두 담는다."""
    return min(N, max(8192, t0 + ms(max(110.0, win.full_end + 30.0))))


def mask_20_60(t0, win, n=N):
    """초기반사 마스크(기본 창에서 20~61.5ms)."""
    return gate_from(t0, win, n) * gate_cosine(t0, win.mask_end, win.full_end, n)


def make_allpass(rng):
    """1차 Schroeder 올패스 4~5단의 임펄스 응답(에너지 1)과 에너지 중심 지연(샘플)."""
    h = np.zeros(AP_LEN)
    h[0] = 1.0
    for d in rng.choice(AP_DELAYS, int(rng.integers(4, 6)), replace=False):
        g = rng.uniform(0.35, 0.55) * rng.choice([-1.0, 1.0])
        b, a = np.zeros(int(d) + 1), np.zeros(int(d) + 1)
        b[0], b[-1] = -g, 1.0
        a[0], a[-1] = 1.0, -g
        h = lfilter(b, a, h)
    h /= np.sqrt(np.sum(h ** 2))
    delay = int(round(float(np.sum(np.arange(AP_LEN) * h ** 2))))
    return h, delay


def allpass_aligned(x, h, delay, n=None):
    """선형 컨볼루션 뒤 에너지 중심 지연만큼 당겨 길이 n(생략 시 x의 길이)으로."""
    n = len(x) if n is None else n
    return fftconvolve(x, h[:, None], axes=0)[delay:delay + n]


def place(out, src, t0, src_ms, start_ms, stop_ms, fade_in=False, fade_out=False):
    """src의 t0+src_ms부터를 out의 t0+[start_ms, stop_ms)에 더한다. 페이드는 2ms 등전력(sin/cos)."""
    a, b = t0 + ms(start_ms), t0 + ms(stop_ms)
    s = t0 + ms(src_ms)
    piece = src[s:s + (b - a)].copy()
    u = 0.5 * np.pi * (np.arange(XFADE) + 0.5) / XFADE
    if fade_in:
        piece[:XFADE] *= np.sin(u)[:, None]
    if fade_out:
        piece[-XFADE:] *= np.cos(u)[:, None]
    out[a:b] += piece


def early_sources(parts, t0, win):
    """원본 반사의 (고역, 저중역) 조각 원천. parts는 split_direct의 세 번째 반환값이다.

    앞쪽 원본은 0: 올패스 이력과 지연 보상으로도 직접음(hi)과 15ms 전(lo)을 읽지 않는다.
    """
    xhp, hi = parts
    n = early_length(t0, win) + AP_LEN
    rel = rel_ms(t0, n)
    return (hi[:n] * ramp(rel, 5.0, 6.0)[:, None],
            (xhp[:n] - hi[:n]) * ramp(rel, 15.0, 16.0)[:, None])


def _filled(src, t0, win, ap_seed, piece_id, base_seed, idx):
    """채움/연장 조각용 별도 올패스(두 귀 공통). 반환: (신호, 지연)."""
    h, delay = make_allpass(np.random.default_rng([base_seed, ap_seed, 8, idx, piece_id]))
    return allpass_aligned(src, h, delay, early_length(t0, win)), delay


def _placed_reflections(sources, t0, ap_seed, base_seed, idx, ceiling, win, cache):
    """평탄화 전의 옮긴 반사 (앞부분 길이, 2)와 채움 올패스 지연. flatten 값과 무관해 캐시한다."""
    hi_src, lo_src = sources
    delays = {}

    def filled(src, piece_id, name):
        key = (ap_seed, piece_id)
        if key not in cache:
            cache[key] = _filled(src, t0, win, ap_seed, piece_id, base_seed, idx)
        out, delays[name] = cache[key]
        return out

    ref = np.zeros((early_length(t0, win), 2))
    A, B, F = win.a, win.b, win.full_end
    X = min(A + 28.0, B - 5.0)
    if ceiling:
        place(ref, hi_src, t0, 5.0, A, A + 26.0, fade_out=True)
        place(ref, filled(hi_src, 0, "hi_extension"), t0, 5.0, A + 24.0, F, fade_in=True)
        place(ref, filled(lo_src, 1, "lo_fill"), t0, 18.0, A, A + 12.0, fade_out=True)
        place(ref, lo_src, t0, 15.0, A + 10.0, X, fade_in=True, fade_out=True)
        place(ref, filled(lo_src, 2, "lo_extension"), t0, 15.0, X - 2.0, B + 8.0, fade_in=True, fade_out=True)
    else:
        place(ref, hi_src, t0, 5.0, A, F)
        place(ref, filled(lo_src, 1, "lo_fill"), t0, 34.0, A, A + 12.0, fade_out=True)
        place(ref, lo_src, t0, 15.0, A + 10.0, F, fade_in=True)
    return ref, delays


def _shifted_early(sources, t0, ap_seed, flatten_beta, base_seed, idx, ceiling, hpf, win, cache):
    """(er_raw, 올패스 전후 보조 자료). 모두 앞부분 길이다."""
    if (ap_seed, "ref") not in cache:
        ref, delays = _placed_reflections(sources, t0, ap_seed, base_seed, idx, ceiling, win, cache)
        cache[ap_seed, "ref"] = (ref * mask_20_60(t0, win, len(ref)), delays)
    ref, fill_delays = cache[ap_seed, "ref"]
    mask = mask_20_60(t0, win, len(ref))

    # 4ms 밀도 평탄화와 1ms 평탄화를 올패스보다 먼저 한다
    flat, g_env = density_flatten(ref, t0, win.level_a, win.level_b, flatten_beta)
    ref_pre = flat * mask

    # 채널당 단일 LTI 올패스. ref_pre는 t0+win.a~win.full_end 밖이 0이라 당기거나 자를 때 잃는 것이 없다
    h, delay = make_allpass(np.random.default_rng([base_seed, ap_seed, 5, idx]))
    if not delay < t0:
        raise RuntimeError(f"올패스 지연({delay}샘플)이 직접음 도착(t0={t0})보다 깁니다")
    er_pre = allpass_aligned(ref_pre, h, delay)
    er_raw = hp_causal(er_pre, hpf) * mask
    span = g_env[t0 + ms(win.level_a):t0 + ms(win.level_b), 0]
    info = {"ap_seed": ap_seed, "flatten": flatten_beta, "allpass_delay_samples": delay,
            "density_gain_23_55_min_max": [float(span.min()), float(span.max())],
            "fill_allpass_delays": fill_delays}
    return er_raw, {"er_pre": er_pre, "ref_pre": ref_pre, "hpf": hpf, "mask": mask, "info": info}


def finish_early(aux):
    """채택한 초기반사에만 필요한 값. 반환: (올패스 없는 er_raw, 기록)."""
    if "er_pre" not in aux:  # 합성 초기반사
        return aux["noap"], aux["info"]
    er_pre, ref_pre = aux["er_pre"], aux["ref_pre"]
    lti_ild = np.abs(third_ild(er_pre, ILD_EARLY_C, NFFT_AN) - third_ild(ref_pre, ILD_EARLY_C, NFFT_AN))
    lti_ic = abs(broad_ic(bp(er_pre, "mid")) - broad_ic(bp(ref_pre, "mid")))
    noap = hp_causal(ref_pre, aux["hpf"]) * aux["mask"]
    return noap, dict(aux["info"], lti_ild_max_db=float(lti_ild.max()), lti_ic_diff=float(lti_ic))


def shifted_original_early(p, t0, ap_seed, flatten_beta, base_seed, idx, ceiling, hpf, win):
    """원본 반사를 옮긴 초기반사(t0+win.a~win.full_end, 시간 포락선 전). 반환: (er_raw, er_no_ap_raw, 기록).

    idx는 시드 번호, ceiling이 참이면 천장 방식(ceil), 아니면 지상 방식(shift)으로 배치한다.
    """
    sources = early_sources(split_direct(p, t0, win)[2], t0, win)
    er, aux = _shifted_early(sources, t0, ap_seed, flatten_beta, base_seed, idx, ceiling, hpf, win, {})
    noap, info = finish_early(aux)
    pad = np.zeros((len(p) - len(er), 2))
    return np.concatenate([er, pad]), np.concatenate([noap, pad]), info


E1_FC = fine_grid(*E1_BAND)
THIRD_E1 = centers(-7, 9)  # 약 200Hz~8kHz
E1_NFFT = 1 << 14


def e1_nfft(n):
    """길이 n의 초기반사에 2배 이상 제로패딩하는 FFT 크기(기본 8192 샘플에 E1_NFFT)."""
    return max(E1_NFFT, 1 << (2 * n - 1).bit_length())


@functools.lru_cache(maxsize=4)
def _e1_axis(nfft):
    f = np.fft.rfftfreq(nfft, 1 / FS)
    return np.log2(np.maximum(f, 1.0)), ramp(f, 160.0, 200.0) * (1.0 - ramp(f, 4000.0, 5000.0))


def common_spectrum_dev(sig, nfft=None):
    """두 귀 합 전력 (PL+PR)/2의 1/24옥타브 스펙트럼 - 9점 이동평균(dB)."""
    L = fine_db(sig.astype(np.float32), E1_FC, e1_nfft(len(sig)) if nfft is None else nfft)
    s = 10 * np.log10((10 ** (L[:, 0] / 10) + 10 ** (L[:, 1] / 10)) / 2 + 1e-30)
    return s - _smooth(s[:, None], 9)[:, 0]


def e1_apply(sig, gain, mask):
    """두 귀에 같은 영위상 크기 이득. gain은 rfft 격자의 값이다."""
    nfft = 2 * (len(gain) - 1)
    return sfft.irfft(sfft.rfft(sig, nfft, axis=0) * gain[:, None], nfft, axis=0)[:len(sig)] * mask


def third_ild(sig, cs, nfft=E1_NFFT):
    pl, pr, _ = band_stats(sig, cs, nfft)
    return 10 * np.log10((pl + 1e-30) / (pr + 1e-30))


def flatten_early_e1_common(early_env, t0, win, autocorr_goal_fn):
    """초기 성분 합 스펙트럼의 1/24옥타브 리플을 두 귀 공통 이득으로 줄인다.

    보정은 누적해 ±E1_MAX_DB로 제한하고 매번 원신호에 한 번만 적용한다. 자기상관이 대조군의 최댓값
    이하가 될 때까지도 반복한다. autocorr_goal_fn을 호출하면 (대조군 청크의 자기상관 최댓값, 청크 크기)를
    차례로 내는 반복자를 주며, 판정에 필요할 때까지만 소비한다. 기록의 autocorr_goal은 관측한
    최댓값(하한, 미평가면 None), autocorr_goal_seen은 평가한 대조군 수다.
    반환: (결과, 기록, 최종 이득 또는 보정하지 않았으면 None).
    """
    mask = mask_20_60(t0, win, len(early_env))
    ref = early_env * mask
    wa, wb = t0 + ms(win.a), t0 + ms(win.b)

    lf, edge = _e1_axis(e1_nfft(len(ref)))

    def gain_of(corr):
        return 10.0 ** (np.interp(lf, np.log2(E1_FC), corr) * edge / 20.0)

    chunks = iter(autocorr_goal_fn())
    max_seen, seen = -np.inf, 0

    def ac_within(ac):
        """ac <= 목표(대조군 전체의 최댓값)인지."""
        nonlocal max_seen, seen
        while not ac <= max_seen:
            chunk = next(chunks, None)
            if chunk is None:
                return False
            max_seen, seen = max(max_seen, chunk[0]), seen + chunk[1]
        return True

    cum = np.zeros(len(E1_FC))
    cur = ref
    dev = common_spectrum_dev(cur)
    first_rip = now_rip = float(np.std(dev))
    first_ac = now_ac = early_autocorr_max(cur, t0, win=win)
    iters = 0
    while iters < E1_ITERS:
        rip_ok = now_rip <= E1_RIPPLE_GOAL
        if rip_ok and ac_within(now_ac):
            break
        cand_corr = np.clip(cum - 0.5 * dev, -E1_MAX_DB, E1_MAX_DB)
        if np.abs(cand_corr - cum).max() < 1e-4:
            break
        cand = e1_apply(ref, gain_of(cand_corr), mask)
        cand_dev = common_spectrum_dev(cand)
        cand_rip = float(np.std(cand_dev))
        cand_ac = early_autocorr_max(cand, t0, win=win)
        if now_rip <= E1_RIPPLE_PASS and cand_rip > E1_RIPPLE_PASS:
            break
        if cand_rip >= now_rip and cand_ac >= now_ac:
            break
        last = now_rip - cand_rip < E1_MIN_GAIN and ac_within(now_ac)
        if last and cand_rip >= now_rip:
            break
        cur, dev, now_rip, now_ac, cum = cand, cand_dev, cand_rip, cand_ac, cand_corr
        iters += 1
        if last:
            break

    info = {"iters": iters, "ripple_before_db": first_rip, "ripple_after_db": now_rip,
            "autocorr_before": first_ac, "autocorr_after": now_ac,
            "autocorr_goal": float(max_seen) if seen else None, "autocorr_goal_seen": seen,
            "cum_corr_min_db": float(cum.min()), "cum_corr_max_db": float(cum.max()),
            "ild_max_change_db": 0.0, "early_ic_change": 0.0, "e1_energy_delta_20_50_db": 0.0}
    if not iters:
        return cur, info, None
    info.update(
        ild_max_change_db=float(np.abs(third_ild(cur, THIRD_E1) - third_ild(ref, THIRD_E1)).max()),
        early_ic_change=float(abs(broad_ic(bp(cur, "ic")[wa:wb]) - broad_ic(bp(ref, "ic")[wa:wb]))),
        e1_energy_delta_20_50_db=db(energy(bp(cur, "mid"), wa, wb) / energy(bp(ref, "mid"), wa, wb)))
    return cur, info, gain_of(cum)


def early_norm(sig, t0, trans, win):
    """초기 창(기본 20~50ms) 500Hz~2kHz 에너지를 이론 포락선의 같은 구간 제곱합에 맞추는 배율."""
    got = energy(bp(sig, "mid"), t0 + ms(win.a), t0 + ms(win.b))
    return float(np.sqrt(trans["early_20_50_ref"] / max(got, 1e-30)))


# ---------------------------------------------------------------- 초기 반사 검증
ILD_EARLY_C = centers(-3, 9)  # 500Hz~8kHz
CONTROL_NFFT = 1 << 13


def early_control_basis(sig, t0, win):
    """대조군이 공유하는 (길이, 평활 크기 스펙트럼, 시간 포락선)."""
    seg = sig[t0 + ms(win.a):t0 + ms(win.full_end)]
    f = np.fft.rfftfreq(CONTROL_NFFT, 1 / FS)
    P = np.abs(sfft.rfft(seg, CONTROL_NFFT, axis=0)) ** 2
    cs = np.vstack([np.zeros((1, 2)), np.cumsum(P, axis=0)])
    lo = np.searchsorted(f, f / 2 ** (1 / 6), "left")
    hi = np.maximum(np.searchsorted(f, f * 2 ** (1 / 6), "right"), lo + 1)
    mag = np.sqrt(np.maximum((cs[hi] - cs[lo]) / (hi - lo)[:, None], 0))
    env = np.sqrt(np.maximum(uniform_filter1d(seg ** 2, ms(4), axis=0, mode="constant"), 0))
    return len(seg), mag, env


_NOISE_SPECTRA = {}  # 앞 NOISE_CACHE_K개의 잡음 스펙트럼. 값은 키만으로 정해진다


def _noise_spectrum(base_seed, k, idx):
    key = (base_seed, k, idx)
    spec = _NOISE_SPECTRA.get(key)
    if spec is None:
        rng = np.random.default_rng([base_seed, k, 7, idx])
        spec = sfft.rfft(rng.standard_normal((CONTROL_NFFT, 2)), axis=0).astype(np.complex64)
        if k < NOISE_CACHE_K:
            if len(_NOISE_SPECTRA) >= 512:
                _NOISE_SPECTRA.clear()
            _NOISE_SPECTRA[key] = spec
    return spec


def control_ms(win):
    """자기상관/상호상관이 보는 t0부터의 길이. 창이 100ms를 넘을 때만 늘린다."""
    return 100.0 if win is None else max(100.0, win.full_end)


def early_controls(basis, idx, base_seed, start_k, stop_k, win):
    """sig와 1/3옥타브 평활 스펙트럼, 4ms 시간 포락선이 같은 독립 난수 start_k <= k < stop_k.

    반환: (개수, t0부터 control_ms(win), 2).
    """
    n, mag, env = basis
    spec = np.stack([_noise_spectrum(base_seed, k, idx) for k in range(start_k, stop_k)])
    s = sfft.irfft(spec * mag.astype(np.float32), CONTROL_NFFT, axis=1)[:, :n].astype(np.float64)
    s /= np.sqrt(np.mean(s ** 2, axis=1, keepdims=True)) + 1e-30
    out = np.zeros((stop_k - start_k, ms(control_ms(win)), 2))
    out[:, ms(win.a):ms(win.full_end)] = s * env
    return out


def chunk_spans(sizes, count):
    """[0, count)를 sizes 순서(마지막 크기는 반복)로 나눈 (시작, 끝)."""
    start, i = 0, 0
    while start < count:
        stop = min(start + sizes[min(i, len(sizes) - 1)], count)
        yield start, stop
        start, i = stop, i + 1


def _stacked(batch):
    """(개수, 시간, 2) -> (시간, 2 * 개수)."""
    return batch.transpose(1, 0, 2).reshape(batch.shape[1], -1)


def _autocorr_columns(x):
    """500Hz~4kHz, 지연 3~25ms 정규화 자기상관 최대 절댓값(열별)."""
    used = np.flatnonzero(x.any(axis=1))
    if not len(used):
        return np.zeros(x.shape[1])
    # 0이 아닌 구간과 필터 울림 여유(10ms)만 거른다. 선형 자기상관의 25ms 지연까지 겹치지 않는 FFT 길이
    x = bp(x[max(0, used[0] - ms(10)):used[-1] + 1 + ms(10)], "peak").astype(np.float32)
    nfft = sfft.next_fast_len(len(x) + ms(25) + 1, True)
    S = sfft.rfft(x, nfft, axis=0)
    r = sfft.irfft(S.real * S.real + S.imag * S.imag, nfft, axis=0)
    return np.max(np.abs(r[ms(3):ms(25) + 1] / (r[0] + 1e-30)), axis=0)


def early_autocorr_batch(controls):
    """대조군별 early_autocorr_max."""
    return _autocorr_columns(_stacked(controls)).reshape(len(controls), 2).max(axis=1)


def early_autocorr_max(sig, t0, win=None):
    """500Hz~4kHz, 지연 3~25ms 정규화 자기상관의 최대 절댓값(양귀 중 큰 값)."""
    return float(np.max(_autocorr_columns(sig[t0:t0 + ms(control_ms(win))])))


def _xcorr_columns(a, x, win):
    """a: (창, 열)의 직접음, x: (control_ms, 열)의 초기반사. 열별 정규화 상호상관 최댓값.

    내적은 FFT 상관으로, 창 에너지는 누적합으로 구한다.
    """
    sig_f = bp(x, "xc")[ms(5) + ms(win.xcorr_lo):ms(15) + ms(win.xcorr_hi)]
    n, lags = len(a), len(sig_f) - len(a) + 1
    nfft = sfft.next_fast_len(len(sig_f), True)
    spec = sfft.rfft(sig_f.astype(np.float32), nfft, axis=0) * np.conj(sfft.rfft(a.astype(np.float32), nfft, axis=0))
    dot = sfft.irfft(spec, nfft, axis=0)[:lags]
    cum = np.concatenate([np.zeros((1, sig_f.shape[1])), np.cumsum(sig_f ** 2, axis=0)])
    energy_w = np.maximum(cum[n:] - cum[:lags], 0.0)
    v = np.abs(dot) / np.sqrt(np.sum(a ** 2, axis=0) * energy_w + 1e-30)
    return np.fmax.reduce(v, axis=0, initial=0.0)  # NaN인 지연은 건너뛴다


def early_xcorr_batch(dry_f_full, controls, t0, win):
    """대조군별 early_xcorr_max."""
    a = np.tile(dry_f_full[t0 + ms(5):t0 + ms(15)], (1, len(controls)))
    return _xcorr_columns(a, _stacked(controls), win).reshape(len(controls), 2).max(axis=1)


def early_xcorr_max(dry_f_full, sig, t0, win):
    """150~700Hz의 dry t0+5~15ms와 초기반사의 지연 xcorr_lo~xcorr_hi(기본 12~18ms) 정규화 상호상관 최댓값.

    dry_f_full은 직접음 시작부터 거른 배열이어야 한다(시작 경계 오차 방지).
    """
    a = dry_f_full[t0 + ms(5):t0 + ms(15)]
    return float(np.max(_xcorr_columns(a, sig[t0:t0 + ms(control_ms(win))], win)))


# ---------------------------------------------------------------- 전이 이론(기본 창에서 40~58ms)
def solve_transition(early_db, tail_db, cfg):
    """a~b ms 적분 = early_db, b ms+ 적분 = tail_db가 되는 초기 밀도와 후기 배율(기본 a=20, b=50)."""
    return dict(_solve_transition(early_db, tail_db, cfg))


@functools.lru_cache(maxsize=16)
def _solve_transition(early_db, tail_db, cfg):
    win = cfg.window
    spec = ir_spec(cfg)
    L = spec.n_out - T0_REF
    t_s = np.arange(L) / FS
    fade_t = out_fade(spec)[T0_REF:, 0]
    gate_t = ramp(t_s * 1000.0, win.a, win.a + GATE_FADE_MS)
    fin_t = np.sin(np.pi / 2.0 * np.clip((t_s * 1000.0 - win.fin_a) / (win.fin_b - win.fin_a), 0.0, 1.0))
    P_late_norm = (10.0 ** (np.maximum(envelope_db_for(t_s, cfg), -300.0) / 10.0)) * (fin_t ** 2) * (gate_t ** 2) * (fade_t ** 2)
    r_trans = ramp(t_s, win.trans_a / 1000.0, win.trans_b / 1000.0)
    at58 = float(np.interp(win.trans_b / 1000.0, t_s, P_late_norm))
    has_build = win.build_end > 0.0
    build = np.sqrt(ramp(t_s * 1000.0, win.a, win.build_end)) if has_build else None
    # 마스크 끝 뒤에는 초기 성분이 없어 밀도 = 후기다. 풀이 중에는 그 앞부분만 다시 계산한다
    m = int(np.searchsorted(t_s, win.mask_end / 1000.0))
    late_tail = float(np.sum(P_late_norm[m:]))

    def curves(v, n):
        P_early, scale_late = 10.0 ** v[0], 10.0 ** v[1]
        P_late_at_58 = scale_late * at58
        t, r, gate = t_s[:n], r_trans[:n], gate_t[:n]
        P_trans = 10.0 ** (((1.0 - r) * 10.0 * np.log10(P_early) + r * 10.0 * np.log10(P_late_at_58)) / 10.0)
        late = scale_late * P_late_norm[:n]
        head = P_early * (gate ** 2)
        if has_build:
            head = head * (build[:n] ** 2)
        target = np.where(t < win.trans_a / 1000.0, head, np.where(t <= win.trans_b / 1000.0, P_trans, late))
        early = np.where(t >= win.mask_end / 1000.0, 0.0, np.maximum(target - late, 0.0))
        return target, late, early

    def residual(v):
        _, late, early = curves(v, m)
        total = early + late
        return np.array([db(total[ms(win.a):ms(win.b)].sum() / FS) - early_db,
                         db((total[ms(win.b):].sum() + 10.0 ** v[1] * late_tail) / FS) - tail_db])

    width_guess = 0.020 if has_build else 0.028
    v = root(residual, np.array([np.log10(lin(early_db) / width_guess), np.log10(lin(tail_db) / 0.20)]),
             method="hybr", options={"xtol": 1e-14}).x
    for _ in range(500):  # 남은 오차는 교대 고정점으로 다듬는다
        err = residual(v)
        if np.abs(err).max() < 1e-10:
            break
        v = v - err / 10
    err = residual(v)
    if not np.abs(err).max() < 1e-8:
        raise RuntimeError(
            f"전이 비율 풀이 실패: early_db={early_db}, late_db={tail_db}, plateau_ms={cfg.plateau_ms}, "
            f"decay_t={cfg.decay_t}, 잔차 {err} dB. 이 조합은 {win.a}~{win.b}ms와 {win.b}ms+ 목표를 동시에 만족할 수 없습니다. "
            "권장 범위: early_db -7~-3, late_db -10~-4, plateau_ms 150~250, decay_t 0.5~1.0. "
            "early_db와 late_db의 차이를 줄이거나(예: early_db >= late_db - 14) 잔향 시간을 조절해 보세요")

    target, late, early = curves(v, L)
    total = early + late
    P_early, scale_late = float(10.0 ** v[0]), float(10.0 ** v[1])
    amp = np.sqrt(early / P_early)
    head = t_s < win.trans_a / 1000.0
    amp[head] = build[head] if has_build else 1.0  # 시작 게이트는 초기반사 신호에 이미 들어 있다
    amp[t_s >= win.mask_end / 1000.0] = 0.0
    part = lambda a, b=L: db(total[a:b].sum() / FS)
    return {
        "P_early": P_early, "scale_late": scale_late,
        "residual_db": float(np.abs(err).max()),
        "pre50": float(total[:ms(50)].sum() / FS), "post50": float(total[ms(50):].sum() / FS),
        "post80": float(total[ms(80):].sum() / FS),
        "e50_160_expected_db": part(ms(win.b), ms(160)),
        "e80_250_expected_db": part(ms(80), ms(250)),
        "e500_plus_expected_db": part(ms(500)),
        "early_20_50_ref": float(np.sum(amp[ms(win.a):ms(win.b)] ** 2)),
        "t": t_s, "env_early_amp": amp, "P_target": target, "P_late": late,
    }


def late_eff_len_s(cfg, trans):
    """초기 창 뒤 400ms까지 후기 밀도의 유효 길이(s). 짧을수록 리플과 구간 비의 통계 요동이 크다."""
    p = trans["P_late"][ms(cfg.window.late_eval_a):ms(400)]
    return float(np.sum(p) ** 2 / max(np.sum(p ** 2), 1e-30) / FS)


def ground_expected_dev(cfg, eq_info, trans):
    """의도한 감쇠(공기 흡수, 고역 감쇠)가 지상 평균 출력의 mid_rel 스펙트럼에 만드는 편차(dB, EQ_C).

    Renderer.expected_dev가 EQ의 _ground_mean과 같은 식으로 구해 eq_info에 담는다(is_extended일 때만).
    """
    value = eq_info.get("expected_dev_db")
    return np.zeros(len(EQ_C)) if value is None else np.asarray(value, dtype=np.float64)


# ---------------------------------------------------------------- 음색 EQ
def air_e_db(cfg):
    """초기반사에 더하는 공기 흡수 곡선(EQ_C, dB). 쓰지 않으면 None."""
    if not cfg.air_max_db < 0.0:
        return None
    return cfg.air_max_db * ramp(EQ_C, cfg.air_start_hz, 16000.0, log=True)


def min_phase_fir(gain_db, taps=2048):
    nfft = 1 << 14
    f = np.fft.rfftfreq(nfft, 1 / FS)
    g = np.interp(np.log2(np.maximum(f, 1.0)), np.log2(EQ_C), gain_db)
    ceps = sfft.irfft(g * np.log(10) / 20, nfft)
    w = np.zeros(nfft)
    w[0] = w[nfft // 2] = 1
    w[1:nfft // 2] = 2
    h = sfft.irfft(np.exp(sfft.rfft(ceps * w)), nfft)[:taps].copy()
    n = 256
    h[-n:] *= 0.5 + 0.5 * np.cos(np.pi * np.arange(n) / n)
    return h


def apply_fir(y, fir):
    return fftconvolve(y, fir[:, None], axes=0)[:len(y)]


def update_eq(eq_e, eq_l, Ty, T0, E, L, Dd):
    """지상 9채널 평균 스펙트럼으로 초기 EQ를 먼저, 남은 편차를 후기 EQ(1옥타브 평활)에 배분한다."""
    k_db = np.mean(10 * np.log10(Ty[EQ_MID])) - np.mean(10 * np.log10(T0[EQ_MID]))
    need = T0 * lin(k_db) - Ty
    low = EQ_C < 112  # 63~100Hz는 부스트 금지

    def settle(g, limit):
        g = np.clip(g - g[EQ_MID].mean(), -limit, limit)
        g[low] = np.minimum(g[low], 0)
        return g

    new_e = settle(eq_e + 10 * np.log10(np.maximum(E + need, 0.1 * E) / E), EQ_EARLY_MAX)
    r = 10 * np.log10(E * lin(new_e - eq_e) / Dd)
    excess = np.maximum(r - (r[EQ_MID].mean() + EARLY_CAP_DB - 0.1), 0)
    new_e = np.clip(new_e - excess, -EQ_EARLY_MAX, EQ_EARLY_MAX)
    E_after = E * lin(new_e - eq_e)
    rest = need - (E_after - E)
    raw_l = eq_l + 10 * np.log10(np.maximum(L + rest, 0.1 * L) / L)
    new_l = settle(gaussian_filter1d(raw_l, sigma=1.0, mode="nearest"), EQ_LATE_MAX)
    r = 10 * np.log10(E_after / Dd)
    info = {"k_db": float(k_db), "early_over_direct_rel_mid_db": (r - r[EQ_MID].mean()).tolist()}
    return new_e, new_l, info


# ---------------------------------------------------------------- 캘리브레이션
def channel_targets(cfg):
    """13채널 공통 목표(직접음 대비)."""
    tail_db = cfg.late_db
    return {"E": lin(cfg.early_db), "T_tail": lin(tail_db), "low": lin(tail_db) * lin(cfg.low_rel_db),
            "e20_50_db": cfg.early_db, "tail_50_plus_db": tail_db}


def channel_targets_for(cfg, delta_db=0.0):
    """channel_targets의 초기/후기/저역 목표를 delta_db만큼 올린 것."""
    if delta_db == 0.0:
        return channel_targets(cfg)
    early_db, tail_db = cfg.early_db + delta_db, cfg.late_db + delta_db
    return {"E": lin(early_db), "T_tail": lin(tail_db), "low": lin(tail_db) * lin(cfg.low_rel_db),
            "e20_50_db": early_db, "tail_50_plus_db": tail_db}


def scale_transition(trans, delta_db=0.0):
    """전이 이론의 반사 전력을 delta_db만큼 동차로 올린다. 시간축과 초기 포락선 모양은 그대로다."""
    if delta_db == 0.0:
        return trans
    g = lin(delta_db)
    out = dict(trans)
    for key in ("P_early", "scale_late", "pre50", "post50", "post80", "P_target", "P_late"):
        out[key] = trans[key] * g
    for key in ("e50_160_expected_db", "e80_250_expected_db", "e500_plus_expected_db"):
        out[key] = trans[key] + delta_db
    return out


def channel_compensation(x, t0s, cfg, plan, trans_base):
    """가까운 귀 DRR 보정의 채널별 (k_db, delta_db, scale).

    k는 원본 직접음(t0+5ms까지, 500Hz~2kHz)의 가까운 귀 에너지 쏠림이고 좌우 쌍은 평균을 쓴다.
    scale은 반사를 delta만큼 올려도 채널의 총 에너지가 유지되는 출력 배율이다.
    """
    def measure(c):
        if plan.role[c] in ("center", "ceiling"):
            return 0.0
        e = ear_mid_head(np.ascontiguousarray(plan.pair(x, c)), t0s[c] + ms(5))
        i = ipsi_index(plan.az[c])
        return max(0.0, float(10 * np.log10(max(2 * e[i] / max(e[i] + e[1 - i], 1e-30), 1e-30))))

    k_db = {c: measure(c) for c in plan.active}
    for left, right in plan.lr_pairs:
        k_db[left] = k_db[right] = 0.5 * (k_db[left] + k_db[right])

    def weight(c):
        if plan.role[c] == "front":
            return cfg.front_comp
        if plan.role[c] == "side_rear":
            return cfg.side_comp if abs(plan.az[c]) <= 110.0 else 0.5 * cfg.side_comp
        return 0.0

    off = cfg.side_comp == 0.0 and cfg.front_comp == 0.0
    r = trans_base["pre50"] + trans_base["post50"]
    delta_db, scale = {}, {}
    for c in plan.active:
        delta = 0.0 if off else float(min(weight(c) * k_db[c], COMP_MAX_DB))
        delta_db[c] = delta
        scale[c] = 1.0 if delta == 0.0 else 10 ** (-10 * math.log10((1.0 + r * lin(delta)) / (1.0 + r)) / 20.0)
    return k_db, delta_db, scale


def _band_weight(key):
    """NFFT_AN 스펙트럼의 내적으로 sosfiltfilt 에너지를 구하는 가중치(Parseval). 반환: (빈 수, 가중치)."""
    f = np.fft.rfftfreq(NFFT_AN, 1 / FS)
    # 이 주파수 위는 |H|^4 < 1e-16이므로 응답을 계산하지 않는다
    limit = int(np.searchsorted(f, {"mid": 14000.0, "low": 2000.0}[key]))
    w = np.abs(sosfreqz(SOS[key], worN=f[:limit], fs=FS)[1]) ** 4
    count = int(np.nonzero(w > 1e-16)[0][-1]) + 1
    w = w * 2.0 / NFFT_AN
    w[0] /= 2
    return count, w[:count, None]


_WEIGHTS = {key: _band_weight(key) for key in ("mid", "low")}


def _cross(X, Y, key):
    """귀별 sum_n f(x)[n] * f(y)[n] (f는 대역 필터). X, Y는 rfft(x, NFFT_AN)."""
    count, w = _WEIGHTS[key]
    a, b = X[:count], Y[:count]
    return np.sum((a.real * b.real + a.imag * b.imag) * w, axis=0)


def _head_lengths(t0, win):
    """(mid, low) 대역을 직접 거르는 앞부분 길이. b+35ms의 리미터 구간과 필터 여유를 담는다."""
    return t0 + ms(win.b + 80.0), t0 + ms(win.b + 160.0)


class DryBasis:
    """직접음에서 나오는 캘리브레이션 자료. dry가 바뀌면 다시 만든다."""

    def __init__(self, dry, t0, win, spec=STANDARD_IR, exact_tail=False):
        self.f = dry * out_fade(spec)
        # b ms 뒤의 직접음 에너지. 전체에서 앞부분을 빼면 작은 값이 상쇄 오차에 묻혀 직접 잰다
        self.tail_energy = None
        if exact_tail:
            lo = t0 + ms(win.b)
            self.tail_energy = {key: float(np.sum(bp(self.f, key)[lo:] ** 2)) for key in ("mid", "low")}
        hm, hl = _head_lengths(t0, win)
        self.head = {"mid": bp(self.f[:hm], "mid"), "low": bp(self.f[:hl], "low")}
        self.X = sfft.rfft(self.f, NFFT_AN, axis=0)
        self.self_total = {k: _cross(self.X, self.X, k) for k in ("mid", "low")}
        self.lo = max(0, t0 + ms(win.a) - ms(35))
        self.hi = min(spec.n_out, t0 + ms(win.b) + ms(35))
        self.peak = bp(dry[self.lo:self.hi], "peak")


@functools.lru_cache(maxsize=64)
def _late_window(t0, cfg):
    """late_mask * 출력 페이드. 캐시된 배열이므로 고치지 말 것."""
    return late_mask(t0, cfg) * out_fade(ir_spec(cfg))


class LateBasis:
    """정상 상태 후기 (main, low)에 포락선을 곱한 캘리브레이션 자료."""

    def __init__(self, main, low, t0, cfg, delta_info=None):
        self.main, self.low = main, low
        spec = ir_spec(cfg)
        fade_b = spec.fade_b
        window, used = _late_window(t0, cfg), slice(t0, fade_b)  # 밖은 0이다
        self.m, self.l = np.zeros((spec.n_out, 2)), np.zeros((spec.n_out, 2))
        np.multiply(main[used], window[used], out=self.m[used])
        np.multiply(low[used], window[used], out=self.l[used])
        if delta_info is not None:  # 고역 감쇠 차분(main 성분에만 있다)
            start, delta = delta_info
            self.m[start:fade_b] += delta
        hm, hl = _head_lengths(t0, cfg.window)
        self.head = {}
        for key, end in (("mid", hm), ("low", hl)):
            f = bp(np.concatenate([self.m[:end], self.l[:end]], axis=1), key)
            self.head[key] = (f[:, :2], f[:, 2:])
        # 교차항과 스펙트럼용이라 float32(-140dB)로 충분하다. 직접음(DryBasis.X)은 상쇄 때문에 float64를 쓴다
        both = np.empty((fade_b, 4), np.float32)
        both[:, :2], both[:, 2:] = self.m[:fade_b], self.l[:fade_b]
        spec = sfft.rfft(both, NFFT_AN, axis=0)
        self.Xm, self.Xl = spec[:, :2], spec[:, 2:]
        self.total = {k: (_cross(self.Xm, self.Xm, k), _cross(self.Xm, self.Xl, k), _cross(self.Xl, self.Xl, k))
                      for k in ("mid", "low")}
        self._cross_dry, self._peak = {}, {}  # 키가 객체를 붙들고 있으므로 id가 재사용되지 않는다

    def cross_dry(self, dry, key):
        """(<dry, main>, <dry, low>). 같은 후기에 대한 flatten/올패스 재시도가 함께 쓴다."""
        value = self._cross_dry.get((dry, key))
        if value is None:
            value = self._cross_dry[dry, key] = (_cross(dry.X, self.Xm, key), _cross(dry.X, self.Xl, key))
        return value

    def peak(self, lo, hi):
        """[lo, hi) 구간 (main, low)의 500Hz~4kHz 신호."""
        value = self._peak.get((lo, hi))
        if value is None:
            f = bp(np.concatenate([self.m[lo:hi], self.l[lo:hi]], axis=1), "peak")
            value = self._peak[lo, hi] = (f[:, :2], f[:, 2:])
        return value


def _gram(dry, late, early_head, key, lo, hi):
    """[lo, 끝) 구간의 4x4 Gram(양귀 평균). 순서는 dry, early, main, low. hi가 있으면 [lo, hi)."""
    F = (dry.head[key], early_head, *late.head[key])
    if hi is not None:
        M = np.stack([f[lo:hi].ravel() for f in F])
        return (M @ M.T) / 2
    G = np.zeros((4, 4))
    n = len(early_head)
    dm, dl = late.cross_dry(dry, key)
    totals = {(0, 0): dry.self_total[key], (0, 2): dm, (0, 3): dl,
              (2, 2): late.total[key][0], (2, 3): late.total[key][1], (3, 3): late.total[key][2]}
    rest = (0, 2, 3)
    head = np.stack([F[i][:lo].ravel() for i in rest])
    head = head @ head.T
    for a, i in enumerate(rest):
        for b, j in enumerate(rest[a:], start=a):
            G[i, j] = G[j, i] = (float(np.sum(totals[i, j])) - head[a, b]) / 2
    # early는 앞부분 밖이 0이다
    G[1, :] = G[:, 1] = (np.stack([f[lo:n].ravel() for f in F]) @ F[1][lo:n].ravel()) / 2
    if dry.tail_energy is not None:
        G[0, 0] = dry.tail_energy[key] / 2
    return G


def _quad(G, a):
    return float(a @ G @ a)


def _solve_gains(grams, targets, start, g_e_max, allow_low_clamp=False):
    """양의 해 (g_e, g_l, g_lo)를 좌표별 2차 방정식 반복으로 푼다. 반환: (이득, low_clamped). 양의 해가 없으면 None.

    allow_low_clamp면 저역만은 양의 해가 없을 때 목표에 가장 가까운 0 이상의 이득에 고정한다.
    """
    low_clamped = False
    a = np.array([1.0, *start])
    for _ in range(60):
        moved = 0.0
        for i, (G, want) in enumerate(zip(grams, targets), start=1):
            old, a[i] = a[i], 0.0
            A, B, C = G[i, i], float(G[i] @ a), _quad(G, a) - want
            disc = B * B - A * C
            x = (-B + np.sqrt(disc)) / A if A > 0 and disc >= 0 else None
            solved = x is not None and x > 0
            if not solved:
                if not (allow_low_clamp and i == 3 and A > 0):
                    return None
                x = max(0.0, -B / A)
            if i == 3:
                low_clamped = not solved
            if i == 1:
                x = min(x, g_e_max)
            a[i] = x
            moved = max(moved, abs(x - old) / max(x, 1e-30))
        if moved < 1e-7:
            break
    return a[1:], low_clamped


def limit_gain(dry_peak, syn, a, b, dref, peak, syn_peak=None):
    """[a, b) 구간의 1ms 정점이 한계를 넘는 곳의 합성 성분 공통 이득.

    dry_peak는 500Hz~4kHz로 거른 직접음, syn은 같은 구간의 합성 성분, syn_peak는 syn을 이미 거른 값(선택)이다.
    반환: (이득 (n,), 이득을 건 합의 [a, b) 정점(dB)). 첫 검사에서 한계 이하면 필터를 돌리지 않는다.
    """
    w = ms(1)
    limit = lin(peak - 0.1)
    s0, s1 = max(0, a - w), min(len(syn), b + w)  # 1ms 평활에 필요한 구간
    r0, r1 = max(0, a - 2 * w), min(len(syn), b + 2 * w)  # 이득이 1이 아닐 수 있는 구간
    total = np.ones(len(syn))
    filtered = bp(syn, "peak") if syn_peak is None else syn_peak
    f0, f1 = max(0, r0 - ms(15)), min(len(syn), r1 + ms(15))  # 다시 거를 구간(필터 감쇠 여유 15ms)
    offset = 0
    for it in range(11):
        v = dry_peak[s0:s1] + filtered[s0 - offset:s1 - offset]
        e = uniform_filter1d(v * v, w, axis=0, mode="constant")[a - s0:b - s0] * w / dref
        top = e.max()
        if top <= limit * LIMIT_SLACK or it == 10:
            break
        over = np.zeros(r1 - r0)
        over[a - r0:b - r0] = np.max(e, axis=1) / limit
        g = np.maximum(1 / np.sqrt(np.maximum(over, 1)), 0.4)
        g = uniform_filter1d(minimum_filter1d(g, 2 * w + 1), w)
        total[r0:r1] *= g
        filtered, offset = bp(syn[f0:f1] * total[f0:f1, None], "peak"), f0
    return total, db(top)


def _filtered_delta(dry, delta, key, margin, end):
    """[dry.lo, dry.hi)의 변화분만 거른다. 반환: (시작, 끝, 거른 (끝 - 시작, 열))."""
    r0, r1 = max(0, dry.lo - margin), min(end, dry.hi + margin)
    padded = np.zeros((r1 - r0, delta.shape[1]))
    padded[dry.lo - r0:dry.hi - r0] = delta
    return r0, r1, bp(padded, key)


def _limiter_spans(t0, win):
    """(대역, 필터 여유, 앞부분 길이, ((Gram 번호, 창 시작, 창 끝), ...))."""
    wa, wb = t0 + ms(win.a), t0 + ms(win.b)
    hm, hl = _head_lengths(t0, win)
    return (("mid", ms(40), hm, ((0, wa, wb), (1, wb, hm))), ("low", ms(120), hl, ((2, wb, hl),)))


def _limited_grams(grams, dry, late, early, early_heads, total, t0, win, skip_low=False):
    """리미터 이득 total(구간 [dry.lo, dry.hi))이 걸린 Gram. 변화분 (total - 1) * 합성만 국소로 거른다.

    early_heads는 {"mid", "low"}별로 거른 early 앞부분이다. skip_low면 저역 Gram은 그대로 둔다.
    """
    lo, hi = dry.lo, dry.hi
    if np.all(total == 1.0):
        return grams
    gain = (total - 1.0)[:, None]
    deltas = np.concatenate([early[lo:hi] * gain, late.m[lo:hi] * gain, late.l[lo:hi] * gain], axis=1)
    out = list(grams)
    for key, margin, end, spans in _limiter_spans(t0, win):
        if skip_low and key == "low":
            continue
        r0, r1, fd = _filtered_delta(dry, deltas, key, margin, end)
        heads = (dry.head[key], early_heads[key], *late.head[key])
        for n, w0, w1 in spans:
            a, b = max(w0, r0), min(w1, r1)
            if b <= a:
                continue
            F = [h[a:b] for h in heads]
            D = [None, *(fd[a - r0:b - r0, 2 * k:2 * k + 2] for k in range(3))]
            G = grams[n].copy()
            for i in range(4):
                for j in range(i, 4):
                    value = 0.0
                    if D[j] is not None:
                        value += float(np.sum(F[i] * D[j]))
                    if D[i] is not None:
                        value += float(np.sum(D[i] * F[j]))
                    if D[i] is not None and D[j] is not None:
                        value += float(np.sum(D[i] * D[j]))
                    G[i, j] += value / 2
                    G[j, i] = G[i, j]
            out[n] = G
    return out


def late_early_head(early, key, end):
    """early(앞부분 배열)를 end 길이의 대역 신호로."""
    padded = np.zeros((end, 2))
    n = min(end, len(early))
    padded[:n] = early[:n]
    return bp(padded, key)


def calibrate(dry, early, late, t0, tg, D, Dlo, dref, trans, win, peak, abort_lim_db=None, cache=None,
              allow_low_clamp=False):
    """합산 출력 기준으로 초기(a~b ms), b ms+, 저역 이득을 맞춘다(기본 a=20, b=50).

    dry는 DryBasis, early는 앞부분 배열, late는 LateBasis다. cache는 이 early에만 쓰는 dict(선택)다.
    allow_low_clamp면 저역 목표가 물리 하한보다 낮을 때 저역 이득을 고정하고 저역 오차를 수렴 판정에서 뺀다.
    반환: ((g_e, g_l, g_lo), 리미터 이득(구간 [dry.lo, dry.hi)), 기록).
    """
    Te, Tt = tg["E"] * D, tg["T_tail"] * D
    Tlo = tg["low"] * Dlo
    targets = (Te, Tt, Tlo)
    wa, wb = t0 + ms(win.a), t0 + ms(win.b)
    hm, hl = _head_lengths(t0, win)
    cache = {} if cache is None else cache
    cache_key = ("calibrate", t0, dry.lo, dry.hi)
    if cache_key not in cache:
        cache[cache_key] = ({"mid": late_early_head(early, "mid", hm), "low": late_early_head(early, "low", hl)},
                            bp(early[dry.lo:dry.hi], "peak"))
    heads, early_peak = cache[cache_key]
    grams = [_gram(dry, late, heads["mid"], "mid", wa, wb), _gram(dry, late, heads["mid"], "mid", wb, None),
             _gram(dry, late, heads["low"], "low", wb, None)]

    E2, Elo = grams[0][1, 1], grams[2][3, 3]
    if not E2 > 1e-30:
        raise RuntimeError("초기반사 에너지가 없습니다. --early-mode synthetic을 사용하세요")
    theory_e = np.sqrt(trans["P_early"] * D / FS)
    theory_l = np.sqrt(trans["scale_late"] * D / FS)
    g_e_max = 3 * np.sqrt(Te / E2)
    start = (theory_e, theory_l, np.sqrt(Tlo / max(Elo, 1e-30)))

    lo, hi = dry.lo, dry.hi
    early_seg, main_seg, low_seg = early[lo:hi], late.m[lo:hi], late.l[lo:hi]
    main_peak, low_peak = late.peak(lo, hi)
    spans = _limiter_spans(t0, win)

    skipped = False  # 마지막 limited()가 저역 변화분을 생략했는지

    def limited(g, exact=False):
        """(리미터 이득, 정점 dB, 리미터를 건 (초기, b+, 저역) 에너지).

        exact가 아니면, 변화분이 b ms 뒤에 없고 감쇠가 0.3dB 이하일 때 저역 변화분을 생략한다.
        """
        nonlocal skipped
        skipped = False
        syn = g[0] * early_seg + g[1] * main_seg + g[2] * low_seg
        total, peak_db = limit_gain(dry.peak, syn, wa - lo, wb - lo, dref, peak,
                                    g[0] * early_peak + g[1] * main_peak + g[2] * low_peak)
        a = np.array([1.0, *g])
        values = [_quad(M, a) for M in grams]
        if not np.all(total == 1.0):  # 이득을 맞춘 합의 변화분(2열)만 거른다
            delta = syn * (total - 1.0)[:, None]
            for key, margin, end, windows in spans:
                if key == "low" and not exact and not np.any(delta[wb - lo:]) and reduction(g, values) <= 0.3:
                    skipped = True
                    continue
                r0, r1, fd = _filtered_delta(dry, delta, key, margin, end)
                F = (dry.head[key], heads[key], *late.head[key])
                for n, w0, w1 in windows:
                    x, y = max(w0, r0), min(w1, r1)
                    if y > x:
                        d = fd[x - r0:y - r0]
                        s = F[0][x:y] + g[0] * F[1][x:y] + g[1] * F[2][x:y] + g[2] * F[3][x:y]
                        values[n] += float(np.sum(d * (2 * s + d))) / 2
        return total, peak_db, values

    def reduction(g, values):
        """리미터가 줄인 초기 에너지(dB)."""
        return db(_quad(grams[0], np.array([1.0, *g])) / values[0])

    def overloaded(g, values):
        return abort_lim_db is not None and reduction(g, values) > abort_lim_db

    low_clamped = False  # 채택한 마지막 풀이의 상태

    def ok(values):
        return (max(abs(db(values[0] / Te)), abs(db(values[1] / Tt))) < 0.03
                and (low_clamped or abs(db(values[2] / Tlo)) < 0.15))

    solved = _solve_gains(grams, targets, start, g_e_max, allow_low_clamp)
    if solved is None:
        g = np.array(start)
    else:
        g, low_clamped = np.array(solved[0]), solved[1]
    converged, iterations = False, 0
    total, peak_db, values = limited(g)
    aborted = overloaded(g, values)
    while not aborted and iterations < 4 and not ok(values):
        skip_low = abs(db(values[2] / _quad(grams[2], np.array([1.0, *g])))) < 0.05
        G = _limited_grams(grams, dry, late, early, heads, total, t0, win, skip_low)  # 다시 풀 때만 4x4를 만든다
        solved = _solve_gains(G, targets, g, g_e_max, allow_low_clamp)
        if solved is None:
            break
        g, low_clamped = solved
        total, peak_db, values = limited(g)
        iterations += 1
        aborted = overloaded(g, values)
    if skipped:  # 수렴 확인은 저역까지 정확히 한다
        total, peak_db, values = limited(g, exact=True)
    converged, truncated = ok(values), False
    if not converged and not aborted:  # 0.7제곱 감쇠 갱신
        def step(want, got, own):
            return float(np.clip(np.sqrt(max(1 + (want - got) / (own + 1e-30), 0.05)), 0.8, 1.25))

        g_e, g_l, g_lo = g
        for _ in range(4 if abort_lim_db is not None else 12):  # 비최종 후보는 짧게 맞춘다
            new = np.array([min(g_e * step(Te, values[0], g_e ** 2 * grams[0][1, 1]) ** 0.7, g_e_max),
                            g_l * step(Tt, values[1], g_l ** 2 * grams[1][2, 2]) ** 0.7,
                            g_lo if low_clamped else
                            g_lo * step(Tlo, values[2], g_lo ** 2 * grams[2][3, 3]) ** 0.7])
            moved = np.max(np.abs(new - g) / (g + 1e-30))
            if moved < 5e-4:
                break
            g = new
            g_e, g_l, g_lo = g
            total, peak_db, values = limited(g)
            iterations += 1
            if ok(values):
                break
        else:
            truncated = abort_lim_db is not None
        if skipped:
            total, peak_db, values = limited(g, exact=True)
        converged = ok(values)
        truncated = truncated and not converged

    g_e, g_l, g_lo = (float(v) for v in g)
    Ae, At, Alo = values
    info = {
        "gain_early": g_e, "gain_late": g_l, "gain_low": g_lo,
        "converged": bool(converged), "iterations": iterations,
        "err_20_50_db": db(Ae / Te), "err_50_plus_db": db(At / Tt), "err_low_db": db(Alo / Tlo),
        "low_clamped": bool(low_clamped),
        "limiter_reduction_db": reduction((g_e, g_l, g_lo), values), "aborted": bool(aborted),
        "truncated": bool(truncated),
        "peak_20_50_db": peak_db,
        "g_early_rel_theory_db": db((g_e / theory_e) ** 2),
        "g_late_rel_theory_db": db((g_l / theory_l) ** 2),
    }
    return (g_e, g_l, g_lo), total, info


# ---------------------------------------------------------------- 채널 배치
class ChannelPlan:
    """레이아웃과 활성 방향 채널에서 만든 처리 순서와 묶음. 기본 9.1.4에서는 모듈 상수와 같은 순서다."""

    def __init__(self, layout, speakers):
        self.layout = layout
        self.active = [s.name for s in speakers]
        self.spk = {s.name: s for s in speakers}
        self.az = {s.name: s.az_deg for s in speakers}
        self.el = {s.name: s.el_deg for s in speakers}
        self.role = {s.name: s.role for s in speakers}
        self.seed_id = {s.name: layouts.canonical_seed_id(s.name) for s in speakers}
        self.ground = [c for c in self.active if self.role[c] != "ceiling"]
        self.ceil = [c for c in self.active if self.role[c] == "ceiling"]
        if not self.ground:
            self.ground, self.ceil = list(self.active), []
        groups = layouts.group_pairs(speakers)
        self.fit_groups = [[s.name for s in g] for g in groups]
        self.lr_pairs = [(g[0].name, g[1].name) for g in groups if len(g) == 2]
        self.has_front_pair = "FL" in self.active and "FR" in self.active

    def pair(self, x, c):
        """(N, 2) 두 귀 신호. 인접 트랙이면 원본과 같은 뷰를 돌려준다."""
        return self.spk[c].pair(x)

    def is_center(self, c):
        return self.role[c] == "center"

    def hpf(self, c):
        return 170 if self.is_center(c) else 120

    def mid_pair_order(self):
        """(전방 쌍, 측후방 쌍, 나머지 쌍). 측후방 쌍은 실행 중에 직접음 ILD 순으로 다시 정렬한다."""
        front = [p for p in self.lr_pairs if self.role[p[0]] == "front"]
        side_names = [("BL", "BR"), ("WL", "WR"), ("SL", "SR")]
        side = [p for p in side_names if p in self.lr_pairs]
        side += [p for p in self.lr_pairs if self.role[p[0]] == "side_rear" and p not in side]
        ceil_names = [("TFL", "TFR"), ("TSL", "TSR"), ("TBL", "TBR")]
        rest = [p for p in ceil_names if p in self.lr_pairs]
        rest += [p for p in self.lr_pairs if p not in front and p not in side and p not in rest]
        return front, side, rest


# ---------------------------------------------------------------- 합성 준비
@functools.lru_cache(maxsize=8)
def _late_fir(eq_bytes):
    """후기 EQ(float64 바이트열)의 최소위상 FIR. 채널이 함께 쓴다."""
    return min_phase_fir(np.frombuffer(eq_bytes))


class Synth:
    """채널별 직접음, HRTF 기저, 초기, 후기 원신호."""

    def __init__(self, x, t0s, cfg, plan, early_modes, progress=None, pool=None):
        self.x, self.t0s = x, t0s
        self.cfg, self.plan, self.early_modes = cfg, plan, early_modes
        self.log = progress if progress is not None else (lambda message: None)
        self.pool = Pool(1) if pool is None else pool
        self.spec = ir_spec(cfg)
        self.trans_base = solve_transition(cfg.early_db, cfg.late_db, cfg)  # 시드 점수용 후기 이론
        r_m = acoustics.estimate_room(cfg)["distance_m"]  # 저역 ILD 목표의 음원 거리
        active = plan.active
        self.dry, self.lp_info, self.D, self.Dlo, self.dref, self._basis = {}, {}, {}, {}, {}, {}
        self.mid_gains = {c: np.zeros(2) for c in active}
        self._orig_20_100 = {}  # 채널별 원본 20~100Hz 에너지

        def prepare_channel(c):
            t0 = t0s[c]
            pair = np.ascontiguousarray(plan.pair(x, c))
            dry_raw, xhp, parts = split_direct(pair, t0, cfg.window)
            ild_info, low_gains = correct_low_ild(dry_raw, t0, plan.az[c], plan.el[c], plan.is_center(c), r_m,
                                                  enabled=cfg.low_ild)
            state = self._dry_state(c, dry_raw, low_gains, np.zeros(2), pair)
            return {"dry_raw": dry_raw, "kernel": kernel_of(xhp, t0),  # 원본에서 뽑으므로 dry 갱신 뒤에도 그대로
                    "sources": early_sources(parts, t0, cfg.window), "ild_info": ild_info,
                    "low_gains": low_gains, "dry": state, "target": self._target_stats(c, pair),
                    "input_mid": ear_mid(pair)}

        prepared = dict(zip(active, self.pool.map(prepare_channel, active)))
        for c in active:
            self.log(f"  직접음 {c}")
            self._set_dry(c, prepared[c]["dry"])
        self.dry_raw = {c: prepared[c]["dry_raw"] for c in active}
        self.kernels = {c: prepared[c]["kernel"] for c in active}
        self.ild_info = {c: prepared[c]["ild_info"] for c in active}
        self.low_gains = {c: prepared[c]["low_gains"] for c in active}
        self.sources = {c: prepared[c]["sources"] for c in active}
        self.dry_low = {c: self.dry[c] for c in active}  # 저역 단독 보정 기준
        # 중역 ILD 판정이 거듭 쓰는 귀별 500Hz~2kHz 에너지(저역 단독 직접음, 원본)
        self.low_mid = {c: self._basis[c].self_total["mid"] for c in active}
        self.input_mid = {c: prepared[c]["input_mid"] for c in active}

        target, self.target_mode = self.make_target({c: prepared[c]["target"] for c in active})
        self.target = target
        self.w, self.winfo = fit_weights(self.kernels, target, plan)
        self.projector = Projector(target, self.spec.stat_n)
        self.oct_rho, self.r_eq = build_freq_decay_tables(self.projector, cfg, self.trans_base)
        self._prepare_raw()
        self._early, self._early_cache = {}, {c: {} for c in active}
        self._late, self._flat = {}, {}  # _flat: 후기 EQ 없이 만든 (main, low, delta_info). late_basis가 다시 쓴다
        self.stats, self.proj_info = {}, {}
        self.scores = {c: {} for c in active}
        self.seeds, self.seed_info = {}, {}
        # low_repr는 select_seeds()가 seed 0의 투영을 만든 뒤 확정한다
        self.low_repr, self.low_repr_mode, self.low_repr_estimate = LOW_REPR, "default", None

    # ---- 직접음
    def _fir_direct(self, dry_raw, low_gains, mid_gains, n=None):
        """dry_raw에 저역+중역 합산 FIR을 한 번 적용한 앞 n샘플(생략 시 전체)."""
        if not (np.any(low_gains) or np.any(mid_gains)):
            return dry_raw[:n]
        return apply_fir_zero_phase(dry_raw, ild_fir_combined(low_gains, mid_gains), n)

    def _dry_state(self, c, dry_raw, low_gains, mid_gains, pair):
        """합산 FIR -> 120Hz 재분할 -> 꼬리 감쇠 -> 기준 에너지."""
        t0 = self.t0s[c]
        dry_ild = self._fir_direct(dry_raw, low_gains, mid_gains)
        dry_re = resplit_120(dry_ild, t0, self.cfg.window)
        if c not in self._orig_20_100:
            self._orig_20_100[c] = energy_20_100(pair)
        dry, info = damp_lp_tail(c, dry_re, dry_ild, pair, t0, self._orig_20_100[c])
        head = dry[:t0 + ms(320)]
        return {"dry": dry, "lp_info": info, "D": energy(bp(head, "mid"), 0, t0 + ms(5)),
                "Dlo": energy(bp(head, "low"), 0, t0 + ms(min(15.0, self.cfg.window.a))), "dref": energy(bp(head, "peak"), 0, t0 + ms(5)),
                "basis": DryBasis(dry, t0, self.cfg.window, self.spec, exact_tail=self.cfg.is_extended)}

    def _set_dry(self, c, state):
        self.dry[c], self.lp_info[c] = state["dry"], state["lp_info"]
        self.D[c], self.Dlo[c], self.dref[c] = state["D"], state["Dlo"], state["dref"]
        self._basis[c] = state["basis"]

    def update_dry(self, channels):
        """중역 보정 이득이 바뀐 채널의 직접음을 다시 만든다."""
        def build(c):
            return self._dry_state(c, self.dry_raw[c], self.low_gains[c], self.mid_gains[c],
                                   np.ascontiguousarray(self.plan.pair(self.x, c)))

        for c, state in zip(channels, self.pool.map(build, channels)):
            self._set_dry(c, state)

    def basis(self, c):
        return self._basis[c]

    def fit_mid(self, c, target_db):
        """t0+5ms까지의 500Hz~2kHz 귀별 이득이 target_db가 되는 명령 이득."""
        t0 = self.t0s[c]
        end, n = t0 + ms(5), t0 + ms(32)

        def measure(mid_gains):
            return ear_mid_head(self._fir_direct(self.dry_raw[c], self.low_gains[c], mid_gains, n), end)

        base = measure(np.zeros(2))
        cmd = np.array(target_db, dtype=float)
        for _ in range(3):
            err = target_db - 10 * np.log10(measure(cmd) / base)
            if np.abs(err).max() < 0.003:
                break
            cmd = cmd + err
        return cmd

    # ---- 후기 목표
    def _target_stats(self, c, pair):
        """(반향이 충분한지, 30~300ms 대역 통계)."""
        t0 = self.t0s[c]
        m = bp(pair[:t0 + ms(250)], "mid")
        valid = db(energy(m, t0 + ms(30), t0 + ms(150)) / max(energy(m, 0, t0 + ms(5)), 1e-30)) >= -25.0
        return valid, band_stats(segment(pair, t0 + ms(30), t0 + ms(300), ms(10)))

    def make_target(self, measured):
        """후기 크기/IC 목표. 반향이 있는 지상 채널 -> 전체 유효 채널 -> HRTF 커널 순으로 쓴다."""
        plan = self.plan
        usable = [c for c in plan.active if measured[c][0]]
        chosen = [c for c in plan.ground if c in usable]
        mode = "ground"
        if not chosen:
            chosen, mode = usable, "all_valid"
        target = [np.zeros(len(AN_C)) for _ in range(3)]
        if chosen:
            for c in chosen:
                st = measured[c][1]
                for i in range(3):
                    target[i] += st[i] / len(chosen)
            return target, mode

        groups = plan.fit_groups
        v = area_weights(plan)
        M = np.array([[1.0 if c in p else 0.0 for p in groups] for c in plan.active])
        w = M @ v
        w = w / w.sum()
        pl, pr = np.zeros(len(AN_C)), np.zeros(len(AN_C))
        for i, c in enumerate(plan.active):
            st = band_stats(self.kernels[c])
            pl += w[i] * st[0]
            pr += w[i] * st[1]
        return [pl, pr, np.sinc(2 * AN_C * 0.18 / 343) * np.sqrt(pl * pr)], "kernel_fallback"

    # ---- 초기 반사
    def early(self, c, ap_seed, flatten_idx):
        """(시간 포락선 전 초기반사, 보조 자료). 앞부분 길이다."""
        key = (c, ap_seed, flatten_idx)
        if key not in self._early:
            plan = self.plan
            if self.early_modes[c] == "synthetic":
                from . import early_fallback  # 순환 import 방지
                dirs = {n: (plan.az[n], plan.el[n]) for n in plan.active}
                er, noap, info = early_fallback.synthetic_early(
                    c, self.kernels, self.winfo["weights"], plan.active, dirs, self.t0s[c], ap_seed,
                    EARLY_FLATTENS[flatten_idx], self.cfg.base_seed, self.cfg.window)
                self._early[key] = (er, {"noap": noap, "info": info})
            else:
                self._early[key] = _shifted_early(
                    self.sources[c], self.t0s[c], ap_seed, EARLY_FLATTENS[flatten_idx], self.cfg.base_seed,
                    plan.seed_id[c], self.early_modes[c] == "ceil", plan.hpf(c), self.cfg.window,
                    self._early_cache[c])
        return self._early[key]

    # ---- 후기 원신호
    def _prepare_raw(self):
        """HRTF 합산(280Hz 위)과 확산 상관 저역을 더한 잡음의 주파수별 2x2 공분산을 촐레스키 분해한다."""
        active = self.plan.active
        K = np.stack([self.kernels[c] for c in active], 1) * np.sqrt(self.w)[None, :, None]  # (탭, 버스, 귀)
        KF = sfft.rfft(K.astype(np.float32), self.spec.stat_n, axis=0)
        a = np.sum(np.abs(KF[:, :, 0]) ** 2, axis=1)
        c = np.sum(np.abs(KF[:, :, 1]) ** 2, axis=1)
        b = np.sum(KF[:, :, 0] * np.conj(KF[:, :, 1]), axis=1)
        f = _stat_tables(self.spec.stat_n)[0]
        ic = np.sinc(2 * f * 0.18 / 343)  # 확산음장 IC, d=0.18m
        r = ramp(f, 180, 280, log=True)
        low = (1 - r) * ramp(f, 120, 150)
        band = (f >= 180) & (f <= 225)
        scale2 = np.sum(a[band] + c[band]) / (2.0 * np.count_nonzero(band))
        a = r ** 2 * a + scale2 * low ** 2
        c = r ** 2 * c + scale2 * low ** 2
        b = r ** 2 * b + scale2 * low ** 2 * ic
        l00 = np.sqrt(a)
        inv = np.divide(1.0, l00, out=np.zeros_like(l00), where=l00 > 0)
        l10 = np.conj(b) * inv
        l11 = np.sqrt(np.maximum(c - np.abs(l10) ** 2, 0.0))
        self._chol = (l00.astype(np.float32), l10.astype(np.complex64), l11.astype(np.float32))

    def raw_comb(self, c, seed):
        """투영 전 원형 신호 (2, stat_n)."""
        l00, l10, l11 = self._chol
        rng = np.random.default_rng([self.cfg.base_seed, seed, 1, self.plan.seed_id[c]])
        g = rng.standard_normal((2, 2, len(l00)), dtype=np.float32)
        z0 = np.empty(len(l00), np.complex64)
        z1 = np.empty(len(l00), np.complex64)
        z0.real, z0.imag, z1.real, z1.imag = g[0, 0], g[0, 1], g[1, 0], g[1, 1]
        return sfft.irfft(np.stack([l00 * z0, l10 * z0 + l11 * z1]), self.spec.stat_n)

    def _project(self, c, seed):
        """(정상 상태 스펙트럼, 투영 기록). 공유 상태를 바꾸지 않아 스레드에서 불러도 된다."""
        return self.projector.project(self.raw_comb(c, seed))

    def project_many(self, tasks):
        """(채널, 시드) 목록을 투영해 self.stats에 담는다."""
        todo = [t for t in tasks if t not in self.stats]
        for (c, seed), (spec, info) in zip(todo, self.pool.map(lambda t: self._project(*t), todo)):
            self.stats[c, seed] = spec
            self.proj_info[f"{c}:{seed}"] = info

    def shelf_hp(self, c, spec, fir=None, hpf=None):
        """동상 영위상 셸프(진폭 상보) 분해, HPF, EQ를 주파수 영역에서 곱하고 정규화한다. 반환: (main, low) (n_out, 2).

        main의 500Hz~2kHz 정상 상태 전력(샘플당, 두 귀 평균)을 1로 맞추고 low에도 같은 배율을 쓴다.
        전력은 주기 stat_n 전체의 Parseval 합이다. 두 귀 평균이라 2(양의 주파수)와 1/2가 상쇄된다.
        """
        stat_n, n_out = self.spec.stat_n, self.spec.n_out
        main, low = _shelf_masks(stat_n, self.plan.hpf(c) if hpf is None else hpf,
                                 None if fir is None else fir.tobytes())
        _, _, _, mid_slice, mid_w = _stat_tables(stat_n)
        spec = spec.astype(np.complex64, copy=False)
        both = np.empty((4, spec.shape[1]), np.complex64)
        np.multiply(spec, main, out=both[:2])
        np.multiply(spec, low, out=both[2:])
        mid = both[:2, mid_slice]
        dens = float(np.sum((mid.real * mid.real + mid.imag * mid.imag) * mid_w)) / stat_n ** 2
        both *= np.float32(1.0 / np.sqrt(dens))
        y = sfft.irfft(both, stat_n, overwrite_x=True)
        return _periodic(y[:2], n_out), _periodic(y[2:], n_out)

    def shelf_hp_delta(self, c, spec, fir=None, hpf=None):
        """shelf_hp에 고역 감쇠 차분을 더한 것. 반환: (main, low, delta_info).

        delta_info는 (start, float32 (fade_b - start, 2)) 또는 None(freq_decay=0)이다.
        """
        if self.cfg.freq_decay == 0.0:
            return (*self.shelf_hp(c, spec, fir, hpf), None)
        stat_n, n_out, fade_b = self.spec.stat_n, self.spec.n_out, self.spec.fade_b
        main, low = _shelf_masks(stat_n, self.plan.hpf(c) if hpf is None else hpf,
                                 None if fir is None else fir.tobytes())
        _, _, _, mid_slice, mid_w = _stat_tables(stat_n)
        spec = spec.astype(np.complex64, copy=False)
        both = np.empty((10, spec.shape[1]), np.complex64)
        np.multiply(spec, main, out=both[:2])
        np.multiply(spec, low, out=both[2:4])
        for k, mask in enumerate(_stat_decay_masks(stat_n)):
            np.multiply(both[:2], mask, out=both[4 + 2 * k:6 + 2 * k])
        mid = both[:2, mid_slice]
        dens = float(np.sum((mid.real * mid.real + mid.imag * mid.imag) * mid_w)) / stat_n ** 2
        both *= np.float32(1.0 / np.sqrt(dens))
        y = sfft.irfft(both, stat_n, overwrite_x=True)
        start, *envelopes = _late_delta_envelopes(self.t0s[c], self.cfg)
        delta = np.zeros((2, fade_b - start), np.float32)
        for k, envelope in enumerate(envelopes):  # fade_b < stat_n이라 주기 연장이 필요 없다
            delta += y[4 + 2 * k:6 + 2 * k, start:fade_b] * envelope
        return _periodic(y[:2], n_out), _periodic(y[2:4], n_out), (start, np.ascontiguousarray(delta.T))

    def late_basis(self, c, seed, eq_l):
        """채널, 시드, 후기 EQ에 대한 LateBasis. 마지막 EQ 것만 캐시한다."""
        key = eq_l.tobytes()
        cached = self._late.get((c, seed))
        if cached is None or cached[0] != key:
            if np.any(eq_l):
                main, low, delta_info = self.shelf_hp_delta(c, self.stats[c, seed], _late_fir(key))
            else:
                flat = self._flat.get((c, seed))
                main, low, delta_info = self.shelf_hp_delta(c, self.stats[c, seed]) if flat is None else flat
            cached = self._late[c, seed] = (key, LateBasis(main, low, self.t0s[c], self.cfg, delta_info))
        return cached[1]

    def drop(self, c, seed):
        self._late.pop((c, seed), None)
        self._flat.pop((c, seed), None)

    # ---- 시드 선택
    def evaluate(self, c, seed, spec=None):
        """EQ 전, 대표 셸프 이득과 포락선을 적용한 후기의 점수와 선택에 쓰는 자료(스레드 안전)."""
        t0 = self.t0s[c]
        main, low, delta_info = self._flat[c, seed] = self.shelf_hp_delta(
            c, self.stats[c, seed] if spec is None else spec)
        stationary = main + self.low_repr * low
        n = t0 + ms(PLAT_SPAN_MS)
        s = stationary[:n] * late_mask(t0, self.cfg)[:n]
        if delta_info is not None and delta_info[0] < n:
            s[delta_info[0]:n] += delta_info[1][:n - delta_info[0]]
        ev = plateau_eval(s, t0, self.trans_base["P_late"], self.cfg.window, fast_oct=True, oct_rho=self.oct_rho)
        violation = sum(max(abs(ev["seg_dev_db"][f]) - SEG_CH_TOL[f], 0) / SEG_CH_TOL[f] for f in PLAT_OCT_F)
        violation += max(ev["ripple_hi_max"] - 2.0, 0) / 2.0
        violation += max(ev["smooth_60_400_db"] - 2.5, 0) / 2.5
        penalty = (0.5 * ev["ripple_hi_mean"] + 0.3 * ev["ripple_lo_mean"]
                   + 0.2 * max(abs(v) for v in ev["taper_dev_db"].values()))
        score = {"violation": float(violation), "penalty": float(penalty), "ev": ev,
                 "dens": ev["dens"][t0:t0 + ms(PLAT_SPAN_MS)]}
        if self.plan.has_front_pair and c in ("FL", "FR"):
            start = min(self.t0s["FL"], self.t0s["FR"])
            scaled = stationary * np.sqrt(self.D[c])
            score["pair_spec"] = [sfft.rfft(segment(scaled, start + ms(100), start + ms(end)), NFFT_AN, axis=0)
                                  for end in (900, 600)]
        return score

    def evaluate_many(self, tasks):
        """(채널, 시드) 목록을 투영하고 점수를 매긴다. 병합은 목록 순서다."""
        todo = [(c, seed) for c, seed in tasks if seed not in self.scores[c]]

        def run(task):  # 투영이 끝난 작업은 다른 투영을 기다리지 않고 바로 점수를 매긴다
            projected = None if task in self.stats else self._project(*task)
            return projected, self.evaluate(*task, None if projected is None else projected[0])

        for (c, seed), (projected, score) in zip(todo, self.pool.map(run, todo)):
            if projected is not None:
                self.stats[c, seed], self.proj_info[f"{c}:{seed}"] = projected
            self.scores[c][seed] = score
            self.log(f"  {c} 시드 {seed}: 위반 {score['violation']:.3f}, 페널티 {score['penalty']:.3f}")

    def choose_low_repr(self):
        """시드 평가용 g_lo / g_l. 입력 추정 중앙값이 [1.2, 2.7] 밖일 때만 추정값을 쓴다."""
        def ratio(c):
            t0 = self.t0s[c]
            _, low = self.shelf_hp(c, self.stats[c, 0])
            e_low = energy(bp(low * late_mask(t0, self.cfg), "low"), t0 + ms(self.cfg.window.b), self.spec.n_out)
            g_l = np.sqrt(self.trans_base["scale_late"] * self.D[c] / FS)
            t_lo = lin(self.cfg.late_db) * lin(self.cfg.low_rel_db) * self.Dlo[c]
            return float(np.sqrt(t_lo / max(e_low, 1e-30)) / g_l)

        estimate = float(np.median(self.pool.map(ratio, self.plan.active)))
        self.low_repr, self.low_repr_mode, self.low_repr_estimate = LOW_REPR, "default", estimate
        if np.isfinite(estimate) and not 1.2 <= estimate <= 2.7:
            self.low_repr, self.low_repr_mode = float(np.clip(estimate, 0.5, 4.0)), "estimated"

    def pair_dev(self, left, right):
        """FL+FR 후기 정상 상태(역보상) IC와 목표의 500Hz~8kHz 최대 편차. 인자는 (시드)다."""
        specs = zip(self.scores["FL"][left]["pair_spec"], self.scores["FR"][right]["pair_spec"])
        long, short = (ic_of(_band_stats_spec(a + b, AN_C, NFFT_AN)) for a, b in specs)
        ic = np.where(AN_C >= 3999, short, long)
        return float(np.abs(ic - ic_of(self.target))[IC_HI].max())

    def _best_pair(self, seeds, devs):
        """평가한 FL/FR 시드 조합 중 (위반, 페널티)가 가장 작은 것."""
        best = None
        for sl in sorted(seeds["FL"]):
            for sr in sorted(seeds["FR"]):
                if (sl, sr) not in devs:
                    devs[sl, sr] = self.pair_dev(sl, sr)
                a, b = self.scores["FL"][sl], self.scores["FR"][sr]
                violation = (a["violation"] + b["violation"]
                             + max(devs[sl, sr] - PHANTOM_IC_GOAL, 0) / PHANTOM_IC_GOAL)
                key = (violation, a["penalty"] + b["penalty"], sl, sr)
                if best is None or key < best:
                    best = key
        return best

    def seed_key(self, c, seed):
        sc = self.scores[c][seed]
        if sc["violation"] == 0:
            return (0, sc["penalty"], seed)
        return (1, sc["violation"] + sc["penalty"], seed)

    def select_seeds(self):
        """비전방 채널은 1개, FL/FR은 2개씩 평가하고, 조건 미달일 때만 예산 안에서 더 평가한다."""
        active = self.plan.active
        pool = self.cfg.seed_pool
        joint = self.plan.has_front_pair
        front = ("FL", "FR") if joint else ()
        singles = [c for c in active if c not in front]
        tried = {c: list(range(min(2, pool) if c in front else 1)) for c in active}
        # 투영은 low_repr와 무관하므로 처음 평가할 시드를 한 배치로 병렬 투영한다
        # low_repr 추정은 모든 채널의 시드 0 투영이 먼저 필요하다
        self.project_many([(c, seed) for c in active for seed in tried[c]])
        self.choose_low_repr()
        self.evaluate_many([(c, seed) for c in active for seed in tried[c]])
        extra = MAX_EXTRA_PROJECTIONS

        def add(channels):
            """채널마다 다음 시드를 하나씩 더 평가한다."""
            nonlocal extra
            tasks = [(c, len(tried[c])) for c in channels]
            self.evaluate_many(tasks)
            for c, seed in tasks:
                tried[c].append(seed)
            extra -= len(tasks)

        def best_single(c):
            return min(tried[c], key=lambda s: self.seed_key(c, s))

        # 위반 재시도(FL/FR 조합 포함)
        devs = {}
        while extra > 0:
            need = [c for c in singles if len(tried[c]) < pool and self.scores[c][best_single(c)]["violation"] > 0]
            need.sort(key=lambda c: (-self.scores[c][best_single(c)]["violation"], active.index(c)))
            chosen = need[:extra]
            if joint and self._best_pair(tried, devs)[0] > 0:
                more = [c for c in front if len(tried[c]) < pool]
                if more and extra >= len(more):
                    chosen = more + chosen[:extra - len(more)]
            if not chosen:
                break
            add(chosen)

        seeds = {c: best_single(c) for c in singles}
        if joint:
            violation, _, sl, sr = self._best_pair(tried, devs)
            seeds["FL"], seeds["FR"] = sl, sr
        extra = self._balance_means(seeds, tried, extra, add)

        if joint:
            sl, sr = seeds["FL"], seeds["FR"]
            violation = (self.scores["FL"][sl]["violation"] + self.scores["FR"][sr]["violation"]
                         + max(self.pair_dev(sl, sr) - PHANTOM_IC_GOAL, 0) / PHANTOM_IC_GOAL)
            self.seed_info["FL_FR"] = {
                "seeds": [sl, sr], "seed": sl if sl == sr else None, "predicted_max_dev": self.pair_dev(sl, sr),
                "tried": [[a, b, dev] for (a, b), dev in sorted(devs.items())], "violation": violation,
                "met_goal": violation == 0}
        self.seeds = {c: seeds[c] for c in active}
        self._flat = {(c, s): v for (c, s), v in self._flat.items() if s == self.seeds[c]}
        for c in active:
            self.log(f"  → {c} 시드 {self.seeds[c]} 선택")

    def _mean_excess(self, seeds):
        """채널 평균 조건(검증 허용치의 80%)의 초과 목록: (초과량, 채널값(dB)의 함수, 부호)."""
        active = self.plan.active
        win = self.cfg.window
        theory = self.trans_base["P_late"]
        scale = max(1.0, np.sqrt(13.0 / max(len(active), 1)))
        ev = {c: self.scores[c][seeds[c]]["ev"] for c in active}
        first = ev[active[0]]
        out = []

        def check(deviation, tol, value):
            tol *= MEAN_CHECK_RATIO
            if abs(deviation) > tol:
                out.append(((abs(deviation) - tol) / tol, value, np.sign(deviation)))

        for f in PLAT_OCT_F:
            seg = db(np.mean([ev[c]["seg_ratio_lin"][f] for c in active])) - first["th_seg_db"][f]
            taper = db(np.mean([ev[c]["taper_ratio_lin"][f] for c in active])) - first["th_taper_db"][f]
            check(seg, min(SEG_CH_TOL[f], SEG_MEAN_TOL[f] * scale),
                  lambda e, f=f: db(e["seg_ratio_lin"][f]) - first["th_seg_db"][f])
            check(taper, min(2.5, TAPER_MEAN_TOL[f] * scale),
                  lambda e, f=f: db(e["taper_ratio_lin"][f]) - first["th_taper_db"][f])
        cut = db(np.mean([ev[c]["rel_500_lin"] for c in active])) - db(first["th_500_lin"])
        check(cut, 1.5, lambda e: db(e["rel_500_lin"]) - db(first["th_500_lin"]))
        ripple = float(np.mean([ev[c]["ripple_hi_ears"] for c in active]))
        if ripple > 1.5 * MEAN_CHECK_RATIO:
            out.append(((ripple - 1.5 * MEAN_CHECK_RATIO) / (1.5 * MEAN_CHECK_RATIO),
                        lambda e: e["ripple_hi_mean"], 1.0))
        dens = np.mean([self.scores[c][seeds[c]]["dens"] for c in active], axis=0)
        smooth = smooth_dev(dens, 0, theory, win)
        tol = min(2.5, 1.0 * scale) * MEAN_CHECK_RATIO
        if smooth > tol:
            out.append(((smooth - tol) / tol, lambda e: e["smooth_60_400_db"], 1.0))
        return out

    def _balance_means(self, seeds, tried, extra, add):
        """평균 조건이 미달이면 기여가 큰 채널부터 다음 시드로 바꿔 본다. seeds를 고치고 남은 예산을 돌려준다."""
        active = self.plan.active
        rejected = set()
        while extra > 0:
            excess = self._mean_excess(seeds)
            if not excess:
                break
            ev = {c: self.scores[c][seeds[c]]["ev"] for c in active}
            contribution = {c: sum(amount * sign * value(ev[c]) for amount, value, sign in excess) for c in active}
            order = sorted((c for c in active if len(tried[c]) < self.cfg.seed_pool and c not in rejected),
                           key=lambda c: (-contribution[c], active.index(c)))
            if not order:
                break
            c = order[0]
            add([c])
            extra -= 1
            total = sum(item[0] for item in excess)
            old = seeds[c]
            candidate = dict(seeds, **{c: tried[c][-1]})
            better = (sum(item[0] for item in self._mean_excess(candidate)) < total
                      and self.scores[c][candidate[c]]["violation"] <= self.scores[c][old]["violation"])
            if better:
                seeds[c] = candidate[c]
            else:
                rejected.add(c)
        return extra


# ---------------------------------------------------------------- 렌더링
def rank(info, peak):
    return (max(info["peak_20_50_db"] - peak, 0) + abs(info["err_20_50_db"])
            + 0.2 * max(info["limiter_reduction_db"] - 1.5, 0))


def e1_unbalanced(e1):
    """E1 공통 보정이 귀 균형(ILD/IC) 허용치를 넘었는지."""
    return e1["ild_max_change_db"] > E1_ILD_MAX_DB or e1["early_ic_change"] > E1_IC_MAX


def step_ok(info, peak):
    return (info["peak_20_50_db"] <= peak and abs(info["err_20_50_db"]) <= 0.2
            and info["limiter_reduction_db"] <= 1.5)


class Renderer:
    def __init__(self, syn):
        self.syn = syn
        self.plan = syn.plan
        self.pool = syn.pool
        self.eq_e, self.eq_l = np.zeros(len(EQ_C)), np.zeros(len(EQ_C))
        self.mid_target = {c: np.zeros(2) for c in self.plan.active}
        self.mid_log = []
        self.order_clamped = set()  # 직접음 ILD 순서 보호 상한에 걸린 쌍
        self.step = dict.fromkeys(self.plan.active, 0)  # flatten 단계
        self.ap_seed = dict.fromkeys(self.plan.active, 0)
        self.early_seed_log = []
        self.stuck = set()
        self.tried = {c: set() for c in self.plan.active}
        self.cfg, self.log = syn.cfg, syn.log
        early = self.cfg.early_db
        self.phantom_range, self.phantom_mid = (early + 2.2, early + 2.6), early + 2.4
        self.peak = early + self.cfg.early_peak_rel_db
        self.tg = channel_targets(self.cfg)
        self.trans = solve_transition(self.cfg.early_db, self.cfg.late_db, self.cfg)
        # 가까운 귀 보정: 채널별 목표/전이/정점 한계. 보정이 0인 채널은 공통 값 그대로다
        self.k_db, self.delta_db, self.scale = channel_compensation(
            syn.x, syn.t0s, self.cfg, self.plan, self.trans)
        active = self.plan.active
        self.tg_ch = {c: channel_targets_for(self.cfg, self.delta_db[c]) for c in active}
        self.trans_ch = {c: scale_transition(self.trans, self.delta_db[c]) for c in active}
        self.peak_ch = {c: self.peak + self.delta_db[c] for c in active}
        delta_fl = self.delta_db.get("FL", 0.0)  # FL/FR은 가중치와 k가 같다
        if delta_fl != 0.0:
            self.phantom_range = tuple(v + delta_fl for v in self.phantom_range)
            self.phantom_mid += delta_fl
        self.res = {}
        self.eq_info, self.research_log = {}, {}
        self.e1_seed_fix_log = []
        self._e1, self._amp = {}, {}
        self._input_cache, self._head_spec = {}, {}
        # 10log10((1 + E_rev) / (1 + E_in)): 목표와 입력(채널 중앙값)의 중역 잔향 대 직접음 비로 어림한다.
        # 양수면 잔향 증가(DRR 감소), 음수면 잔향 감소(DRR 증가)
        e_in_vals = [max(float(np.mean(syn.input_mid[c])) / max(syn.D[c], 1e-30) - 1.0, 0.0)
                     for c in self.plan.active]
        e_in_med = float(np.median(e_in_vals)) if e_in_vals else 0.0
        e_rev = float(self.trans["pre50"] + self.trans["post50"])
        self.drr_delta_db = 10.0 * math.log10((1.0 + e_rev) / (1.0 + e_in_med))

    def _eq_fir(self):
        air_db = air_e_db(self.cfg)
        return min_phase_fir(self.eq_e if air_db is None else self.eq_e + air_db)

    def _amplitude(self, t0, n):
        key = (t0, n)
        if key not in self._amp:
            self._amp[key] = np.interp((np.arange(n) - t0) / FS, self.trans["t"], self.trans["env_early_amp"])[:, None]
        return self._amp[key]

    def early_e1(self, c, ap_seed, flatten_idx):
        """EQ -> 전이 포락선 -> 20~50ms 정규화 -> 공통 E1 -> 재정규화. 결과는 초기 EQ별로 캐시한다."""
        key = (c, ap_seed, flatten_idx, self.eq_e.tobytes())
        if key in self._e1:
            return self._e1[key]
        syn, t0, trans = self.syn, self.syn.t0s[c], self.trans_ch[c]
        raw, aux = syn.early(c, ap_seed, flatten_idx)
        win = self.cfg.window
        fe = self._eq_fir()
        emask = mask_20_60(t0, win, len(raw))
        amp = self._amplitude(t0, len(raw))
        env = apply_fir(raw, fe) * emask * amp
        sc = early_norm(env, t0, trans, win)
        env = env * sc

        def goal_chunks():
            basis = early_control_basis(env, t0, win)
            for k, stop in chunk_spans(E1_CONTROL_CHUNKS, self.cfg.early_control_count):
                controls = early_controls(basis, self.plan.seed_id[c], self.cfg.base_seed, k, stop, win)
                yield float(np.max(early_autocorr_batch(controls))), stop - k

        er, e1info, gain = flatten_early_e1_common(env, t0, win, goal_chunks)
        # 보정하지 않았으면 er은 env에 마스크를 한 번 더 곱한 것뿐이다. 남는 레벨 차는 calibrate가 흡수한다
        sc2 = early_norm(er, t0, trans, win) if e1info["iters"] else 1.0
        out = {"er": er * sc2, "info": e1info, "aux": aux, "fe": fe, "sc": sc, "sc2": sc2, "gain": gain,
               "emask": emask, "amp": amp}
        self._e1[key] = out
        return out

    def one(self, c, si, seed, ap_seed=None, abort_lim_db=None):
        """한 후보의 이득을 맞춘다. 출력 신호는 materialize()에서 만든다."""
        syn, t0 = self.syn, self.syn.t0s[c]
        e1 = self.early_e1(c, self.ap_seed[c] if ap_seed is None else ap_seed, si)
        basis = syn.basis(c)
        late = syn.late_basis(c, seed, self.eq_l)
        gains, total, info = calibrate(basis, e1["er"], late, t0, self.tg_ch[c], syn.D[c], syn.Dlo[c], syn.dref[c],
                                       self.trans_ch[c], self.cfg.window, self.peak_ch[c], abort_lim_db, cache=e1,
                                       allow_low_clamp=self.cfg.is_extended)
        info.update(early_step=si, late_seed=seed, e1=e1["info"])
        return {"info": info, "gains": gains, "total": total, "basis": basis, "late": late, "e1": e1}

    def _delta(self, cand):
        """리미터가 합성 성분에 만든 변화분. 반환: (구간 [dry.lo, dry.hi)의 값, 시작)."""
        if "delta" not in cand:
            g_e, g_l, g_lo = cand["gains"]
            basis, late, early = cand["basis"], cand["late"], cand["e1"]["er"]
            lo, hi = basis.lo, basis.hi
            local = g_l * late.m[lo:hi] + g_lo * late.l[lo:hi]
            end = min(len(early), hi)
            if end > lo:
                local[:end - lo] += g_e * early[lo:end]
            cand["delta"] = (local * (cand["total"] - 1.0)[:, None], lo)
        return cand["delta"]

    def materialize(self, c, cand):
        """채택한 후보의 출력 신호를 만든다."""
        if "y" in cand:
            return cand
        g_e, g_l, g_lo = cand["gains"]
        basis, late, early = cand["basis"], cand["late"], cand["e1"]["er"]
        lo, hi = basis.lo, basis.hi
        n = len(early)
        early_part = g_e * early
        syn_full = g_l * late.m + g_lo * late.l
        syn_full[:n] += early_part
        syn_full[lo:hi] += self._delta(cand)[0]
        lim = np.ones(n)
        lim[lo:hi] = cand["total"]
        cand.update(y=basis.f + syn_full, lim=lim[:, None], early_final=early_part * lim[:, None],
                    unit=late.main + (g_lo / g_l) * late.low, g_l=g_l)
        return cand

    def spectra(self, cand):
        """(출력, 초기 조각, 후기 조각)의 rfft. 초기 조각만 새로 변환하고 나머지는 캐시를 더한다."""
        if "spectra" not in cand:
            g_e, g_l, g_lo = cand["gains"]
            basis, late, e1 = cand["basis"], cand["late"], cand["e1"]
            if "er_spec" not in e1:
                e1["er_spec"] = sfft.rfft(e1["er"].astype(np.float32), NFFT_AN, axis=0)
            early = g_e * e1["er_spec"]
            late_part = g_l * late.Xm + g_lo * late.Xl
            out = basis.X + early + late_part
            delta, lo = self._delta(cand)
            if np.any(delta):
                padded = np.zeros((lo + len(delta), 2), np.float32)
                padded[lo:] = delta
                out = out + sfft.rfft(padded, NFFT_AN, axis=0)
            cand["spectra"] = (out, early, late_part)
        return cand["spectra"]

    def render(self, c):
        """flatten 단계를 바꿔 가며 가장 좋은 후보를 고른다. 반환: (결과, 더 시도할 수 없는지, 시도한 시드)."""
        found = []
        tries = 1 if c in self.stuck else len(EARLY_FLATTENS)
        seed = self.syn.seeds[c]
        stuck = False
        for k in range(tries):
            si = (self.step[c] + k) % len(EARLY_FLATTENS)  # 올패스 시드는 고정, flatten만 바꾼다
            found.append(self.one(c, si, seed, abort_lim_db=ABORT_LIM_DB if k < tries - 1 else None))
            if step_ok(found[-1]["info"], self.peak_ch[c]):
                break
        else:
            stuck = True  # 전 단계를 시도해도 미달이면 이후에는 최선 단계만 쓴다
        best = min(found, key=lambda r: rank(r["info"], self.peak_ch[c]))
        if best["info"]["aborted"] or best["info"]["truncated"]:  # 고른 후보가 중간에 멈춘 것이면 끝까지 맞춘다
            best = self.one(c, best["info"]["early_step"], seed)
        return best, stuck, seed  # 출력 신호는 필요한 곳에서 materialize()로 만든다

    def render_many(self, chs, label):
        chs = list(chs)
        for c, (best, stuck, seed) in zip(chs, self.pool.map(self.render, chs)):
            self.log(f"  {label} {c}")
            self.tried[c].add(seed)
            if stuck:
                self.stuck.add(c)
            self.step[c] = best["info"]["early_step"]
            self.res[c] = best

    def _input_spectrum(self, c):
        if c not in self._input_cache:
            self._input_cache[c] = spectrum(self.plan.pair(self.syn.x, c))
        return self._input_cache[c]

    def _head_spectrum(self, c):
        """직접음 t0+5ms까지의 스펙트럼. 직접음이 바뀌면 다시 만든다."""
        dry = self.syn.dry[c]
        cached = self._head_spec.get(c)
        if cached is None or cached[0] is not dry:
            t0 = self.syn.t0s[c]
            end = t0 + ms(5)
            head = dry[:end].copy()
            head[t0 + ms(4):end] *= (0.5 + 0.5 * np.cos(np.pi * np.arange(ms(1)) / ms(1)))[:, None]
            cached = self._head_spec[c] = (dry, spectrum(head))
        return cached[1]

    def _ground_mean(self, measure, undo_intended=True):
        """지상 채널의 (출력, 입력, 초기, 후기, 직접음) 스펙트럼 평균. 초기는 공기 흡수 전 값으로 바꾼다.

        undo_intended가 거짓이면 의도한 감쇠를 되돌리지 않은 평균 그대로다.
        """
        ground = self.plan.ground
        acc = [np.zeros(len(EQ_C)) for _ in range(5)]
        for c, values in zip(ground, self.pool.map(measure, ground)):
            w = self.scale[c] ** 2  # 출력에 걸 배율. 입력(1번)에는 걸지 않는다
            for i, v in enumerate(values):
                acc[i] += (v if i == 1 or w == 1.0 else v * w) / len(ground)
        if not undo_intended:
            return acc
        air_db = air_e_db(self.cfg)
        if air_db is not None:  # 공기 흡수는 의도한 감쇠이므로 EQ가 되돌리지 않게 흡수 전 값으로 본다
            e_nc = acc[2] / lin(air_db)
            acc[0] += e_nc - acc[2]
            acc[2] = e_nc
        if self.syn.r_eq is not None:  # 고역 감쇠도 의도한 감쇠이므로 감쇠 전 후기로 본다
            l_nc = acc[3] / self.syn.r_eq
            acc[0] += l_nc - acc[3]
            acc[3] = l_nc
        return acc

    def _quick_eq_solve(self):
        """렌더하기 전에 근사 합성(EQ 0, 이론 이득, E1과 리미터 생략)으로 EQ를 수렴시킨다."""
        syn, win = self.syn, self.cfg.window
        air_db = air_e_db(self.cfg)
        air_fir = None if air_db is None else min_phase_fir(air_db)

        def measure(c):
            t0, trans = syn.t0s[c], self.trans_ch[c]
            raw = syn.early(c, self.ap_seed[c], 0)[0]
            if air_fir is not None:
                raw = apply_fir(raw, air_fir)
            env = raw * mask_20_60(t0, win, len(raw)) * self._amplitude(t0, len(raw))
            g_e = np.sqrt(trans["P_early"] * syn.D[c] / FS)
            early = (g_e * early_norm(env, t0, trans, win) * env).astype(np.float32)
            fade_b = syn.spec.fade_b
            flat = syn._flat.get((c, syn.seeds[c]))
            main, low, delta_info = syn.shelf_hp_delta(c, syn.stats[c, syn.seeds[c]]) if flat is None else flat
            g_l = np.sqrt(trans["scale_late"] * syn.D[c] / FS)
            late = ((g_l * main[:fade_b] + g_l * syn.low_repr * low[:fade_b])
                    * _late_window(t0, self.cfg)[:fade_b]).astype(np.float32)
            if delta_info is not None:
                late[delta_info[0]:fade_b] += np.float32(g_l) * delta_info[1]
            early_spec = sfft.rfft(early, NFFT_AN, axis=0)
            late_spec = sfft.rfft(late, NFFT_AN, axis=0)
            out = syn.basis(c).X + early_spec + late_spec
            return (_spectrum_of(out), self._input_spectrum(c), _spectrum_of(early_spec),
                    _spectrum_of(late_spec), self._head_spectrum(c))

        Ty, T0, E, L, Dd = self._ground_mean(measure)
        rest = np.maximum(Ty - E - L, 0.0)  # EQ가 바꾸지 않는 성분(직접음과 교차항)
        for _ in range(EQ_SOLVE_ITERS):
            E_cur, L_cur = E * lin(self.eq_e), L * lin(self.eq_l)
            self.eq_e, self.eq_l, self.eq_info = update_eq(
                self.eq_e, self.eq_l, rest + E_cur + L_cur, T0, E_cur, L_cur, Dd)

    def _measure_rendered(self, c):
        """렌더 결과의 (출력, 입력, 초기, 후기, 직접음) 스펙트럼."""
        out, early, late = self.spectra(self.res[c])
        return (_spectrum_of(out), self._input_spectrum(c), _spectrum_of(early), _spectrum_of(late),
                self._head_spectrum(c))

    def expected_dev(self):
        """EQ가 되돌리지 않는 의도한 감쇠가 지상 평균 출력의 mid_rel 스펙트럼에 만드는 편차(dB, EQ_C)."""
        rendered = self._ground_mean(self._measure_rendered, undo_intended=False)[0]
        intended = self._ground_mean(self._measure_rendered)[0]
        return mid_rel(rendered) - mid_rel(intended)

    def eq_pass(self, safety_only=False):
        """현재 지상 9채널 결과로 EQ를 갱신한다. 반환: 다시 렌더할 만큼 바뀌었는지(아니면 EQ를 그대로 둔다).

        safety_only면 실측 스펙트럼 편차가 안전 범위를 벗어난 경우에만 갱신한다.
        """

        Ty, T0, E, L, Dd = self._ground_mean(self._measure_rendered)
        new_e, new_l, self.eq_info = update_eq(self.eq_e, self.eq_l, Ty, T0, E, L, Dd)
        if safety_only:
            dev = mid_rel(Ty) - mid_rel(T0)
            main = dev[(EQ_C >= 245) & (EQ_C <= 8100)]
            low = dev[(EQ_C >= 60) & (EQ_C <= 205)]
            lo, hi = EQ_SAFE_LOW_DB
            if np.abs(main).max() <= EQ_SAFE_MAIN_DB and low.min() >= lo and low.max() <= hi:
                return False
        if np.abs(new_l - self.eq_l).max() < EQ_LATE_KEEP_DB:
            new_l = self.eq_l
        if max(np.abs(new_e - self.eq_e).max(), np.abs(new_l - self.eq_l).max()) < EQ_STOP_DB:
            return False
        if not np.array_equal(new_e, self.eq_e):
            self._e1.clear()  # 이전 초기 EQ의 캐시는 다시 쓰이지 않는다(메인 스레드에서만 부른다)
        self.eq_e, self.eq_l = new_e, new_l
        return True

    def shortfall(self, y, c):
        """(미달 항목 수, 허용치 대비 초과 합)."""
        ev = plateau_eval(y, self.syn.t0s[c], self.trans_ch[c]["P_target"], self.cfg.window, fast_oct=True,
                          oct_rho=self.syn.oct_rho)
        over = [(abs(ev["seg_dev_db"][f]) - SEG_CH_TOL[f]) / SEG_CH_TOL[f] for f in PLAT_OCT_F]
        over.append((ev["ripple_hi_max"] - 2.0) / 2.0)
        over.append((ev["smooth_60_400_db"] - 2.5) / 2.5)
        bad = [v for v in over if v > 0]
        return (len(bad), float(sum(bad)))

    def research(self):
        """EQ 수렴 뒤 미달 채널만 다른 시드를 한 번 더 찾는다.

        이미 평가한 시드를 점수 순으로, 그다음 평가하지 않은 시드를 번호 순으로 시도한다.
        """
        syn = self.syn
        active = self.plan.active
        scores = self.pool.map(lambda c: self.shortfall(self.materialize(c, self.res[c])["y"], c), active)
        for c, first in zip(active, scores):
            if first[0] == 0:
                continue
            score = first
            best_rank = rank(self.res[c]["info"], self.peak_ch[c])
            evaluated = sorted(syn.scores[c], key=lambda s: syn.seed_key(c, s))
            order = evaluated + [s for s in range(self.cfg.seed_pool) if s not in syn.scores[c]]
            before = syn.seeds[c]
            count = 0
            for seed in order:
                if seed in self.tried[c]:
                    continue
                if count >= RESEARCH_SEEDS:
                    break
                syn.evaluate_many([(c, seed)])
                if self.plan.has_front_pair and c in ("FL", "FR"):
                    pair = (seed, syn.seeds["FR"]) if c == "FL" else (syn.seeds["FL"], seed)
                    if syn.pair_dev(*pair) > PHANTOM_IC_GOAL:
                        continue
                count += 1
                self.log(f"  재탐색 {c} 시드 {seed}")
                r = self.materialize(c, self.one(c, self.step[c], seed))
                self.tried[c].add(seed)
                s = self.shortfall(r["y"], c)
                if s < score and rank(r["info"], self.peak_ch[c]) <= best_rank + 0.05:
                    syn.drop(c, syn.seeds[c])
                    score, syn.seeds[c] = s, seed
                    self.res[c] = r
                else:
                    syn.drop(c, seed)
                if score[0] == 0:
                    break
            self.research_log[c] = {"seed_before": before, "seed_after": syn.seeds[c], "tried": count,
                                    "misses_before": first[0], "misses_after": score[0]}

    def _transition_power(self, c, y):
        """t0부터 전이 판정 끝까지의 500Hz~2kHz 밀도(직접음 대비). 검증과 같은 식이다."""
        t0 = self.syn.t0s[c]
        end = ms(self.cfg.window.transition_eval_b) + ms(5)
        m = bp(y[:t0 + end + ms(40)], "mid")[t0:t0 + end]
        ref = self.syn.D[c] if self.delta_db[c] == 0.0 else self.syn.D[c] * lin(self.delta_db[c])
        return np.mean(m ** 2, axis=1) / ref

    def fix_transition(self):
        """채널 평균 밀도가 전이 구간에서 설계 곡선을 벗어나면 합성 성분에 공통 이득 곡선을 건다.

        시드는 바꾸지 않는다. 이득은 전 채널 공통이고 ±TRANSITION_MAX_DB 안이며, 벗어난 시점에만 걸린다.
        """
        syn, win, active = self.syn, self.cfg.window, self.plan.active
        a, b = ms(win.transition_eval_a), ms(win.transition_eval_b)
        want = self.trans["P_target"][:b + ms(5)] / FS
        want_db = 10 * np.log10(np.maximum(uniform_filter1d(want, ms(5), mode="constant"), 0.0) + 1e-30)
        power = self.pool.map(lambda c: self._transition_power(c, self.materialize(c, self.res[c])["y"]), active)
        mean = np.mean(power, axis=0)

        def deviation(curve):
            v = uniform_filter1d(mean * 10.0 ** (curve / 10.0), ms(5), mode="constant")
            return 10 * np.log10(np.maximum(v, 0.0) + 1e-30) - want_db

        curve = np.zeros(len(mean))
        d = deviation(curve)
        before = float(np.abs(d[a:b]).max())
        if before <= TRANSITION_TRIGGER_DB:
            return
        for _ in range(8):
            if np.abs(d[a:b]).max() <= TRANSITION_GOAL_DB:
                break
            excess = np.sign(d) * np.maximum(np.abs(d) - TRANSITION_GOAL_DB + 0.05, 0.0)
            excess[:a - ms(3)] = 0.0
            excess[b + ms(3):] = 0.0
            curve = np.clip(curve - uniform_filter1d(excess, ms(3), mode="constant"),
                            -TRANSITION_MAX_DB, TRANSITION_MAX_DB)
            d = deviation(curve)
        after = float(np.abs(d[a:b]).max())
        self.research_log["transition"] = {"before_db": before, "after_db": after,
                                           "gain_min_db": float(curve.min()), "gain_max_db": float(curve.max())}
        self.log(f"  전이 보정: {before:.2f} -> {after:.2f} dB")
        for c in active:
            t0, r = syn.t0s[c], self.res[c]
            gain = np.ones((syn.spec.n_out, 1))
            gain[t0:t0 + len(curve), 0] = 10.0 ** (curve / 20.0)
            direct = syn.basis(c).f
            n = len(r["early_final"])
            self.res[c] = dict(r, y=direct + (r["y"] - direct) * gain,
                               early_final=r["early_final"] * gain[:n], lim=r["lim"] * gain[:n],
                               unit=r["unit"] * gain)

    def _noap_final(self, r):
        """올패스 없는 초기반사(최종 이득 적용)와 올패스 전후 비교 기록."""
        if "_noap" not in r:  # 리미터/전이 이득(lim)은 바뀔 수 있으므로 곱하기 전 값을 담는다
            e1 = r["e1"]
            noap_raw, einfo = finish_early(e1["aux"])
            noap = apply_fir(noap_raw, e1["fe"]) * e1["emask"] * e1["amp"] * e1["sc"]
            if e1["gain"] is not None:
                noap = e1_apply(noap, e1["gain"], e1["emask"])
            r["_noap"] = (r["gains"][0] * (noap * e1["sc2"]), einfo)
        noap, einfo = r["_noap"]
        return noap * r["lim"], einfo

    def final_early_ok(self, c, cand):
        """리미터까지 거친 최종 초기반사의 자기상관과 올패스 전후 ILD가 검증 조건을 만족하는지."""
        syn, win, t0 = self.syn, self.cfg.window, self.syn.t0s[c]
        if syn.early_modes[c] == "synthetic":
            return True
        r = self.materialize(c, cand)
        final, noap = r["early_final"], self._noap_final(r)[0]
        sl = slice(t0 + ms(win.a), t0 + ms(win.mask_end))
        diff = third_ild(final[sl], ILD_EARLY_C, E1_NFFT) - third_ild(noap[sl], ILD_EARLY_C, E1_NFFT)
        if np.sqrt(np.mean(diff ** 2)) > 1.0 or np.abs(diff).max() > 2.0:
            return False
        basis = None
        if self.cfg.is_extended:  # 검증과 같은 조건의 상호상관. 확장 창은 올패스 시드에 따라 넘을 수 있다
            dry_f = bp(syn.dry[c][:t0 + ms(max(60.0, win.full_end))], "xc")
            xc = early_xcorr_max(dry_f, final, t0, win)
            basis = early_control_basis(final, t0, win)
            for k, stop in chunk_spans(E1_CONTROL_CHUNKS, self.cfg.early_control_count):
                controls = early_controls(basis, self.plan.seed_id[c], self.cfg.base_seed, k, stop, win)
                if xc <= float(np.max(early_xcorr_batch(dry_f, controls, t0, win))):
                    break
            else:
                return False
        e1 = r["info"]["e1"]
        # 리미터도 E1 보정도 없으면 최종 초기반사는 E1이 판정한 신호의 상수배라 같은 대조군 조건을 다시 보지 않는다
        if (np.all(r["total"] == 1.0) and not e1["iters"] and e1["autocorr_goal"] is not None
                and e1["autocorr_after"] <= e1["autocorr_goal"]):
            return True
        ac = early_autocorr_max(final, t0, win=win)
        basis = early_control_basis(final, t0, win) if basis is None else basis
        for k, stop in chunk_spans(E1_CONTROL_CHUNKS, self.cfg.early_control_count):
            controls = early_controls(basis, self.plan.seed_id[c], self.cfg.base_seed, k, stop, win)
            if ac <= float(np.max(early_autocorr_batch(controls))):
                return True
        return False

    def _search_e1_seed(self, c, final=False):
        """한 채널의 올패스 시드 탐색. 반환: (최선 후보, 그 시드, E1 무보정 후보를 찾았는지).

        final이면 최종 초기반사 점검(final_early_ok)도 통과해야 한다.
        """
        peak = self.peak_ch[c]

        def ok(info):
            return step_ok(info, peak)

        def passes(r):
            return not final or self.final_early_ok(c, r)

        def key(r):
            i = r["info"]
            ild = i["e1"]["ild_max_change_db"]
            return (int(not passes(r)), int(not ok(i)) + int(ild > E1_ILD_MAX_DB), ild, rank(i, peak))

        seed, si0 = self.syn.seeds[c], self.step[c]
        old_ap, old = self.ap_seed[c], self.res[c]
        best_r, best_ap, found = old, old_ap, False
        best_key = None
        pool_size = self.cfg.early_ap_seed_pool
        for start, stop in ((0, pool_size), (pool_size, _ap_seed_limit(pool_size))):
            # 지연 확장은 ILD/IC나 최종 점검이 미달일 때만 한다(정점 미달만으로는 하지 않는다)
            if start and (found or not (e1_unbalanced(best_r["info"]["e1"]) or not passes(best_r))):
                break
            for ap in range(start, stop):
                if ap == old_ap:
                    continue
                r = self.one(c, si0, seed, ap_seed=ap)
                if not ok(r["info"]):
                    cands = [r] + [self.one(c, si, seed, ap_seed=ap)
                                   for si in range(len(EARLY_FLATTENS)) if si != si0]
                    r = min(cands, key=lambda v: (not ok(v["info"]), rank(v["info"], peak)))
                if ok(r["info"]) and not e1_unbalanced(r["info"]["e1"]) and passes(r):
                    best_r, best_ap, found = r, ap, True
                    break
                best_key = key(best_r) if best_key is None else best_key
                now = key(r)
                if now < best_key:
                    best_r, best_ap, best_key = r, ap, now
        return self.materialize(c, best_r), best_ap, found

    def fix_e1_seeds(self, label, final=False):
        """step_ok나 E1의 ILD/IC 조건이 미달인 비-FL/FR 채널만 다른 올패스 시드를 찾는다.

        final이면 최종 초기반사 점검에 실패한 채널(FL/FR 포함)도 찾는다.
        """
        front = ("FL", "FR") if self.plan.has_front_pair else ()
        passed = {}
        if final:
            active = self.plan.active
            passed = dict(zip(active, self.pool.map(lambda c: self.final_early_ok(c, self.res[c]), active)))
        need = []
        for c in self.plan.active:
            late_bad = not passed.get(c, True)
            info = self.res[c]["info"]
            step_bad = c not in front and not step_ok(info, self.peak_ch[c])
            e1_bad = c not in front and e1_unbalanced(info["e1"])
            if step_bad or e1_bad or late_bad:
                need.append((c, "final_early" if late_bad else "both" if step_bad and e1_bad
                             else "e1" if e1_bad else "step_ok"))
        results = self.pool.map(lambda item: self._search_e1_seed(item[0], final), need)
        changed_front = []
        for (c, reason), (best, ap, found) in zip(need, results):
            self.log(f"  {label} E1 시드 탐색 {c} → 올패스 {ap}")
            old_ap, old = self.ap_seed[c], self.res[c]
            if best is not old:
                if c in front:
                    changed_front.append(c)
                self.ap_seed[c], self.res[c] = ap, best
                self.step[c] = best["info"]["early_step"]
                self.stuck.discard(c)
            self.e1_seed_fix_log.append({
                "label": label, "channel": c, "reason": reason, "ap_before": old_ap, "ap_after": ap,
                "lim_before": old["info"]["limiter_reduction_db"],
                "lim_after": best["info"]["limiter_reduction_db"],
                "iters_before": old["info"]["e1"]["iters"], "iters_after": best["info"]["e1"]["iters"],
                "ild_before": old["info"]["e1"]["ild_max_change_db"],
                "ild_after": best["info"]["e1"]["ild_max_change_db"], "found_ok": found})
        if final and changed_front:
            e = self._phantom_early_db()
            lo, hi = self.phantom_range
            self.early_seed_log.append({
                "label": f"{label} 팬텀 실측", "channels": changed_front,
                "phantom_e20_50_db": e, "in_range": bool(lo <= e <= hi)})

    def _phantom_early_db(self):
        """렌더된 FL+FR의 팬텀 초기 에너지(직접음 대비 dB)."""
        t0 = min(self.syn.t0s["FL"], self.syn.t0s["FR"])
        win = self.cfg.window
        fl, fr = (self.materialize(c, self.res[c])["y"] for c in ("FL", "FR"))
        both = (fl + fr)[:t0 + ms(win.b) + ms(80)]
        m = bp(both, "mid")
        return db(energy(m, t0 + ms(win.a), t0 + ms(win.b)) / energy(m, 0, t0 + ms(5)))

    def select_fl_fr_early_seeds(self, flatten_idx_fl=0, flatten_idx_fr=0, label="초기"):
        """FL/FR 올패스 시드 조합을 팬텀 20~50ms, 정점, 리미터로 고른다.

        early_ap_seed_pool x early_ap_seed_pool 조합을 먼저 평가하고, 범위 안에 E1 균형 조합(e1_unbalanced가
        아닌 조합)이 없으면 최대 _ap_seed_limit(pool_size)까지 pool_size씩 지연 확장한다.
        """
        syn = self.syn
        win = self.syn.cfg.window
        prefer_short = True  # E1 보정이 남는 조합은 뒤로 미룬다
        idx = {"FL": flatten_idx_fl, "FR": flatten_idx_fr}
        pool_size = self.cfg.early_ap_seed_pool

        def measure(task):
            c, s = task
            t0 = syn.t0s[c]
            wa, wb = t0 + ms(win.a), t0 + ms(win.b)
            basis = syn.basis(c)
            lo, hi = basis.lo, basis.hi
            e1 = self.early_e1(c, s, idx[c])
            n = min(wb + ms(80), len(e1["er"]))
            e_c = np.sqrt(self.trans_ch[c]["P_early"] * syn.D[c] / FS) * e1["er"][:n]
            total, pk = limit_gain(basis.peak, e_c[lo:hi], wa - lo, wb - lo, syn.dref[c], self.peak_ch[c])
            red = 0.0
            if not np.all(total == 1.0):  # 리미터가 걸린 조합만 정점과 감쇠를 다시 잰다
                limited = e_c.copy()
                limited[lo:hi] *= total[:, None]
                dry = basis.f[:n]
                e_unlim = energy(bp(dry + e_c, "mid"), wa, wb)
                e_lim = energy(bp(dry + limited, "mid"), wa, wb)
                pk = peak_20_50((dry + limited)[lo:hi], t0 - lo, syn.dref[c], win)
                red = db(e_unlim / max(e_lim, 1e-30))
            return (bp(e_c, "mid")[wa:wb], pk, red, e1["info"]["iters"], e1["info"]["ild_max_change_db"],
                    e1_unbalanced(e1["info"]))

        mids, pk, red, iters, ild, bad = ({"FL": [], "FR": []} for _ in range(6))

        def evaluate(seeds):
            tasks = [(c, s) for c in ("FL", "FR") for s in seeds]
            for (c, s), values in zip(tasks, self.pool.map(measure, tasks)):
                self.log(f"  {label} {c} 올패스 시드 {s}")
                for store, v in zip((mids, pk, red, iters, ild, bad), values):
                    store[c].append(v)

        evaluate(range(pool_size))

        t0 = min(syn.t0s["FL"], syn.t0s["FR"])
        d_ph = energy(bp((syn.dry["FL"] + syn.dry["FR"])[:t0 + ms(60)], "mid"), 0, t0 + ms(5))
        lo, hi = self.phantom_range

        def combo(sl, sr):
            a, b = mids["FL"][sl], mids["FR"][sr]
            n = min(len(a), len(b))
            e = db(float(np.sum((a[:n] + b[:n]) ** 2) / 2) / d_ph)
            key = (max(pk["FL"][sl] - self.peak_ch["FL"], 0) + max(pk["FR"][sr] - self.peak_ch["FR"], 0),
                   max(red["FL"][sl] - 1.5, 0) + max(red["FR"][sr] - 1.5, 0),
                   max(pk["FL"][sl], pk["FR"][sr]), abs(e - self.phantom_mid), sl, sr)
            if prefer_short:
                key = (int(max(iters["FL"][sl], iters["FR"][sr]) > 0), *key)
            key = (int(bad["FL"][sl] or bad["FR"][sr]), *key)  # E1이 귀 균형을 해치는 조합은 맨 뒤
            return key, e

        def balanced(v):
            sl, sr = v[0][-2], v[0][-1]
            return not (bad["FL"][sl] or bad["FR"][sr])

        def within_limits(v):
            sl, sr = v[0][-2], v[0][-1]
            return (pk["FL"][sl] <= self.peak_ch["FL"] and pk["FR"][sr] <= self.peak_ch["FR"]
                    and red["FL"][sl] <= 1.5 and red["FR"][sr] <= 1.5)

        combos = [combo(sl, sr) for sl in range(pool_size) for sr in range(pool_size)]
        combos_r1 = list(combos)
        inside_r1 = [v for v in combos_r1 if lo <= v[1] <= hi]
        inside = list(inside_r1)
        cur, limit = pool_size, _ap_seed_limit(pool_size)
        if not any(balanced(v) for v in inside):
            while cur < limit:
                nxt = min(cur + pool_size, limit)
                evaluate(range(cur, nxt))
                new = [combo(sl, sr) for sl in range(nxt) for sr in range(nxt) if sl >= cur or sr >= cur]
                combos += new
                inside += [v for v in new if lo <= v[1] <= hi]
                cur = nxt
                if any(balanced(v) and within_limits(v) for v in inside):
                    break
        clean_inside = [v for v in inside if balanced(v)]
        if clean_inside:
            key, e = min(clean_inside, key=lambda v: v[0])
        elif inside_r1:  # 확장해도 없으면 1라운드 조합에서만 골라 확장 전보다 나빠지지 않게 한다
            key, e = min(inside_r1, key=lambda v: v[0])
        else:
            key, e = min(combos_r1, key=lambda v: (min(abs(v[1] - lo), abs(v[1] - hi)), v[0]))
        sl, sr = key[-2], key[-1]
        self.ap_seed["FL"], self.ap_seed["FR"] = sl, sr
        self.stuck -= {"FL", "FR"}  # 시드가 바뀌면 flatten 단계를 다시 모두 시험한다
        self.early_seed_log.append({
            "label": label, "flatten_idx": [flatten_idx_fl, flatten_idx_fr], "selected_seeds": [sl, sr],
            "phantom_e20_50_db": e, "in_range": bool(lo <= e <= hi), "pk_db": [pk["FL"][sl], pk["FR"][sr]],
            "lim_red_db": [red["FL"][sl], red["FR"][sr]],
            "range_min_max_db": [min(v[1] for v in combos), max(v[1] for v in combos)],
            "pool_evaluated": cur})
        self.early_seed_log[-1].update(e1_iters=[iters["FL"][sl], iters["FR"][sr]],
                                           e1_ild_db=[ild["FL"][sl], ild["FR"][sr]])
        self.log(f"  {label} FL/FR 올패스 시드 {sl}/{sr}, 팬텀 20~50ms {e:.2f} dB")

    def mid_ild_pass(self, label):
        """쌍 평균 500Hz~2kHz 총 ILD가 원본+0.45dB를 넘는 쌍만 직접음 ILD를 줄인다. 반환: 바뀐 채널.

        바뀐 채널의 직접음은 여기서 다시 만든다.
        """
        syn, plan = self.syn, self.plan
        changed, log = [], {}
        self.order_clamped.clear()  # 마지막 판정의 상한 상태만 남긴다

        def measure(c):
            basis = syn.basis(c)
            out = self.spectra(self.res[c])[0]
            synth = out - basis.X
            return (basis.self_total["mid"], _cross(synth, synth, "mid"), syn.low_mid[c], syn.input_mid[c])

        energies = dict(zip(plan.active, self.pool.map(measure, plan.active)))
        direct_now = {}

        def direct_pair(src, chs):
            values = []
            for c in chs:
                key = (id(src[c]), c)
                if key not in direct_now:
                    direct_now[key] = ear_mid_head(src[c], syn.t0s[c] + ms(5))
                values.append(side_ild(direct_now[key], plan.az[c]))
            return float(np.mean(values))

        def final_pair(chs):
            """지금 이득의 직접음 ILD. 재분할과 꼬리 감쇠는 t0+15ms 뒤만 바꾸므로 직접음을 다시 만들지 않는다."""
            values = []
            for c in chs:
                t0 = syn.t0s[c]
                sig = syn._fir_direct(syn.dry_raw[c], syn.low_gains[c], syn.mid_gains[c], t0 + ms(45))
                values.append(side_ild(ear_mid_head(sig, t0 + ms(5)), plan.az[c]))
            return float(np.mean(values))

        front, side, rest = plan.mid_pair_order()
        side = sorted(side, key=lambda p: direct_pair(syn.dry_low, p))  # 저역 보정 후 직접음 ILD 오름차순
        for left, right in front + side + rest:
            data, now, orig = [], [], []
            for c in (left, right):
                i = ipsi_index(plan.az[c])
                j = 1 - i
                d, r, d0, ex = energies[c]
                now.append(db((d[i] + r[i]) / (d[j] + r[j])))
                orig.append(side_ild(ex, plan.az[c]))
                data.append((d0[i], d0[j], r[i], r[j]))
            entry = {"tot_ild_now_db": float(np.mean(now)), "tot_ild_original_db": float(np.mean(orig))}
            key = f"{left}/{right}"
            log[key] = entry
            base_cap = MID_ILD_RED_MAX_DB - MID_CAP_SAFETY
            pair_cap_red = base_cap
            position = side.index((left, right)) if (left, right) in side else 0
            if position:  # 직접음 ILD 순서: 앞 쌍의 최종값 + 0.10dB 아래로 내려가지 않게 한다
                previous = side[position - 1]
                previous_final = final_pair(previous)
                own_low = direct_pair(syn.dry_low, (left, right))
                pair_cap_red = min(pair_cap_red, max(0.0, own_low - (previous_final + 0.10)))
                entry.update(previous_pair="/".join(previous), previous_final_pair_db=previous_final,
                             own_low_pair_db=own_low, pair_cap_red_db=pair_cap_red)
                if pair_cap_red <= 0.01:
                    entry["action"] = "보정 없음(순서 보호)"
                    if entry["tot_ild_now_db"] > entry["tot_ild_original_db"] + MID_ILD_MARGIN_DB:
                        entry["clamped_by_order"] = True
                        self.order_clamped.add(key)
                    continue
            if entry["tot_ild_now_db"] <= entry["tot_ild_original_db"] + MID_ILD_MARGIN_DB:
                entry["action"] = "유지"
                continue
            g_i, g_c = [], []
            for (di, dc, ri, rc), target in zip(data, orig):
                r_tot = lin(target + MID_ILD_MARGIN_DB)
                s = di + dc
                ni = float(np.clip((r_tot * (s + rc) - ri) / (1.0 + r_tot), 0.05 * s, 0.95 * s))
                g_i.append(db(ni / di))
                g_c.append(db((s - ni) / dc))
            gi, gc = float(np.mean(g_i)), float(np.mean(g_c))
            entry["requested_ipsi_contra_db"] = [gi, gc]
            if gc <= 0:  # 직접음 ILD를 키우는 보정은 하지 않는다
                entry["action"] = "보정 없음(ILD 증가 방향)"
                continue
            cap_c = MID_CONTRA_MAX_DB - MID_CAP_SAFETY
            clamped = gc > cap_c
            gc = min(gc, cap_c)
            if gc - gi > pair_cap_red:
                if pair_cap_red < base_cap:
                    entry["clamped_by_order"] = True
                    self.order_clamped.add(key)
                Di, Dc = data[0][0] + data[1][0], data[0][1] + data[1][1]
                k = lin(-pair_cap_red)
                a_c = (Di + Dc) / (k * Di + Dc)  # 쌍 합 직접음 에너지 유지
                gi, gc, clamped = db(k * a_c), db(a_c), True
            il = ipsi_index(plan.az[left])
            old_i, old_c = self.mid_target[left][il], self.mid_target[left][1 - il]
            if (gc - gi) - (old_c - old_i) <= MID_DEADBAND_DB:
                entry["action"] = "유지(기존 보정이 더 크거나 차이가 작음)"
                continue
            entry.update(action="적용", applied_ipsi_contra_db=[gi, gc], clamped=bool(clamped))
            for c in (left, right):
                target = np.zeros(2)
                target[ipsi_index(plan.az[c])], target[1 - ipsi_index(plan.az[c])] = gi, gc
                self.mid_target[c] = target
                changed.append(c)
            gains = syn.pool.map(lambda c: syn.fit_mid(c, self.mid_target[c]), (left, right))
            syn.mid_gains[left], syn.mid_gains[right] = gains
        syn.update_dry(changed)
        self.mid_log.append({"pass": label, "pairs": log})
        return changed

    def finish(self):
        """최종 후보에만 필요한 올패스 없는 초기반사와 올패스 전후 비교를 만든다."""
        built = self.pool.map(lambda c: self._noap_final(self.materialize(c, self.res[c])), self.plan.active)
        for c, (noap_final, einfo) in zip(self.plan.active, built):
            r = self.res[c]
            self.res[c] = {"y": r["y"], "early_final": r["early_final"], "noap_final": noap_final,
                           "info": dict(r["info"], early=einfo), "unit": r["unit"], "g_l": r["g_l"]}

    def build(self):
        syn = self.syn
        syn.select_seeds()
        plan = self.plan
        joint = plan.has_front_pair
        self._quick_eq_solve()  # 올패스는 크기가 1이라 시드 선택 전에 푼다. 선택이 만든 초기 EQ 캐시를 렌더가 다시 쓴다
        if joint:
            self.select_fl_fr_early_seeds(0, 0, "초기")
        self.render_many(plan.active, "초기")
        before_l = self.eq_l
        if self.eq_pass(safety_only=True):  # 실측 편차가 안전 범위 밖일 때만 근사 EQ를 고친다
            late_changed = not np.array_equal(before_l, self.eq_l)
            self.render_many(plan.active if late_changed else plan.ground, "EQ1")
        self.research()
        self.fix_e1_seeds("EQ후")

        if joint:
            e20_50 = self._phantom_early_db()
            lo, hi = self.phantom_range
            reselect = not lo <= e20_50 <= hi
            reselect = reselect or any(e1_unbalanced(self.res[c]["info"]["e1"]) for c in ("FL", "FR"))
            self.early_seed_log.append({"label": "EQ후 실측", "phantom_e20_50_db": e20_50, "reselect": reselect})
            if reselect:
                self.select_fl_fr_early_seeds(self.step["FL"], self.step["FR"], "EQ후 재선택")
                self.render_many(("FL", "FR"), "FL/FR 재렌더")

        # 확장 설정에서 잔향이 입력보다 1dB 넘게 줄면(근거리) 총 ILD가 커지는 것이 자연스러워 직접음 ILD를 줄이지 않는다
        if self.cfg.is_extended and self.drr_delta_db < -1.0:
            self.log(f"  중역 ILD 보정 생략: 입력보다 잔향 감소(DRR 증가) {-self.drr_delta_db:.1f} dB")
        else:
            changed = self.mid_ild_pass("1차")
            self.render_many(changed, "중역 ILD 1차")

            changed = self.mid_ild_pass("2차")
            if changed:
                eq_changed = self.eq_pass()
                self.render_many(plan.active if eq_changed else changed, "중역 ILD 2차")

        self.fix_e1_seeds("최종 렌더 후", final=True)  # 뒤에 eq_pass를 실행하지 않는다
        self.fix_transition()
        if self.cfg.is_extended:  # finish()가 스펙트럼 자료를 버리기 전에 구한다
            self.eq_info["expected_dev_db"] = self.expected_dev()
        self.finish()
        out = np.zeros((syn.spec.n_out, plan.layout.n_channels))
        for c in plan.active:
            s = plan.spk[c]
            y = self.res[c]["y"] if self.scale[c] == 1.0 else self.res[c]["y"] * self.scale[c]
            out[:, s.left_idx] = y[:, 0]
            out[:, s.right_idx] = y[:, 1]
        return out


# ---------------------------------------------------------------- 진입점
def apply_lfe(out, x, layout, lfe_info):
    """LFE와 레이아웃에 없는 트랙을 출력에 채운다(처리 대상 채널은 건드리지 않는다)."""
    used = {i for s in layout.speakers for i in (s.left_idx, s.right_idx)}
    for i in range(layout.n_channels):
        if i not in used:
            out[:, i] = x[:, i]
    sp = layout.lfe_speaker()
    if sp is None:
        return out
    cols = [sp.left_idx, sp.right_idx]
    mode = lfe_info["lfe_mode"]
    if mode == "passthrough":
        out[:, cols] = x[:, cols]
    elif mode == "scaled_fc_copy":
        fc = next(s for s in layout.speakers if s.name == "FC")
        out[:, cols] = out[:, [fc.left_idx, fc.right_idx]] * lfe_info["scale"]
    elif mode == "silent":
        out[:, cols] = 0.0
    else:
        raise ValueError(f"알 수 없는 lfe_mode: {mode}")
    return out


def run_core(x_48k: np.ndarray, t0s: dict[str, int] | None = None, config: ShapeConfig | None = None,
             progress: Callable[[str], None] | None = None, *, layout=None, early_modes=None,
             noise_floor_info=None, lfe_info=None) -> CoreResult:
    """(98646, C) 48kHz, min t0 = 1149인 코어 BRIR을 셰이핑한다.

    decay_t가 1.5s를 넘으면 (spec.n_out, C) 입력도 받는다. (98646, C) 입력은 spec.n_out까지 제로패딩하며,
    출력 길이는 어느 쪽이든 spec.n_out이다.

    layout을 생략하면 standard-32ch다. t0s를 생략하면 채널별 두 귀 onset 중 이른 값을 쓴다.
    early_modes(채널 -> shift/ceil/synthetic)를 생략하면, layout과 noise_floor_info도 없을 때는
    천장=ceil, 나머지=shift이고, 그 밖에는 자동 판정한다.
    """
    cfg = ShapeConfig() if config is None else config
    auto_early = layout is not None or noise_floor_info is not None
    layout = layouts.BUILTIN_LAYOUTS["standard-32ch"] if layout is None else layout
    x = np.array(x_48k, dtype=np.float64, order="C")  # 호출자 배열은 건드리지 않는다
    spec = ir_spec(cfg)
    if x.ndim != 2 or x.shape[1] != layout.n_channels or x.shape[0] not in (N, spec.n_out):
        allowed = " 또는 ".join(f"({n}, {layout.n_channels})" for n in sorted({N, spec.n_out}))
        raise ValueError(f"입력 shape은 {allowed}여야 합니다: {x.shape}")
    if not np.isfinite(x).all():
        raise ValueError("입력에 NaN 또는 Inf가 있습니다")
    speakers = layout.active_speakers(x)
    if not speakers:
        raise ValueError("신호가 있는 방향 채널이 없습니다")
    plan = ChannelPlan(layout, speakers)
    if t0s is None:
        t0s = {c: min(onset(plan.pair(x, c)[:, 0]), onset(plan.pair(x, c)[:, 1])) for c in plan.active}
    else:
        t0s = {c: int(t0s[c]) for c in plan.active}
    if not min(t0s.values()) >= ms(1):
        raise ValueError(f"직접음 도착(t0)은 {ms(1)}샘플 이상이어야 합니다: {min(t0s.values())}")
    lfe_info = layouts.analyze_lfe(x, layout) if lfe_info is None else lfe_info
    if len(x) < spec.n_out:
        x = np.concatenate([x, np.zeros((spec.n_out - len(x), layout.n_channels))])

    modes = {c: "ceil" if plan.role[c] == "ceiling" else "shift" for c in plan.active}
    if early_modes is None and auto_early:
        from . import early_fallback  # 순환 import 방지
        early_modes = early_fallback.classify_early_modes(
            x, speakers, t0s, noise_floor_info, cfg.early_db,
            target_width_ms=cfg.window.effective_width_ms)["modes"]
    for c, mode in (early_modes or {}).items():
        if c in modes:
            if mode not in ("shift", "ceil", "synthetic"):
                raise ValueError(f"{c}: 알 수 없는 early mode: {mode}")
            modes[c] = mode

    with Pool(cfg.workers) as pool:
        syn = Synth(x, t0s, cfg, plan, modes, progress, pool)
        ren = Renderer(syn)
        out = apply_lfe(ren.build(), x, layout, lfe_info)
    return CoreResult(
        out_f64=out, out_f32=out.astype(np.float32), t0s=t0s,
        late_seeds=syn.seeds, early_ap_seeds=ren.ap_seed, early_flatten_steps=ren.step,
        seed_info=syn.seed_info, seed_research=ren.research_log, e1_seed_fix_log=ren.e1_seed_fix_log,
        early_seed_selection=ren.early_seed_log, mid_ild_log=ren.mid_log,
        eq_info=dict(ren.eq_info, centers_hz=EQ_C.copy(), early_db=ren.eq_e, late_db=ren.eq_l),
        target=syn.target, hrtf_weights=syn.winfo,
        synthesis_info={c: ren.res[c]["info"] for c in plan.active},
        dry=syn.dry, dry_raw=syn.dry_raw, dry_low=syn.dry_low,
        low_gains=syn.low_gains, mid_gains=syn.mid_gains,
        low_ild_info=syn.ild_info, lp_tail_info=syn.lp_info, mid_target=ren.mid_target,
        proj_info=syn.proj_info, trans=ren.trans, tg=ren.tg, rendered=ren.res,
        config=cfg, plan=plan, x_core=x, D=syn.D, dref=syn.dref, early_modes=modes,
        target_mode=syn.target_mode, low_repr_used=syn.low_repr, low_repr_mode=syn.low_repr_mode,
        low_repr_estimate=syn.low_repr_estimate, lfe_info=lfe_info,
        order_clamped=sorted(ren.order_clamped), peak_limit=ren.peak,
        n_out=spec.n_out, fade_a=spec.fade_a, fade_b=spec.fade_b, drr_delta_db=ren.drr_delta_db,
        input_stats={"e20_100": syn._orig_20_100, "spectrum": ren._input_cache, "ear_mid": syn.input_mid},
        oct_rho=syn.oct_rho, room_metrics=acoustics.estimate_room(cfg, ren.trans),
        channel_k_db=ren.k_db, channel_delta_db=ren.delta_db, channel_scale=ren.scale,
    )
