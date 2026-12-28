# 알고리즘

코드: `scripts/brir_modifier/`(`acoustics.py`, `dsp.py`, `core.py`, `io.py`, `early_fallback.py`, `layouts.py`, `verify.py`).

## 파이프라인

```text
입력 (다채널 WAV | 스피커별 WAV 폴더)
  |  레이아웃 해석, 활성 채널, 좌우 뒤바뀜 검사, LFE 판정, 잡음 바닥
  v
정규화   48 kHz / min t0 = 1149 샘플(23.94 ms) / N = 98646 (2.055 s)
  |
  +--> 직접음    3대역 분해 -> 저역+중역 영위상 FIR -> 120~150 Hz 재분할 -> 저역 꼬리 감쇠
  |
  +--> 초기반사  shift | ceil | synthetic -> 평탄화 -> 채널당 단일 LTI 올패스
  |              -> EQ, 전이 포락선 -> 공통 E1
  |
  +--> 후기잔향  target -> HRTF 확산 기저 -> STFT 투영 -> 셸프, HPF, EQ -> 포락선
  v
합산, 채널별 게인 캘리브레이션, 1.9~2.0 s 페이드아웃, LFE 채우기
  |
  +--> 3분류 검증 + K-가중 권장 게인 (48 kHz 코어 신호로 판정)
  v
역정규화 (trim 기본 | full, 입력 샘플레이트로 역리샘플) -> float32 WAV + 리포트
```

## 정규화와 역정규화

- `t0`는 피크의 10%에 처음 닿는 샘플이며, 두 귀 중 이른 쪽을 쓴다.
- 입력이 이미 `48 kHz / 98646 / min t0 = 1149`이면 손대지 않는다.
- 그 밖에는 리샘플(컨볼루션 이득 보정), `t0` 이동, 자르기 또는 0 채우기를 한다. 정규화한 길이가 `STANDARD` 2.055 s, `LONG` 2.73 s를 넘는 부분은 버린다.
- `trim`(기본): 앞에 더한 구간을 제거한다. 제거분이 직접음 대비 -60 dB를 넘으면 최대 5 ms를 남긴다.
- `full`: `min t0 = 23.94 ms`인 코어 시간축을 유지한다.
- 출력 길이는 입력 길이와 같지 않을 수 있고, 페이드아웃 뒤는 0이다.

### IR 길이 (`IRSpec`)

`core.ir_spec(cfg)`가 `decay_t`로 고른다. 위의 `N = 98646`과 2.0 s 페이드아웃은 `STANDARD` 값이다.

| 이름 | 조건 | 길이(샘플) | 페이드아웃(샘플) | 원형 STFT 주기 |
| --- | --- | --- | --- | --- |
| `STANDARD` | `decay_t <= 1.5` | 98646 (2.055 s) | 91200 ~ 96000 (1.9 ~ 2.0 s) | 98304 |
| `LONG` | `decay_t > 1.5` | 131072 (2.73 s) | 123626 ~ 128426 (2.58 ~ 2.68 s) | 131072 |

`LONG`은 정규화한 입력을 131072 샘플까지 보존하고 부족하면 뒤를 0으로 채운다. 코어 출력도 그 길이다. `48 kHz / 98646 / min t0 = 1149` 입력은 `run_core`가 채운다.

## 직접음

- 저역(120~250 Hz 아래)은 전체 길이를 유지하고, 중역은 `t0+12~15 ms`, 고역(400~700 Hz 위)은 `t0+5~7 ms`에서 닫는다.
- 150~400 Hz 직접음 ILD는 기본적으로 원본을 보존한다. `low_ild=true`이면 거리 연동 강체 구 물리 목표 ILD로 보정한다(ITD 보존, [저역 ILD 보정](#저역-ild-보정)).
- 500 Hz~2 kHz는 좌우 쌍의 총 ILD가 원본 +0.45 dB를 넘을 때만 줄인다. 직접음 ILD 순서를 보호한다.
- 위쪽 대역은 `t0+15~45 ms`에 0으로 줄고, 120~150 Hz 아래 꼬리는 125 Hz 감쇠 시간이 길면 추가로 감쇠한다.

직접음은 ILD 보정과 게이트를 거친 신호이므로 원본과 비트 단위로 같지는 않다.

### 저역 ILD 보정

- **기본 꺼짐:** `low_ild=false`(기본)이면 보정하지 않고 원본 `150~400 Hz` ILD를 보존한다(`eligible=false`, `reason: 비활성`). CLI `--low-ild`, 설정 JSON, GUI 세부 설정에서 켠다. 아래 내용은 `low_ild=true`일 때 적용한다.
- **목표:** Duda & Martens(1998) 강체 구(반지름 `8.75 cm`) 전달함수의 `150~400 Hz` 대역 에너지 비를 음원 쪽 ILD로 쓴다. 거리 `r`은 [등가 공간 추정](#등가-공간-추정)의 음원 거리(전이를 풀지 않은 닫힌 식)다. 왼쪽 음원(`az < 0`)은 `+`, 오른쪽은 `-`(L/R dB)다.
- **제외:** 센터 역할 채널과 `|cos(el)·sin(|az|)| < 0.05`(정중면)인 채널.
- **방법:** 두 귀 에너지 합을 유지하는 귀별 이득을 영위상 FIR로 적용해 ITD를 보존한다. 직접음 창(`t0+10~12 ms`에서 닫음)에서 다시 재며 맞춘다.
- **상한:** 귀별 이득은 `±1 dB`. 넘으면 목표를 현재 값 쪽으로 당기고(`lam *= 0.98/gmax`), 잔차가 `0.05 dB` 이상이면 절반으로 줄여 최대 4회 시도한다. 모두 실패하면 보정하지 않는다(`reason: 미수렴`).
- **기록(`CoreResult.low_ild_info`):** `applied`, `eligible`, `ild_before_db`, `ild_after_db`, `target_db`, `target_distance_m`, `alpha`(목표까지 간 비율), `gain_l_db`, `gain_r_db`, `clamped`, `converged`, 미수렴 또는 비활성 시 `reason`.

## 초기반사 (`t0+22~71.5 ms`)

아래 시각은 기본 창(`itdg_ms=22`, `early_end_ms=60`) 기준이다. 창을 바꾸면 [초기반사 창](#초기반사-창)에 따라 함께 이동한다.

좌우 쌍 단위로 판정한다. 증폭 필요량은 22~60 ms 목표에 맞추려면 원본 5~30 ms를 몇 dB 키워야 하는지다.

| 조건 (위에서부터) | 방식 |
| --- | --- |
| 증폭 필요량 > 12 dB, 또는 5~30 ms SNR < 15 dB | `synthetic` |
| 30~45 / 5~30 ms 밀도비 < -7.3 dB, 또는 30~45 ms SNR < 10 dB | `ceil` |
| 그 밖 (증폭량 ≤ 12 dB, 밀도비 ≥ -7.3 dB) | `shift` |

- SNR 조건은 잡음 바닥을 잴 수 있을 때만 적용한다.
- `shift`: 원본 `t0+5 ms` 이후의 고역과 `t0+15 ms` 이후의 저중역을 뒤로 옮긴다.
- `ceil`: 옮길 원본이 짧은 경우용이다. 별도 올패스를 거친 연장 조각으로 뒤쪽을 채운다.
- `synthetic`: 22~70 ms에 반사 606개를 만든다. 12개 가상 방향을 가장 가까운 활성 스피커의 직접음 커널에 연결하고 8 kHz 공기 흡음 필터를 건다. **실청 미확인.**
- 평탄화(4 ms, 1 ms) 뒤 채널당 단일 LTI 올패스를 건다. 두 귀에 같은 필터라 올패스 전후의 ILD와 IC가 보존된다(`shift`/`ceil`).
- 공통 E1: 두 귀에 같은 영위상 이득으로 200~4000 Hz 스펙트럼 리플을 줄인다. 누적 보정은 ±4 dB.
- `FL/FR`은 올패스 시드 조합을 팬텀 22~60 ms 에너지, 정점, 리미터로 고른다. 처음에는 `early_ap_seed_pool`×`early_ap_seed_pool`(기본 12×12)을 평가하고, 팬텀 범위 안에 E1 균형 조합이 없으면 최대 `max(pool, min(4*pool, 48))`까지 `pool`씩 지연 확장한다. 확장해도 없으면 처음 조합에서 고른다. 그 밖의 채널은 필요할 때만 `fix_e1_seeds`가 다른 시드를 찾는다. 이 탐색도 E1 ILD/IC 조건이나 최종 초기반사 점검이 미달이면 같은 상한까지 지연 확장한다.

## 후기잔향

1. **target**(1/3옥타브 크기와 IC), 3단계 폴백. 리포트의 `target_mode`에 기록된다.
   - `ground`: 30~150 ms 에너지가 직접음 대비 -25 dB 이상인 지상 채널의 30~300 ms
   - `all_valid`: 지상에 없으면 조건을 만족하는 전체 채널
   - `kernel_fallback`: 모두 없으면 직접음 커널과 확산음장 IC
2. **HRTF 확산 기저:** 직접음 커널(`t0-1 ms ~ t0+6 ms`)로 잡음을 여러 방향에서 합성한다. 280 Hz 아래는 확산음장 상관 `sinc(2·f·0.18/343)`을 가진 잡음으로 바꾼다.
3. **STFT 투영:** 원형 STFT 창 2개 `(4096, 16384)`에서 크기와 귀 간 위상차를 동시에 target에 맞춘다(최대 3회).
4. 동상 영위상 셸프(180~280 Hz) 분해, HPF(120 Hz, center는 170 Hz), EQ, 정규화.
5. **포락선**을 맨 마지막에 곱한다. 52~68 ms에서 페이드인한다.

### 음색 EQ

지상 채널의 평균 스펙트럼을 원본에 맞추는 초기반사 EQ와 후기 EQ다.

1. **해석적 사전 수렴:** 렌더 전에 근사 합성(EQ 0, 이론 이득, E1과 리미터 생략)의 스펙트럼으로 4회 반복해 EQ를 정한 뒤 초기 렌더를 한다.
2. **실측 안전망:** 초기 렌더의 편차가 250 Hz~8 kHz `±1.05 dB`, 63~200 Hz `-0.1 ~ +2.1 dB` 안이면 EQ를 그대로 둔다. 벗어나면 실측으로 한 번 갱신하고, 바뀐 폭이 충분할 때만 다시 렌더한다. 검증 허용치(`±1.5 dB`, `-0.5 ~ +2.5 dB`)는 바뀌지 않는다.
3. 중역 ILD 2차 보정으로 직접음이 바뀌면 실측으로 다시 갱신한다(안전 범위와 무관).

## 병렬 처리

채널과 시드 단위 작업을 `workers`개의 스레드로 나눈다. 메인 스레드가 채널·시드 순서로 결과를 합치므로 `workers=1`과 `8`의 출력은 같다(기준 9.1.4, 제거 전 공간 프로필 3종에서 확인).

### 포락선

`p = plateau_ms/1000`, `T = decay_t`, 전이 폭 `w = 0.040 s`, `t`는 `t0` 기준 초.

```text
u      = clip((t - (p - w/2)) / w, 0, 1)
h(t)   = w * (u/2 - sin(pi*u) / (2*pi)) + max(t - (p + w/2), 0)
env_dB = -(60 / T) * h(t)
```

기본값에서는 80 ms까지 평탄, 80~120 ms `C²` 전이, 이후 `T=1.0 s` 일정 지수 감쇠다. `plateau_ms ≥ early_end_ms + 20`이므로 전이 폭은 설정과 관계없이 40 ms다.

### 고역 감쇠 (`freq_decay`)

ISO 9613-1 순수 공기 흡수(`20 °C`, `50 %`, `101.325 kPa`)만 주파수별 감쇠에 더한다. 표면 흡음은 전 대역에서 같다고 본다.

```text
da(f)   = max(alpha(f) - alpha(1 kHz), 0)          # dB/m
1/T(f)  = 1/T + freq_decay * 343 * da(f) / 60
```

- `4, 8, 16 kHz`의 감쇠 곡선을 1옥타브 폭 상보 raised-cosine 대역(합 1)으로 섞어 후기 잔향에만 적용한다. 평탄 구간에서는 대역 간 차이가 없다.
- 플래토 검증의 이론 곡선(`oct_rho`)과 음색 EQ(`r_eq`)는 이 감쇠를 의도한 것으로 반영해 되돌리지 않는다. `freq_decay=0`이면 둘 다 없다.
- `air_max_db`(초기반사 공기 흡수)와는 별개다.

### 등가 공간 추정

`acoustics.estimate_room`의 계산이다. `T = decay_t`, `b = early_end_ms`. 공간 치수(`room_*_m`)가 있으면 아래의 `W`, `D`, `H` 추정 대신 그 값을 쓰고 `alpha_bar`는 `1 - exp(-24 ln10 V / (343 S T))`다. 없으면 다음과 같다.

```text
W_mix = 0.45 * (b - 12)          # Lindau et al. 2012: t_mp = 20*V/S + 12, V/S = W/9
W_T   = 55.9 * 0.30 * T          # Eyring, a0 = -ln(1 - alpha_bar) = 0.30
W = D = sqrt(W_mix * W_T)        # 두 추정의 기하 평균
H = 0.4 * W,  V = 0.4 * W^3      # 1:1:0.4 형상
d_c    = 0.057 * sqrt(Q * V / T) # Q = 2.5
r/d_c  = sqrt(E_rev / D_direct)  # 전이 풀이가 있으면 pre50 + post50, 없으면 10^(early_db/10) + 10^(late_db/10)
r      = d_c * r/d_c
```

`V`와 `d_c`는 `early_db`, `late_db`와 무관하다. `T30`은 직접음과 설계 목표 밀도의 역적분에서 `-5~-35 dB`를 회귀해 구한다. 모두 등가 추정치이며 실측 공간이 아니다.

### 공간 설계 (`design_room`)

GUI의 `/api/design-room`이 쓴다. 입력은 `W, D, H`, 거리 `r`, 잔향 `T`이며 `r`은 바닥 대각선 이하여야 한다. `0.80`, `1.10`, `5.9`는 **경험적 보정 상수**(실측 물리 상수가 아님)로, 기본 공간(19×19×7.6 m, 3.8 m, 1.0 s)에서 기본 설정을 약 0.1~0.2 dB 안으로 재현하도록 골랐다. `clamp`는 범위 제한이며 ms 값은 0.5 ms 단위로 반올림한다.

자동 설계의 상한은 `itdg` 28 ms, `end` 80 ms(C80 경계)다. 수동 설정 범위(`itdg_ms` 10~35 ms, `early_end_ms` 30~90 ms)는 그대로다. `build`는 기본값의 램프 길이(50 - 22 = 28 ms)를 상한으로 둔 심리음향적 상승 완충 구간이며, `t^2` 반사 밀도 법칙이 아니다. `f_e`는 지수 감쇠 분배와 밀도비 상한(`K = 5.9`) 중 작은 값으로, 대형 홀의 과다한 초기 반사와 건조한 방의 급격한 밀도 단차를 함께 막는다.

```text
V = W*D*H,  S = 2(WD + WH + DH)
d_c   = 0.057 * sqrt(2.5 * V / T),   E_rev = (r / d_c)^2
itdg  = clamp(0.80 * min(hypot(r, 2*max(H-1.2, 0.3)) - r, hypot(r, min(W, D)) - r) / 343 * 1000, 10, 28)
end   = clamp(1.10 * (20*V/S + 12), max(30, itdg+20), min(80, itdg+55))
w     = end - itdg
build = min(end - 10, itdg + 28)                                                 # end >= itdg+20이므로 build >= itdg+10
plat  = clamp(end + 20 + 0.55*max(end-25, 0), end+20, 350)
air   = clamp(-(alpha(12.7 kHz) - alpha(4 kHz)) * 343*(itdg+end)/2000, -6, 0)    # air_start_hz = 4000
tau_e = w - 0.5*(build - itdg)                                                   # ms
peak  = clamp(5.8 - 10 log10(tau_e), -12, -6)
tau_l = (plat - end)/1000 + T / (6 ln10)                                         # s
f_e   = min(1 - exp(-6 ln10 * (end/1000) / T), 5.9*(tau_e/1000) / (5.9*(tau_e/1000) + tau_l))
early_db = 10 log10(E_rev * f_e),   late_db = 10 log10(E_rev * (1 - f_e))
```

한쪽이 범위(`early_db` -18~+6, `late_db` -20~+6)에 걸리면 남는 에너지를 다른 쪽에 싣는다. 양쪽이 모두 한계이거나 도달 거리 `d_c * sqrt(E_early + E_late)`가 `r`과 `max(0.15 m, 8 %)`보다 많이 다르면 `saturated`다.

### 레벨 정의

직접음 에너지 `D`는 0~`t0+5 ms`의 500 Hz~2 kHz 양귀 평균이다.

```text
E(t0+a~b)      = D * 10^(early_db/10)
E(t0+b~)       = D * 10^(late_db/10)
저역(120~250 Hz) b~ = D_low * 10^((late_db + low_rel_db)/10)
```

`D_low`는 같은 저역의 0~`t0+15 ms` 직접음 에너지다. `a = itdg_ms`, `b = early_end_ms`다. `b-10 ~ b+8`(기본 50~68 ms) 전이는 두 적분 목표를 동시에 만족하는 초기 밀도와 후기 배율을 수치로 푼다.

## 기본 파라미터

| 이름 | 기본 | 뜻 |
| --- | --- | --- |
| `early_db` | -4.5 | `a~b` 에너지(직접음 대비 dB) |
| `late_db` | -5.5 | `b` 이후 에너지 |
| `low_rel_db` | -12.0 | 저역 `b` 이후의 추가 상대 레벨 |
| `plateau_ms` | 100.0 | 평탄 구간의 끝 |
| `decay_t` | 1.0 | 이후의 감쇠 시간 T(s) |
| `freq_decay` | 1.0 | 공기 흡수 기반 고역 감쇠 (0 ~ 1) |
| `itdg_ms` | 22.0 | 초기 지연 갭 `a` (10 ~ 35) |
| `early_end_ms` | 60.0 | 초기 구간 끝 `b` (30 ~ 90, `b-a`는 20 ~ 55) |
| `buildup_end_ms` | 50.0 | 빌드업 끝. 0이면 없음, 아니면 `a+10 ~ b-10` |
| `air_start_hz` | 4000.0 | 초기반사 공기 흡수 시작 (2000 ~ 12000) |
| `air_max_db` | -3.0 | 16 kHz에서의 최대 감쇠 (-6 ~ 0, 0이면 없음) |
| `early_peak_rel_db` | -8.0 | `early_db` 대비 초기 정점 한계 (-12 ~ -6) |
| `low_ild` | false | `150~400 Hz` 직접음 저역 ILD 보정 (불리언) |
| `room_width_m`, `room_depth_m`, `room_height_m` | 0.0 | 명시 공간 치수. 셋 다 0이면 추정 |

`low_ild`가 없는 기존 설정 JSON은 기본값 `false`로 읽는다.

그 밖의 범위: `early_db` -18 ~ +6, `late_db` -20 ~ +6, `plateau_ms` 50 ~ 350, `decay_t` 0.25 ~ 2.5. `plateau_ms`는 `early_end_ms + 20` 이상이어야 한다.

## 초기반사 창

`a = itdg_ms`, `b = early_end_ms`(ms, `t0` 기준)일 때 처리와 검증 창은 다음과 같다.

| 용도 | 구간 (기본값) |
| --- | --- |
| 초기 에너지·정점·정규화 | `a ~ b` (22~60) |
| 초기반사 마스크 | `a ~ b+10`, `b+11.5`에서 0 (22~70~71.5) |
| 초기→후기 전이 / 후기 페이드인 | `b-10 ~ b+8` / `b-8 ~ b+8` (50~68 / 52~68) |
| 플래토 평가 시작 | `b+10`, 구간비는 `b+15` (70 / 75) |
| 밀도 기준 / 15 ms 상호상관 지연 | `a+3 ~ b+5` / `a-8 ~ a-2` (25~65 / 14~20) |

DRR, C50, C80 등 표준 지표의 창은 고정이다. 빌드업이 있으면 `a ~ buildup_end_ms`에서 초기 밀도가 raised-cosine으로 올라가며 `buildup` 검사가 추가된다. 공기 흡수는 초기반사 EQ에만 더하고 음색 EQ가 되돌리지 않도록 보정한다. `FL/FR` 올패스 시드 선택에서는 창과 관계없이 E1 보정이 필요 없는 조합을 우선한다. 이전 창 설정(20~50 ms, 빌드업·공기 흡수 없음)은 이 규칙을 쓰지 않던 버전과 `FL/FR` 시드 선택이 달라질 수 있다.

`base_seed`(20261220), `seed_pool`(12), `early_ap_seed_pool`(12, 조건 미달 시 `max(pool, min(4*pool, 48))`까지 지연 확장), `early_control_count`(200), `workers`(라이브러리 기본 1, CLI·GUI 미지정 시 자동 `max(1, min(8, CPU//2))`)는 `--config` JSON으로 바꿀 수 있다. 결과는 시드 기반이라 같은 환경과 설정에서 재현되며, `workers`(스레드 수)에 따라 달라지지 않는다.

## 검증 3분류

`passed = invariant 전부 && target 전부`. 리포트에는 `passed` 필드가 없고 `failures`가 비어 있으면 합격이다.

| 분류 | 항목 |
| --- | --- |
| `invariant` | `format`, `finite`, `silent_zero`, `tail_zero`, `lfe_consistency`, `unmapped_passthrough`, `direct_preserved` |
| `target` | 직접음 보존·ILD·ITD, 초기반사 자기상관·상호상관·IC·ILD·리플, 구간 에너지, DRR/C50/C80, 플래토 구간비, 전이 40~65 ms, 스펙트럼, 총 ILD, 후기 IC, 팬텀 |
| `advisory` | `etc_500ms_median_200hz`, `etc_500ms_median_broadband`, `kurtosis_hi`, `kurtosis_250_mean`, `tot_ild_pair_clamped`, `low_ild_clamped` |

- `low_ild_target`(`target`): 보정 대상이고 상한에 걸리지 않고 수렴한 채널은 저역 ILD가 목표에서 `0.1 dB` 안이어야 한다. 상한에 걸리거나 미수렴한 채널이 있으면 `low_ild_clamped`(`advisory`)가 남는다.
- `direct_preserved`: `t0+5 ms`까지 출력이 처리한 직접음과 `1e-6` 안에서 같고, 분해한 직접음(`dry_raw`)이 입력과 같아야 한다. ILD 보정이 없는 채널은 출력도 입력과 `float32` 비트 단위로 같아야 한다.
- DRR/C50/C80 하한은 설정의 이론값에 고정 여유(`verify.THRESHOLD_MARGINS`)를 더한 값이고, 정점 한계는 `early_db + early_peak_rel_db`다. `etc_500ms_median_200hz`는 설정과 관계없이 `advisory`다.
- 지상 채널에 `synthetic`이 있으면 `spectrum_250_8k`, `spectrum_63_200`은 `advisory`가 된다.
- `synthetic` 채널에는 `early_ap_lti_ild`, `early_ap_lti_ic`, `early_ic_preserve`, `early_ild_preserve`를 적용하지 않는다.
- `advisories`에는 미달한 `advisory` 항목과 입력 처리 경고 문장이 함께 들어간다.

## 확장 설정의 처리와 검증

`ShapeConfig.is_extended`는 공간 치수가 하나라도 있거나, 값이 이전 범위(`core.LEGACY_CONFIG_RANGES`)를 벗어나거나, `early_end_ms - itdg_ms`가 25~40 밖이면 참이다. 참일 때만 아래를 적용하므로 기본 설정의 처리와 판정은 그대로다.

처리: 저역 이득이 물리 하한에 걸리면 고정하고(`low_clamped`), 올패스 선택에서 초기반사 상호상관을 검증과 같은 조건으로 확인하며, 입력보다 잔향이 1 dB 넘게 줄면(`drr_delta_db < -1`) 중역 ILD 보정을 생략한다. 직접음 게이트와 120 Hz 재분할은 초기 창이 이르면 `itdg_ms`, `early_end_ms`에 맞춰 당긴다.

| 규칙 | 내용 |
| --- | --- |
| R1 직접음 잔류 | 게이트 전 직접음의 중역 에너지만큼 `ch_drr`, `direct_over_5_50`, `phantom_drr`의 하한을 낮춤 |
| R2 유효 길이 | 후기 유효 길이가 기본 설정보다 짧으면 `sqrt(비)`(1 ~ 2.2)배로 `seg_50_160`, `seg_80_250`, `seg_ratio_*`, `taper_ratio_*`, `ripple_hi_*` 허용치를 넓힘 |
| R3 짧은 꼬리 | 500 ms의 포락선이 -60 dB 아래면 `cutoff_500ms_rel_mean`, `seg_500_plus`, `taper_ratio_mean_*`를 `advisory`로 옮김 |
| R4 총 ILD | DRR 변화(`|drr_delta_db|`)가 1 dB를 넘으면 `tot_ild_pair`는 `advisory` |

- **확산 예측 하한:** `0 < drr_delta_db <= 1`이면 확산 에너지가 더해질 때 예상되는 총 ILD 감소만큼 지상 쌍의 하한을 내린다.
- **`low_clamped`:** 고정된 채널의 저역 비가 목표보다 +1 ~ +3 dB면 `low_ratio`에서 빼고 `advisory`의 `low_ratio_clamped`로 남긴다.
- **스펙트럼:** `spectrum_250_8k`는 의도한 공기 흡수·고역 감쇠를 뺀 편차로 본다. `spectrum_63_200`은 63~100 Hz의 **절대 레벨** 변화로 판정한다(대역 평균 -0.5 ~ +2.5 dB, 각 대역 -1 ~ +3 dB). 125~200 Hz의 상대 편차는 `advisory`의 `spectrum_125_200`이다. 저역이 1.5 dB 넘게 얇아지면 `advisories`에 문장을 남긴다.

## 게인

`recommended_gain`은 지상 채널의 K-가중 에너지를 원본과 맞추는 값(dB)이다.

- `raw_convolver_gain_db`: 컨볼버가 IR을 그대로 쓸 때

## 알려진 특성과 한계

- **WL/WR 총 ILD:** 기준 결과에서 쌍 평균이 원본보다 `+0.635 dB`로 ±0.6 dB를 넘는다. 직접음 ILD 순서(BL → WL → SL)를 지키는 상한 때문이며, 이 도구는 상한에 걸린 쌍을 `advisory`로 분류한다.
- **후기 ILD 시간 변동:** 기준 결과에서 50 ms 창 ILD의 시간 표준편차가 투영 전 원시 합성의 약 70%(채널별 64~76%)였다.
- 직접음 창에 강한 초저역(예: `60 Hz` 방 모드)이 있으면 `150~400 Hz`로 새는 에너지를 필터로 바꿀 수 없어 저역 ILD 보정이 미수렴(무보정)할 수 있다.
- 기준 9.1.4 입력에서 현재 기본값에 저역 ILD 보정을 켠 설정(`low_ild=true`)은 실청 확인됨(2026-12-26). 현재 기본값(`low_ild=false`)은 같은 입력에서 비교한 스피커 쌍에 한해 실청 확인됨. 그 외 커스텀 설정·다른 실측 BRIR·`synthetic` 폴백도 실청 미확인.
- `synthetic` 폴백은 원본 반사를 옮기는 방식과 다르다. 반사 패턴이 측정한 방을 반영하지 않는다.
- `STANDARD`는 정규화한 길이가 2.055 s, `LONG`은 2.73 s를 넘는 부분을 버린다. 20~120 Hz의 버린 에너지가 -30 dB를 넘으면 `advisories`에 기록한다.
- 시드 평가용 저역 비율(`LOW_REPR = 1.7`)은 입력 추정 중앙값이 1.2~2.7을 벗어날 때만 추정값으로 바꾼다.
- 설정 범위 안이어도 극단값에서는 `target`이 미달할 수 있다.

## 검증 상태

- `tests/test_repro.py`는 `shape_file` 출력을 기대 WAV와 `float32` 비트 단위로 비교한다. 리포트가 있으면 SHA-256을 대조하고 그 `config`로, 없으면 현재 기본값으로 실행한다.
- 과거 승인 기준은 이전 기본값(`early_db=-5`, `plateau_ms=200`, `decay_t=0.72` 등)이었다. 그 기준(9.1.4 표준 32ch, 13채널 실측 BRIR, 48 kHz, `min t0 = 23.94 ms`, 2.055 s): 이전 버전의 `run_core` 결과는 승인 WAV와 `np.array_equal = True`였다. 저역 꼬리 감쇠의 저역 필터 이중 적용 수정과 고속화 재설계(원형 STFT 2-window 투영, 시드 탐색, 해석적 EQ)로 **비트 일치를 보장하지 않으며, 청감 재승인이 필요하다.**
- 범용 테스트 27종 통과(기준 9.1.4 입력 포함: 형식, 유한성, 리샘플 16 kHz 이득, 결정론성, 폴백, 잡음 바닥, 직접음 훼손 검출, 공간 설계와 `LONG` IR 입력 꼬리 보존, 리포트 버전·설정, ABX 스크립트 등).
- **기준 외 실측 BRIR과 `synthetic` 폴백의 청감은 실청 미확인.**
