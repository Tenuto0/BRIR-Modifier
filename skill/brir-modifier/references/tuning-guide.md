# 튜닝 가이드

**기준 9.1.4 입력에서 현재 기본값에 저역 ILD 보정을 켠 설정(`low_ild=true`)은 실청 확인됨(2026-12-26). 현재 기본값(`low_ild=false`)은 같은 입력에서 비교한 스피커 쌍에 한해 실청 확인됨. 2026-12-29에는 같은 입력의 공간 설정 `25×25×11 m`(`r=8.2 m`, `T=0.75 s`)에서 `side_comp=1.0`, `front_comp=0.5`, `low_ild=true` 조합도 실청 확인됨. 그 외 커스텀 설정·다른 실측 BRIR·`synthetic` 폴백도 실청 미확인.** 아래 조절 방향은 에너지 설계상의 의도이며 실청으로 확인하지 않았다. 한 번에 한 항목만 바꾸고 원본과 레벨을 맞춰 비교한다.

## 증상별 조절

| 증상 | 먼저 | 다음 |
| --- | --- | --- |
| 드라이함, 방이 작음 | `--late-db -4.5` | `--decay-t 1.15` |
| 잔향 과다, 명료도 저하 | `--late-db -8` | `--decay-t 0.8` |
| 탁함, 저역 과다 | `--late-db -8` | `--low-rel-db`를 올렸다면 `-12`까지 내림 |
| 사이드가 가깝게 붙음 | `--early-db -3.5` | `--late-db -4.5` |
| 꼬리가 짧음 / 김 | `--decay-t` 올림 / 내림 | |
| 중간이 꺾임(게이트 느낌) | `--decay-t 1.2` | `--plateau-ms 80` |
| 프리링·지연에 민감 | `--head trim`(기본) | `--head full`은 쓰지 않는다 |

- 저역 ILD 보정은 `--low-ild`(GUI 세부 설정)로 켜고 끌 수 있으며(기본 끔), 중역 ILD 안전망은 자동이다.
- `--side-comp`, `--front-comp`(GUI 세부 설정)는 직접음이 가까운 귀에 쏠린 채널의 반사를 늘려 거리감을 보정한다(0=끔, [동작](algorithm.md#가까운-귀-drr-보정-side_comp-front_comp)).
- 영위상 필터에 의한 프리링을 없애는 옵션은 없다.
- 출력은 2.0 s에서 끝난다. `decay_t`가 1.5 s를 넘으면 2.68 s까지 자동 연장한다.

## 허용 범위

| 옵션 | 설정 키 | 기본 | 범위 |
| --- | --- | --- | --- |
| `--early-db` | `early_db` | -4.5 | -18 ~ +6 |
| `--late-db` | `late_db` | -5.5 | -20 ~ +6 |
| `--low-rel-db` | `low_rel_db` | -12.0 | -12 ~ -2 |
| `--plateau-ms` | `plateau_ms` | 100 | 50 ~ 350 |
| `--decay-t` | `decay_t` | 1.0 | 0.25 ~ 2.5 |
| `--freq-decay` | `freq_decay` | 1.0 | 0 ~ 1 |
| `--itdg-ms` | `itdg_ms` | 22 | 10 ~ 35 |
| `--early-end-ms` | `early_end_ms` | 60 | 30 ~ 90 (`itdg_ms`보다 20 ~ 55 뒤) |
| `--buildup-end-ms` | `buildup_end_ms` | 50 | 0 또는 `itdg_ms+10` ~ `early_end_ms-10` |
| `--air-start-hz` | `air_start_hz` | 4000 | 2000 ~ 12000 |
| `--air-max-db` | `air_max_db` | -3.0 | -6 ~ 0 |
| `--early-peak-rel-db` | `early_peak_rel_db` | -8.0 | -12 ~ -6 |
| `--low-ild` / `--no-low-ild` | `low_ild` | false | 불리언 |
| `--side-comp` | `side_comp` | 0 | 0 ~ 1 |
| `--front-comp` | `front_comp` | 0 | 0 ~ 1 |
| `--room-width-m`, `--room-depth-m` | `room_width_m`, `room_depth_m` | 0 | 0 또는 3 ~ 40 |
| `--room-height-m` | `room_height_m` | 0 | 0 또는 2.2 ~ 20 |

`plateau_ms`는 `early_end_ms + 20` 이상이어야 한다. 공간 치수는 셋 다 0이거나 셋 다 범위 안이어야 한다. 이전 범위를 벗어난 설정에는 [확장 검증 규칙](algorithm.md#확장-설정의-처리와-검증)을 쓴다.

## 기본값

공간 프로필 프리셋은 없다.

| 설정 키 | 기본값 |
| --- | --- |
| `early_db` | -4.5 |
| `late_db` | -5.5 |
| `low_rel_db` | -12.0 |
| `plateau_ms` | 100 |
| `decay_t` | 1.0 |
| `freq_decay` | 1.0 |
| `itdg_ms` | 22 |
| `early_end_ms` | 60 |
| `buildup_end_ms` | 50 |
| `air_start_hz` | 4000 |
| `air_max_db` | -3.0 |
| `early_peak_rel_db` | -8.0 |
| `low_ild` | false |
| `side_comp` | 0 |
| `front_comp` | 0 |

이 값의 등가 추정치는 공간 `약 19 × 19 × 8 m`, 음원 거리 `약 3.8 m`, 임계 거리 `d_c 4.7 m`, `r/dc` `0.80×`, `DRR +2.0 dB`, `T30 1.00 s`이다.

실패하기 어려운 시작 범위: `early_db` -7~-3, `late_db` -10~-4, `plateau_ms` 100~250, `decay_t` 0.5~1.0. 범위 안이어도 `target` 검증은 미달할 수 있다.

`--config` JSON 예:

```json
{"late_db": -7.0, "decay_t": 0.65, "seed_pool": 12}
```

적용 순서는 JSON → `--preset` → 명령행 값이다. `--preset fast`는 `seed_pool`만 12에서 4로 줄이며 결과가 `quality`와 달라진다.

## 재생 환경

어느 환경이든 원본과 같은 출력 게인 구조에서 `recommended_gain` 값을 더해 비교한다. 값이 음수면 낮춘다.

### HeSuVi / Equalizer APO / 일반 컨볼버

- `raw_convolver_gain_db`를 적용한다(예: Equalizer APO의 `Preamp`).
- 사용하는 프로그램의 트랙 순서와 `.channels.txt`를 대조한다. HeSuVi 14ch 순서는 [layouts.md](layouts.md)에 있다.
- 컨볼버의 샘플레이트를 출력 WAV(입력과 동일)에 맞춘다.
- 추가 리버브나 가상 서라운드 효과는 끈다.

이 도구의 출력을 각 프로그램에 실제로 로드하는 확인은 하지 않았다.
