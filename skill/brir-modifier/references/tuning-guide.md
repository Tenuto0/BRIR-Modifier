# 튜닝 가이드

**청감이 승인된 것은 기준 9.1.4 입력의 기본값뿐이다.** 아래 조절 방향은 에너지 설계상의 의도이며 실청으로 확인하지 않았다. 한 번에 한 항목만 바꾸고 원본과 레벨을 맞춰 비교한다.

## 증상별 조절

| 증상 | 먼저 | 다음 |
| --- | --- | --- |
| 드라이함, 방이 작음 | `--late-db -5` | `--decay-t 0.85` |
| 잔향 과다, 명료도 저하 | `--late-db -8` | `--decay-t 0.6` |
| 탁함, 저역 과다 | `--low-rel-db -9` | `--late-db -7` |
| 사이드가 가깝게 붙음 | `--early-db -4` | `--late-db -5` |
| 꼬리가 짧음 / 김 | `--decay-t` 올림 / 내림 | |
| 중간이 꺾임(게이트 느낌) | `--decay-t 0.9` | `--plateau-ms 160` |
| 프리링·지연에 민감 | `--head trim`(기본) | `--head full`은 쓰지 않는다 |

- 직접음 ILD 보정량은 자동이며 조절 옵션이 없다.
- 영위상 필터에 의한 프리링을 없애는 옵션은 없다.
- 출력은 2.0 s에서 끝나므로 `decay_t`를 크게 해도 그 뒤는 남지 않는다.

## 허용 범위

| 옵션 | 설정 키 | 기본 | 범위 |
| --- | --- | --- | --- |
| `--early-db` | `early_db` | -5.0 | -12 ~ -2 |
| `--late-db` | `late_db` | -6.0 | -15 ~ -2 |
| `--low-rel-db` | `low_rel_db` | -7.0 | -12 ~ -2 |
| `--plateau-ms` | `plateau_ms` | 200 | 80 ~ 350 |
| `--decay-t` | `decay_t` | 0.72 | 0.35 ~ 1.5 |
| `--itdg-ms` | `itdg_ms` | 20 | 18 ~ 25 |
| `--early-end-ms` | `early_end_ms` | 50 | 45 ~ 65 (`itdg_ms`보다 25 ~ 40 뒤) |
| `--buildup-end-ms` | `buildup_end_ms` | 0 | 0 또는 `itdg_ms+10` ~ `early_end_ms-10` |
| `--air-start-hz` | `air_start_hz` | 4000 | 2000 ~ 12000 |
| `--air-max-db` | `air_max_db` | 0 | -3 ~ 0 |
| `--early-peak-rel-db` | `early_peak_rel_db` | -8.5 | -12 ~ -6 |

`plateau_ms`는 `early_end_ms + 20` 이상이어야 한다.

## 공간 프로필

`--profile default`(Medium Hall, 기본), `--profile large_hall_5m`(Large Hall) 또는 `--profile large_theater`(Large Theater). `large_hall_5m`은 `early_db -3.5`, `late_db -5.6`, `itdg_ms 22`, `early_end_ms 60`, `buildup_end_ms 50`, `air_max_db -3`, `early_peak_rel_db -8`이다. `large_theater`는 `early_db -5`, `late_db -7`, `low_rel_db -12`, `plateau_ms 170`, `itdg_ms 22`, `early_end_ms 60`, `buildup_end_ms 50`, `air_max_db -3`, `early_peak_rel_db -8`이다.

실패하기 어려운 시작 범위: `early_db` -7~-3, `late_db` -10~-4, `plateau_ms` 150~250, `decay_t` 0.5~1.0. 범위 안이어도 `target` 검증은 미달할 수 있다.

`--config` JSON 예:

```json
{"late_db": -7.0, "decay_t": 0.65, "seed_pool": 12}
```

적용 순서는 `--profile` → JSON → `--preset` → 명령행 값이다. `--preset fast`는 `seed_pool`만 12에서 4로 줄이며 결과가 `quality`와 달라진다.

## 재생 환경

어느 환경이든 원본과 같은 출력 게인 구조에서 `recommended_gain` 값을 더해 비교한다. 값이 음수면 낮춘다.

### HeSuVi / Equalizer APO / 일반 컨볼버

- `raw_convolver_gain_db`를 적용한다(예: Equalizer APO의 `Preamp`).
- 사용하는 프로그램의 트랙 순서와 `.channels.txt`를 대조한다. HeSuVi 14ch 순서는 [layouts.md](layouts.md)에 있다.
- 컨볼버의 샘플레이트를 출력 WAV(입력과 동일)에 맞춘다.
- 추가 리버브나 가상 서라운드 효과는 끈다.

이 도구의 출력을 각 프로그램에 실제로 로드하는 확인은 하지 않았다.
