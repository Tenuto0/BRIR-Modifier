---
name: brir-modifier
description: BRIR(바이노럴 룸 임펄스 응답, binaural room impulse response)의 외부화와 공간감을 극대화한다. 원본 초기반사 이식(early reflections), 방 모드 없는 후기 잔향(modal-free late reverb), 외부화, 공간감, 거리감, 100 ms 평탄 + T=1.0 s 지수 감쇠. HeSuVi, Impulcifer 등 다채널 BRIR/HRIR WAV를 변환·진단·튜닝해 달라는 요청에 사용.
---

# BRIR Modifier

다채널 BRIR의 직접음은 살리고, 초기반사를 `t0+22 ms` 뒤로 옮기고, 후기 잔향을 새로 합성한다. `t0`는 채널별 직접음 도착 시각이다.

- **직접음 저역 ILD(기본 끔):** 끄면 원본 `150~400 Hz` ILD를 보존한다. `--low-ild`로 켜면 `150~400 Hz` 직접음 ILD를 거리 연동 강체 구 물리 목표 ILD로 보정한다. ITD와 두 귀 에너지 합은 보존하고 귀별 이득은 `±1 dB`까지다(센터·정중면 제외).
- **가까운 귀 거리 보정(`side_comp`, `front_comp`, 기본 0.0):** 끄면 기존 출력과 비트 단위로 같다. 측면(`SL/SR`, `WL/WR` 1.0×, `BL/BR` 0.5×)과 전면 좌우(`FL/FR`)의 가까운 귀 직접음 쏠림만큼 초기·후기·저역 반사를 올리고(최대 `+3 dB`), 출력 배율로 `500~2000 Hz` 음량과 직접음 파형을 보존한다. CLI는 `--side-comp`, `--front-comp`.
- **`freq_decay`(기본 1.0):** 고역 감쇠는 ISO 9613-1 순수 공기 흡수만 반영한다(표면 흡음의 주파수 특성은 넣지 않음). `0`이면 전 대역이 같다. CLI는 `--freq-decay`.
- **공간 추정(`acoustics.py`):** Lindau 혼합 시간과 Eyring 흡음으로 구한 두 폭의 기하 평균, `1:1:0.4` 형상, `Q=2.5`. 등가 추정치이며 실측 공간이 아니다([algorithm.md](references/algorithm.md#등가-공간-추정)). 아래 명령은 모두 이 스킬 폴더에서 실행한다.

**검증 범위:** 기준 9.1.4 표준 32ch 입력에서 현재 기본값에 저역 ILD 보정을 켠 설정(`low_ild=true`, 2026-12-26)과 `25×25×11 m`(`r=8.2 m`, `T=0.75 s`)에 `side_comp=1.0`, `front_comp=0.5`, `low_ild=true`를 적용한 설정(2026-12-29)은 실청 확인됨. 현재 기본값(`low_ild=false`)은 같은 입력에서 비교한 스피커 쌍에 한해 실청 확인됨. 이전 기본값은 별도 승인 기준이며, **그 외 커스텀 설정, 다른 입력(다른 사람의 실측 BRIR 포함), `synthetic` 폴백은 실청 미확인**이다. 결과를 보고할 때 이 사실을 반드시 알린다.

## 1. 환경 확인

```bash
python -c "import numpy, scipy, soundfile; print(numpy.__version__, scipy.__version__, soundfile.__version__)"
```

실패하면 `venv`를 만든다(Python 3.10 이상).

```powershell
# Windows PowerShell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
```

```bash
# macOS / Linux
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

이후 `python` 대신 `venv`의 인터프리터를 쓴다. 검증에 쓴 고정 버전은 `requirements-lock.txt`(Python 3.13.0)에 있다.

## 2. 입력 진단

```bash
python scripts/modify_brir.py <입력> --inspect
```

파일은 쓰지 않고 JSON을 출력한다.

| 필드 | 확인할 것 |
| --- | --- |
| `sample_rate`, `duration_s`, `t0_ms` | 입력 형식과 직접음 도착 |
| `layout`, `active` | 트랙 매핑이 실제와 맞는지 |
| `noise_floor.status` | `known` / `partial` / `unknown` |
| `track_swap_violations` | 비어 있어야 정상 |
| `lfe.lfe_mode` | `silent` / `scaled_fc_copy` / `passthrough` |
| `early.pairs.*.mode` | 좌우 쌍별 `shift` / `ceil` / `synthetic` |
| `notes` | 레이아웃 판정 근거(파일명·`ICHL`·부분 TrueHD 형제 파일), 중간 파일 안내, 절단 경고 |
| `alternative_layouts` | 트랙 수만으로 추정해 다를 수 있는 배치(`hesuvi-16ch`, `hrir-30ch`) |

## 3. 사용자에게 물어볼 결정

- 트랙 수가 모호하면(파일명·`ICHL`로도 정해지지 않음) `--layout` 또는 `.channels.txt`를 무엇으로 할지. 추측하지 않는다([layouts.md](references/layouts.md)).
- Impulcifer 출력물은 파일명을 유지해 입력한다. `headphone-responses.wav`/`room-responses.wav`는 측정 파일이라 거부되며, 부분 TrueHD는 같은 폴더의 `hrir.wav`나 `hesuvi.wav`가 필요하다.
- `alternative_layouts`가 있고 `track_swap_violations`나 한쪽 귀 무음 오류가 나면, 어느 배치인지 사용자에게 확인한다.
- `track_swap_violations`가 있으면 트랙 매핑이 맞는지. 맞다고 확인된 경우에만 `--ignore-polarity-check`.
- `synthetic`이 나오면 그대로 진행할지, `--early-mode shift|ceil`로 강제할지(강제는 모든 채널에 적용).
- LFE가 `passthrough`(원본 유지) 또는 `scaled_fc_copy`(FC 비례 복사)로 판정된 것이 의도와 맞는지.
- 목표 레벨이나 초기반사 창을 바꿀지([tuning-guide.md](references/tuning-guide.md)). `itdg_ms`는 `10~35 ms`(기본 `22`)다.

## 4. 실행

```bash
python scripts/modify_brir.py <입력> <출력.wav> [--layout <이름|json>] [--preset quality|fast] [--workers N] [--head trim|full]
```

- 확장 범위: `early_db`/`late_db` 상한 `+6 dB`, `decay_t` `0.25~2.5 s`, `early_end_ms` `30~90 ms`. `decay_t`가 1.5 s를 넘으면 IR 길이가 `2.68 s`로 자동 연장된다. 전체 범위는 [tuning-guide.md](references/tuning-guide.md).
- `--room-width-m --room-depth-m --room-height-m`는 셋을 함께 준다. 공간 추정에 실제 치수를 쓸 뿐 다른 값을 유도하지 않는다(공간·거리에서 값을 유도하는 것은 GUI).
- 기존 파일은 덮어쓰지 않는다. 출력, `<출력.wav>.report.json`, `<출력.wav>.channels.txt`가 모두 없는 새 경로를 준다.
- 기본은 `quality`, `workers`는 자동(`max(1, min(8, CPU//2))`), `trim`. `workers`는 스레드 수다. 기준 9.1.4(13채널, 현재 기본값)의 콜드 CLI 실측은 `workers=8` 중앙값 2.86초(5회, `2.84~2.87초`), 이전 기본값 `workers=1` 약 4.4초다(Windows, 16스레드 AMD CPU). PC와 입력에 따라 달라진다. 메모리 부족 등 오류가 나면 `--workers 1`로 실행한다.
- 종료 코드: `0` 합격, `1` 오류(출력 없음), `2` 출력은 썼지만 검증 미달. 명령행 인자 오류도 `2`이며 이때는 출력이 없다.

## 5. 리포트 확인

`<출력.wav>.report.json`의 `checks`, `failures`, `advisories`를 본다.

- [ ] `invariant`(형식·유한성·직접음 보존 등): `failures`에 `invariant:`가 있으면 **중단**하고 출력을 쓰지 않는다.
- [ ] `target`(음향 목표): `failures`에 `target:`이 있으면 항목 이름을 그대로 **보고**한다.
- [ ] `advisory`: `advisories`를 경고로 전달한다. 예: `low_ild_clamped`(저역 ILD를 목표까지 다 옮기지 못함), `tot_ild_pair_clamped`, `etc_500ms_median_broadband`, 저역 절단 문장.
- [ ] `early_modes`: `synthetic` 채널이 있는지 확인한다. 폴백 여부는 `advisories`가 아니라 여기에 기록된다.

## 6. 보고

1. 바꾼 파라미터(없으면 "기본값")
2. `invariant` / `target` / `advisory` 결과
3. 권장 게인 `recommended_gain.raw_convolver_gain_db` (원본과 음량을 맞추는 컨볼버 게인)
4. "실청 확인은 기준 9.1.4 입력에 한한다. 현재 기본값(`low_ild=false`)은 비교한 스피커 쌍만, 저역 ILD 보정(`low_ild=true`)은 2026-12-26에, `25×25×11 m` + `side_comp=1.0`, `front_comp=0.5`, `low_ild=true`는 2026-12-29에 확인했다. 그 외 입력, 커스텀 설정, `synthetic` 폴백은 실청 미확인"

## 참고 문서

- [references/algorithm.md](references/algorithm.md): 처리 과정, 수식, 검증 항목, 한계
- [references/layouts.md](references/layouts.md): 트랙 순서, 사이드카, 폴더 입력, LFE
- [references/tuning-guide.md](references/tuning-guide.md): 증상별 조절, 재생 환경
