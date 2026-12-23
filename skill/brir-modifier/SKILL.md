---
name: brir-modifier
description: BRIR(바이노럴 룸 임펄스 응답, binaural room impulse response)을 홀 음향으로 셰이핑한다. 원본 초기반사 이식(early reflections), 방 모드 없는 후기 잔향(modal-free late reverb), 공간감, 거리감, 200 ms 평탄 + T=0.72 s 지수 감쇠. Omniphony, HeSuVi, Impulcifer용 다채널 BRIR/HRIR WAV를 변환·진단·튜닝해 달라는 요청에 사용.
---

# BRIR Modifier

다채널 BRIR의 직접음은 살리고, 초기반사를 `t0+20 ms` 뒤로 옮기고, 후기 잔향을 새로 합성한다. `t0`는 채널별 직접음 도착 시각이다. 아래 명령은 모두 이 스킬 폴더에서 실행한다.

**검증 범위:** 승인 기준은 9.1.4 Omniphony 32ch 입력 하나뿐이다. **그 밖의 입력(다른 사람의 실측 BRIR 포함)과 `synthetic` 폴백은 실청 미확인**이다. 결과를 보고할 때 이 사실을 반드시 알린다.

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
| `notes` | 절단 경고 등 |

## 3. 사용자에게 물어볼 결정

- 트랙 수가 `2/4/12/24/28`처럼 모호하면 `--layout` 또는 `.channels.txt`를 무엇으로 할지. 추측하지 않는다([layouts.md](references/layouts.md)).
- `track_swap_violations`가 있으면 트랙 매핑이 맞는지. 맞다고 확인된 경우에만 `--ignore-polarity-check`.
- `synthetic`이 나오면 그대로 진행할지, `--early-mode shift|ceil`로 강제할지(강제는 모든 채널에 적용).
- LFE가 `passthrough`(원본 유지) 또는 `scaled_fc_copy`(FC 비례 복사)로 판정된 것이 의도와 맞는지.
- 목표 레벨을 바꿀지([tuning-guide.md](references/tuning-guide.md)). `itdg_ms`는 `20 ms` 고정이다.

## 4. 실행

```bash
python scripts/modify_brir.py <입력> <출력.wav> [--layout <이름|json>] [--preset quality|fast] [--workers N] [--head trim|full]
```

- 기존 파일은 덮어쓰지 않는다. 출력, `<출력.wav>.report.json`, `<출력.wav>.channels.txt`가 모두 없는 새 경로를 준다.
- 기본은 `quality`, `workers=1`, `trim`. 기준 9.1.4(13채널)는 약 4분 걸렸다.
- 종료 코드: `0` 합격, `1` 오류(출력 없음), `2` 출력은 썼지만 검증 미달. 명령행 인자 오류도 `2`이며 이때는 출력이 없다.

## 5. 리포트 확인

`<출력.wav>.report.json`의 `checks`, `failures`, `advisories`를 본다.

- [ ] `invariant`(형식·유한성·직접음 보존 등): `failures`에 `invariant:`가 있으면 **중단**하고 출력을 쓰지 않는다.
- [ ] `target`(음향 목표): `failures`에 `target:`이 있으면 항목 이름을 그대로 **보고**한다.
- [ ] `advisory`: `advisories`를 경고로 전달한다. 예: `tot_ild_pair_clamped`, `etc_500ms_median_broadband`, 저역 절단 문장.
- [ ] `early_modes`: `synthetic` 채널이 있는지 확인한다. 폴백 여부는 `advisories`가 아니라 여기에 기록된다.

## 6. 보고

1. 바꾼 파라미터(없으면 "기본값")
2. `invariant` / `target` / `advisory` 결과
3. 권장 게인 `recommended_gain`: `omniphony_loader_gain_db`(Omniphony), `raw_convolver_gain_db`(일반 컨볼버)
4. Omniphony 사용 시 `Hybrid room`과 앰비소닉 센드 끄기
5. Omniphony에서 16/32트랙이 아닌 출력은 사이드카를 바꿔야 함([layouts.md](references/layouts.md#omniphony에서-출력-읽기))
6. "기준 9.1.4 외 입력과 `synthetic` 폴백은 실청 미확인"

## 참고 문서

- [references/algorithm.md](references/algorithm.md): 처리 과정, 수식, 검증 항목, 한계
- [references/layouts.md](references/layouts.md): 트랙 순서, 사이드카, 폴더 입력, LFE
- [references/tuning-guide.md](references/tuning-guide.md): 증상별 조절, 재생 환경
