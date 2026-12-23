# BRIR Modifier

다채널 BRIR(바이노럴 룸 임펄스 응답)을 홀 음향으로 바꾸는 도구입니다.

- 원본의 전방향 초기반사를 `20 ms` 뒤로 옮겨 자연스러움을 살립니다.
- 후기 잔향은 방 모드(특정 저역의 울림) 없이 새로 합성합니다.
- 직접음 대비 에너지를 정해 명료도를 맞춥니다.
- `200 ms`까지 평탄하고 이후 `T=0.72 s`로 일정하게 감쇠합니다.

> **검증 범위:** 청감이 승인된 것은 제작자의 9.1.4 BRIR 하나입니다. **다른 사람의 실측 BRIR과, 반사가 거의 없는 입력에 쓰는 `synthetic` 폴백의 청감은 실청 미확인**입니다. 원본을 보관하고 작은 음량부터 비교해 들으세요.

## 요구 사항

- Python 3.10 이상
- Windows, macOS, Linux (**검증은 Windows + Python 3.13.0에서만** 했고 macOS/Linux는 미확인)
- `numpy`, `scipy`, `soundfile` ([requirements.txt](skill/brir-modifier/requirements.txt))

## 설치

`skill/brir-modifier` 폴더에서 실행합니다. 이후의 모든 명령도 이 폴더 기준입니다.

```powershell
# Windows PowerShell
cd skill\brir-modifier
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

```bash
# macOS / Linux
cd skill/brir-modifier
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

검증에 쓴 버전을 그대로 설치하려면 `requirements-lock.txt`를 쓰세요. 낮은 Python 버전에서 설치가 안 되면 `requirements.txt`를 쓰세요.

## 빠른 시작

### 1. 입력 진단

```bash
python scripts/modify_brir.py <입력.wav> --inspect
```

`layout`의 트랙 매핑이 맞는지, `track_swap_violations`가 비었는지, `early`의 방식(`shift`/`ceil`/`synthetic`)을 확인합니다. 파일은 만들지 않습니다.

### 2. 변환

```bash
# Omniphony 32ch / 16ch, HeSuVi(Impulcifer) 14ch / 30ch: 자동 인식
python scripts/modify_brir.py <입력.wav> <출력.wav>

# 5.1 (12트랙)
python scripts/modify_brir.py <입력.wav> <출력.wav> --layout 5.1-12ch

# 스테레오 스피커 2개 (4트랙)
python scripts/modify_brir.py <입력.wav> <출력.wav> --layout stereo-4ch

# 스피커별 WAV 폴더 (FL.wav 또는 FL-left.wav + FL-right.wav)
python scripts/modify_brir.py <입력_폴더> <출력.wav>

# 커스텀 배치
python scripts/modify_brir.py <입력.wav> <출력.wav> --layout <배치.json>
```

트랙 순서는 [layouts.md](skill/brir-modifier/references/layouts.md)를 보세요. 특히 HeSuVi는 오른쪽 스피커의 귀 순서가 반대이고, `12/24/28` 트랙은 프로그램마다 해석이 다릅니다.

기존 파일은 덮어쓰지 않습니다. 새 출력 경로를 지정하세요.

### 3. 리포트 확인과 게인 적용

출력 옆에 `<출력.wav>.report.json`이 생깁니다.

| 필드 | 뜻 |
| --- | --- |
| `failures` | 비어 있으면 합격. `invariant:`가 있으면 출력을 쓰지 마세요. `target:`은 음향 목표 미달 |
| `advisories` | 참고 경고 |
| `checks` | `invariant` / `target` / `advisory` 항목별 결과 |
| `early_modes` | 채널별 초기반사 방식 |
| `recommended_gain` | 원본과 음량을 맞추는 게인(dB) |

- Omniphony: `omniphony_loader_gain_db` 적용. **`Hybrid room`과 앰비소닉 센드를 끄세요.**
- HeSuVi / Equalizer APO / 일반 컨볼버: `raw_convolver_gain_db` 적용.

**Omniphony 주의:** 16/32트랙이 아닌 출력에는 `<출력.wav>.channels.txt`가 생기는데, Omniphony가 요구하는 형식과 달라 그대로 두면 로드에 실패합니다. [바꾸는 방법](skill/brir-modifier/references/layouts.md#omniphony에서-출력-읽기)을 따르세요.

종료 코드: `0` 합격, `1` 오류(출력 없음), `2` 검증 미달(출력은 있음). 명령행 인자 오류도 `2`입니다.

## 주요 옵션

| 옵션 | 기본 | 설명 |
| --- | --- | --- |
| `--inspect` | | 변환 없이 진단만 |
| `--layout` | `auto` | 프리셋 이름 또는 JSON 경로 |
| `--early-db` | -5.0 | 20~50 ms 에너지(-12 ~ -2) |
| `--late-db` | -6.0 | 50 ms 이후 에너지(-15 ~ -2) |
| `--low-rel-db` | -7.0 | 저역 잔향 상대 레벨(-12 ~ -2) |
| `--plateau-ms` | 200 | 평탄 구간 끝(80 ~ 350) |
| `--decay-t` | 0.72 | 감쇠 시간 T, 초(0.35 ~ 1.5) |
| `--early-mode` | `auto` | `auto`, `shift`, `ceil`, `synthetic` |
| `--head` | `trim` | `trim`은 앞 지연을 입력 수준으로, `full`은 직접음을 23.94 ms에 유지 |
| `--preset` | `quality` | `fast`는 후기 시드 수를 12에서 4로 줄임 |
| `--workers` | 1 | 후기 시드 평가 프로세스 수 |
| `--config` | | 설정 JSON |
| `--report` | `<출력.wav>.report.json` | 리포트 경로 |
| `--ignore-polarity-check` | | 좌우 뒤바뀜 검사 위반을 무시 |

출력은 입력과 같은 샘플레이트의 float32 WAV이며, 길이는 입력과 다를 수 있습니다(2 s에서 페이드아웃 종료). 조절 방법은 [tuning-guide.md](skill/brir-modifier/references/tuning-guide.md), 내부 동작은 [algorithm.md](skill/brir-modifier/references/algorithm.md)를 보세요.

## AI 에이전트 스킬로 설치

**`skill/brir-modifier` 폴더 하나만** 복사하면 코드, `SKILL.md`, 문서, `requirements.txt`, `requirements-lock.txt`가 모두 포함됩니다. `.venv`는 복사하지 말고 새 위치에서 만드세요.

| 에이전트 | 위치 |
| --- | --- |
| Claude Code | `~/.claude/skills/brir-modifier` |
| Antigravity | `~/.gemini/config/skills/brir-modifier` |
| Codex 등 | 사용하는 버전의 스킬 폴더(경로 미확인) |

설치 뒤 에이전트에게 "이 BRIR에 `brir-modifier`를 적용해 줘"처럼 요청합니다.

## 테스트

저장소 루트에서 실행합니다.

```bash
# 범용 테스트: 합성 입력 9개 실행, 1번 기준 파일 테스트는 건너뜀
python -B tests/test_universal.py

# 기준 결과 재현 (외부 기준 파일 필요)
python -B tests/test_repro.py <입력.wav> <기대출력.wav> [리포트.json]
```

- 외부 기준 파일이 있으면 환경 변수 `BRIR_REF_INPUT`에 입력 WAV 경로를 지정해 1번 테스트까지 실행합니다.
- 재현 테스트는 인자 대신 `BRIR_REF_INPUT`, `BRIR_REF_EXPECTED`(선택: `BRIR_REF_REPORT`)를 써도 됩니다. 리포트가 없으면 WAV 비트 일치만 확인합니다.
- 기준 BRIR 파일은 배포하지 않습니다.

## 소요 시간 (실측)

| 대상 | 시간 |
| --- | --- |
| 기준 9.1.4 (13채널, `quality`, `workers=1`) | 약 4분 |
| 합성 5.1 (`fast` + 테스트 축소 설정) | 약 35~40초 |
| `test_universal.py` 전체 10개 | 약 281초 |

PC와 설정에 따라 달라집니다. 다른 조합은 재지 않았습니다.

## 검증 범위

| 항목 | 상태 |
| --- | --- |
| 9.1.4 Omniphony 32ch, 13채널 실측 BRIR (48 kHz, `min t0 = 23.94 ms`, 2.055 s) | 핵심 처리 함수의 결과가 승인 WAV와 비트 일치(`np.array_equal = True`) |
| 합성 입력 범용 케이스 10종 | 자동 검증 통과(형식, 유한성, 리샘플 이득, 결정론성, 폴백 등) |
| 다른 사람의 실측 BRIR | **실청 미확인** |
| `synthetic` 폴백 | **실청 미확인** |
| 출력의 재생 프로그램 로드 | 미확인 |
