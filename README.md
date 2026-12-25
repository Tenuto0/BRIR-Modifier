# BRIR Modifier `v0.1.0-beta.2`

다채널 BRIR(바이노럴 룸 임펄스 응답)의 외부화와 공간감을 극대화하는 도구입니다.

- 원본의 전방향 초기반사를 `20 ms` 뒤로 옮겨 자연스러움을 살립니다.
- 후기 잔향은 방 모드(특정 저역의 울림) 없이 새로 합성합니다.
- 직접음 대비 에너지를 정해 명료도를 맞춥니다.
- `200 ms`까지 평탄하고 이후 `T=0.72 s`로 일정하게 감쇠합니다.

> **검증 범위:** 청감이 승인된 것은 제작자의 9.1.4 BRIR 하나입니다. **다른 사람의 실측 BRIR과, 반사가 거의 없는 입력에 쓰는 `synthetic` 폴백의 청감은 실청 미확인**입니다. 원본을 보관하고 작은 음량부터 비교해 들으세요.

## 요구 사항

- Python 3.10 이상
- Windows, macOS, Linux (**검증은 Windows + Python 3.13.0에서만** 했고 macOS/Linux는 미확인)
- `numpy`, `scipy`, `soundfile` ([requirements.txt](requirements.txt))

설치와 실행은 모두 **저장소 루트**가 기준입니다.

## 빠른 시작 (GUI)

- **Windows:** `start_gui.bat`을 더블클릭합니다. 패키지가 없으면 처음 실행 때 `.venv`를 만들고 패키지 3종을 자동 설치한 뒤 창을 엽니다(인터넷 연결 필요). 시스템 Python에 이미 설치돼 있으면 바로 실행합니다.
- **macOS / Linux (미확인):** `./start_gui.sh` (실행 권한이 없으면 `chmod +x start_gui.sh`)

명령행 옵션은 런처 뒤에 그대로 붙일 수 있습니다(예: `.\start_gui.bat --no-browser`).

`127.0.0.1`에만 열리는 로컬 웹 화면이며, Chrome/Edge가 있으면 독립 창으로, 없으면 기본 브라우저로 엽니다. 콘솔에 출력되는 `URL:`에는 세션 토큰이 들어 있습니다.

| 옵션 | 설명 |
| --- | --- |
| `--no-browser` | 브라우저를 자동으로 열지 않음(창을 닫아도 자동 종료하지 않음) |
| `--port <번호>` | 포트 지정(기본: 빈 포트 자동 할당) |

왼쪽의 처리 순서에서 화면을 고르고, 아래 막대에서 변환합니다.

- **입력:** 파일/폴더 선택, 레이아웃, 자동 진단과 스피커별 결과
- **잔향:** 공간 프로필 카드, 슬라이더 5종과 설계 목표 곡선 실시간 미리보기, 설정 JSON 불러오기/저장
- **출력:** 출력 경로, 결과 리포트 요약, 로그
- **설정:** 시드 탐색, 병렬 프로세스 수, 화면 테마(기본: 어둡게)
- **아래 막대:** 변환/취소, 진행 단계, 권장 게인(`raw_convolver_gain_db`) 복사

추가로 설치할 패키지는 없습니다(표준 라이브러리 + 기존 `requirements.txt`). `python -B brir_modifier_gui.py`로 직접 실행했는데 필요한 패키지가 없으면 루트 `.venv`(없으면 `skill/brir-modifier/.venv`)의 Python으로 다시 실행합니다. 네이티브 파일 대화상자는 `tkinter`를 사용하며, 없으면 경로를 직접 입력하세요. macOS/Linux에서의 GUI 실행은 **미확인**입니다.

## 수동 설치 (저장소 루트 기준)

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

검증에 쓴 버전을 그대로 설치하려면 `requirements.txt` 대신 `skill/brir-modifier/requirements-lock.txt`를 지정하세요. 낮은 Python 버전에서 설치가 안 되면 `requirements.txt`를 쓰세요.

## CLI 사용

저장소 루트에서 실행합니다. 아래는 Windows의 루트 `.venv` 기준입니다. macOS / Linux에서는 `.venv/bin/python`을, 시스템 Python에 패키지를 설치했다면 `python`을 쓰세요.

### 1. 입력 진단

```powershell
.\.venv\Scripts\python skill/brir-modifier/scripts/modify_brir.py <입력.wav> --inspect
```

`layout`의 트랙 매핑이 맞는지, `track_swap_violations`가 비었는지, `early`의 방식(`shift`/`ceil`/`synthetic`)을 확인합니다. 파일은 만들지 않습니다.

### 2. 변환

```powershell
# 표준 32ch / 7.1 16ch, HeSuVi(Impulcifer) 14ch / 30ch, Impulcifer-pip313 출력물: 자동 인식
.\.venv\Scripts\python skill/brir-modifier/scripts/modify_brir.py <입력.wav> <출력.wav>

# 5.1 (12트랙)
.\.venv\Scripts\python skill/brir-modifier/scripts/modify_brir.py <입력.wav> <출력.wav> --layout 5.1-12ch

# 스테레오 스피커 2개 (4트랙)
.\.venv\Scripts\python skill/brir-modifier/scripts/modify_brir.py <입력.wav> <출력.wav> --layout stereo-4ch

# 스피커별 WAV 폴더 (FL.wav 또는 FL-left.wav + FL-right.wav)
.\.venv\Scripts\python skill/brir-modifier/scripts/modify_brir.py <입력_폴더> <출력.wav>

# 커스텀 배치
.\.venv\Scripts\python skill/brir-modifier/scripts/modify_brir.py <입력.wav> <출력.wav> --layout <배치.json>
```

**Impulcifer-pip313 출력물**은 파일명을 바꾸지 않으면 자동 인식합니다.

- `hrir.wav`(16~32ch), `hesuvi.wav`(14~30ch) 트림판, `jamesdsp.wav`, `responses.wav`(보정 전 중간 파일)
- Compact BRIR의 `ICHL` 청크(출력에도 보존)
- `truehd_11ch_*` / `truehd_13ch_*` (부분판은 같은 폴더의 `hrir.wav` 또는 `hesuvi.wav`와 샘플이 일치해야 함)
- `Hangloose/`의 스피커별 WAV는 폴더 입력으로 지정

측정 응답인 `headphone-responses.wav`, `room-responses.wav`는 자동 인식에서 거부합니다.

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

- HeSuVi / Equalizer APO / 일반 컨볼버: `raw_convolver_gain_db` 적용.

종료 코드: `0` 합격, `1` 오류(출력 없음), `2` 검증 미달(출력은 있음). 명령행 인자 오류도 `2`입니다.

## 공간 프로필

`--profile <id>`(GUI는 **잔향** 화면의 카드)로 고릅니다. 생략하면 `default`입니다.

| id | 이름 | 공간 | 음원 거리 | 잔향 시간 |
| --- | --- | --- | --- | --- |
| `default` | Medium Hall | 12 × 12 × 5 m | 2.5 ~ 3.0 m | T60 0.86 s |
| `large_hall_5m` | Large Hall | 25 × 25 × 9 m | 약 5 m | T60 0.84 s |

공간과 거리는 등가 공간 추정치이고, 잔향 시간은 기준 9.1.4 입력의 실측(500 Hz~2 kHz, 13ch 평균)입니다. `large_hall_5m`은 **실청 승인 기준이 아닙니다**. 적용 순서는 프로필 → `--config` → `--preset` → 개별 옵션입니다.

## 주요 옵션

| 옵션 | 기본 | 설명 |
| --- | --- | --- |
| `--inspect` | | 변환 없이 진단만 |
| `--layout` | `auto` | 프리셋 이름 또는 JSON 경로 |
| `--profile` | `default` | 공간/음향 프로필(`default`, `large_hall_5m`) |
| `--early-db` | -5.0 | 초기 구간(기본 20~50 ms) 에너지(-12 ~ -2) |
| `--late-db` | -6.0 | 초기 구간 이후(기본 50 ms~) 에너지(-15 ~ -2) |
| `--low-rel-db` | -7.0 | 저역 잔향 상대 레벨(-12 ~ -2) |
| `--plateau-ms` | 200 | 평탄 구간 끝(80 ~ 350) |
| `--decay-t` | 0.72 | 감쇠 시간 T, 초(0.35 ~ 1.5) |
| `--itdg-ms` 외 창·공기 흡수 옵션 | 프로필 값 | [tuning-guide.md](skill/brir-modifier/references/tuning-guide.md) 참고 |
| `--early-mode` | `auto` | `auto`, `shift`, `ceil`, `synthetic` |
| `--head` | `trim` | `trim`은 앞 지연을 입력 수준으로, `full`은 직접음을 23.94 ms에 유지 |
| `--preset` | `quality` | `fast`는 후기 시드 수를 12에서 4로 줄임 |
| `--workers` | 자동 | 후기 시드 평가 프로세스 수(생략 시 `max(1, min(8, CPU//2))`, 프로세스 오류 시 `--workers 1`) |
| `--config` | | 설정 JSON |
| `--report` | `<출력.wav>.report.json` | 리포트 경로 |
| `--ignore-polarity-check` | | 좌우 뒤바뀜 검사 위반을 무시 |

출력은 입력과 같은 샘플레이트의 float32 WAV이며, 길이는 입력과 다를 수 있습니다(2 s에서 페이드아웃 종료). 조절 방법은 [tuning-guide.md](skill/brir-modifier/references/tuning-guide.md), 내부 동작은 [algorithm.md](skill/brir-modifier/references/algorithm.md)를 보세요.

## AI 에이전트 스킬로 설치

**`skill/brir-modifier` 폴더 하나만** 복사하면 코드, `SKILL.md`, 문서, `requirements.txt`, `requirements-lock.txt`가 모두 포함됩니다. `.venv`는 복사하지 말고 새 위치에서 만드세요. 이 저장소에서 루트 `.venv`를 쓰면 스킬 폴더에 `.venv`가 섞이지 않아 그대로 복사할 수 있습니다.

| 에이전트 | 위치 |
| --- | --- |
| Claude Code | `~/.claude/skills/brir-modifier` |
| Antigravity | `~/.gemini/config/skills/brir-modifier` |
| Codex 등 | 사용하는 버전의 스킬 폴더(경로 미확인) |

설치 뒤 에이전트에게 "이 BRIR에 `brir-modifier`를 적용해 줘"처럼 요청합니다.

## 테스트

저장소 루트에서 실행합니다. 루트 `.venv`에 설치했다면 `python` 대신 `.\.venv\Scripts\python`(macOS / Linux: `.venv/bin/python`)을 쓰세요.

```bash
# 범용 테스트: 합성 입력 13개 실행, 1번 기준 파일 테스트는 건너뜀
python -B tests/test_universal.py

# 기준 결과 재현 (외부 기준 파일 필요)
python -B tests/test_repro.py <입력.wav> <기대출력.wav> [리포트.json]

# GUI 서버 테스트: 합성 입력, 보안/미리보기/종료 코드/취소/CLI 일치
python -B tests/test_gui.py
```

- 외부 기준 파일이 있으면 환경 변수 `BRIR_REF_INPUT`에 입력 WAV 경로를 지정해 1번 테스트까지 실행합니다.
- 재현 테스트는 인자 대신 `BRIR_REF_INPUT`, `BRIR_REF_EXPECTED`(선택: `BRIR_REF_REPORT`)를 써도 됩니다. 리포트가 없으면 WAV 비트 일치만 확인합니다.
- 기준 BRIR 파일은 배포하지 않습니다.

## 소요 시간 (실측)

Windows, 16스레드 CPU 기준(`run_core` + `verify` 전체).

| 대상 | 시간 |
| --- | --- |
| 기준 9.1.4 (13채널, `quality`, `workers=8` 자동) | 약 2분 22초 (`run_core` 125초 + `verify` 17초) |
| 기준 9.1.4 (13채널, `quality`, `workers=1`) | 약 3분 31초 (`run_core` 196초 + `verify` 15초) |
| 합성 5.1 (`fast` + 테스트 축소 설정, `workers=1`) | 약 28~38초 |
| `test_gui.py` 7개 | 약 1분 20초~2분 |
| `test_universal.py` 10개 | 약 3분 30초~5분 |

테스트 시간은 Impulcifer 호환 테스트(각 파일 1개)를 추가하기 전의 실측입니다.

PC와 전력·열 상태, 설정에 따라 달라집니다.

## 검증 범위

| 항목 | 상태 |
| --- | --- |
| 9.1.4 표준 32ch, 13채널 실측 BRIR (48 kHz, `min t0 = 23.94 ms`, 2.055 s) | 핵심 처리 함수의 결과가 승인 WAV와 비트 일치(`np.array_equal = True`) |
| 합성 입력 범용 케이스 10종 | 자동 검증 통과(형식, 유한성, 리샘플 이득, 결정론성, 폴백 등) |
| 다른 사람의 실측 BRIR | **실청 미확인** |
| `synthetic` 폴백 | **실청 미확인** |
| 출력의 재생 프로그램 로드 | 미확인 |
