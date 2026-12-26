# BRIR Modifier `v0.1.0-beta.5`

**직접음은 살리고, 반사와 잔향을 다시 설계해 헤드폰 소리를 머리 밖의 넓은 공간으로 보내는 것을 목표로 하는 BRIR 변환 도구입니다.**

BRIR(바이노럴 룸 임펄스 응답)은 "이 방의 이 스피커 소리가 내 두 귀에 어떻게 들리는가"를 녹음한 WAV 파일입니다. 컨볼버에 걸면 헤드폰으로 스피커를 듣는 듯한 소리가 납니다. 그런데 원본에 따라 이런 문제가 생깁니다.

| 원본의 상태 | 흔한 증상 |
| --- | --- |
| 작은 방에서 측정한 BRIR | 소리가 머릿속이나 코앞에 갇히고, 특정 저역이 웅웅 울림(방 모드) |
| 반사가 거의 없는 건조한 HRIR/BRIR | 공간감과 거리감이 부족함 |

이 도구는 다음 세 가지로 대응합니다.

1. **직접음 보존:** 스피커의 방향 정보를 담은 첫 소리는 유지합니다.
2. **초기반사 이식:** 원본의 전방향 초기반사를 조금 뒤(`20 ms` 또는 `22 ms`)로 옮깁니다.
3. **후기 잔향 합성:** 방 모드가 없는 잔향을 새로 만듭니다.

원본 파일은 바꾸지 않고 새 WAV를 만듭니다. GUI와 명령줄(CLI) 모두 쓸 수 있습니다.

> 원본을 보관하고 **작은 음량부터** 비교해 들으세요.

## 목차

- [핵심 동작 한눈에 보기](#핵심-동작-한눈에-보기)
- [공간 프로필](#공간-프로필)
- [요구 사항](#요구-사항)
- [빠른 시작 (GUI)](#빠른-시작-gui)
- [소리 조절 가이드](#소리-조절-가이드)
- [지원하는 입력 형식과 레이아웃](#지원하는-입력-형식과-레이아웃)
- [수동 설치와 CLI 사용법](#수동-설치와-cli-사용법)
- [AI 에이전트 스킬로 설치](#ai-에이전트-스킬로-설치)
- [테스트, 소요 시간, 검증 범위](#테스트-소요-시간-검증-범위)

## 핵심 동작 한눈에 보기

시간은 `t0`(채널마다 직접음이 도착하는 순간)를 0으로 셉니다.

```text
Medium Hall (default)
|
|-- 0 ~ 5 ms ------- 직접음 (보존)
|-- 5 ~ 20 ms ------ 초기 지연 갭 ITDG (반사를 비워 둠)
|-- 20 ~ 50 ms ----- 원본 초기반사 이식
|-- 50 ~ 200 ms ---- 평탄 구간 (잔향 레벨 유지)
|-- 200 ms ~ ------- 지수 감쇠 T = 0.72 s
'-- 2.0 s ---------- 페이드아웃 끝

Large Hall (large_hall_5m)
|
|-- 0 ~ 5 ms ------- 직접음 (보존)
|-- 5 ~ 22 ms ------ 초기 지연 갭 ITDG (반사를 비워 둠)
|-- 22 ~ 60 ms ----- 원본 초기반사 이식
|                    (22 -> 50 ms 완만한 빌드업, 4 kHz 이상 공기 흡수)
|-- 60 ~ 200 ms ---- 평탄 구간 (잔향 레벨 유지)
|-- 200 ms ~ ------- 지수 감쇠 T = 0.72 s
'-- 2.0 s ---------- 페이드아웃 끝
```

- 도표는 흐름을 단순화한 것입니다. 구간 경계는 부드럽게 겹치며, 초기반사에서 후기 잔향으로는 Medium Hall 기준 약 `40~58 ms`에서 넘어갑니다.
- 직접음은 "보존"하되 원본과 비트 단위로 같지는 않습니다. 대역별 게이트를 거치고, 좌우 음량 차(ILD)를 보정합니다([저역 ILD 보정](#저역-ild-보정)). 저역과 중역의 직접음은 `5 ms`보다 길게 남습니다.
- `200 ms` 뒤에는 `0.72 s`당 60 dB씩 작아집니다. `500 ms` 부근이면 평탄 구간보다 약 25 dB 낮아져 꼬리가 정리됩니다.
- 옮길 반사가 부족한 채널은 `ceil`(짧은 원본을 늘려 채움), 거의 없으면 `synthetic`(반사를 합성)으로 처리합니다.

자세한 처리 과정은 [algorithm.md](skill/brir-modifier/references/algorithm.md)에 있습니다.

## 공간 프로필

어떤 크기의 공간처럼 만들지 고르는 설정 묶음입니다. 고르지 않으면 `Medium Hall`입니다.

| id | 이름 | 공간 | 음원 거리 | 잔향 시간 |
| --- | --- | --- | --- | --- |
| `default` | **Medium Hall** | 약 14 × 14 × 6 m | 약 2.8 m | T30 0.86 s |
| `large_hall_5m` | **Large Hall** | 약 16 × 16 × 6 m | 약 3.7 m | T30 0.84 s |
| `large_theater` | **Large Theater** | 약 16 × 16 × 6 m | 약 3.1 m | T30 0.80 s |

### 무엇이 다른가요

아래 "들리는 느낌"은 설계 의도입니다.

| 들리는 느낌(의도) | 내부에서 하는 일 | Medium Hall | Large Hall | Large Theater |
| --- | --- | --- | --- | --- |
| 첫 반사가 늦게 올수록 벽이 더 멀게 | 초기 지연 `itdg_ms` | 20 | 22 | 22 |
| 반사음의 풍부함 | 초기반사 양 `early_db` | -5.0 | -3.5 | -5.0 |
| 울림의 양 | 후기 잔향 양 `late_db` | -6.0 | -5.6 | -7.0 |
| 저음 울림의 양 | 저역 잔향 상대 레벨 `low_rel_db` | -12.0 | -12.0 | -12.0 |
| 잔향이 유지되다가 줄기 시작하는 시점 | 평탄 구간 끝 `plateau_ms` | 200 | 200 | 170 |
| 반사가 퍼져서 도착하는 길이 | 초기반사 끝 `early_end_ms` | 50 | 60 | 60 |
| 반사가 또렷한 에코로 튀지 않게 | 빌드업 끝 `buildup_end_ms` | 0 (없음) | 50 | 50 |
| 멀리 간 소리처럼 고음이 살짝 부드럽게 | 공기 흡수 `air_max_db` (`air_start_hz=4000`) | 0 (없음) | -3.0 | -3.0 |
| (안전 한계) 초기반사의 최대 정점 | `early_peak_rel_db` | -8.5 | -8.0 | -8.0 |

`low_rel_db=-12.0`, `decay_t=0.72`는 세 프로필이 같습니다.

- 공간 크기, 음원 거리, `T30`은 모두 설정값에서 계산한 **등가 추정치**입니다. 실제로 그런 방에서 측정한 것이 아니며, 프로필 카드, CLI 요약, 리포트의 `room_metrics`가 같은 계산식을 씁니다.
- `T30`은 설계 목표 곡선의 `-5 ~ -35 dB` 기울기로 구한 잔향 시간이며 설정값 `decay_t`와 같은 숫자가 아닙니다.

### 실시간 공간·거리 표시

GUI는 설정을 바꿀 때마다 `등가 공간`, `음원 거리`(임계 거리 `d_c` 함께), `임계 거리 비율`(`r/dc`와 DRR), `실효 잔향`을 다시 보여 줍니다. CLI는 변환이 끝나면 `공간 추정:` 한 줄로 출력합니다. `초기 반사`(`early_db`)와 `후기 잔향`(`late_db`)을 올리면 `r/dc`와 음원 거리가 커지며, 임계 거리는 이 두 값과 무관합니다. 계산식은 [algorithm.md](skill/brir-modifier/references/algorithm.md#등가-공간-추정)에 있습니다.

### 고역 감쇠 (`freq_decay`)

잔향이 줄어들 때 공기 흡수(ISO 9613-1, 20 °C, 상대 습도 50 %)만큼 고역이 먼저 사라지게 합니다. `0`이면 전 대역이 같은 속도로, `1`(기본, 세 프로필 공통)이면 공기 흡수를 모두 반영해 줄어듭니다. `decay_t=0.72`에서 1 kHz는 `0.72 s`, 4 kHz는 약 `0.65 s`, 8 kHz는 약 `0.51 s`, 16 kHz는 약 `0.29 s`입니다. 벽 재질에 따른 흡음 차이는 모델에 넣지 않습니다.

### 저역 ILD 보정

`150~400 Hz` 직접음의 좌우 음량 차를, 추정한 음원 거리에 놓인 **강체 구(머리 반지름 8.75 cm) 물리 모델**의 값으로 옮깁니다. 영위상 필터라 좌우 도착 시간 차(ITD)는 보존하고 두 귀 에너지의 합도 유지합니다. 센터와 정중면 스피커는 제외합니다. 귀별 이득은 `±1 dB`를 넘지 않으며, 모자라면 목표의 일부만 반영하고 `advisories`에 `low_ild_clamped`를 남깁니다.

## 요구 사항

- Python 3.10 이상
- `numpy`, `scipy`, `soundfile` ([requirements.txt](requirements.txt), GUI 런처가 자동 설치)
- Windows, macOS, Linux (**검증은 Windows + Python 3.13.0에서만** 했습니다)

## 빠른 시작 (GUI)

### 실행

이 저장소를 내려받아 압축을 푼 뒤:

- **Windows:** `start_gui.bat`을 더블클릭합니다.
- **macOS / Linux (미확인):** 터미널에서 `./start_gui.sh`를 실행합니다. 권한 오류가 나면 `chmod +x start_gui.sh`를 먼저 실행하세요.

필요한 패키지가 없으면 처음 한 번 저장소 루트에 `.venv`(이 도구 전용 Python 환경)를 만들고 자동 설치합니다. 이때는 인터넷 연결이 필요합니다. 이미 설치돼 있으면 바로 실행합니다.

화면은 내 컴퓨터에서만 접속되는 `127.0.0.1` 로컬 웹 페이지입니다. Chrome/Edge가 있으면 독립 창으로, 없으면 기본 브라우저로 열립니다. 콘솔의 `URL:`에는 **세션 토큰**이 들어 있으니 남에게 공유하지 마세요.

런처 뒤에 옵션을 붙일 수 있습니다(예: `.\start_gui.bat --no-browser`).

| 옵션 | 설명 |
| --- | --- |
| `--no-browser` | 브라우저를 자동으로 열지 않음(창을 닫아도 프로그램이 자동 종료하지 않음) |
| `--port <번호>` | 포트 지정(기본: 빈 포트 자동 선택) |
| `--version` | 버전 표시 |

### 1단계: 입력

1. **파일 선택**(WAV) 또는 **폴더 선택**(스피커별 WAV)을 누르거나 경로를 입력합니다.
2. 자동 진단이 끝나면 스피커 수, 샘플레이트, 스피커별 직접음 위치와 초기반사 방식을 확인합니다.
3. 자동 인식에 실패하면 **레이아웃**에서 배치를 고릅니다(커스텀 JSON 가능).
4. "좌우 트랙이 뒤바뀐 것으로 보입니다" 경고가 뜨면 레이아웃부터 확인하세요. 배치가 맞다고 확인한 경우에만 확인란을 체크합니다.

### 2단계: 잔향

- **프로필 카드:** `Medium Hall`, `Large Hall`, `Large Theater` 중 하나를 누릅니다. 처음에는 `Medium Hall`로 충분합니다.
- **슬라이더 6종:** 초기 반사, 후기 잔향, 저역 잔향, 평탄 구간, 감쇠 시간, 고역 감쇠. 두 번 누르면 기본값으로 돌아갑니다. 값을 바꾸면 프로필 표시는 "사용자 지정"이 됩니다.
- **곡선 미리보기와 공간 표시:** 설계 목표 에너지(고역 감쇠를 켜면 8 kHz 곡선 포함)와 [등가 공간·거리·r/dc](#실시간-공간거리-표시)가 실시간으로 바뀝니다(실제 출력의 측정값은 아닙니다).
- **저장 / 불러오기:** 설정을 JSON 파일로 보관하고 다시 씁니다. **기본값** 버튼은 음향 설정을 되돌립니다.

### 3단계: 출력과 변환

1. **출력 경로**를 확인합니다. 기존 파일은 덮어쓰지 않으므로 새 이름이어야 합니다.
2. **앞부분 처리**는 보통 `trim`(앞 지연을 입력 수준으로 정리)을 그대로 둡니다. `full`은 직접음을 `23.94 ms` 위치에 유지합니다.
3. 아래 막대의 **변환**을 누릅니다. 분석 → 잔향 합성 → 초기 반사 → 음색 보정 → 검증 순으로 진행되며 **취소**할 수 있습니다.
4. 결과가 **합격**인지 확인합니다. "필수 검사 실패"이면 그 출력은 쓰지 마세요.
5. **권장 게인**의 **복사**를 눌러, 사용하는 컨볼버의 게인(Preamp)에 반영합니다.

### 4단계: 설정 (필요할 때만)

| 항목 | 설명 |
| --- | --- |
| 시드 탐색 | `quality`(기본) 또는 `fast`(빠르지만 결과가 달라짐) |
| 병렬 프로세스 수 | 병렬 스레드 수. 기본은 추천값. 메모리 오류가 나면 `1`로 |
| 화면 테마 | 어둡게(기본) / 밝게 / 시스템 |
| 전체 기본값 | 음향 설정과 계산 설정을 모두 초기화 |

파일 대화상자는 `tkinter`를 사용합니다. 없으면 경로를 직접 입력하세요.

## 소리 조절 가이드

**먼저 기본값으로 들어 보고, 한 번에 하나씩만** 바꾼 뒤 원본과 음량을 맞춰 비교하세요. 아래의 변화 방향은 에너지 설계상의 의도입니다.

### 슬라이더 6종

| 슬라이더 (설정 키) | 올리면 | 내리면 | 기본 | 추천 시작 범위 | 허용 범위 |
| --- | --- | --- | --- | --- | --- |
| 초기 반사 (`early_db`) | 옆 벽의 존재감, 넓이 증가 | 직접음 위주로 또렷 | -5.0 | -7 ~ -3 | -12 ~ -2 |
| 후기 잔향 (`late_db`) | 울림이 많고 방이 커짐 | 건조하고 명료 | -6.0 | -10 ~ -4 | -15 ~ -2 |
| 저역 잔향 (`low_rel_db`) | 저음이 풍성, 과하면 탁함 | 저음이 깔끔 | -12.0 | 풍성하게 -9 ~ -7 | -12 ~ -2 |
| 평탄 구간 (`plateau_ms`) | 잔향이 더 오래 유지 | 더 빨리 줄기 시작 | 200 | 150 ~ 250 | 80 ~ 350 |
| 감쇠 시간 (`decay_t`, 초) | 꼬리가 길어짐 | 꼬리가 짧아짐 | 0.72 | 0.5 ~ 1.0 | 0.35 ~ 1.5 |
| 고역 감쇠 (`freq_decay`) | 고역 꼬리가 빨리 사라져 부드러움 | 고역 꼬리가 오래 남아 밝음 | 1.0 | 1.0 | 0 ~ 1 |

### 증상으로 찾기

| 증상 | 먼저 | 다음 |
| --- | --- | --- |
| 건조함, 방이 작음 | `--late-db -5` | `--decay-t 0.85` |
| 잔향 과다, 말소리가 흐림 | `--late-db -8` | `--decay-t 0.6` |
| 탁함, 저역 과다 | `--late-db -8` | `--low-rel-db`를 올렸다면 `-12`까지 내림 |
| 옆 스피커가 가깝게 붙음 | `--early-db -4` | `--late-db -5` |

### 고급 옵션 (CLI, 설정 JSON)

| 옵션 | 뜻 | Medium / Large(Hall·Theater) | 허용 범위 |
| --- | --- | --- | --- |
| `--itdg-ms` | 직접음과 첫 반사 사이 간격 | 20 / 22 | 18 ~ 25 |
| `--early-end-ms` | 초기반사 구간의 끝 | 50 / 60 | 45 ~ 65 (`itdg_ms`보다 25 ~ 40 뒤) |
| `--buildup-end-ms` | 반사가 서서히 커지는 구간의 끝 | 0 / 50 | 0 또는 `itdg_ms+10` ~ `early_end_ms-10` |
| `--air-start-hz` | 공기 흡수 시작 주파수 | 4000 / 4000 | 2000 ~ 12000 |
| `--air-max-db` | 초기반사의 16 kHz 최대 감쇠 | 0 / -3 | -3 ~ 0 |
| `--early-peak-rel-db` | 초기반사 정점 한계(`early_db` 대비) | -8.5 / -8.0 | -12 ~ -6 |

`plateau_ms`는 `early_end_ms + 20` 이상이어야 합니다. 범위 안의 값이라도 음향 목표 검증에는 미달할 수 있습니다. 더 자세한 내용은 [tuning-guide.md](skill/brir-modifier/references/tuning-guide.md)를 보세요.

## 지원하는 입력 형식과 레이아웃

입력은 다채널 WAV 하나 또는 스피커별 WAV가 든 폴더입니다.

| 입력 | `--layout` 지정 |
| --- | --- |
| 표준 32ch, 7.1 16ch | 필요 없음(자동) |
| HeSuVi(Impulcifer) 14ch, 30ch | 필요 없음(자동) |
| 5.1 12ch | `5.1-12ch` |
| 스테레오 스피커 2개(4ch) | `stereo-4ch` |
| 정면 스피커 1개(2ch) | `stereo-2ch` |
| 스피커별 폴더 (`FL.wav` 또는 `FL-left.wav` + `FL-right.wav`) | 필요 없음 |
| 그 밖의 배치 | 커스텀 JSON 경로 |

트랙 수만으로 자동 인식하는 것은 `14`, `16`, `30`, `32`트랙뿐입니다. 파일명, `.channels.txt`, WAV의 `ICHL` 청크가 있으면 그 정보를 씁니다.

### Impulcifer-pip313 출력물

파일명을 바꾸지 않고 넣으면 자동 인식합니다.

- `hrir.wav`(16~32ch), `hesuvi.wav`(14~30ch) 트림판
- `jamesdsp.wav`(4ch), `responses.wav`(32ch, 보정 전 중간 파일)
- Compact BRIR의 `ICHL` 청크(출력에도 보존)
- `truehd_11ch_*` / `truehd_13ch_*` (부분판은 같은 폴더의 `hrir.wav` 또는 `hesuvi.wav`와 샘플이 일치해야 함)
- `Hangloose/` 폴더의 스피커별 WAV(폴더 입력으로 지정)

측정 응답인 `headphone-responses.wav`, `room-responses.wav`는 BRIR이 아니므로 거부합니다.

### 주의할 점

- **HeSuVi는 오른쪽 스피커의 귀 순서가 반대**입니다(R 귀, L 귀).
- **`12`, `24`, `28`트랙은 프로그램마다 해석이 다릅니다.** 예를 들어 Impulcifer 순서의 12트랙은 5~6번째 스피커가 BL/BR이지만 `5.1-12ch`는 SL/SR로 읽습니다.
- 10 s를 넘는 파일이나 스윕 녹음처럼 보이는 파일은 거부합니다. 디컨볼루션한 임펄스 응답을 넣으세요.

트랙 순서, 사이드카, 커스텀 JSON 형식은 [layouts.md](skill/brir-modifier/references/layouts.md)에 있습니다.

## 수동 설치와 CLI 사용법

### 설치

저장소 루트에서 실행합니다.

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

검증에 쓴 버전을 그대로 설치하려면 `requirements.txt` 대신 [requirements-lock.txt](skill/brir-modifier/requirements-lock.txt)(`skill/brir-modifier/requirements-lock.txt`)를 지정하세요. 낮은 Python 버전에서 설치가 안 되면 `requirements.txt`를 쓰세요.

아래 예시는 Windows 기준입니다. macOS / Linux에서는 `.\.venv\Scripts\python` 대신 `.venv/bin/python`을 쓰세요.

### 1. 입력 진단

파일을 만들지 않고 입력을 어떻게 읽었는지 보여 줍니다.

```powershell
.\.venv\Scripts\python skill/brir-modifier/scripts/modify_brir.py <입력.wav> --inspect
```

`layout`의 트랙 매핑이 맞는지, `track_swap_violations`가 비어 있는지, `early`의 방식(`shift`/`ceil`/`synthetic`)을 확인하세요.

### 2. 변환

```powershell
# 기본 (Medium Hall, 자동 인식)
.\.venv\Scripts\python skill/brir-modifier/scripts/modify_brir.py <입력.wav> <출력.wav>

# Large Hall
.\.venv\Scripts\python skill/brir-modifier/scripts/modify_brir.py <입력.wav> <출력.wav> --profile large_hall_5m

# 5.1 (12트랙)
.\.venv\Scripts\python skill/brir-modifier/scripts/modify_brir.py <입력.wav> <출력.wav> --layout 5.1-12ch

# 스피커별 WAV 폴더 (출력은 입력 폴더 밖에)
.\.venv\Scripts\python skill/brir-modifier/scripts/modify_brir.py <입력_폴더> <출력.wav>

# 커스텀 배치와 잔향 조절
.\.venv\Scripts\python skill/brir-modifier/scripts/modify_brir.py <입력.wav> <출력.wav> --layout <배치.json> --late-db -5 --decay-t 0.85
```

### 3. 리포트 확인과 권장 게인 적용

출력 옆에 `<출력.wav>.report.json`이 생깁니다.

| 필드 | 뜻 |
| --- | --- |
| `failures` | 비어 있으면 합격. `invariant:`(형식, 직접음 보존 등)가 있으면 **출력을 쓰지 마세요**. `target:`은 음향 목표 미달 |
| `advisories` | 참고 경고 |
| `checks` | `invariant` / `target` / `advisory` 항목별 결과 |
| `early_modes` | 채널별 초기반사 방식 |
| `recommended_gain.raw_convolver_gain_db` | 원본과 음량을 맞추는 게인(dB) |

`raw_convolver_gain_db`를 HeSuVi, Equalizer APO, 일반 컨볼버의 게인에 더합니다(음수면 낮춤).

| 종료 코드 | 뜻 |
| --- | --- |
| `0` | 합격 |
| `1` | 오류(출력 없음) |
| `2` | 검증 미달(출력은 있음). 명령행 인자 오류도 `2`이며 이때는 출력이 없음 |

### 옵션 전체

`modify_brir.py <입력 WAV|폴더> [출력 WAV] [옵션]` (출력은 `--inspect`일 때만 생략)

| 옵션 | 기본 | 설명 |
| --- | --- | --- |
| `--version` | | 버전 표시 |
| `--inspect` | | 변환 없이 진단만 |
| `--layout` | `auto` | 프리셋 이름 또는 JSON 경로 |
| `--profile` | `default` | `default`, `large_hall_5m`, `large_theater` |
| `--early-db` | -5.0 | 초기반사 구간 에너지(직접음 대비 dB) |
| `--late-db` | -6.0 | 초기 구간 이후 에너지 |
| `--low-rel-db` | -12.0 | 저역 잔향 상대 레벨 |
| `--plateau-ms` | 200 | 평탄 구간 끝 |
| `--decay-t` | 0.72 | 감쇠 시간 T(초) |
| `--freq-decay` | 1.0 | 공기 흡수 기반 고역 감쇠(0 ~ 1, 0은 전 대역 동일) |
| `--itdg-ms` | 20 | 초기 지연 |
| `--early-end-ms` | 50 | 초기 구간 끝 |
| `--buildup-end-ms` | 0 | 빌드업 끝(0은 없음) |
| `--air-start-hz` | 4000 | 공기 흡수 시작 주파수 |
| `--air-max-db` | 0 | 공기 흡수 최대 감쇠 |
| `--early-peak-rel-db` | -8.5 | 초기 정점 한계 |
| `--early-mode` | `auto` | `auto`, `shift`, `ceil`, `synthetic` (강제하면 모든 채널에 적용) |
| `--head` | `trim` | `trim`은 앞 지연을 입력 수준으로, `full`은 직접음을 23.94 ms에 유지 |
| `--preset` | `quality` | `fast`는 후기 시드 수를 12에서 4로 줄임 |
| `--workers` | 자동 | 병렬 스레드 수. 생략 시 `--config`의 값, 그것도 없으면 `max(1, min(8, CPU//2))` |
| `--config` | | 설정 JSON |
| `--report` | `<출력.wav>.report.json` | 리포트 경로 |
| `--ignore-polarity-check` | | 좌우 뒤바뀜 검사 위반을 무시(배치를 확인한 경우만) |

표의 기본값은 `Medium Hall` 기준입니다. 설정은 `--profile` → `--config` → `--preset` → 개별 옵션 순서로 덮어씁니다. 뒤의 것이 우선합니다.

### 출력 형식

- 입력과 **같은 샘플레이트의 float32 WAV**입니다.
- `2 s`에서 페이드아웃으로 끝나므로 길이가 입력과 다를 수 있습니다.
- 기존 파일은 덮어쓰지 않습니다.
- 배치에 따라 `<출력.wav>.channels.txt`(트랙 이름 목록)를 함께 만듭니다.

## AI 에이전트 스킬로 설치

**`skill/brir-modifier` 폴더 하나만** 복사하면 코드, `SKILL.md`, 문서, 요구 사항 파일이 모두 포함됩니다. `.venv`는 복사하지 말고 새 위치에서 만드세요.

| 에이전트 | 위치 |
| --- | --- |
| Claude Code | `~/.claude/skills/brir-modifier` |
| Antigravity | `~/.gemini/config/skills/brir-modifier` |
| Codex 등 | 사용하는 버전의 스킬 폴더(경로 미확인) |

설치한 뒤 "이 BRIR에 `brir-modifier`를 적용해 줘"처럼 요청합니다.

## 테스트, 소요 시간, 검증 범위

### 테스트 실행

저장소 루트에서 실행합니다. 루트 `.venv`를 쓴다면 `python` 대신 `.\.venv\Scripts\python`(macOS / Linux: `.venv/bin/python`)을 쓰세요.

```bash
# 범용 테스트 19개 (합성 입력 17개 + 기준 파일 2개)
python -B tests/test_universal.py

# 기준 결과 재현 (외부 기준 파일 필요)
python -B tests/test_repro.py <입력.wav> <기대출력.wav> [리포트.json]

# GUI 서버 테스트 11개 (보안, 미리보기, 프로필, 진단 키, 취소, CLI 일치 등)
python -B tests/test_gui.py
```

- 기준 파일 테스트는 환경 변수 `BRIR_REF_INPUT`이 없으면 건너뜁니다.
- `test_repro.py`는 기준 WAV와 `float32` 비트 단위 일치(`np.array_equal = True`)를 확인합니다. 인자 대신 `BRIR_REF_INPUT`, `BRIR_REF_EXPECTED`(선택: `BRIR_REF_REPORT`)를 써도 됩니다.
- 기준 BRIR 파일은 배포하지 않습니다.

### 처리 구조

- 후기 잔향은 원형 STFT 창 2개 `(4096, 16384)`로 투영합니다.
- 음색 EQ는 렌더 전에 해석적으로 수렴시키고, 렌더 뒤 실측 편차가 안전 범위를 벗어날 때만 다시 고칩니다.
- 채널과 시드 작업은 스레드로 병렬 처리합니다. 자세한 내용은 [알고리즘](skill/brir-modifier/references/algorithm.md)을 보세요.

### 소요 시간 (실측)

Windows, 16스레드 AMD CPU 기준입니다. 변환 시간은 새 프로세스로 CLI를 실행한(콜드) 전체 시간의 중앙값입니다. PC, 전력·열 상태, 설정에 따라 달라집니다.

| 대상 | 시간 |
| --- | --- |
| 기준 9.1.4 변환 (13ch, `default`, `quality`, `workers=8` 자동) | 중앙값 2.74초 (20회, `2.63~2.94초`) |
| 기준 9.1.4 변환 (13ch, `default`, `quality`, `workers=1`) | 약 4.4초 (3회) |
| `test_universal.py` 19개 (기준 포함) | 약 31초 |
| `test_gui.py` 11개 | 약 18초 |

### 검증 범위

| 항목 | 상태 |
| --- | --- |
| `Medium Hall` + 기준 9.1.4 BRIR (표준 32ch, 13채널, 48 kHz) | 이전 버전은 기준 WAV와 비트 일치. 저역 꼬리 감쇠 수정과 고속화 재설계(원형 STFT 2-window 투영, 시드 탐색, 해석적 EQ) 후 **비트 일치 미보장, 청감 재승인 필요** |
| `Large Hall` | 이전 버전은 참조 결과와 비트 일치. 위와 같은 이유로 **미보장** |
| `Large Theater` | 설계 곡선 및 자동 테스트 통과 |
| 합성 입력 | 형식, 유한성, 리샘플, 결정론성, 폴백 등을 자동 테스트로 확인 |
| macOS / Linux 실행 | **미확인** |
| 출력을 재생 프로그램에 직접 로드 | **미확인** |
