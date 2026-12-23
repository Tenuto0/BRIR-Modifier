# 레이아웃과 트랙 순서

트랙 번호는 모두 0부터다.

## 선택 우선순위

1. `--layout <프리셋|json 경로>` (`ICHL` 청크를 읽지 않는다)
2. 사이드카 `<입력.wav>.channels.txt` 또는 `<입력>.channels.txt`, 그리고 WAV의 `ICHL` 청크. 둘 다 있는데 매핑이 다르면 오류
3. 파일명 정확 일치(대소문자 무시, 접두사 일치 없음)
4. 트랙 수(14, 16, 30, 32만)

| 파일명 | 트랙 수 | 결과 |
| --- | --- | --- |
| `hesuvi.wav` | 짝수 14~30 | `hesuvi-{n}ch` |
| `hrir.wav` | 짝수 16~32 | 16은 `7.1-16ch`, 32는 `standard-32ch`, 그 밖은 `hrir-{n}ch` |
| `jamesdsp.wav` | 4 | `stereo-4ch` |
| `responses.wav` | 32 | `standard-32ch` (EQ·헤드폰·룸 보정 전 중간 파일) |
| `truehd_11ch_11ch.wav` / `truehd_13ch_13ch.wav` | 22 / 26 | `truehd-7.0.4-22ch` / `truehd-7.0.6-26ch` |
| `truehd_{11,13}ch_{m}ch.wav` (부분판) | 2m | 형제 파일 검증(아래). m과 트랙 수가 맞지 않으면 오류 |
| `headphone-responses.wav`, `room-responses.wav` | | 측정 응답이므로 거부(`--layout` 지정 시 처리) |

표의 트랙 수 범위를 벗어나면(`truehd_*`, 측정 응답 제외) 4번 트랙 수 규칙으로 넘어간다.

| 트랙 수 | 트랙 수만으로 인식 |
| --- | --- |
| 14 | `hesuvi-14ch` |
| 16 | `7.1-16ch` |
| 30 | `hesuvi-30ch` |
| 32 | `standard-32ch` |

그 밖의 트랙 수는 위 1~3으로 정해지지 않으면 오류다. 이름을 바꾼 16ch HeSuVi나 30ch HRIR은 트랙 수 규칙에서 다르게 읽히므로, 도구가 `hesuvi-16ch` / `hrir-30ch`를 대안(`alternative_layouts`)으로 안내한다.

## Impulcifer-pip313: `ICHL`과 부분 TrueHD

- **Compact `ICHL`:** RIFF WAVE의 `ICHL` 청크(`{"version":1,"tracks":["FL-left",...]}`, 4096바이트 이하)에서 트랙 이름을 읽는다. 청크 내용이 잘못되면 오류이며 `--layout`으로 우회한다. `ICHL`로 인식한 입력은 출력에도 `ICHL`을 쓰고 사이드카를 함께 만든다. `--layout`을 지정하면 출력에 `ICHL`이 없다.
- **부분 TrueHD:** 같은 폴더의 `hrir.wav`, 없거나 맞지 않으면 `hesuvi.wav`에서 두 귀가 모두 활성인 스피커를 TrueHD 순서로 골라, 개수·샘플레이트·샘플이 완전히 같을 때만 인식한다. 아니면 트랙 수로 추정하지 않고 오류다(`--layout <json>` 또는 `.channels.txt` 지정).
- **`Hangloose/`:** 스피커별 WAV 폴더는 아래 [분할 WAV 폴더](#분할-wav-폴더) 입력으로 지정한다.

## 프리셋 트랙 순서

아래는 스피커마다 (왼쪽 귀, 오른쪽 귀)가 연속으로 놓인다.

| 프리셋 | 스피커 순서 |
| --- | --- |
| `standard-32ch` | FL FR FC LFE BL BR SL SR WL WR TFL TFR TSL TSR TBL TBR |
| `7.1-16ch` | FL FR FC LFE BL BR SL SR |
| `9.1.4-28ch` | FL FR FC LFE BL BR SL SR WL WR TFL TFR TBL TBR |
| `7.1.4-24ch` | FL FR FC LFE BL BR SL SR TFL TFR TBL TBR |
| `5.1-12ch` | FL FR FC LFE **SL SR** |
| `stereo-4ch` | FL FR |
| `stereo-2ch` | FL 1개(정면 0°, center로 처리) |
| `hrir-18ch` ~ `hrir-30ch` (짝수) | `standard-32ch` 순서의 앞 n트랙 |
| `truehd-7.0.4-22ch` | FL FR FC BL BR SL SR TFL TFR TBL TBR |
| `truehd-7.0.6-26ch` | FL FR FC BL BR SL SR TFL TFR TSL TSR TBL TBR |

Impulcifer 순서의 12트랙 파일은 5~6번째 스피커가 BL/BR이다. `5.1-12ch`는 이를 SL/SR(±90°)로 읽으므로, BL/BR이면 JSON이나 사이드카로 지정한다.

## HeSuVi 14~30ch

**오른쪽 스피커 FR/SR/BR은 (R 귀, L 귀) 역순이고, FC는 `6: FC-left`, `13: FC-right`로 떨어져 있다.**

| 트랙 | 내용 | 트랙 | 내용 |
| --- | --- | --- | --- |
| 0 | FL-left | 7 | **FR-right** |
| 1 | FL-right | 8 | **FR-left** |
| 2 | SL-left | 9 | **SR-right** |
| 3 | SL-right | 10 | **SR-left** |
| 4 | BL-left | 11 | **BR-right** |
| 5 | BL-right | 12 | **BR-left** |
| 6 | **FC-left** | 13 | **FC-right** |

`hesuvi-30ch`는 위 14트랙 뒤에 (L, R) 순서의 쌍이 이어진다.

| 14–15 | 16–17 | 18–19 | 20–21 | 22–23 | 24–25 | 26–27 | 28–29 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| WL | WR | TFL | TFR | TSL | TSR | TBL | TBR |

`hesuvi-16ch` ~ `hesuvi-28ch`(짝수)는 이 30트랙 순서의 앞 n트랙이다.

출력은 입력과 같은 트랙 순서를 유지한다.

## 사이드카 `.channels.txt` (이 도구의 형식)

트랙마다 이름 하나를 순서대로 적는다. 공백, 줄바꿈, 쉼표, 세미콜론으로 구분하고 `#` 뒤는 주석이다.

```text
FL-left FL-right
FR-left FR-right
UNUSED  UNUSED
SL-left SL-right
```

- 접미사는 `-left/-right` 또는 `-l/-r`(`_`도 가능). 이름 수는 트랙 수와 같아야 한다.
- 표준 이름만 쓸 수 있다. 다른 이름은 JSON을 쓴다.
- 결과 배치가 `standard-32ch`, `7.1-16ch`가 아니면 도구가 `<출력.wav>.channels.txt`를 함께 쓴다.

## 분할 WAV 폴더

```text
<폴더>/
  FL.wav                      스테레오 (L 귀, R 귀)
  FR-left.wav  FR-right.wav   모노 2개
  channels.txt                선택 (위 사이드카 형식)
```

- 파일 이름은 표준 스피커 이름(또는 `--layout` JSON의 이름). 구분자는 `-`, `_`, 공백, 접미사는 `left/right/l/r`.
- 모든 파일의 샘플레이트가 같아야 한다. 길이가 다르면 짧은 쪽을 0으로 채운다.
- 출력은 다채널 WAV 1개이며 입력 폴더 밖에 써야 한다.

## 입력 거부 조건

- 10 s 초과, 또는 2 s 초과이면서 끝부분이 전체 평균보다 큰 신호, 또는 5 s 초과이면서 끝부분이 최대 구간 대비 -15 dB 이상(스윕 녹음 등). 디컨볼루션한 IR을 넣는다.
- 빈 파일, NaN/Inf, 한쪽 귀만 무음인 스피커.

두 귀가 모두 무음인 스피커는 처리하지 않는다.

## 커스텀 JSON

```json
{
  "name": "my-5.1-rear",
  "n_channels": 12,
  "speakers": [
    {"name": "FL", "left": 0, "right": 1},
    {"name": "FR", "left": 2, "right": 3},
    {"name": "FC", "left": 4, "right": 5},
    {"name": "LFE", "left": 6, "right": 7},
    {"name": "BL", "left": 8, "right": 9},
    {"name": "BR", "left": 10, "right": 11}
  ]
}
```

모든 항목에 `name`, `left`, `right`가 필요하다. 표준 이름이 아닌 스피커는 `az`(왼쪽이 음수), `el`, `role`(`front`, `center`, `side_rear`, `ceiling`, `lfe`)이 모두 필요하다.

예제: [standard_32ch.json](../layouts/standard_32ch.json), [hesuvi_14ch.json](../layouts/hesuvi_14ch.json), [surround_51.json](../layouts/surround_51.json), [stereo_4ch.json](../layouts/stereo_4ch.json)

## LFE 3가지 모드

| `lfe_mode` | 판정 | 출력 |
| --- | --- | --- |
| `silent` | LFE가 없거나 무음 | 0 |
| `scaled_fc_copy` | LFE가 FC의 상수배(상대 잔차 ≤ 1e-3) | 처리된 FC × 같은 배율 |
| `passthrough` | 그 밖 | 셰이핑 없이 유지(정규화의 시간 이동·리샘플은 적용) |

## 좌우 뒤바뀜 검사

방위각 20° 이상인 스피커의 직접음에서 음원 쪽 귀의 500 Hz~4 kHz 에너지가 더 큰지, 500 Hz~1.5 kHz ITD 부호(±50 µs)가 맞는지 확인한다. 위반하면 변환을 중단한다. `--inspect`는 `track_swap_violations`에 표시만 한다. 배치가 맞다고 확인한 경우에만 `--ignore-polarity-check`를 쓴다.
