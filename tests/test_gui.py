"""로컬 웹 GUI(gui 패키지) 자동 테스트.

사용: python -B tests/test_gui.py [테스트 이름 일부 ...]
입력은 모두 여기에서 합성하고 임시 폴더에만 쓴다. 하나라도 실패하면 exit 1.
"""
import contextlib
import dataclasses
import hashlib
import http.client
import json
import os
import re
import struct
import subprocess
import sys
import tempfile
import threading
import time
import traceback

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

import numpy as np  # noqa: E402

from gui import jobs as gui_jobs  # noqa: E402
from gui.server import create_server  # noqa: E402
from gui.update import RELEASES_URL, UpdateChecker, parse_version  # noqa: E402
from brir_modifier import __version__, acoustics, core, layouts  # noqa: E402
from test_universal import LAYOUT_51, check, make_brir, write_wav  # noqa: E402

QUICK = {"seed_pool": 4, "early_ap_seed_pool": 3, "early_control_count": 20, "workers": 1}
FINISHED = ("done", "failed", "cancelled")
EXTRAS = ("", ".report.json", ".channels.txt")
CSP = "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; frame-ancestors 'none'"

# 실제 CLI 대신 끼워 넣는 자식. 동작은 입력 파일의 내용으로 고른다.
FAKE_CLI = r'''
import json
import sys
import wave

args = sys.argv[1:]
if "--inspect" in args:
    print(json.dumps({"track_swap_violations": []}))
    sys.exit(0)
with open(args[0], encoding="utf-8") as fh:
    mode = fh.read()
out, report = args[1], args[args.index("--report") + 1]
if mode == "exit1":
    print("오류: 모사한 실패", file=sys.stderr)
    sys.exit(1)
if mode == "hang":  # 취소 시험: 하위 프로세스를 만들고 임시 출력을 반쯤 쓴 채 멈춘다
    import subprocess
    import time

    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
    with open(out, "wb") as fh:
        fh.write(b"partial")
    print(f"child_pid={child.pid}", flush=True)
    time.sleep(600)
    sys.exit(1)
if mode == "usage_error":
    print("usage: fake: error: unrecognized arguments", file=sys.stderr)
    sys.exit(2)
with wave.open(out, "wb") as fh:
    fh.setnchannels(2)
    fh.setsampwidth(2)
    fh.setframerate(48000)
    fh.writeframes(bytes(64))
if mode == "wav_only":
    sys.exit(2)
if mode == "bad_report":
    with open(report, "w", encoding="utf-8") as fh:
        fh.write('{"checks": ')
    sys.exit(0)
with open(out + ".channels.txt", "w", encoding="utf-8") as fh:
    fh.write("FL-left\nFL-right\n")
with open(report, "w", encoding="utf-8") as fh:
    json.dump({"checks": {"invariant": {"format": True}, "target": {"seg_20_50": False}, "advisory": {}},
               "recommended_gain": {"raw_convolver_gain_db": -1.25}, "early_modes": {}, "advisories": []}, fh)
sys.exit(2)
'''


# ---------------------------------------------------------------- 도우미
class Client:
    def __init__(self, port, token):
        self.port, self.token = port, token

    def raw(self, method, path, body=None, headers=None):
        """headers의 값이 None이면 그 헤더를 보내지 않는다. 반환: (상태, 헤더, 본문)."""
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=120)
        try:
            conn.putrequest(method, path, skip_host=True, skip_accept_encoding=True)
            merged = {"Host": f"127.0.0.1:{self.port}", "X-BRIR-Token": self.token}
            if body is not None:
                merged.update({"Content-Type": "application/json", "Content-Length": str(len(body))})
            merged.update(headers or {})
            for name, value in merged.items():
                if value is not None:
                    conn.putheader(name, value)
            conn.endheaders(body)
            response = conn.getresponse()
            return response.status, {k.lower(): v for k, v in response.getheaders()}, response.read()
        finally:
            conn.close()

    def get(self, path, expect=200):
        status, _, body = self.raw("GET", path)
        check(status == expect, f"GET {path}: {status} {body[:300]!r}")
        return json.loads(body)

    def post(self, path, data, expect=200):
        status, _, body = self.raw("POST", path, json.dumps(data).encode("utf-8"))
        check(status == expect, f"POST {path}: {status} {body.decode('utf-8', 'replace')[:300]}")
        return json.loads(body)


@contextlib.contextmanager
def running_server():
    server = create_server(0, no_browser=True)
    network_calls = []

    def offline():
        network_calls.append(1)
        raise OSError("테스트는 외부 네트워크를 쓰지 않습니다")

    server.updater._fetcher = offline
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    try:
        yield server, Client(server.server_port, server.token)
    finally:
        server.close()
        thread.join(10)
    check(not network_calls, f"업데이트 조회가 {len(network_calls)}번 호출됨")


@contextlib.contextmanager
def patched(owner, name, value):
    original = getattr(owner, name)
    setattr(owner, name, value)
    try:
        yield original
    finally:
        setattr(owner, name, original)


@contextlib.contextmanager
def fake_cli(folder):
    path = os.path.join(folder, "fake_cli.py")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(FAKE_CLI)
    with patched(gui_jobs, "CLI", path):
        yield


@contextlib.contextmanager
def redirected_temp(folder):
    """서버와 자식의 임시 폴더를 folder 안으로 돌려 정리 여부를 확인할 수 있게 한다."""
    names = ("TMP", "TEMP", "TMPDIR")
    saved, saved_dir = {k: os.environ.get(k) for k in names}, tempfile.tempdir
    os.environ.update(dict.fromkeys(names, folder))
    tempfile.tempdir = folder
    try:
        yield
    finally:
        tempfile.tempdir = saved_dir
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def wait_for(probe, timeout, what, interval=0.1):
    deadline = time.monotonic() + timeout
    while True:
        value = probe()
        if value:
            return value
        check(time.monotonic() < deadline, f"시간 초과({timeout}s): {what}")
        time.sleep(interval)


def diagnose(client, input_path, config, layout="auto"):
    """진단이 끝날 때까지 기다린다. 반환: (inspect_id, 진단 기록). 실패한 진단도 그대로 돌려준다."""
    reply = client.post("/api/inspect", {"input_path": input_path, "layout": layout, "early_mode": "auto",
                                         "config": config})

    def finished():
        record = client.get("/api/state")["inspect"]
        check(record["id"] == reply["inspect_id"], "다른 진단으로 바뀜")
        return record if record["status"] != "running" else None

    return reply["inspect_id"], wait_for(finished, 180, "진단")


def inspect(client, input_path, config, layout="auto"):
    inspect_id, record = diagnose(client, input_path, config, layout)
    check(record["status"] == "done", f"진단 실패: {record['error']}")
    return inspect_id


def run_body(input_path, output_path, inspect_id, config, layout="auto"):
    return {"input_path": input_path, "output_path": output_path, "layout": layout, "early_mode": "auto",
            "head": "trim", "config": config, "inspect_id": inspect_id, "ignore_polarity_check": False}


def wait_run(client, timeout):
    def finished():
        state = client.get("/api/state")
        return state if state["status"] in FINISHED else None

    return wait_for(finished, timeout, "변환", 0.2)


def leftovers(output_path):
    return [extra or ".wav" for extra in EXTRAS if os.path.exists(output_path + extra)]


def write_text(path, text):
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)


def read_bytes(path):
    with open(path, "rb") as fh:
        return fh.read()


def without_peak_time(data):
    """libsndfile이 float WAV의 PEAK 청크에 쓰는 생성 시각(4바이트)만 0으로 바꾼다."""
    buf = bytearray(data)
    if buf[:4] in (b"RIFF", b"RF64") and buf[8:12] == b"WAVE":
        pos = 12
        while pos + 8 <= len(buf) and buf[pos:pos + 4] != b"data":
            size = struct.unpack_from("<I", buf, pos + 4)[0]
            if buf[pos:pos + 4] == b"PEAK":
                buf[pos + 12:pos + 16] = bytes(4)
            pos += 8 + size + (size & 1)
    return bytes(buf)


def process_table():
    """{pid: (부모 pid, 명령행)}."""
    if os.name == "nt":
        powershell = os.path.join(os.environ["SystemRoot"], "System32", "WindowsPowerShell", "v1.0",
                                  "powershell.exe")
        script = ("[Console]::OutputEncoding=[Text.Encoding]::UTF8; Get-CimInstance Win32_Process | "
                  "Select-Object ProcessId,ParentProcessId,CommandLine | ConvertTo-Json -Compress")
        out = subprocess.run([powershell, "-NoProfile", "-NonInteractive", "-Command", script],
                             stdin=subprocess.DEVNULL, capture_output=True, timeout=60, check=True).stdout
        return {r["ProcessId"]: (r["ParentProcessId"], r["CommandLine"] or "")
                for r in json.loads(out.decode("utf-8-sig", "replace"))}
    out = subprocess.run(["ps", "-eo", "pid=,ppid=,args="], capture_output=True, timeout=60, check=True).stdout
    rows = (line.split(None, 2) for line in out.decode("utf-8", "replace").splitlines())
    return {int(r[0]): (int(r[1]), r[2] if len(r) > 2 else "") for r in rows if len(r) >= 2}


def descendants(table, root):
    found, frontier = set(), [root]
    while frontier:
        parent = frontier.pop()
        for pid, (ppid, _) in table.items():
            if ppid == parent and pid not in found:
                found.add(pid)
                frontier.append(pid)
    return found


# ---------------------------------------------------------------- 테스트
def _check_entry_point():
    """진입점을 실제로 띄워 URL 출력, --no-browser, /api/quit 종료 코드를 확인한다."""
    proc = subprocess.Popen(
        [sys.executable, "-B", os.path.join(ROOT, "brir_modifier_gui.py"), "--no-browser", "--port", "0"],
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=gui_jobs.child_env(),
        **gui_jobs.group_kwargs())
    try:
        lines = []
        reader = threading.Thread(target=lambda: lines.append(proc.stdout.readline()), daemon=True)
        reader.start()
        reader.join(60)
        line = lines[0].decode("utf-8", "replace").strip() if lines else ""
        match = re.fullmatch(r"URL: http://127\.0\.0\.1:(\d+)/#(\S+)", line)
        check(match, f"URL 출력 형식이 다름: {line!r}")
        client = Client(int(match.group(1)), match.group(2))
        check(client.get("/api/bootstrap")["app_mode"] == {"no_browser": True}, "no_browser가 아님")
        client.post("/api/quit", {})
        check(proc.wait(30) == 0, f"종료 코드 {proc.returncode}")
    finally:
        gui_jobs.kill_tree(proc)
        proc.wait(30)
        proc.stdout.close()


def test_security_and_mime():
    def headers_ok(headers, label):
        check(headers.get("x-content-type-options") == "nosniff", f"{label}: nosniff 없음")
        check(headers.get("cache-control") == "no-store", f"{label}: no-store 없음")
        check(headers.get("content-security-policy") == CSP, f"{label}: CSP가 다름")
        check(not any(k.startswith("access-control-") for k in headers), f"{label}: CORS 헤더가 있음")

    with running_server() as (server, client):
        for path, mime in (("/", "text/html"), ("/app.css", "text/css"), ("/app.js", "text/javascript")):
            status, headers, body = client.raw("GET", path, headers={"X-BRIR-Token": None})
            check(status == 200 and body, f"{path}: {status}")
            check(headers.get("content-type") == f"{mime}; charset=utf-8", f"{path}: {headers.get('content-type')}")
            headers_ok(headers, path)

        for path in ("/nope", "/../README.md", "/%2e%2e/README.md", "/gui/server.py", "/web/app.js"):
            status, headers, body = client.raw("GET", path)
            check(status in (403, 404), f"{path}: {status}")
            check(b"BRIR Modifier\n" not in body and b"def create_server" not in body, f"{path}: 파일 내용 노출")
            headers_ok(headers, path)

        status, headers, _ = client.raw("GET", "/api/bootstrap")
        check(status == 200, f"정상 요청 거부: {status}")
        headers_ok(headers, "/api/bootstrap")
        origin = f"http://127.0.0.1:{server.server_port}"
        check(client.raw("GET", "/api/bootstrap", headers={"Origin": origin})[0] == 200, "정상 Origin 거부")
        bad = {
            "토큰 누락": {"X-BRIR-Token": None},
            "토큰 오류": {"X-BRIR-Token": "wrong"},
            "Host 오류": {"Host": f"localhost:{server.server_port}"},
            "Origin 오류": {"Origin": "http://example.invalid"},
        }
        for label, override in bad.items():
            for method, path, body in (("GET", "/api/bootstrap", None), ("GET", "/api/state", None),
                                       ("POST", "/api/preview", b"{}")):
                status, headers, _ = client.raw(method, path, body, override)
                check(status == 403, f"{label} {method} {path}: {status}")
                headers_ok(headers, label)

        big = json.dumps({"config": {}, "pad": "x" * (70 * 1024)}).encode("utf-8")
        status = client.raw("POST", "/api/preview", big)[0]
        check(status in (400, 413), f"64KB 초과 본문: {status}")
        status = client.raw("POST", "/api/preview", b"{}", {"Content-Type": "text/plain"})[0]
        check(status == 400, f"비-JSON Content-Type: {status}")

    _check_entry_point()


def test_config_defaults_and_preservation():
    default = dataclasses.asdict(core.ShapeConfig())
    with running_server() as (_, client):
        boot = client.get("/api/bootstrap")
        check(boot["defaults"] == default, f"bootstrap 기본값이 다름: {boot['defaults']}")
        check(client.post("/api/preview", {"config": boot["defaults"]})["is_default_profile"] is True,
              "기본 설정이 기본 프로필이 아님")
        recommended = boot.get("recommended_workers")
        check(isinstance(recommended, int) and 1 <= recommended <= 8, f"recommended_workers가 다름: {recommended!r}")
        # GUI 화면의 초기 설정: workers만 권장값이며 소리 프로필은 그대로 기본이다
        reply = client.post("/api/preview", {"config": dict(boot["defaults"], workers=recommended)})
        check(reply["is_default_profile"] is True, "권장 workers를 넣은 기본 설정이 기본 프로필이 아님")
        check(reply["normalized_config"] == dict(default, workers=recommended), "workers가 보존되지 않음")

        steps = {"early_db": (0.1, 1), "late_db": (0.1, 1), "low_rel_db": (0.1, 1), "plateau_ms": (1, 0),
                 "decay_t": (0.01, 2)}
        moved, restored = dict(default), dict(default)
        for key, (step, digits) in steps.items():
            value = default[key]
            for _ in range(3):
                value += step
            moved[key] = round(value, digits)
            for _ in range(3):
                value -= step
            restored[key] = round(value, digits)
        check(client.post("/api/preview", {"config": moved})["is_default_profile"] is False,
              "바꾼 설정이 기본 프로필로 판정됨")
        reply = client.post("/api/preview", {"config": restored})
        check(reply["is_default_profile"] is True, f"복원 후 기본 프로필이 아님: {restored}")
        check(reply["normalized_config"] == default, f"복원 후 설정이 다름: {reply['normalized_config']}")

        hidden = {"base_seed": 123, "seed_pool": 7, "early_ap_seed_pool": 5, "early_control_count": 33,
                  "workers": 3}
        got = client.post("/api/preview", {"config": hidden})["normalized_config"]
        check(got == dict(default, **hidden), f"숨은 필드가 보존되지 않음: {got}")

        reply = client.post("/api/preview", {"config": {"low_ild": True}})
        check(reply["normalized_config"]["low_ild"] is True and reply["is_default_profile"] is False,
              f"low_ild 켬 미리보기: {reply['normalized_config']}")
        for bad in ("yes", 1):
            error = client.post("/api/preview", {"config": {"low_ild": bad}}, expect=422)
            check(error["code"] == "invalid_config", f"low_ild={bad!r}: {error}")

        for key in ("side_comp", "front_comp"):
            for good in (0.05, 1.0):
                reply = client.post("/api/preview", {"config": {key: good}})
                check(reply["normalized_config"][key] == good and reply["is_default_profile"] is False,
                      f"{key}={good} 미리보기: {reply['normalized_config']}")
            for bad in (-0.05, 1.05, "yes"):
                error = client.post("/api/preview", {"config": {key: bad}}, expect=422)
                check(error["code"] == "invalid_config", f"{key}={bad!r}: {error}")


ROOM_KEYS = ("width_m", "depth_m", "height_m", "volume_m3", "distance_m", "dc_m", "r_over_dc", "dc_label", "drr_db",
             "t30_eff_s", "alpha_bar", "ceiling_itdg_ms", "decay_by_hz", "q_assumed", "aspect_ratio")


def check_room_metrics(room):
    check(set(ROOM_KEYS) <= set(room), f"room_metrics 키가 빠짐: {set(ROOM_KEYS) - set(room)}")
    numbers = [room[k] for k in ROOM_KEYS if k not in ("dc_label", "aspect_ratio", "decay_by_hz")]
    numbers += [room["decay_by_hz"][f] for f in ("1000", "4000", "8000", "16000")]
    check(all(isinstance(v, (int, float)) and np.isfinite(v) for v in numbers), f"room_metrics 값: {room}")


def test_preview_matches_core():
    def expected(power):
        return 10 * np.log10(np.maximum(power / 1000.0, 1e-12))

    def sample(power, index):
        out = np.zeros(len(index))
        out[index < len(power)] = power[index[index < len(power)]]
        return out

    def indices(t_ms):
        return np.rint(np.asarray(t_ms) * core.FS / 1000).astype(int)

    other = {"early_db": -4.0, "late_db": -8.0, "low_rel_db": -9.0, "plateau_ms": 160, "decay_t": 0.9}
    base = core.ShapeConfig()
    base_trans = core.solve_transition(base.early_db, base.late_db, base)
    with running_server() as (_, client):
        timings = []
        for values in ({}, {}, other):
            started = time.perf_counter()
            reply = client.post("/api/preview", {"config": values})
            timings.append((time.perf_counter() - started) * 1000)

            cfg = core.ShapeConfig(**values)
            trans = core.solve_transition(cfg.early_db, cfg.late_db, cfg)
            t, low_t = indices(reply["t_ms"]), indices(reply["low_t_ms"])
            check(len(t) == 467 and t[0] == 0 and t[400] == core.ms(1000) and t[-1] == core.ms(2650),
                  f"가로축이 다름: {len(t)}")
            check(np.all(np.diff(t) > 0), "가로축이 증가하지 않음")
            check(len(low_t) == 447 and low_t[0] == core.ms(cfg.early_end_ms) and low_t[380] == core.ms(1000)
                  and low_t[-1] == core.ms(2650) and np.all(np.diff(low_t) > 0), "저역 가로축이 다름")
            beyond = t >= len(trans["P_target"])
            check(beyond.any() and np.allclose(np.asarray(reply["current_db"])[beyond], -120.0)
                  and np.allclose(np.asarray(reply["hf_8k_db"])[beyond], -120.0),
                  "STANDARD 길이 뒤가 바닥값이 아님")
            pairs = (("current_db", expected(sample(trans["P_target"], t))),
                     ("default_db", expected(sample(base_trans["P_target"], t))),
                     ("low_db", expected(sample(trans["P_late"], low_t) * core.lin(cfg.low_rel_db))))
            for key, want in pairs:
                got = np.asarray(reply[key])
                check(got.shape == want.shape, f"{key} 길이가 다름")
                error = float(np.abs(got - want).max())
                check(error < 1e-4, f"{key} 최대 오차 {error} dB ({values})")
            check_room_metrics(reply["room_metrics"])
            hf = np.asarray(reply["hf_8k_db"], dtype=float)
            check(hf.shape == t.shape and np.isfinite(hf).all(), "hf_8k_db 길이 또는 값이 다름")
        reply = client.post("/api/preview", {"config": {"freq_decay": 0.0}})
        check(reply["hf_8k_db"] is None, "freq_decay=0인데 hf_8k_db가 있음")
        check_room_metrics(reply["room_metrics"])
    print(f"    미리보기 왕복: 첫 요청 {timings[0]:.1f} ms, 기본값 캐시 후 {timings[1]:.1f} ms, "
          f"다른 설정 {timings[2]:.1f} ms")


def test_exit_codes_and_corrupt_report():
    cases = (("exit1", "failed"), ("target_miss", "done"), ("usage_error", "failed"), ("wav_only", "failed"),
             ("bad_report", "failed"))
    with tempfile.TemporaryDirectory() as tmp, fake_cli(tmp), running_server() as (_, client):
        for mode, expected in cases:
            src = os.path.join(tmp, f"{mode}.wav")
            out = os.path.join(tmp, f"{mode}_out.wav")
            write_text(src, mode)
            client.post("/api/run", run_body(src, out, inspect(client, src, {}), {}))
            state = wait_run(client, 60)
            check(state["status"] == expected, f"{mode}: {state['status']} {state['error']}")
            if expected == "done":
                result = state["result"]
                check(result["exit_code"] == 2 and result["verdict"] == "target_miss", f"{mode}: {result}")
                check(result["failed"]["target"] == ["seg_20_50"] and result["gain_db"] == -1.25, f"{mode}: 요약")
                check(sorted(leftovers(out)) == sorted([".wav", ".report.json", ".channels.txt"]),
                      f"{mode}: 결과 파일 {leftovers(out)}")
                check(state["output_path"] == out, f"{mode}: output_path {state['output_path']}")
            else:
                check(state["error"] and state["result"] is None, f"{mode}: 오류 정보")
                check(not leftovers(out), f"{mode}: 실패했는데 파일이 남음 {leftovers(out)}")
                check(state["output_path"] is None, f"{mode}: 실패인데 output_path가 있음")


def test_exclusive_copy_no_overwrite():
    keep = b"existing file"
    with tempfile.TemporaryDirectory() as tmp, fake_cli(tmp), running_server() as (server, client):
        src = os.path.join(tmp, "in.wav")
        write_text(src, "target_miss")
        for number, victim in enumerate(EXTRAS):
            out = os.path.join(tmp, f"out{number}.wav")
            inspect_id = inspect(client, src, {})
            seen = {}
            original = gui_jobs.copy_exclusive

            def colliding(pairs, target=out + victim, copy=original, seen=seen):
                seen["status"] = server.jobs.snapshot(0)["status"]
                try:
                    server.jobs.cancel()
                    seen["cancel"] = "accepted"
                except gui_jobs.ConflictError:
                    seen["cancel"] = "rejected"
                with open(target, "xb") as fh:
                    fh.write(keep)
                copy(pairs)

            with patched(gui_jobs, "copy_exclusive", colliding):
                client.post("/api/run", run_body(src, out, inspect_id, {}))
                state = wait_run(client, 60)
            label = victim or ".wav"
            check(seen == {"status": "committing", "cancel": "rejected"}, f"{label}: {seen}")
            check(state["status"] == "failed", f"{label}: {state['status']} {state['error']}")
            check(read_bytes(out + victim) == keep, f"{label}: 기존 파일이 바뀜")
            check(leftovers(out) == [label], f"{label}: 롤백되지 않음 {leftovers(out)}")


def test_cancel_workers2_cleanup():
    with tempfile.TemporaryDirectory() as tmp, fake_cli(tmp):
        systmp, src, out = (os.path.join(tmp, n) for n in ("systmp", "in.wav", "out.wav"))
        os.mkdir(systmp)
        write_text(src, "hang")
        config = dict(QUICK, workers=2)
        with redirected_temp(systmp), running_server() as (server, client):
            inspect_id = inspect(client, src, config)
            client.post("/api/run", run_body(src, out, inspect_id, config))
            proc = wait_for(lambda: server.jobs._proc, 30, "자식 시작")

            def child_ready():
                state = client.get("/api/state")
                check(state["status"] == "running", f"취소 전에 끝남: {state['status']} {state['error']}")
                found = re.search(r"child_pid=(\d+)", "\n".join(state["logs"]))
                if not found:
                    return None
                table = process_table()
                children = descendants(table, proc.pid)
                if int(found.group(1)) not in children:
                    return None
                return {p: table[p][1] for p in children | {proc.pid} if p in table}

            tracked = wait_for(child_ready, 60, "하위 프로세스", 0.3)
            client.post("/api/cancel", {})
            state = wait_run(client, 60)
            check(state["status"] == "cancelled", f"{state['status']} {state['error']}")
            check(state["output_path"] is None and state["result"] is None, "취소인데 결과가 있음")

            def survivors():
                table = process_table()
                return sorted(
                    p for p, (_, cmd) in table.items()
                    if tracked.get(p) == cmd or ("fake_cli.py" in cmd and tmp in cmd))

            deadline = time.monotonic() + 30
            while (alive := survivors()) and time.monotonic() < deadline:
                time.sleep(0.5)
            check(not alive, f"남은 프로세스: {alive}")
            check(not leftovers(out), f"취소 후 파일이 남음: {leftovers(out)}")
            check(sorted(os.listdir(tmp)) == ["fake_cli.py", "in.wav", "systmp"], f"출력 폴더: {os.listdir(tmp)}")
            stale = [n for n in os.listdir(systmp) if n.startswith("brir-gui-")]
            check(not stale, f"임시 폴더가 남음: {stale}")


def test_gui_cli_sha256_match():
    with tempfile.TemporaryDirectory() as tmp:
        src, config_path, cli_out, gui_out = (
            os.path.join(tmp, n) for n in ("in.wav", "config.json", "cli.wav", "gui.wav"))
        write_wav(src, make_brir(LAYOUT_51, rev_db=-3.0))
        write_text(config_path, json.dumps(QUICK))
        done = subprocess.run(
            [sys.executable, "-B", str(gui_jobs.CLI), src, cli_out, "--layout", "5.1-12ch", "--config", config_path],
            stdin=subprocess.DEVNULL, capture_output=True, env=gui_jobs.child_env(), timeout=900)
        check(done.returncode in (0, 2), f"CLI 실패 {done.returncode}: {done.stderr.decode('utf-8', 'replace')}")

        with running_server() as (_, client):
            preview = client.post("/api/preview", {"config": QUICK})
            check(preview["is_default_profile"] is True, "기본 설정 미리보기가 기본 프로필이 아님")
            check_room_metrics(preview["room_metrics"])
            old_id = inspect(client, src, QUICK, "5.1-12ch")
            current_id = inspect(client, src, QUICK, "5.1-12ch")
            body = run_body(src, gui_out, current_id, QUICK, "5.1-12ch")
            stale = {
                "없는 id": dict(body, inspect_id="0" * 16),
                "이전 id": dict(body, inspect_id=old_id),
                "early_db 불일치": dict(body, config=dict(QUICK, early_db=-4.0)),
                "layout 불일치": dict(body, layout="auto"),
            }
            for label, payload in stale.items():
                reply = client.post("/api/run", payload, expect=409)
                check(reply["code"] == "stale_inspect", f"{label}: {reply}")
            check(client.get("/api/state")["status"] == "idle" and not leftovers(gui_out), "거부했는데 실행됨")

            client.post("/api/run", body)
            state = wait_run(client, 900)
        check(state["status"] == "done", f"{state['status']} {state['error']}")
        check(state["result"]["exit_code"] == done.returncode,
              f"종료 코드 GUI {state['result']['exit_code']} / CLI {done.returncode}")

        with open(gui_out + ".report.json", encoding="utf-8") as fh:
            room = json.load(fh)["room_metrics"]
        check_room_metrics(room)
        check(all(room[k] == preview["room_metrics"][k] for k in ("volume_m3", "dc_m", "width_m", "height_m")),
              "리포트와 미리보기의 등가 공간이 다름")

        cli, gui = read_bytes(cli_out), read_bytes(gui_out)
        sha = lambda data: hashlib.sha256(data).hexdigest()
        print(f"    원본 SHA-256 CLI {sha(cli)}\n    원본 SHA-256 GUI {sha(gui)}")
        if cli != gui:
            print("    원본 해시가 다름. PEAK 청크의 생성 시각을 제외하고 비교합니다")
        check(sha(without_peak_time(cli)) == sha(without_peak_time(gui)), "CLI와 GUI의 출력 WAV가 다름")
        check(state["result"]["report"]["output_sha256"] == sha(gui), "리포트 해시와 저장된 파일이 다름")
        check(read_bytes(cli_out + ".channels.txt") == read_bytes(gui_out + ".channels.txt"), "사이드카가 다름")


def test_layout_candidates_and_renamed_30ch():
    with tempfile.TemporaryDirectory() as tmp, running_server() as (_, client):
        # hrir-30ch 합성은 LFE가 무음이고 BL/SL에는 신호가 있다
        cases = (("renamed_30.wav", "hrir-30ch", 30, {"hrir-30ch"}),
                 ("renamed_24.wav", "7.1.4-24ch", 24, {"7.1.4-24ch", "hrir-24ch", "hesuvi-24ch"}))
        for filename, preset, n, wanted in cases:
            path = os.path.join(tmp, filename)
            write_wav(path, make_brir(layouts.BUILTIN_LAYOUTS[preset]))
            _, record = diagnose(client, path, {})
            check(record["status"] == "failed", f"{filename}: {record['status']}")
            check(str(n) in record["error"], f"{filename}: {record['error']}")
            check(wanted <= set(record["layout_candidates"]), f"{filename}: 후보 {record['layout_candidates']}")

        path = os.path.join(tmp, "hesuvi.wav")
        write_wav(path, make_brir(layouts.BUILTIN_LAYOUTS["hesuvi-16ch"]))
        _, record = diagnose(client, path, {})
        check(record["status"] == "done", f"hesuvi.wav: {record['error']}")
        result = record["result"]
        check(result["layout"]["name"] == "hesuvi-16ch", f"hesuvi.wav: {result['layout']['name']}")
        check(any("hesuvi.wav" in note for note in result["notes"]), f"파일명 안내가 없음: {result['notes']}")


def test_default_shape():
    wanted = {"early_db": -4.5, "late_db": -5.5, "low_rel_db": -12.0, "plateau_ms": 100.0, "decay_t": 1.0,
              "freq_decay": 1.0, "itdg_ms": 22.0, "early_end_ms": 60.0, "buildup_end_ms": 50.0,
              "air_start_hz": 4000.0, "air_max_db": -3.0, "early_peak_rel_db": -8.0, "low_ild": False,
              "side_comp": 0.0, "front_comp": 0.0}
    with running_server() as (_, client):
        boot = client.get("/api/bootstrap")
        check(boot["shape_keys"] == list(core.SHAPE_KEYS), f"shape_keys: {boot['shape_keys']}")
        check("profiles" not in boot, "프로필이 남아 있음")
        check(set(wanted) == set(core.SHAPE_KEYS), "음향 필드 목록이 다름")
        got = {k: boot["defaults"][k] for k in wanted}
        check(got == wanted, f"기본값이 다름: {got}")

        reply = client.post("/api/preview", {"config": boot["defaults"]})
        check(reply["is_default_profile"] is True and reply["low_t_ms"][0] == 60.0, "기본값 미리보기가 다름")
        text = acoustics.format_room_summary(reply["room_metrics"])
        check(text == {"room_size": "약 19 × 19 × 8 m", "distance": "약 3.8 m", "reverb_time": "T30 1.00 s"},
              f"공간 요약: {text}")

        old = {"early_db": -4.0, "late_db": -8.0, "low_rel_db": -9.0, "plateau_ms": 160, "decay_t": 0.9}
        got = client.post("/api/preview", {"config": old})["normalized_config"]
        check(got == dict(dataclasses.asdict(core.ShapeConfig()), **old), f"구버전 설정 보완이 다름: {got}")


def test_room_designer():
    default = dataclasses.asdict(core.ShapeConfig())
    with running_server() as (_, client):
        boot = client.get("/api/bootstrap")
        check(boot["room_keys"] == list(core.ROOM_KEYS), f"room_keys: {boot['room_keys']}")
        check(boot["room_ranges"] == {k: list(v) for k, v in acoustics.ROOM_RANGES.items()},
              f"room_ranges: {boot['room_ranges']}")
        start = {"width_m": 19.0, "depth_m": 19.0, "height_m": 7.6, "distance_m": 3.8, "reverb_s": 1.0}
        check(boot["default_room"] == start, f"default_room: {boot['default_room']}")

        def design(changes=None, config=default, expect=200):
            return client.post("/api/design-room", {"room": dict(start, **(changes or {})), "config": config},
                               expect=expect)

        def consistent(reply):
            check(set(reply) == {"config", "preview", "achieved_distance_m", "saturated", "notes"},
                  f"응답 키: {set(reply)}")
            check(reply["config"] == reply["preview"]["normalized_config"], "config와 preview가 다름")
            check(len(reply["preview"]["t_ms"]) == 467, "preview 축이 다름")

        reply = design(config=dict(default, workers=2, low_rel_db=-9.0))
        consistent(reply)
        config = reply["config"]
        check([config[k] for k in core.ROOM_KEYS] == [19.0, 19.0, 7.6], f"공간 치수: {config}")
        check(config["workers"] == 2 and config["low_rel_db"] == -9.0, "설계 대상이 아닌 값이 바뀜")
        check(not reply["saturated"] and abs(reply["achieved_distance_m"] - 3.8) < 0.15,
              f"기본 공간: {reply['achieved_distance_m']}")
        check(reply["preview"]["is_default_profile"] is False, "명시 공간이 기본 프로필로 판정됨")

        reply = design(config=dict(default, low_ild=True))
        consistent(reply)
        check(reply["config"]["low_ild"] is True, f"low_ild가 보존되지 않음: {reply['config']}")

        # 초기 반사가 상한에 걸리면 남은 에너지를 후기에 실어 거리를 유지한다
        reply = design({"width_m": 12, "depth_m": 12, "height_m": 4, "distance_m": 8, "reverb_s": 0.5})
        consistent(reply)
        check(reply["config"]["early_db"] == core.CONFIG_RANGES["early_db"][1] and not reply["saturated"]
              and abs(reply["achieved_distance_m"] - 8) < 0.15, f"에너지 재분배: {reply['achieved_distance_m']}")

        reply = design({"width_m": 10, "depth_m": 10, "height_m": 3, "distance_m": 12, "reverb_s": 0.25})
        consistent(reply)
        check(reply["saturated"] is True and reply["achieved_distance_m"] < 11 and reply["notes"],
              f"포화: {reply['saturated']} {reply['achieved_distance_m']} {reply['notes']}")

        for label, changes in (("대각선 초과", {"width_m": 5, "depth_m": 5, "distance_m": 15}),
                               ("범위 밖", {"reverb_s": 3.0}), ("문자열", {"width_m": "19"}),
                               ("누락", {"height_m": None})):
            error = design(changes, expect=422)
            check(error["code"] == "invalid_room" and error["field"] == "room", f"{label}: {error}")
        error = client.post("/api/design-room", {"room": [], "config": default}, expect=400)
        check(error["field"] == "room", f"room 타입: {error}")

        reply = design({"reverb_s": 2.2})
        consistent(reply)
        preview = reply["preview"]
        check(preview["t_ms"][-1] >= 2500 and preview["room_metrics"]["ir_duration_s"] > 2.5,
              f"LONG 길이: {preview['room_metrics']['ir_duration_s']}")
        check(preview["current_db"][preview["t_ms"].index(2500.0)] > -119, "LONG 곡선이 2.5 s에서 바닥값")

        explicit = dict(default, room_width_m=19.0, room_depth_m=19.0, room_height_m=7.6)
        check(client.post("/api/preview", {"config": explicit})["is_default_profile"] is False,
              "ROOM_KEYS만 바꾼 설정이 기본 프로필로 판정됨")


def test_inspect_key_window():
    base = gui_jobs.make_inspect_key("in.wav", "auto", "auto", core.ShapeConfig())
    for change in ({"itdg_ms": 21.0}, {"early_end_ms": 62.0}, {"buildup_end_ms": 35.0}):
        key = gui_jobs.make_inspect_key("in.wav", "auto", "auto", core.ShapeConfig(**change))
        check(key != base, f"{change}: 진단 키가 그대로")
    check(gui_jobs.make_inspect_key("in.wav", "auto", "auto", core.ShapeConfig(low_ild=True)) == base,
          "low_ild가 진단 키를 바꿈")
    with tempfile.TemporaryDirectory() as tmp, fake_cli(tmp), running_server() as (_, client):
        src, out = os.path.join(tmp, "in.wav"), os.path.join(tmp, "out.wav")
        write_text(src, "target_miss")
        inspect_id = inspect(client, src, {})
        reply = client.post("/api/run", run_body(src, out, inspect_id, {"itdg_ms": 21.0}), expect=409)
        check(reply["code"] == "stale_inspect" and not leftovers(out), f"창 변경 후 실행됨: {reply}")


def test_update_check():
    def release(tag, **extra):
        return dict(extra, tag_name=tag)

    def checked(current, items):
        return UpdateChecker(current, lambda: items).check()

    check(parse_version(__version__), f"현재 버전을 해석할 수 없음: {__version__}")
    ordered = ["0.1.0-beta.2", "0.1.0-beta.10", "0.1.0-rc.1", "0.1.0", "0.1.1"]
    keys = [parse_version(v).key for v in ordered]
    check(all(a < b for a, b in zip(keys, keys[1:])), f"SemVer 순서가 다름: {keys}")
    check(parse_version("v0.1.0+build1") == parse_version("0.1.0"), "v 접두사나 빌드 메타데이터 처리가 다름")
    for bad in ("v0.1.0-beta.\uff12", "\uff10.1.0", None, 123, "", "0.1", "v0.1.0 beta", "release-1.0.0"):
        check(parse_version(bad) is None, f"잘못된 버전을 받아들임: {bad!r}")

    got = checked("0.1.0", [release("v0.1.2"), release("v0.3.0"), release("v9.0.0", draft=True),
                            {"tag_name": None}, "x", release("v0.2.0")])
    check((got["status"], got["latest_version"]) == ("available", "0.3.0"), f"최댓값 선택이 다름: {got}")

    mixed = [release("v0.2.0-beta.1", prerelease=True), release("v0.1.1")]
    got = checked("0.1.0", mixed)
    check((got["status"], got["latest_version"]) == ("available", "0.1.1"), f"정식 버전: {got}")
    got = checked("0.1.0-beta.2", mixed)
    check((got["status"], got["latest_version"]) == ("available", "0.2.0-beta.1"), f"베타 버전: {got}")
    got = checked("0.1.0-beta.2", [release("v0.1.0")])
    check((got["status"], got["latest_version"]) == ("available", "0.1.0"), f"베타에서 정식 감지: {got}")
    got = checked("0.1.0", [])
    check((got["status"], got["latest_version"], got["release_url"]) == ("up_to_date", None, RELEASES_URL),
          f"빈 목록: {got}")

    for url in ("https://evil.example/phish", "https://github.com/Tenuto0/BRIR-Modifier/../../evil"):
        got = checked("0.1.0", [release("v0.2.0", html_url=url)])
        check(got["release_url"] == f"{RELEASES_URL}/tag/v0.2.0", f"html_url을 사용함: {got['release_url']}")

    def raising(exc):
        def fetcher():
            raise exc
        return fetcher

    for fetcher in (raising(http.client.IncompleteRead(b"")), raising(OSError("offline")),
                    lambda: {"message": "rate limit"}):
        got = UpdateChecker("0.1.0", fetcher).check()
        check(got["status"] == "error" and got["error"] and got["release_url"] == RELEASES_URL, f"오류 응답: {got}")

    calls, entered, proceed, results = [], threading.Event(), threading.Event(), []

    def slow():
        calls.append(1)
        entered.set()
        proceed.wait(10)
        return [release("v0.2.0")]

    checker = UpdateChecker("0.1.0", slow)
    threads = [threading.Thread(target=lambda f=force: results.append(checker.check(force=f)), daemon=True)
               for force in (False, True)]
    threads[0].start()
    check(entered.wait(10), "첫 조회가 시작되지 않음")
    threads[1].start()
    time.sleep(0.2)
    proceed.set()
    for thread in threads:
        thread.join(10)
    check(len(calls) == 1 and len(results) == 2 and results[0] == results[1], f"중복 조회: {len(calls)}, {results}")

    for force in (False, True):
        attempts = []

        def flaky():
            attempts.append(1)
            if len(attempts) == 1:
                raise OSError("offline")
            return []

        checker = UpdateChecker("0.1.0", flaky)
        check(checker.check()["status"] == "error", "첫 조회가 실패하지 않음")
        check(checker.check(force=force)["status"] == "up_to_date" and len(attempts) == 2,
              f"오류 직후 재시도가 막힘 (force={force})")

    with running_server() as (server, client):
        status = client.raw("POST", "/api/update", b"{}", {"X-BRIR-Token": None})[0]
        check(status == 403, f"인증 없는 요청: {status}")
        reply = client.post("/api/update", {"force": "yes"}, expect=400)
        check(reply["field"] == "force", f"force 타입 오류: {reply}")
        server.updater._fetcher = lambda: [release("v999.0.0")]
        reply = client.post("/api/update", {"force": False})
        check((reply["status"], reply["latest_version"]) == ("available", "999.0.0"), f"정상 요청: {reply}")


TESTS = [test_update_check, test_security_and_mime, test_config_defaults_and_preservation, test_preview_matches_core,
         test_default_shape, test_room_designer, test_inspect_key_window,
         test_exit_codes_and_corrupt_report, test_exclusive_copy_no_overwrite, test_cancel_workers2_cleanup,
         test_gui_cli_sha256_match, test_layout_candidates_and_renamed_30ch]


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    chosen = [t for t in TESTS if len(sys.argv) < 2 or any(a in t.__name__ for a in sys.argv[1:])]
    if not chosen:
        print("해당하는 테스트가 없습니다")
        return 1
    rows = []
    for test in chosen:
        print(f"[실행] {test.__name__}", flush=True)
        started = time.time()
        try:
            test()
            status, note = "PASS", ""
        except Exception as exc:  # 한 항목이 실패해도 나머지를 계속 실행한다
            status, note = "FAIL", f"{type(exc).__name__}: {exc}"
            traceback.print_exc()
        rows.append((test.__name__, status, time.time() - started, note))
        print(f"[{status}] {test.__name__} ({rows[-1][2]:.1f} s) {note}", flush=True)

    print("\n요약")
    for name, status, seconds, note in rows:
        print(f"  {status}  {seconds:8.1f} s  {name}  {note}")
    failed = sum(r[1] == "FAIL" for r in rows)
    print(f"{len(rows) - failed}/{len(rows)} 통과, 실패 {failed}, 총 {sum(r[2] for r in rows):.0f} s")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
