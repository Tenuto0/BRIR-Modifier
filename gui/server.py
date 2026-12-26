"""로컬 HTTP 서버: 보안 검사, 정적 파일, API, 설계 곡선 미리보기, 창 수명 관리."""
from __future__ import annotations

import dataclasses
import hmac
import importlib.util
import json
import os
import secrets
import socket
import socketserver
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import numpy as np

from .jobs import ApiError, ConflictError, JobManager, choice, resolve_config
from .jobs import kill_tree, modify_brir, layouts
from .update import UpdateChecker
from brir_modifier import __version__, acoustics, core  # jobs가 scripts 경로를 등록한 뒤에 가져온다

GUI_DIR = Path(__file__).resolve().parent
DIALOG = GUI_DIR / "dialog.py"
STATIC = {"/": ("index.html", "text/html; charset=utf-8"),
          "/app.css": ("app.css", "text/css; charset=utf-8"),
          "/app.js": ("app.js", "text/javascript; charset=utf-8")}
SECURITY_HEADERS = (
    ("X-Content-Type-Options", "nosniff"),
    ("Cache-Control", "no-store"),
    ("Content-Security-Policy",
     "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; frame-ancestors 'none'"),
)
MAX_BODY = 64 * 1024
CLOSE_DELAY_S = 10.0
DIALOG_TIMEOUT_S = 600
DIALOG_MODES = ("input_file", "input_dir", "output_wav", "layout_json")


class Preview:
    """설계 목표 곡선. solve_transition 호출은 전역 락으로 직렬화한다."""

    def __init__(self):
        self._lock = threading.Lock()
        self._default = None
        self._end = core.ms(1000)
        # 0~1000ms는 2.5ms 간격 401점, 1025~2650ms는 25ms 간격 66점
        self._tail = np.linspace(core.ms(1025), core.ms(2650), 66).astype(int)
        self._index = np.concatenate([np.linspace(0, self._end, 401).astype(int), self._tail])

    @staticmethod
    def _db(power):
        return 10 * np.log10(np.maximum(power / 1000.0, 1e-12))

    @staticmethod
    def _sample_power(arr, idx):
        """arr[idx]. 배열 끝(STANDARD 길이) 뒤의 점은 0이다."""
        out = np.zeros(len(idx))
        inside = idx < len(arr)
        out[inside] = arr[idx[inside]]
        return out

    def design(self, data):
        """공간 설정에서 값을 유도하고 미리보기까지 한 번에 만든다."""
        room = data.get("room")
        if not isinstance(room, dict):
            raise ApiError(400, "invalid_room", "room은 JSON 객체여야 합니다", "room")
        _, current = resolve_config(data.get("config"))
        try:
            numbers = {}
            for name in acoustics.ROOM_RANGES:
                value = room.get(name)
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise TypeError(f"{name}은(는) 숫자여야 합니다")
                numbers[name] = float(value)
            designed = acoustics.design_room(**numbers, base_values=current)
        except (ValueError, TypeError, OverflowError) as exc:
            raise ApiError(422, "invalid_room", str(exc), "room") from exc
        preview = self.build(designed["values"])
        return {"config": preview["normalized_config"], "preview": preview,
                "achieved_distance_m": designed["achieved_distance_m"],
                "saturated": designed["saturated"], "notes": designed["notes"]}

    def build(self, raw):
        cfg, values = resolve_config(raw)
        started = time.perf_counter()
        with self._lock:
            try:
                if self._default is None:
                    base = core.ShapeConfig()
                    trans = core.solve_transition(base.early_db, base.late_db, base)
                    self._default = self._db(self._sample_power(trans["P_target"], self._index)).tolist()
                trans = core.solve_transition(cfg.early_db, cfg.late_db, cfg)
            except RuntimeError as exc:
                raise ApiError(422, "solve_failed", str(exc), "config") from exc
        low_index = np.concatenate(
            [np.linspace(core.ms(cfg.early_end_ms), self._end, 381).astype(int), self._tail])
        target = self._sample_power(trans["P_target"], self._index)
        hf_8k_db = None
        if cfg.freq_decay > 0.0:
            t_s = self._index / core.FS
            decay_8k = acoustics.decay_time_at(8000, cfg.decay_t, cfg.freq_decay)
            diff = core.envelope_db_for(t_s, cfg, decay_8k) - core.envelope_db_for(t_s, cfg)
            hf_8k_db = self._db(target * 10.0 ** (diff / 10.0)).tolist()
        return {
            "room_metrics": acoustics.estimate_room(cfg, trans),
            "hf_8k_db": hf_8k_db,
            "t_ms": (self._index * 1000 / core.FS).tolist(),
            "current_db": self._db(target).tolist(),
            "default_db": self._default,
            "low_t_ms": (low_index * 1000 / core.FS).tolist(),
            "low_db": self._db(self._sample_power(trans["P_late"], low_index) * core.lin(cfg.low_rel_db)).tolist(),
            "is_default_profile": cfg.is_default_profile,
            "normalized_config": values,
            "compute_ms": (time.perf_counter() - started) * 1000,
        }


class Dialogs:
    """별도 프로세스 파일 대화상자. 한 번에 하나만 연다."""

    def __init__(self):
        self._busy = threading.Lock()
        self._proc = None

    @staticmethod
    def available():
        try:
            return all(importlib.util.find_spec(name) is not None for name in ("tkinter", "_tkinter"))
        except (ImportError, ValueError):
            return False

    def ask(self, payload):
        mode = choice(payload.get("mode"), DIALOG_MODES, "mode")
        command = [sys.executable, "-B", str(DIALOG), "--mode", mode]
        for key, option in (("initial_dir", "--initial-dir"), ("initial_file", "--initial-file")):
            value = payload.get(key)
            if value:
                if not isinstance(value, str) or "\0" in value:
                    raise ApiError(400, "invalid_value", f"{key}가 올바르지 않습니다", key)
                command.append(f"{option}={value}")
        if not self._busy.acquire(blocking=False):
            raise ConflictError("dialog_open", "이미 파일 선택 창이 열려 있습니다")
        try:
            flags = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {"start_new_session": True}
            proc = self._proc = subprocess.Popen(
                command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                env=dict(os.environ, PYTHONIOENCODING="utf-8"), **flags)
            try:
                out, _ = proc.communicate(timeout=DIALOG_TIMEOUT_S)
            except subprocess.TimeoutExpired:
                kill_tree(proc)
                proc.communicate()
                raise ApiError(500, "dialog_timeout", "파일 선택 창의 응답 시간이 지났습니다")
            try:
                result = json.loads(out.decode("utf-8"))
            except ValueError:
                raise ApiError(500, "dialog_failed", "파일 선택 창을 열 수 없습니다. 경로를 직접 입력하세요")
            if not result.get("ok"):
                raise ApiError(500, "dialog_failed", f"파일 선택 창을 열 수 없습니다: {result.get('error')}")
            return {"path": result.get("path")}
        finally:
            self._proc = None
            self._busy.release()

    def shutdown(self):
        kill_tree(self._proc)


class Lifecycle:
    """열린 창이 모두 닫히면 잠시 뒤 종료한다. --no-browser에서는 자동 종료하지 않는다."""

    def __init__(self, enabled, jobs, stop_event):
        self._enabled, self._jobs, self._stop = enabled, jobs, stop_event
        self._lock = threading.Lock()
        self._windows = set()
        self._timer = None

    def hello(self, window_id):
        with self._lock:
            self._windows.add(window_id)
            self._cancel_timer()

    def bye(self, window_id):
        with self._lock:
            if window_id not in self._windows:
                return
            self._windows.discard(window_id)
            if self._enabled and not self._windows:
                self._schedule(CLOSE_DELAY_S)

    def _schedule(self, delay):
        self._cancel_timer()
        self._timer = threading.Timer(delay, self._expire)
        self._timer.daemon = True
        self._timer.start()

    def _cancel_timer(self):
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None

    def _expire(self):
        with self._lock:
            if self._windows:
                return
            if self._jobs.busy():  # 변환이 끝날 때까지 기다린다
                self._schedule(1.0)
                return
            self._stop.set()

    def shutdown(self):
        with self._lock:
            self._cancel_timer()


def default_room():
    """공간 패널의 초기값. 기본 설정의 등가 공간이며 설정에는 적용하지 않는다."""
    cfg = core.ShapeConfig()
    room = acoustics.estimate_room(cfg)
    values = {key: round(room[key], 1) for key in ("width_m", "depth_m", "height_m", "distance_m")}
    return dict(values, reverb_s=round(cfg.decay_t, 2))


def bootstrap(no_browser):
    return {
        "version": __version__,
        "defaults": dataclasses.asdict(core.ShapeConfig()),
        "ranges": core.CONFIG_RANGES,
        "shape_keys": list(core.SHAPE_KEYS),
        "room_keys": list(core.ROOM_KEYS),
        "room_ranges": acoustics.ROOM_RANGES,
        "default_room": default_room(),
        "preset_seed_pool": modify_brir.PRESET_SEED_POOL,
        "layouts": [{"name": name, "n_channels": spec.n_channels, "speakers": [s.name for s in spec.speakers]}
                    for name, spec in layouts.BUILTIN_LAYOUTS.items()],
        "cpu_count": os.cpu_count() or 1,
        "recommended_workers": core.recommended_workers(),
        "dialog_available": Dialogs.available(),
        "app_mode": {"no_browser": no_browser},
    }


class BrirServer(ThreadingHTTPServer):
    allow_reuse_address = False
    daemon_threads = True

    def __init__(self, port, token, no_browser):
        super().__init__(("127.0.0.1", port), Handler)
        self.token = token
        self.no_browser = no_browser
        self.stop_event = threading.Event()
        self.jobs = JobManager()
        self.preview = Preview()
        self.dialogs = Dialogs()
        self.updater = UpdateChecker(__version__)
        self.lifecycle = Lifecycle(not no_browser, self.jobs, self.stop_event)

    def server_bind(self):
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        # HTTPServer.server_bind의 느릴 수 있는 getfqdn 호출을 건너뛴다
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = "127.0.0.1", self.server_address[1]

    def close(self):
        self.stop_event.set()
        self.lifecycle.shutdown()
        self.dialogs.shutdown()
        self.jobs.shutdown()
        self.shutdown()
        self.server_close()


class Handler(BaseHTTPRequestHandler):
    server_version = "BRIRModifier"
    sys_version = ""
    timeout = 30

    def address_string(self):
        return self.client_address[0]

    def log_message(self, format, *args):
        pass

    def _send(self, status, body, content_type):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        for name, value in SECURITY_HEADERS:
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status, data):
        body = json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf-8", "replace")
        self._send(status, body, "application/json; charset=utf-8")

    def _error(self, status, code, message, field=None):
        self._json(status, {"code": code, "message": message, "field": field})

    def _authorize(self):
        host = f"127.0.0.1:{self.server.server_port}"
        if self.headers.get("Host") != host:
            raise ApiError(403, "bad_host", "허용되지 않은 Host입니다")
        origin = self.headers.get("Origin")
        if origin is not None and origin != f"http://{host}":
            raise ApiError(403, "bad_origin", "허용되지 않은 Origin입니다")
        token = self.headers.get("X-BRIR-Token", "")
        if not hmac.compare_digest(token.encode("utf-8", "replace"), self.server.token.encode("utf-8")):
            raise ApiError(403, "bad_token", "세션 토큰이 올바르지 않습니다. 프로그램이 출력한 URL로 접속하세요")

    def _drain(self):
        """응답 전에 연결이 끊기지 않게 읽지 않은 본문을 비운다(최대 1MB)."""
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            return
        if length > 0:
            self.rfile.read(min(length, 1 << 20))

    def _read_body(self):
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            raise ApiError(400, "bad_request", "Content-Length가 필요합니다")
        if length < 0:
            raise ApiError(400, "bad_request", "Content-Length가 올바르지 않습니다")
        if length > MAX_BODY:
            self._drain()
            raise ApiError(413, "too_large", "요청 본문은 64KB를 넘을 수 없습니다")
        raw = self.rfile.read(length)
        content_type = self.headers.get("Content-Type", "").split(";")[0].strip().lower()
        if content_type != "application/json":
            raise ApiError(400, "bad_content_type", "Content-Type은 application/json이어야 합니다")
        try:
            data = json.loads(raw.decode("utf-8"))
        except (ValueError, RecursionError):
            raise ApiError(400, "bad_json", "JSON을 해석할 수 없습니다")
        if not isinstance(data, dict):
            raise ApiError(400, "bad_json", "요청 본문은 JSON 객체여야 합니다")
        return data

    def _dispatch(self, handler):
        try:
            handler()
        except ApiError as exc:
            self._error(exc.status, exc.code, exc.message, exc.field)
        except (BrokenPipeError, ConnectionError, TimeoutError):
            self.close_connection = True
        except Exception as exc:
            print(f"내부 오류: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            self._error(500, "internal", f"내부 오류가 발생했습니다({type(exc).__name__})")

    def do_GET(self):
        self._dispatch(self._get)

    def do_POST(self):
        self._dispatch(self._post)

    def _get(self):
        url = urlsplit(self.path)
        if url.path in STATIC:
            name, content_type = STATIC[url.path]
            self._send(200, (GUI_DIR / "web" / name).read_bytes(), content_type)
            return
        if not url.path.startswith("/api/"):
            raise ApiError(404, "not_found", "없는 경로입니다")
        self._authorize()
        if url.path == "/api/bootstrap":
            self._json(200, bootstrap(self.server.no_browser))
        elif url.path == "/api/state":
            try:
                since = int(parse_qs(url.query).get("since", ["0"])[0])
            except ValueError:
                raise ApiError(400, "bad_request", "since는 정수여야 합니다", "since")
            self._json(200, self.server.jobs.snapshot(since))
        else:
            raise ApiError(404, "not_found", "없는 경로입니다")

    def _post(self):
        path = urlsplit(self.path).path
        try:
            if not path.startswith("/api/"):
                raise ApiError(404, "not_found", "없는 경로입니다")
            self._authorize()
        except ApiError:
            self._drain()
            raise
        data = self._read_body()
        server = self.server
        if path == "/api/preview":
            self._json(200, server.preview.build(data.get("config")))
        elif path == "/api/design-room":
            self._json(200, server.preview.design(data))
        elif path == "/api/inspect":
            self._json(200, server.jobs.start_inspect(data))
        elif path == "/api/run":
            self._json(200, server.jobs.start_run(data))
        elif path == "/api/cancel":
            self._json(200, server.jobs.cancel())
        elif path == "/api/reveal":
            self._json(200, server.jobs.reveal())
        elif path == "/api/dialog":
            self._json(200, server.dialogs.ask(data))
        elif path == "/api/update":
            force = data.get("force", False)
            if not isinstance(force, bool):
                raise ApiError(400, "invalid_value", "force는 불리언이어야 합니다", "force")
            self._json(200, server.updater.check(force=force))
        elif path in ("/api/hello", "/api/bye"):
            window_id = str(data.get("window_id", ""))[:64]
            (server.lifecycle.hello if path == "/api/hello" else server.lifecycle.bye)(window_id)
            self._json(200, {"ok": True})
        elif path == "/api/quit":
            if server.jobs.busy():
                raise ConflictError("busy", "변환 중에는 종료할 수 없습니다")
            self._json(200, {"ok": True})
            server.stop_event.set()
        else:
            raise ApiError(404, "not_found", "없는 경로입니다")


def create_server(port=0, *, no_browser=False):
    return BrirServer(port, secrets.token_urlsafe(32), no_browser)
