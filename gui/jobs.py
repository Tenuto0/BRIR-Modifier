"""진단, 변환, 취소, 결과의 배타 복사."""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "skill" / "brir-modifier" / "scripts"
CLI = SCRIPTS_DIR / "modify_brir.py"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import modify_brir  # noqa: E402
from brir_modifier import layouts  # noqa: E402

EARLY_MODES = ("auto", "shift", "ceil", "synthetic")
HEAD_MODES = ("trim", "full")
STAGES = ("분석", "잔향 합성", "초기 반사", "음색 보정", "검증")
BUSY = ("running", "committing")
MAX_LOG_LINES = 5000


class ApiError(Exception):
    def __init__(self, status, code, message, field=None):
        super().__init__(message)
        self.status, self.code, self.message, self.field = status, code, message, field


class ConflictError(ApiError):
    def __init__(self, code, message, field=None):
        super().__init__(409, code, message, field)


# ---------------------------------------------------------------- 입력 검증
def clean_path(value, field):
    if not isinstance(value, str) or "\0" in value:
        raise ApiError(400, "invalid_path", "경로가 필요합니다", field)
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] == '"':
        value = value[1:-1]
    if not value:
        raise ApiError(400, "invalid_path", "경로가 필요합니다", field)
    return os.path.abspath(os.path.expanduser(value))


def choice(value, allowed, field):
    if value not in allowed:
        raise ApiError(400, "invalid_value", f"{field}는 {', '.join(allowed)} 중 하나여야 합니다", field)
    return value


def resolve_layout_arg(value):
    if value == "auto" or (isinstance(value, str) and value in layouts.BUILTIN_LAYOUTS):
        return value
    path = clean_path(value, "layout")
    if not path.lower().endswith(".json") or not os.path.isfile(path):
        raise ApiError(422, "invalid_layout", "레이아웃 JSON 파일을 찾을 수 없습니다", "layout")
    return path


def resolve_config(raw):
    """CLI와 같은 build_config() 검증을 거친다. 반환: (ShapeConfig, 전체 설정 dict)."""
    raw = {} if raw is None else raw
    if not isinstance(raw, dict):
        raise ApiError(400, "invalid_config", "설정은 JSON 객체여야 합니다", "config")
    try:
        with tempfile.TemporaryDirectory(prefix="brir-gui-") as tmp:
            path = os.path.join(tmp, "config.json")
            write_json(path, raw)
            cfg = modify_brir.build_config(path)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ApiError(422, "invalid_config", str(exc), "config") from exc
    return cfg, dataclasses.asdict(cfg)


def write_json(path, data):
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh)


def _file_stamp(path):
    """(mtime_ns, size). 없거나 읽을 수 없으면 None."""
    try:
        info = os.stat(path)
    except (OSError, ValueError):
        return None
    return [info.st_mtime_ns, info.st_size]


def _input_stamps(input_path, layout_arg):
    """입력과 진단에 쓰이는 사이드카, 레이아웃 JSON의 변경 여부를 나타내는 값."""
    extras = []
    if os.path.isdir(input_path):
        try:
            names = sorted(n for n in os.listdir(input_path) if n.lower().endswith(".wav"))
        except OSError:
            names = []
        stamps = [[n, _file_stamp(os.path.join(input_path, n))] for n in names]
        extras.append(os.path.join(input_path, "channels.txt"))
    else:
        stamps = _file_stamp(input_path)
        sidecar = layouts.find_sidecar(input_path)
        if sidecar:
            extras.append(sidecar)
    if layout_arg != "auto" and layout_arg not in layouts.BUILTIN_LAYOUTS:
        extras.append(layout_arg)
    return [stamps, [[path, _file_stamp(path)] for path in extras if os.path.isfile(path)]]


def make_inspect_key(input_path, layout_arg, early_mode, cfg):
    """진단 결과(초기반사 판정)에 영향을 주는 값과 입력 파일의 변경 시각, 크기를 담는다."""
    blob = json.dumps([os.path.normcase(input_path), layout_arg, early_mode, cfg.early_db, cfg.itdg_ms,
                       cfg.early_end_ms, cfg.buildup_end_ms, _input_stamps(input_path, layout_arg)])
    return hashlib.sha256(blob.encode("utf-8", "surrogatepass")).hexdigest()


def suggest_output(input_path):
    """입력 옆(폴더 입력은 폴더 밖)의 비어 있는 출력 경로."""
    path = Path(input_path)
    stem = path.name if path.is_dir() else path.stem
    number = 1
    while True:
        suffix = "_modified" if number == 1 else f"_modified_{number}"
        candidate = str(path.parent / f"{stem}{suffix}.wav")
        if not any(os.path.exists(candidate + extra) for extra in ("", ".report.json", ".channels.txt")):
            return candidate
        number += 1


def check_output(input_path, output_path, report_path):
    """4분 뒤에 실패하지 않도록 최종 경로를 먼저 검사한다."""
    if os.name == "nt" and any(ch in os.path.basename(output_path) for ch in '<>:"|?*'):
        raise ApiError(422, "invalid_output", "출력 파일 이름에 쓸 수 없는 문자가 있습니다", "output_path")
    try:
        modify_brir.check_paths(input_path, output_path, report_path)
        for target in (output_path, report_path, f"{output_path}.channels.txt"):
            with open(target, "xb"):
                pass
            os.remove(target)
    except ValueError as exc:
        raise ApiError(422, "invalid_output", str(exc), "output_path") from exc
    except OSError as exc:
        raise ApiError(422, "output_not_writable", f"출력 위치에 쓸 수 없습니다: {exc.strerror or exc}",
                       "output_path") from exc


# ---------------------------------------------------------------- 프로세스
def child_env():
    return dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1")


def group_kwargs():
    if os.name == "nt":
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    return {"start_new_session": True}


def kill_tree(proc):
    """자식과 그 하위 프로세스를 함께 종료한다."""
    if proc is None or proc.poll() is not None:
        return
    if os.name == "nt":
        # 부모를 먼저 terminate하면 하위 프로세스를 놓치므로 바로 트리째 종료한다
        taskkill = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "taskkill.exe")
        try:
            done = subprocess.run([taskkill, "/PID", str(proc.pid), "/T", "/F"], stdin=subprocess.DEVNULL,
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15,
                                  creationflags=subprocess.CREATE_NO_WINDOW).returncode == 0
        except (OSError, subprocess.SubprocessError):
            done = False
        if not done and proc.poll() is None:
            proc.kill()
        return
    try:
        group = os.getpgid(proc.pid)
        os.killpg(group, signal.SIGTERM)
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            proc.poll()
            os.killpg(group, 0)
            time.sleep(0.05)
        os.killpg(group, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


# ---------------------------------------------------------------- 로그와 결과 해석
def stage_of(line):
    text = line.strip()
    if text.startswith(("검증 ", "클릭/스네어")):
        return 4
    if re.match(r"(EQ\d|EQ후|천장 |재탐색 |중역 ILD|FL/FR 재렌더|최종 렌더 후)", text):
        return 3
    if text.startswith("초기 "):
        return 2
    if re.match(r"(→ )?\S+ 시드 \d+", text):
        return 1
    if text.startswith("직접음 "):
        return 0
    return None


def summarize(report):
    checks = report.get("checks", {})
    failed = {kind: [k for k, ok in checks.get(kind, {}).items() if not ok]
              for kind in ("invariant", "target", "advisory")}
    verdict = "unusable" if failed["invariant"] else "target_miss" if failed["target"] else "pass"
    return {
        "verdict": verdict, "failed": failed,
        "gain_db": report.get("recommended_gain", {}).get("raw_convolver_gain_db"),
        "synthetic_channels": [c for c, m in report.get("early_modes", {}).items() if m == "synthetic"],
        # advisories에는 미달 advisory 항목 이름도 들어 있어 failed와 겹친다
        "notes": [n for n in report.get("advisories", []) if n not in failed["advisory"]],
    }


def error_message(lines, fallback):
    for line in reversed(lines):
        if line.startswith("오류:"):
            return line[len("오류:"):].strip()
    return next((line.strip() for line in reversed(lines) if line.strip()), fallback)


def copy_exclusive(pairs):
    """기존 파일을 덮어쓰지 않고 복사한다. 실패하면 이번에 만든 파일만 지운다."""
    created = []
    try:
        for src, dst in pairs:
            with open(src, "rb") as source, open(dst, "xb") as target:
                created.append(dst)
                shutil.copyfileobj(source, target, 1 << 20)
    except BaseException:
        for path in reversed(created):
            try:
                os.remove(path)
            except OSError:
                pass
        raise


class JobManager:
    def __init__(self):
        self._lock = threading.Lock()
        self._closed = False
        self._status, self._stage, self._error, self._result = "idle", None, None, None
        self._logs, self._log_seq, self._run_id = [], 0, 0
        self._started, self._ended = None, None
        self._paths = {"output_path": None, "report_path": None, "sidecar_path": None}
        self._proc, self._cancel_requested, self._run_thread = None, False, None
        self._inspect, self._inspect_proc, self._inspect_thread = None, None, None
        self._last_output = None

    # ---------------------------------------------------------------- 진단
    def start_inspect(self, payload):
        input_path = clean_path(payload.get("input_path"), "input_path")
        layout_arg = resolve_layout_arg(payload.get("layout", "auto"))
        early_mode = choice(payload.get("early_mode", "auto"), EARLY_MODES, "early_mode")
        cfg, values = resolve_config(payload.get("config"))
        record = {"id": secrets.token_hex(8),
                  "key": make_inspect_key(input_path, layout_arg, early_mode, cfg),
                  "status": "running", "result": None, "error": None, "layout_candidates": [],
                  "input_path": input_path}
        with self._lock:
            if self._closed:
                raise ConflictError("closing", "종료 중입니다")
            previous, self._inspect_proc = self._inspect_proc, None
            self._inspect = record
        kill_tree(previous)
        with self._lock:
            if self._inspect is record and not self._closed:
                tmp = tempfile.mkdtemp(prefix="brir-gui-")
                try:
                    cfg_path = os.path.join(tmp, "config.json")
                    write_json(cfg_path, values)
                    proc = subprocess.Popen(
                        [sys.executable, "-B", str(CLI), input_path, "--inspect", "--layout", layout_arg,
                         "--early-mode", early_mode, "--config", cfg_path],
                        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                        env=child_env(), **group_kwargs())
                except OSError:
                    shutil.rmtree(tmp, ignore_errors=True)
                    record.update(status="failed", error="진단 프로세스를 시작하지 못했습니다")
                    raise
                self._inspect_proc = proc
                self._inspect_thread = threading.Thread(target=self._inspect_worker, args=(proc, tmp, record))
                self._inspect_thread.start()
        return {"inspect_id": record["id"], "inspect_key": record["key"]}

    def _inspect_worker(self, proc, tmp, record):
        try:
            out, err = proc.communicate()
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        update = {"status": "failed"}
        if proc.returncode == 0:
            try:
                update = {"status": "done", "result": json.loads(out.decode("utf-8", "replace"))}
            except ValueError:
                update["error"] = "진단 결과를 해석할 수 없습니다"
        else:
            message = error_message(err.decode("utf-8", "replace").splitlines(), "진단에 실패했습니다")
            update["error"] = message
            count = re.search(r"(\d+)트랙은 배치가 모호", message) or re.search(r"입력은 (\d+)트랙", message)
            if count:
                update["layout_candidates"] = [name for name, spec in layouts.BUILTIN_LAYOUTS.items()
                                               if spec.n_channels == int(count.group(1))]
        with self._lock:
            if self._inspect is record:
                record.update(update)
                self._inspect_proc = None

    # ---------------------------------------------------------------- 변환
    def start_run(self, payload):
        input_path = clean_path(payload.get("input_path"), "input_path")
        output_path = clean_path(payload.get("output_path"), "output_path")
        layout_arg = resolve_layout_arg(payload.get("layout", "auto"))
        early_mode = choice(payload.get("early_mode", "auto"), EARLY_MODES, "early_mode")
        head = choice(payload.get("head", "trim"), HEAD_MODES, "head")
        cfg, values = resolve_config(payload.get("config"))
        ignore = payload.get("ignore_polarity_check") is True
        key = make_inspect_key(input_path, layout_arg, early_mode, cfg)
        report_path = f"{output_path}.report.json"
        with self._lock:
            if self._closed:
                raise ConflictError("closing", "종료 중입니다")
            if self._status in BUSY:
                raise ConflictError("busy", "이미 변환 중입니다")
            record = self._inspect
            if (not record or record["id"] != payload.get("inspect_id") or record["key"] != key
                    or record["status"] != "done"):
                raise ConflictError("stale_inspect", "현재 설정과 일치하는 진단이 없습니다. 다시 진단하세요")
            if record["result"].get("track_swap_violations") and not ignore:
                raise ApiError(422, "track_swap", "좌우 트랙 배치를 확인해야 합니다", "ignore_polarity_check")
            check_output(input_path, output_path, report_path)
            self._run_id += 1
            self._status, self._stage, self._error, self._result = "running", STAGES[0], None, None
            self._logs, self._cancel_requested = [], False
            self._started, self._ended = time.monotonic(), None
            self._paths = {"output_path": output_path, "report_path": report_path, "sidecar_path": None}
            job = {"input": input_path, "output": output_path, "report": report_path, "layout": layout_arg,
                   "early_mode": early_mode, "head": head, "config": values, "ignore": ignore}
            self._run_thread = threading.Thread(target=self._run_worker, args=(job,))
            self._run_thread.start()
            return {"run_id": self._run_id}

    def _run_worker(self, job):
        outcome = None
        try:
            with tempfile.TemporaryDirectory(prefix="brir-gui-") as tmp:
                outcome = self._execute(job, tmp)
        except Exception as exc:  # 상태가 running에 남지 않게 모든 오류를 결과로 바꾼다
            if outcome is None:
                outcome = {"status": "failed", "error": str(exc)}
        with self._lock:
            if self._cancel_requested:
                outcome = {"status": "cancelled"}
            self._status = outcome["status"]
            self._error = outcome.get("error")
            self._result = outcome.get("result")
            self._ended = time.monotonic()
            self._proc = None
            if self._status == "done":
                self._paths["sidecar_path"] = outcome.get("sidecar_path")
                self._last_output = job["output"]
            else:
                self._paths = dict.fromkeys(self._paths)

    def _execute(self, job, tmp):
        cfg_path = os.path.join(tmp, "config.json")
        tmp_out = os.path.join(tmp, os.path.basename(job["output"]))  # 리포트의 output_name을 보존한다
        tmp_report = f"{tmp_out}.report.json"
        write_json(cfg_path, job["config"])
        command = [sys.executable, "-B", str(CLI), job["input"], tmp_out, "--layout", job["layout"],
                   "--early-mode", job["early_mode"], "--head", job["head"], "--config", cfg_path,
                   "--report", tmp_report]
        if job["ignore"]:
            command.append("--ignore-polarity-check")
        with self._lock:
            if self._cancel_requested:
                return {"status": "cancelled"}
            proc = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, env=child_env(), **group_kwargs())
            self._proc = proc
        try:
            for raw in proc.stdout:
                self._add_log(raw.decode("utf-8", "replace").rstrip("\r\n"))
            code = proc.wait()
        finally:
            if proc.poll() is None:
                kill_tree(proc)
                proc.wait()
            proc.stdout.close()

        report = None
        if code in (0, 2) and os.path.isfile(tmp_out):
            try:
                with open(tmp_report, encoding="utf-8") as fh:
                    report = json.load(fh)
            except (OSError, ValueError):
                report = None
            if not (isinstance(report, dict) and "checks" in report and "recommended_gain" in report):
                report = None
        with self._lock:
            if self._cancel_requested:
                return {"status": "cancelled"}
            if report is None:
                lines = [text for _, text in self._logs]
                return {"status": "failed",
                        "error": f"{error_message(lines, '변환에 실패했습니다')} (종료 코드 {code})"}
            self._status = "committing"

        pairs = [(tmp_out, job["output"])]
        sidecar = None
        if os.path.isfile(f"{tmp_out}.channels.txt"):
            sidecar = f"{job['output']}.channels.txt"
            pairs.append((f"{tmp_out}.channels.txt", sidecar))
        pairs.append((tmp_report, job["report"]))
        try:
            copy_exclusive(pairs)
        except OSError as exc:
            return {"status": "failed", "error": f"결과를 저장하지 못했습니다: {exc}"}
        return {"status": "done", "sidecar_path": sidecar,
                "result": dict(summarize(report), exit_code=code, report=report)}

    def _add_log(self, line):
        index = stage_of(line)
        with self._lock:
            self._log_seq += 1
            self._logs.append((self._log_seq, line))
            del self._logs[:-MAX_LOG_LINES]
            if index is not None and index > STAGES.index(self._stage):
                self._stage = STAGES[index]

    def cancel(self):
        with self._lock:
            if self._status != "running":
                raise ConflictError("not_cancellable", "취소할 수 있는 변환이 없습니다")
            self._cancel_requested = True
            proc = self._proc
        kill_tree(proc)
        return {"ok": True}

    # ---------------------------------------------------------------- 조회
    def busy(self):
        with self._lock:
            return self._status in BUSY

    def snapshot(self, since):
        with self._lock:
            elapsed = None
            if self._started is not None:
                elapsed = (self._ended or time.monotonic()) - self._started
            inspect = None
            if self._inspect:
                inspect = {k: v for k, v in self._inspect.items() if k != "input_path"}
                if inspect["status"] == "done":
                    inspect["default_output"] = suggest_output(self._inspect["input_path"])
            return {"status": self._status, "stage": self._stage, "run_id": self._run_id, "elapsed_s": elapsed,
                    "error": self._error, "result": self._result, **self._paths, "inspect": inspect,
                    "last_log_index": self._log_seq, "logs": [t for i, t in self._logs if i > since]}

    def reveal(self):
        """마지막 성공 출력의 상위 폴더만 연다."""
        with self._lock:
            path = self._last_output
        if not path or not os.path.isdir(os.path.dirname(path)):
            raise ConflictError("nothing_to_reveal", "열 수 있는 출력 폴더가 없습니다")
        parent = os.path.dirname(path)
        if os.name == "nt":
            if os.path.isfile(path):
                explorer = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "explorer.exe")
                subprocess.Popen(f'"{explorer}" /select,"{path}"')  # 셸을 거치지 않는다
            else:
                os.startfile(parent)
        elif sys.platform == "darwin":
            subprocess.Popen(["open", "-R", path] if os.path.isfile(path) else ["open", parent])
        else:
            subprocess.Popen(["xdg-open", parent])
        return {"ok": True}

    def shutdown(self):
        with self._lock:
            self._closed = True
            proc = None
            if self._status == "running":  # committing은 끝까지 기다린다
                self._cancel_requested = True
                proc = self._proc
            inspect_proc = self._inspect_proc
            threads = (self._run_thread, self._inspect_thread)
        kill_tree(proc)
        kill_tree(inspect_proc)
        for thread in threads:
            if thread is not None:
                thread.join(timeout=60)
