"""BRIR Modifier 로컬 웹 GUI 진입점.

사용: python -B brir_modifier_gui.py [--no-browser] [--port N]
"""
import argparse
import importlib
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import webbrowser
from pathlib import Path

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

ROOT = Path(__file__).resolve().parent
SKILL_DIR = ROOT / "skill" / "brir-modifier"
REQUIRED = ("numpy", "scipy", "soundfile")
REEXEC_ENV = "BRIR_GUI_REEXEC"


def app_version():
    init_file = SKILL_DIR / "scripts" / "brir_modifier" / "__init__.py"
    try:
        m = re.search(r'__version__\s*=\s*"([^"]+)"', init_file.read_text(encoding="utf-8"))
        if m:
            return m.group(1)
    except OSError:
        pass
    return "0.1.0-beta.1"


def missing_packages():
    missing = []
    for name in REQUIRED:
        try:
            importlib.import_module(name)
        except Exception:  # 깨진 설치는 ImportError 외의 오류를 낼 수 있다
            missing.append(name)
    return missing


def venv_python():
    for base in (ROOT, SKILL_DIR):
        for parts in (("Scripts", "python.exe"), ("bin", "python")):
            candidate = base.joinpath(".venv", *parts)
            if candidate.is_file():
                return candidate
    return None


def relaunch(python):
    env = dict(os.environ, **{REEXEC_ENV: "1"})
    proc = subprocess.Popen([str(python), "-B", str(Path(__file__).resolve()), *sys.argv[1:]], env=env)
    while True:
        try:
            return proc.wait()
        except KeyboardInterrupt:  # 자식이 같은 신호를 받아 직접 정리한다
            continue


def find_app_browser():
    if os.name == "nt":
        bases = [os.environ.get(k) for k in ("ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA")]
        for relative in (("Google", "Chrome", "Application", "chrome.exe"),
                         ("Microsoft", "Edge", "Application", "msedge.exe")):
            for base in filter(None, bases):
                candidate = os.path.join(base, *relative)
                if os.path.isfile(candidate):
                    return candidate
    for name in ("google-chrome", "chromium", "chromium-browser", "microsoft-edge", "chrome", "msedge"):
        found = shutil.which(name)
        if found:
            return found
    return None


def open_window(url):
    browser = find_app_browser()
    if browser:
        try:
            subprocess.Popen([browser, f"--app={url}"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL)
            return
        except OSError:
            pass
    webbrowser.open(url)


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        if stream is not None:
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="BRIR Modifier 로컬 웹 GUI")
    parser.add_argument("--version", action="version", version=f"BRIR Modifier v{app_version()}")
    parser.add_argument("--no-browser", action="store_true", help="브라우저를 자동으로 열지 않는다")
    parser.add_argument("--port", type=int, default=0, help="포트(기본 0: 빈 포트 자동 할당)")
    args = parser.parse_args(argv)
    if not 0 <= args.port <= 65535:
        parser.error("--port는 0~65535여야 합니다")

    missing = missing_packages()
    if missing:
        python = venv_python()
        if python is not None and not os.environ.get(REEXEC_ENV):
            return relaunch(python)
        print(f"필요한 패키지가 없습니다: {', '.join(missing)}\n"
              "다음 명령으로 직접 설치한 뒤 다시 실행하세요:\n"
              "  python -m pip install -r requirements.txt", file=sys.stderr)
        return 1

    sys.path.insert(0, str(ROOT))
    from gui.server import create_server

    try:
        server = create_server(args.port, no_browser=args.no_browser)
    except OSError as exc:
        print(f"서버를 시작할 수 없습니다(포트 {args.port}): {exc}", file=sys.stderr)
        return 1

    stop = server.stop_event
    for name in ("SIGTERM", "SIGBREAK"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), lambda *_: stop.set())
    worker = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.2}, daemon=True)
    try:
        worker.start()
        url = f"http://127.0.0.1:{server.server_port}/#{server.token}"
        print(f"URL: {url}", flush=True)
        if not args.no_browser:
            open_window(url)
        while not stop.wait(0.5):
            pass
    except KeyboardInterrupt:
        pass
    finally:
        server.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
