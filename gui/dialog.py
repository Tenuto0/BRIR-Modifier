"""네이티브 파일 대화상자. 서버와 분리된 프로세스에서만 실행한다.

stdout에 UTF-8 JSON 한 줄을 쓴다: {"ok": true, "path": 문자열|null} 또는 {"ok": false, "error": 문자열}
"""
import argparse
import json
import os
import sys

MODES = ("input_file", "input_dir", "output_wav", "layout_json")


def ask(mode, initial_dir, initial_file):
    if os.name == "nt":
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:  # 지원하지 않는 환경에서는 기본 배율을 쓴다
            pass
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    try:
        root.withdraw()
        root.attributes("-topmost", True)
        root.update()
        options = {"parent": root}
        if initial_dir and os.path.isdir(initial_dir):
            options["initialdir"] = initial_dir
        if mode == "input_dir":
            path = filedialog.askdirectory(title="입력 폴더 선택", mustexist=True, **options)
        elif mode == "input_file":
            path = filedialog.askopenfilename(
                title="입력 WAV 선택", filetypes=[("WAV", "*.wav"), ("모든 파일", "*.*")], **options)
        elif mode == "layout_json":
            path = filedialog.askopenfilename(
                title="레이아웃 JSON 선택", filetypes=[("JSON", "*.json"), ("모든 파일", "*.*")], **options)
        else:
            if initial_file:
                options["initialfile"] = initial_file
            path = filedialog.asksaveasfilename(
                title="출력 WAV 위치", defaultextension=".wav", filetypes=[("WAV", "*.wav")],
                confirmoverwrite=False, **options)
        return os.path.normpath(path) if path else None
    finally:
        root.destroy()


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=MODES)
    parser.add_argument("--initial-dir")
    parser.add_argument("--initial-file")
    args = parser.parse_args(argv)
    try:
        result = {"ok": True, "path": ask(args.mode, args.initial_dir, args.initial_file)}
    except Exception as exc:
        result = {"ok": False, "error": str(exc)}
    sys.stdout.buffer.write((json.dumps(result, ensure_ascii=False) + "\n").encode("utf-8", "replace"))
    sys.stdout.buffer.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
