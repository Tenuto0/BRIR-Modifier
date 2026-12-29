"""BRIR 외부화·공간감 셰이핑 CLI.

사용: python modify_brir.py <입력 WAV|폴더> <출력 WAV> [옵션]
      python modify_brir.py <입력 WAV|폴더> --inspect
종료 코드: 0 합격, 1 오류(출력 없음), 2 출력은 썼으나 검증 미달.
"""
import argparse
import dataclasses
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from brir_modifier import __version__, acoustics, core, early_fallback, layouts, verify  # noqa: E402
from brir_modifier import io as brir_io  # noqa: E402

PRESET_SEED_POOL = {"quality": 12, "fast": 4}
INT_FIELDS = ("base_seed", "seed_pool", "early_ap_seed_pool", "early_control_count", "workers")
BOOL_FIELDS = ("low_ild",)


def load_config(path):
    """설정 JSON을 읽어 검사한 dict. path가 없으면 빈 dict."""
    if not path:
        return {}
    with open(path, encoding="utf-8-sig") as fh:
        loaded = json.load(fh)
    if not isinstance(loaded, dict):
        raise ValueError("설정 JSON은 객체여야 합니다")
    unknown = set(loaded) - {f.name for f in dataclasses.fields(core.ShapeConfig)}
    if unknown:
        raise ValueError(f"알 수 없는 설정 항목: {sorted(unknown)}")
    return loaded


def build_config(config_path=None, preset=None, *, loaded=None, **overrides):
    """ShapeConfig 기본값 -> JSON 설정 -> preset -> 명령행 값 순으로 덮어쓴다.

    loaded는 load_config()로 이미 읽은 설정이며, 주면 config_path를 다시 읽지 않는다.
    """
    values = dict(load_config(config_path) if loaded is None else loaded)
    if preset:
        values["seed_pool"] = PRESET_SEED_POOL[preset]
    values.update({k: v for k, v in overrides.items() if v is not None})
    values = {k: v if k in BOOL_FIELDS else int(v) if k in INT_FIELDS else float(v) for k, v in values.items()}
    return core.ShapeConfig(**values)


def prepare(input_path, layout_arg="auto", early_mode="auto", config=None):
    """입력 로드, 진단, 정규화, 초기반사 판정. 파일은 쓰지 않는다."""
    cfg = core.ShapeConfig() if config is None else config
    loaded = brir_io.load_input(input_path, layout_arg)
    x, fs, layout = loaded.x, loaded.fs, loaded.layout
    alternatives = layouts.alternative_layouts_for(layout.name, loaded.layout_source)
    try:
        speakers = layout.active_speakers(x)
    except ValueError as exc:
        if not alternatives or "한쪽 귀" not in str(exc):
            raise
        raise ValueError(f"{exc} (입력은 {layout.n_channels}트랙입니다. "
                         f"{', '.join(alternatives)}인지 확인하세요)") from exc
    if not speakers:
        raise ValueError("신호가 있는 방향 채널이 없습니다")
    t0s_orig = {sp.name: brir_io.speaker_t0(x, sp) for sp in speakers}
    noise_floor = brir_io.estimate_noise_floor(x, fs, speakers, t0s_orig)
    violations = layouts.check_track_swap(x, fs, layout, t0s_orig)
    lfe_info = layouts.analyze_lfe(x, layout)
    x_core, meta = brir_io.normalize_to_core(x, fs, layout, speakers, n_out=core.ir_spec(cfg).n_out)
    t0s = {sp.name: brir_io.speaker_t0(x_core, sp) for sp in speakers}
    early = early_fallback.classify_early_modes(x_core, speakers, t0s, noise_floor, cfg.early_db, early_mode,
                                                target_width_ms=cfg.window.effective_width_ms)
    notes = [*loaded.notes, *meta.advisories]
    if layout.name == "stereo-2ch":
        notes.append("stereo-2ch는 FL 스피커 1개를 정면(center)으로 처리합니다")
    return {"loaded": loaded, "speakers": speakers, "config": cfg, "t0s_orig": t0s_orig,
            "noise_floor": noise_floor, "violations": violations, "lfe_info": lfe_info,
            "x_core": x_core, "meta": meta, "t0s": t0s, "early": early, "notes": notes,
            "alternative_layouts": alternatives}


def inspection(prep):
    loaded = prep["loaded"]
    return verify.clean({
        "input_name": loaded.name, "sample_rate": loaded.fs, "n_samples": len(loaded.x),
        "duration_s": len(loaded.x) / loaded.fs, "layout": loaded.layout.describe(),
        "active": [sp.name for sp in prep["speakers"]],
        "t0_samples": prep["t0s_orig"],
        "t0_ms": {k: v * 1000 / loaded.fs for k, v in prep["t0s_orig"].items()},
        "noise_floor": prep["noise_floor"], "track_swap_violations": prep["violations"],
        "lfe": prep["lfe_info"], "normalization": dataclasses.asdict(prep["meta"]),
        "early": prep["early"], "notes": prep["notes"], "alternative_layouts": prep["alternative_layouts"],
    })


def _same_file(a, b):
    if os.path.exists(a) and os.path.exists(b):
        return os.path.samefile(a, b)
    return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


def check_paths(input_path, output_path, report_path):
    """입력과 기존 파일을 덮어쓰지 않는다."""
    if not str(output_path).lower().endswith(".wav"):
        raise ValueError("출력은 .wav 파일이어야 합니다")
    targets = [output_path, report_path, f"{output_path}.channels.txt"]
    for target in targets:
        if _same_file(target, input_path):
            raise ValueError(f"입력을 덮어쓸 수 없습니다: {target}")
        if os.path.exists(target):
            raise ValueError(f"이미 있는 파일은 덮어쓰지 않습니다: {target}")
    if _same_file(output_path, report_path):
        raise ValueError("출력과 리포트 경로가 같습니다")
    if _same_file(report_path, f"{output_path}.channels.txt"):
        raise ValueError("리포트와 사이드카(.channels.txt) 경로가 같습니다")
    if os.path.isdir(input_path):
        root = os.path.normcase(os.path.abspath(input_path))
        for target in targets:
            if os.path.normcase(os.path.abspath(target)).startswith(root + os.sep):
                raise ValueError("출력은 입력 폴더 밖에 두어야 합니다")
    for target in (output_path, report_path):
        parent = os.path.dirname(os.path.abspath(target))
        if not os.path.isdir(parent):
            raise ValueError(f"출력 폴더가 없습니다: {parent}")


def shape_file(input_path, output_path, *, layout_arg="auto", config=None, early_mode="auto", head="trim",
               report_path=None, ignore_polarity=False, progress=None):
    """입력을 셰이핑해 출력 WAV와 리포트를 쓴다. 반환: (report, CoreResult)."""
    input_path, output_path = os.fspath(input_path), os.fspath(output_path)
    report_path = os.fspath(report_path) if report_path else f"{output_path}.report.json"
    check_paths(input_path, output_path, report_path)
    prep = prepare(input_path, layout_arg, early_mode, config)
    loaded, cfg, meta = prep["loaded"], prep["config"], prep["meta"]
    notes = list(prep["notes"])
    if prep["violations"]:
        detail = ", ".join(f"{v['channel']}({'/'.join(v['reasons'])})" for v in prep["violations"])
        if not ignore_polarity:
            alternatives = prep["alternative_layouts"]
            hint = f" ({', '.join(alternatives)}인지 확인하세요)" if alternatives else ""
            raise ValueError(f"좌우 트랙이 뒤바뀐 것으로 보입니다: {detail}. "
                             f"--layout을 확인하거나 --ignore-polarity-check를 쓰세요{hint}")
        notes.append(f"좌우 극성 검사 위반(무시): {detail}")

    result = core.run_core(
        prep["x_core"], prep["t0s"], cfg, progress, layout=loaded.layout, early_modes=prep["early"]["modes"],
        noise_floor_info=prep["noise_floor"], lfe_info=prep["lfe_info"])
    verification = verify.verify(result, progress)

    y48 = result.out_f32 if meta.is_exact_canonical else result.out_f64
    y = brir_io.denormalize_from_core(y48, meta, head)
    outputs = [output_path] if loaded.layout.is_standard_layout else [output_path, f"{output_path}.channels.txt"]
    created = [path for path in outputs if not os.path.exists(path)]  # 실패하면 이번에 만든 파일만 지운다
    try:
        brir_io.save_output(output_path, y, loaded.fs, loaded.layout, loaded.file_format,
                            embed_ichl=loaded.from_ichl)
        with open(output_path, "rb") as fh:
            digest = hashlib.sha256(fh.read()).hexdigest()
        report = verify.build_report(
            result, verification, input_name=loaded.name, output_name=os.path.basename(output_path),
            input_sha256=loaded.sha256, output_sha256=digest, sample_rate_in=loaded.fs, norm_meta=meta,
            extra_advisories=notes)
        with open(report_path, "x", encoding="utf-8") as fh:
            created.append(report_path)
            json.dump(report, fh, ensure_ascii=False, indent=1, allow_nan=False)
    except BaseException:
        for path in reversed(created):
            try:
                os.remove(path)
            except OSError:
                pass
        raise
    return report, result


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="BRIR 외부화·공간감 셰이핑")
    p.add_argument("--version", action="version", version=f"BRIR Modifier v{__version__}")
    p.add_argument("input", help="다채널 WAV 또는 스피커별 WAV 폴더")
    p.add_argument("output", nargs="?", help="출력 WAV (--inspect가 아니면 필수)")
    p.add_argument("--inspect", action="store_true", help="변환 없이 입력 진단만 출력")
    p.add_argument("--layout", default="auto",
                   help=f"auto, {', '.join(layouts.BUILTIN_LAYOUTS)} 또는 JSON 경로")
    p.add_argument("--config", help="ShapeConfig JSON")
    for name in ("early-db", "late-db", "low-rel-db", "plateau-ms", "decay-t", "itdg-ms", "early-end-ms",
                 "buildup-end-ms", "air-start-hz", "air-max-db", "early-peak-rel-db", "freq-decay",
                 "room-width-m", "room-depth-m", "room-height-m"):
        p.add_argument(f"--{name}", type=float)
    p.add_argument("--side-comp", type=float, help="측면/후방 채널의 가까운 귀 DRR 보정 0.0 ~ 1.0 (기본 0=끔)")
    p.add_argument("--front-comp", type=float, help="전면 채널의 가까운 귀 DRR 보정 0.0 ~ 1.0 (기본 0=끔)")
    p.add_argument("--low-ild", action=argparse.BooleanOptionalAction, default=None,
                   help="150~400 Hz 직접음 저역 ILD 보정 켜기/끄기 (기본 끔)")
    p.add_argument("--early-mode", default="auto", choices=("auto", "shift", "ceil", "synthetic"))
    p.add_argument("--head", default="trim", choices=("trim", "full"))
    p.add_argument("--preset", choices=tuple(PRESET_SEED_POOL), help="생략하면 quality")
    p.add_argument("--workers", type=int, help="후기 시드 평가 스레드 수(생략 시 --config의 값, 그것도 없으면 자동: max(1, min(8, CPU//2)))")
    p.add_argument("--report", help="기본 <output>.report.json")
    p.add_argument("--ignore-polarity-check", action="store_true")
    args = p.parse_args(argv)
    if not args.inspect and not args.output:
        p.error("output이 필요합니다(--inspect 제외)")
    return args


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args(argv)
    try:
        loaded = load_config(args.config)
        workers = args.workers
        if workers is None and "workers" not in loaded:
            workers = core.recommended_workers()
        cfg = build_config(preset=args.preset, loaded=loaded, workers=workers,
                           **{key: getattr(args, key) for key in core.SHAPE_KEYS + core.ROOM_KEYS})
        if args.inspect:
            prep = prepare(args.input, args.layout, args.early_mode, cfg)
            print(json.dumps(inspection(prep), ensure_ascii=False, indent=1, allow_nan=False))
            return 0
        report, result = shape_file(
            args.input, args.output, layout_arg=args.layout, config=cfg, early_mode=args.early_mode,
            head=args.head, report_path=args.report, ignore_polarity=args.ignore_polarity_check,
            progress=lambda message: print(message, flush=True))
    except (ValueError, TypeError, OverflowError, RuntimeError, OSError) as exc:
        print(f"오류: {exc}", file=sys.stderr)
        return 1
    gain = report["recommended_gain"]
    print("권장 게인: " + ", ".join(f"{k}={'-' if v is None else format(v, '+.2f')}" for k, v in gain.items()))
    room = result.room_metrics
    text = acoustics.format_room_summary(room)
    print(f"공간 추정: {text['room_size']}, 거리 {text['distance']}, r/dc {room['r_over_dc']:.2f} "
          f"(DRR {room['drr_db']:+.1f} dB, {text['reverb_time']})")
    if report["advisories"]:
        print("참고:", "; ".join(report["advisories"]))
    if report["failures"]:
        print("검증 미달:", ", ".join(report["failures"]))
        return 2
    print("전체 합격")
    return 0


if __name__ == "__main__":
    sys.exit(main())
