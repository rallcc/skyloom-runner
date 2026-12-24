"""Blender helper script executed via `blender -b --factory-startup --disable-autoexec file.blend -P render_override.py -- <json>`.

Supports two modes:
- `inspect`: Audits external assets (images, libraries, caches, fonts), active camera,
  Python drivers, and scene settings; emits `SKYLOOM_PREFLIGHT:<json>`; optionally
  renders a fast capped 1-frame JPEG preview (<=640px wide, 16 samples for Cycles).
- `render`: Applies explicit operator overrides while preserving original .blend defaults,
  auto-configures Cycles GPU (OptiX -> CUDA -> CPU fallback), and renders full output.
"""

import json
import os
import sys
import time
import bpy


def parse_config() -> dict:
    argv = sys.argv
    if "--" not in argv:
        return {}
    raw = argv[argv.index("--") + 1]
    return json.loads(raw)


def configure_cycles_gpu(scene: bpy.types.Scene) -> str:
    prefs = bpy.context.preferences.addons.get("cycles")
    if not prefs:
        return "CPU"

    cprefs = prefs.preferences
    for backend in ("OPTIX", "CUDA"):
        try:
            cprefs.compute_device_type = backend
            cprefs.get_devices()
            gpu_found = False
            for device in cprefs.devices:
                if device.type == backend:
                    device.use = True
                    gpu_found = True
                else:
                    device.use = False
            if gpu_found:
                scene.cycles.device = "GPU"
                return backend
        except Exception:
            continue

    scene.cycles.device = "CPU"
    return "CPU"


def resolve_eevee_engine_id() -> str:
    # Blender 4.2–4.5 used BLENDER_EEVEE_NEXT; Blender 5.0+ renamed it back to BLENDER_EEVEE.
    version = bpy.app.version
    if (4, 2, 0) <= version < (5, 0, 0):
        return "BLENDER_EEVEE_NEXT"
    return "BLENDER_EEVEE"


def set_image_format(scene: bpy.types.Scene, fmt: str, quality: int = 95) -> None:
    # Blender 5.0+ separates image vs video output via image_settings.media_type.
    img_settings = scene.render.image_settings
    if hasattr(img_settings, "media_type"):
        img_settings.media_type = "IMAGE"
    img_settings.file_format = fmt
    if fmt == "JPEG":
        img_settings.quality = quality


def collect_missing_assets() -> list[dict]:
    missing: list[dict] = []
    seen: set[tuple[str, str]] = set()

    def record(kind: str, name: str, raw_path: str) -> None:
        key = (kind, raw_path or name)
        if key in seen:
            return
        seen.add(key)
        missing.append({"kind": kind, "name": name, "filepath": raw_path})

    # Images (skip generated, viewer, render result, or packed files)
    for img in bpy.data.images:
        if img.source not in ("FILE", "SEQUENCE", "MOVIE"):
            continue
        if img.packed_file is not None:
            continue
        raw = img.filepath or ""
        if not raw:
            continue
        resolved = bpy.path.abspath(raw)
        if not os.path.exists(resolved):
            record("image", img.name, raw)

    # Linked .blend libraries
    for lib in bpy.data.libraries:
        if getattr(lib, "packed_file", None) is not None:
            continue
        raw = lib.filepath or ""
        if raw and not os.path.exists(bpy.path.abspath(raw)):
            record("library", lib.name, raw)

    # External caches (Alembic / USD / VDB)
    for cf in bpy.data.cache_files:
        raw = cf.filepath or ""
        if raw and not os.path.exists(bpy.path.abspath(raw)):
            record("cache", cf.name, raw)

    # External fonts (ignore builtin font)
    for font in bpy.data.fonts:
        if font.packed_file is not None:
            continue
        raw = font.filepath or ""
        if not raw or raw == "<builtin>":
            continue
        if not os.path.exists(bpy.path.abspath(raw)):
            record("font", font.name, raw)

    return missing


def count_python_drivers() -> int:
    count = 0
    for id_col_name in ("objects", "meshes", "materials", "node_groups", "armatures", "cameras", "lights", "scenes"):
        col = getattr(bpy.data, id_col_name, None)
        if not col:
            continue
        for datablock in col:
            anim = getattr(datablock, "animation_data", None)
            if not anim or not anim.drivers:
                continue
            for fcurve in anim.drivers:
                drv = getattr(fcurve, "driver", None)
                if drv and drv.type == "SCRIPTED":
                    count += 1
    return count


def get_scene_samples(scene: bpy.types.Scene) -> int | None:
    if scene.render.engine == "CYCLES":
        return int(scene.cycles.samples)
    if "EEVEE" in scene.render.engine and hasattr(scene.eevee, "taa_render_samples"):
        return int(scene.eevee.taa_render_samples)
    return None


def run_inspect(cfg: dict, scene: bpy.types.Scene) -> None:
    engine_override = (cfg.get("engine_override") or "").upper()
    if engine_override == "CYCLES":
        scene.render.engine = "CYCLES"
    elif engine_override == "EEVEE":
        scene.render.engine = resolve_eevee_engine_id()

    current_engine = scene.render.engine
    compute_device = "GPU"
    if current_engine == "CYCLES":
        compute_device = configure_cycles_gpu(scene)

    missing_assets = collect_missing_assets()
    driver_count = count_python_drivers()
    has_camera = scene.camera is not None
    warnings: list[str] = []
    if not has_camera:
        warnings.append("No active camera assigned to the scene.")

    report = {
        "blender_version": ".".join(str(x) for x in bpy.app.version[:3]),
        "engine": current_engine,
        "compute_device": compute_device,
        "has_camera": has_camera,
        "camera_name": scene.camera.name if has_camera else None,
        "frame_current": scene.frame_current,
        "frame_start": scene.frame_start,
        "frame_end": scene.frame_end,
        "fps": scene.render.fps / (scene.render.fps_base or 1.0),
        "resolution_x": scene.render.resolution_x,
        "resolution_y": scene.render.resolution_y,
        "resolution_percentage": scene.render.resolution_percentage,
        "samples": get_scene_samples(scene),
        "missing_assets": missing_assets,
        "has_python_drivers": driver_count > 0,
        "driver_count": driver_count,
        "warnings": warnings,
    }

    # Optional fast 1-frame JPEG preview (<=640px wide, 16 samples for Cycles)
    preview_path = cfg.get("preview_path")
    if cfg.get("render_preview") and has_camera and preview_path:
        t0 = time.monotonic()
        try:
            res_x = max(1, int(scene.render.resolution_x * (scene.render.resolution_percentage / 100.0)))
            scale = min(100, max(10, int((640.0 / res_x) * 100)))
            scene.render.resolution_percentage = scale
            if current_engine == "CYCLES":
                scene.cycles.samples = min(16, int(scene.cycles.samples or 16))
            elif "EEVEE" in current_engine and hasattr(scene.eevee, "taa_render_samples"):
                scene.eevee.taa_render_samples = min(16, int(scene.eevee.taa_render_samples or 16))

            target_frame = cfg.get("frame_single")
            if target_frame is None:
                target_frame = cfg.get("frame_start")
            if target_frame is not None:
                scene.frame_set(int(target_frame))

            set_image_format(scene, "JPEG", quality=80)
            scene.render.filepath = preview_path
            bpy.ops.render.render(write_still=True)
            report["preview_duration_sec"] = round(time.monotonic() - t0, 2)
        except Exception as exc:
            report["warnings"].append(f"Preview render failed: {exc}")

    print(f"SKYLOOM_PREFLIGHT:{json.dumps(report)}", flush=True)


def run_render(cfg: dict, scene: bpy.types.Scene) -> None:
    engine_override = (cfg.get("engine_override") or "").upper()
    if engine_override == "CYCLES":
        scene.render.engine = "CYCLES"
    elif engine_override == "EEVEE":
        scene.render.engine = resolve_eevee_engine_id()

    current_engine = scene.render.engine
    compute_device = "GPU"
    if current_engine == "CYCLES":
        compute_device = configure_cycles_gpu(scene)

    samples = cfg.get("samples_override")
    if samples:
        samples = int(samples)
        if current_engine == "CYCLES":
            scene.cycles.samples = samples
        elif "EEVEE" in current_engine and hasattr(scene.eevee, "taa_render_samples"):
            scene.eevee.taa_render_samples = samples

    res_scale = cfg.get("resolution_scale")
    if res_scale:
        scene.render.resolution_percentage = int(res_scale)

    output_format = (cfg.get("output_format") or "PNG").upper()
    render_type = cfg.get("render_type") or "still"

    if render_type == "animation":
        # Render frames as PNG sequence; skip existing frames restored from R2 checkpoints
        set_image_format(scene, "PNG")
        scene.render.use_overwrite = False
        scene.render.use_placeholder = False
    elif output_format == "JPG":
        set_image_format(scene, "JPEG", quality=95)
    elif output_format == "EXR":
        set_image_format(scene, "OPEN_EXR")
    else:
        set_image_format(scene, "PNG")

    if render_type == "animation":
        if cfg.get("frame_start") is not None:
            scene.frame_start = int(cfg["frame_start"])
        if cfg.get("frame_end") is not None:
            scene.frame_end = int(cfg["frame_end"])
    else:
        if cfg.get("frame_single") is not None:
            scene.frame_set(int(cfg["frame_single"]))

    output_path = cfg.get("output_path")
    if output_path:
        scene.render.filepath = output_path

    info = {
        "blender_version": ".".join(str(x) for x in bpy.app.version[:3]),
        "engine": current_engine,
        "compute_device": compute_device,
        "frame_current": scene.frame_current,
        "frame_start": scene.frame_start,
        "frame_end": scene.frame_end,
        "fps": scene.render.fps / (scene.render.fps_base or 1.0),
        "resolution_x": scene.render.resolution_x,
        "resolution_y": scene.render.resolution_y,
        "resolution_percentage": scene.render.resolution_percentage,
    }
    print(f"SKYLOOM_INFO:{json.dumps(info)}", flush=True)

    if cfg.get("run_render", True):
        if render_type == "animation":
            bpy.ops.render.render(animation=True)
        else:
            bpy.ops.render.render(write_still=True)


def main() -> None:
    cfg = parse_config()
    scene = bpy.context.scene
    if cfg.get("mode") == "inspect":
        run_inspect(cfg, scene)
    else:
        run_render(cfg, scene)


if __name__ == "__main__":
    main()
