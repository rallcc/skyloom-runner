"""Skyloom Google Colab Render Worker.

Polls a Cloudflare Worker control plane for pre-flight inspection and render jobs,
automatically downloads/caches the matching Blender version (3.x–5.2+), renders with
GPU (Cycles OptiX/CUDA) or headless Xvfb (EEVEE), streams live telemetry (sec/frame,
ETA, estimated CU), supports graceful in-band stop, and uploads outputs to R2.
"""

from __future__ import annotations

import gzip
import json
import os
import re
import shutil
import socket
import subprocess
import tarfile
import tempfile
import time
import uuid
import zipfile
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import requests

try:
    import zstandard as zstd
except ImportError:
    zstd = None

CHUNK_SIZE = 15 * 1024 * 1024  # 15 MB multipart chunks
SINGLE_UPLOAD_LIMIT = 50 * 1024 * 1024  # 50 MB
DEFAULT_BLENDER_VERSION = "4.2"

# Approximate CU/hr rates for live dashboard estimates (Colab provides no billing API)
EST_CU_PER_HOUR = {
    "T4": 1.96,
    "L4": 2.73,
    "A100": 11.77,
    "G4": 5.0,
    "CPU": 0.0,
}


def estimate_cu_rate(gpu_name: str) -> float:
    upper = (gpu_name or "").upper()
    for key, rate in EST_CU_PER_HOUR.items():
        if key in upper:
            return rate
    return 2.73 if "GPU" in upper else 0.0


def parse_blender_header(data: bytes) -> Optional[str]:
    """Extract major.minor version from legacy (<5.0) or Blender 5.0+ .blend headers.

    Legacy format:       BLENDER-v402       (bytes 9..11 = 3-digit version)
    Blender 5.0+ format: BLENDER17-01v0502  (bytes 13..16 = 4-digit version)
    """
    if len(data) < 12:
        return None
    text = data[:24].decode("ascii", errors="ignore")

    m_new = re.match(r"^BLENDER\d{2}[_-]\d{2}[vV](\d{2})(\d{2})", text)
    if m_new:
        return f"{int(m_new.group(1))}.{int(m_new.group(2))}"

    m_old = re.match(r"^BLENDER[_-][vV](\d)(\d{2})", text)
    if m_old:
        return f"{int(m_old.group(1))}.{int(m_old.group(2))}"

    return None


def detect_blend_version(blend_path: Path) -> Optional[str]:
    """Detect Blender major.minor version from uncompressed, gzip, or zstd .blend files."""
    with open(blend_path, "rb") as f:
        head = f.read(64)

    direct = parse_blender_header(head)
    if direct:
        return direct

    if head[:2] == b"\x1f\x8b":
        try:
            with gzip.open(blend_path, "rb") as gz:
                return parse_blender_header(gz.read(32))
        except Exception:
            return None

    if head[:4] == b"\x28\xb5\x2f\xfd" and zstd is not None:
        try:
            with open(blend_path, "rb") as f:
                dctx = zstd.ZstdDecompressor()
                with dctx.stream_reader(f) as reader:
                    return parse_blender_header(reader.read(32))
        except Exception:
            return None

    return None


def safe_extract_zip(zf: zipfile.ZipFile, dest_dir: Path) -> None:
    """Extract a ZIP archive safely, blocking Zip Slip path traversal and symlinks."""
    dest_resolved = dest_dir.resolve()
    for info in zf.infolist():
        unix_mode = info.external_attr >> 16
        if (unix_mode & 0o170000) == 0o120000:
            raise RuntimeError(f"Blocked symlink entry in ZIP archive: {info.filename}")

        target_path = (dest_resolved / info.filename).resolve()
        if target_path != dest_resolved and dest_resolved not in target_path.parents:
            raise RuntimeError(f"Blocked unsafe path in ZIP archive: {info.filename}")

    zf.extractall(dest_resolved)


def find_primary_blend(directory: Path) -> Optional[Path]:
    """Pick the most likely primary .blend file inside an extracted zip directory."""
    blends = [p for p in directory.rglob("*.blend") if "__MACOSX" not in p.parts]
    if not blends:
        return None
    blends.sort(key=lambda p: (len(p.parts), -p.stat().st_size))
    return blends[0]


def detect_gpu() -> tuple[str, float]:
    """Return (gpu_name, vram_gb) via nvidia-smi."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            text=True,
            timeout=10,
        ).strip()
        if not out:
            return ("CPU", 0.0)
        line = out.splitlines()[0]
        parts = [p.strip() for p in line.split(",")]
        name = parts[0]
        vram_gb = round(float(parts[1]) / 1024.0, 1) if len(parts) > 1 else 0.0
        return (name, vram_gb)
    except Exception:
        return ("CPU", 0.0)


def resolve_blender_download_url(version: str) -> tuple[str, str]:
    """Resolve major.minor (e.g. '5.2') or full patch ('5.2.6') to an official Linux x64 tarball URL."""
    parts = version.strip().split(".")
    major_minor = f"{parts[0]}.{parts[1]}" if len(parts) >= 2 else DEFAULT_BLENDER_VERSION
    index_url = f"https://download.blender.org/release/Blender{major_minor}/"

    if len(parts) >= 3:
        filename = f"blender-{version}-linux-x64.tar.xz"
        return (version, f"{index_url}{filename}")

    resp = requests.get(index_url, timeout=30)
    resp.raise_for_status()
    pattern = re.compile(rf"blender-({re.escape(major_minor)}\.\d+)-linux-x64\.tar\.xz")
    matches = pattern.findall(resp.text)
    if not matches:
        raise RuntimeError(f"Could not find Linux x64 build for Blender {major_minor} at {index_url}")

    def ver_key(v: str) -> tuple[int, ...]:
        return tuple(int(x) for x in v.split("."))

    latest = max(set(matches), key=ver_key)
    return (latest, f"{index_url}blender-{latest}-linux-x64.tar.xz")


class BlenderManager:
    def __init__(self, local_cache_dir: Path, drive_cache_dir: Optional[Path] = None):
        self.local_cache_dir = local_cache_dir
        self.drive_cache_dir = drive_cache_dir
        self.local_cache_dir.mkdir(parents=True, exist_ok=True)
        if self.drive_cache_dir:
            self.drive_cache_dir.mkdir(parents=True, exist_ok=True)

    def ensure_blender(self, requested_version: str, progress_cb=None) -> tuple[str, Path]:
        resolved_ver, url = resolve_blender_download_url(requested_version)
        install_dir = self.local_cache_dir / f"blender-{resolved_ver}-linux-x64"
        binary = install_dir / "blender"
        if binary.exists():
            return (resolved_ver, binary)

        tar_name = f"blender-{resolved_ver}-linux-x64.tar.xz"
        local_tar = self.local_cache_dir / tar_name
        drive_tar = (self.drive_cache_dir / tar_name) if self.drive_cache_dir else None

        if drive_tar and drive_tar.exists():
            if progress_cb:
                progress_cb(f"Loading Blender {resolved_ver} from Drive cache...")
            shutil.copy2(drive_tar, local_tar)
        elif not local_tar.exists():
            if progress_cb:
                progress_cb(f"Downloading Blender {resolved_ver}...")
            with requests.get(url, stream=True, timeout=180) as r:
                r.raise_for_status()
                with open(local_tar, "wb") as f:
                    for chunk in r.iter_content(chunk_size=4 * 1024 * 1024):
                        if chunk:
                            f.write(chunk)
            if drive_tar and not drive_tar.exists():
                try:
                    shutil.copy2(local_tar, drive_tar)
                except Exception:
                    pass

        if progress_cb:
            progress_cb(f"Extracting Blender {resolved_ver}...")
        with tarfile.open(local_tar, "r:xz") as tf:
            try:
                tf.extractall(self.local_cache_dir, filter="data")
            except TypeError:
                tf.extractall(self.local_cache_dir)

        try:
            local_tar.unlink(missing_ok=True)
        except Exception:
            pass

        if not binary.exists():
            raise RuntimeError(f"Blender binary missing after extraction: {binary}")
        return (resolved_ver, binary)


class SkyloomWorker:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        worker_id: str = "colab-primary",
        poll_interval: int = 5,
        use_drive_cache: bool = False,
        override_script_path: Optional[Path] = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.session = requests.Session()
        self.session.headers.update({"Authorization": f"Bearer {api_key}"})
        self.worker_id = worker_id
        self.poll_interval = poll_interval
        self.gpu_name, self.vram_gb = detect_gpu()
        self.cu_per_hour = estimate_cu_rate(self.gpu_name)
        self.session_started_at = datetime.now(timezone.utc).isoformat()
        self.override_script = override_script_path or (Path(__file__).parent / "render_override.py")

        drive_dir = Path("/content/drive/MyDrive/skyloom-cache/blender") if use_drive_cache else None
        self.blender_mgr = BlenderManager(Path("/content/skyloom-blender"), drive_dir)
        self.last_blender_ver: Optional[str] = None

    def heartbeat(self, status: str, current_job_id: Optional[str] = None) -> dict:
        try:
            r = self.session.post(
                f"{self.base_url}/api/worker/heartbeat",
                json={
                    "worker_id": self.worker_id,
                    "gpu_name": self.gpu_name,
                    "vram_gb": self.vram_gb,
                    "status": status,
                    "current_job_id": current_job_id,
                    "blender_version": self.last_blender_ver,
                    "session_started_at": self.session_started_at,
                },
                timeout=15,
            )
            if r.ok:
                return r.json()
        except Exception as exc:
            print(f"[heartbeat warning] {exc}", flush=True)
        return {}

    def claim_job(self) -> tuple[Optional[dict], Optional[str], int]:
        resp = self.session.post(f"{self.base_url}/api/worker/claim", timeout=20)
        resp.raise_for_status()
        data = resp.json()
        return data.get("job"), data.get("mode"), int(data.get("awaiting_approval_count") or 0)

    def report_progress(self, job_id: str, **fields) -> bool:
        """Send progress update. Returns True if operator cancelled the job."""
        try:
            resp = self.session.post(
                f"{self.base_url}/api/worker/jobs/{job_id}/progress",
                json=fields,
                timeout=20,
            )
            if resp.ok:
                return bool(resp.json().get("cancelled", False))
        except Exception as exc:
            print(f"[progress warning] {exc}", flush=True)
        return False

    def fail_job(self, job_id: str, error_message: str, log_tail: str = "") -> None:
        try:
            self.session.post(
                f"{self.base_url}/api/worker/jobs/{job_id}/fail",
                json={"error_message": error_message, "log_tail": log_tail[-8000:]},
                timeout=20,
            )
        except Exception as exc:
            print(f"[fail report warning] {exc}", flush=True)

    def download_input(self, job_id: str, dest: Path) -> None:
        with self.session.get(f"{self.base_url}/api/worker/jobs/{job_id}/input", stream=True, timeout=300) as r:
            r.raise_for_status()
            with open(dest, "wb") as f:
                for chunk in r.iter_content(chunk_size=4 * 1024 * 1024):
                    if chunk:
                        f.write(chunk)

    def upload_preview(self, job_id: str, preview_path: Path) -> None:
        with open(preview_path, "rb") as f:
            r = self.session.put(
                f"{self.base_url}/api/worker/jobs/{job_id}/preview",
                data=f,
                headers={"Content-Type": "image/jpeg"},
                timeout=60,
            )
            r.raise_for_status()

    def list_checkpoint_frames(self, job_id: str) -> list[str]:
        try:
            r = self.session.get(f"{self.base_url}/api/worker/jobs/{job_id}/frames", timeout=30)
            if r.ok:
                return list(r.json().get("frames") or [])
        except Exception as exc:
            print(f"[checkpoint list warning] {exc}", flush=True)
        return []

    def download_checkpoint_frame(self, job_id: str, filename: str, dest: Path) -> bool:
        try:
            with self.session.get(
                f"{self.base_url}/api/worker/jobs/{job_id}/frames/{filename}", stream=True, timeout=60
            ) as r:
                if not r.ok:
                    return False
                with open(dest, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)
                return True
        except Exception as exc:
            print(f"[checkpoint download warning] {filename}: {exc}", flush=True)
            return False

    def upload_checkpoint_frame(self, job_id: str, frame_path: Path) -> None:
        try:
            with open(frame_path, "rb") as f:
                r = self.session.put(
                    f"{self.base_url}/api/worker/jobs/{job_id}/frames/{frame_path.name}",
                    data=f,
                    headers={"Content-Type": "image/png"},
                    timeout=60,
                )
                r.raise_for_status()
        except Exception as exc:
            print(f"[checkpoint upload warning] {frame_path.name}: {exc}", flush=True)

    def upload_output(self, job_id: str, file_path: Path, filename: str, log_tail: str, est_cu: float) -> None:
        size = file_path.stat().st_size
        if size <= SINGLE_UPLOAD_LIMIT:
            with open(file_path, "rb") as f:
                resp = self.session.put(
                    f"{self.base_url}/api/worker/jobs/{job_id}/output",
                    data=f,
                    headers={"X-Output-Filename": filename, "X-Est-CU": f"{est_cu:.4f}"},
                    timeout=300,
                )
                resp.raise_for_status()
            return

        start = self.session.post(
            f"{self.base_url}/api/worker/jobs/{job_id}/output/multipart/start",
            json={"filename": filename},
            timeout=30,
        )
        start.raise_for_status()
        meta = start.json()
        upload_id = meta["uploadId"]
        key = meta["key"]

        parts = []
        with open(file_path, "rb") as f:
            part_number = 1
            while True:
                data = f.read(CHUNK_SIZE)
                if not data:
                    break
                r = self.session.put(
                    f"{self.base_url}/api/worker/jobs/{job_id}/output/multipart/part",
                    params={"uploadId": upload_id, "key": key, "partNumber": part_number},
                    data=data,
                    timeout=300,
                )
                r.raise_for_status()
                parts.append(r.json())
                part_number += 1

        comp = self.session.post(
            f"{self.base_url}/api/worker/jobs/{job_id}/output/multipart/complete",
            json={
                "uploadId": upload_id,
                "key": key,
                "filename": filename,
                "parts": parts,
                "log_tail": log_tail[-8000:],
                "est_cu": est_cu,
            },
            timeout=60,
        )
        comp.raise_for_status()

    def _prepare_blend_input(self, job: dict, workdir: Path, log_line) -> tuple[Path, Optional[str], str, Path]:
        input_path = workdir / job["input_filename"]
        self.download_input(job["id"], input_path)
        log_line(f"Downloaded {input_path.name} ({input_path.stat().st_size} bytes)")

        if input_path.suffix.lower() == ".zip":
            extract_dir = workdir / "scene"
            extract_dir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(input_path, "r") as zf:
                safe_extract_zip(zf, extract_dir)
            blend_path = find_primary_blend(extract_dir)
            if not blend_path:
                raise RuntimeError("No .blend file found inside the uploaded ZIP archive.")
            log_line(f"Selected primary scene: {blend_path.name}")
        else:
            blend_path = input_path

        detected_ver = detect_blend_version(blend_path)
        requested_ver = job.get("blender_version") or detected_ver or DEFAULT_BLENDER_VERSION
        log_line(
            f"Blender version: requested={job.get('blender_version') or 'auto'}, "
            f"detected={detected_ver or 'unknown'}, using={requested_ver}"
        )

        def on_blender_progress(msg: str) -> None:
            log_line(msg)
            self.report_progress(
                job["id"],
                status="downloading",
                progress_pct=15,
                progress_detail=msg,
                detected_version=detected_ver,
            )

        resolved_ver, blender_bin = self.blender_mgr.ensure_blender(requested_ver, progress_cb=on_blender_progress)
        self.last_blender_ver = resolved_ver
        return blend_path, detected_ver, resolved_ver, blender_bin

    def _has_nvidia_egl(self) -> bool:
        if self.gpu_name == "CPU":
            return False
        icd = Path("/usr/share/glvnd/egl_vendor.d/10_nvidia.json")
        if icd.exists():
            return True
        # Colab ships libEGL_nvidia.so.0 under /usr/lib64-nvidia without the glvnd ICD JSON.
        candidates = [
            Path("/usr/lib64-nvidia/libEGL_nvidia.so.0"),
            Path("/usr/lib/x86_64-linux-gnu/libEGL_nvidia.so.0"),
        ]
        for lib in candidates:
            if lib.exists():
                try:
                    icd.parent.mkdir(parents=True, exist_ok=True)
                    icd.write_text(json.dumps({
                        "file_format_version": "1.0.0",
                        "ICD": {"library_path": str(lib)},
                    }))
                    return True
                except Exception:
                    return False
        return False

    def _build_render_env(self, use_egl: bool) -> dict[str, str]:
        env = os.environ.copy()
        if use_egl:
            env.pop("DISPLAY", None)
            env["__EGL_VENDOR_LIBRARY_FILENAMES"] = "/usr/share/glvnd/egl_vendor.d/10_nvidia.json"
            env["__GLX_VENDOR_LIBRARY_NAME"] = "nvidia"
            env["EGL_PLATFORM"] = "device"
        return env

    def _needs_eevee_context(self, job: dict) -> bool:
        engine_ov = (job.get("engine_override") or "").upper()
        if engine_ov == "CYCLES":
            return False
        if engine_ov == "EEVEE":
            return True
        preflight_raw = job.get("preflight_json")
        if preflight_raw:
            try:
                pf = json.loads(preflight_raw)
                return "EEVEE" in (pf.get("engine") or "").upper()
            except Exception:
                pass
        return True

    def _should_use_xvfb(self, job: dict) -> bool:
        if not self._needs_eevee_context(job):
            return False
        # Prefer native headless NVIDIA EGL GPU when available; only fall back to CPU Xvfb otherwise.
        if self._has_nvidia_egl():
            return False
        return shutil.which("xvfb-run") is not None

    def inspect_job(self, job: dict) -> None:
        job_id = job["id"]
        t_start = time.monotonic()
        print(f"\n=== Pre-flight inspecting: {job['name']} ({job_id}) ===", flush=True)
        logs: deque[str] = deque(maxlen=120)

        def log_line(msg: str) -> None:
            print(msg, flush=True)
            logs.append(msg)

        try:
            with tempfile.TemporaryDirectory(prefix=f"skyloom_pf_{job_id[:8]}_") as tmp:
                workdir = Path(tmp)
                preview_path = workdir / "preview.jpg"
                self.heartbeat("inspecting", job_id)
                blend_path, detected_ver, resolved_ver, blender_bin = self._prepare_blend_input(job, workdir, log_line)

                cfg = {
                    "mode": "inspect",
                    "engine_override": job.get("engine_override"),
                    "frame_single": job.get("frame_single"),
                    "frame_start": job.get("frame_start"),
                    "render_preview": True,
                    "preview_path": str(preview_path),
                }
                cmd = [
                    str(blender_bin),
                    "-b",
                    "--factory-startup",
                    "--disable-autoexec",
                    "--python-exit-code",
                    "1",
                    str(blend_path),
                    "-P",
                    str(self.override_script),
                    "--",
                    json.dumps(cfg),
                ]
                use_egl = self._needs_eevee_context(job) and self._has_nvidia_egl()
                use_xvfb = self._should_use_xvfb(job)
                if use_xvfb:
                    cmd = ["xvfb-run", "-a", *cmd]

                log_line(f"Running pre-flight ({'EGL GPU' if use_egl else 'Xvfb' if use_xvfb else 'headless'}): " + " ".join(cmd))
                proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                    env=self._build_render_env(use_egl),
                )
                report: dict = {}
                assert proc.stdout is not None
                for raw in proc.stdout:
                    line = raw.rstrip()
                    if not line:
                        continue
                    logs.append(line)
                    if line.startswith("SKYLOOM_PREFLIGHT:"):
                        try:
                            report = json.loads(line.split("SKYLOOM_PREFLIGHT:", 1)[1])
                        except Exception:
                            pass

                ret = proc.wait()
                if ret != 0 and not report:
                    raise RuntimeError(f"Blender pre-flight exited with code {ret}")

                if preview_path.exists() and preview_path.stat().st_size > 0:
                    self.upload_preview(job_id, preview_path)
                    log_line(f"Uploaded preview JPEG ({preview_path.stat().st_size} bytes)")

                inspect_sec = round(time.monotonic() - t_start, 2)
                resp = self.session.post(
                    f"{self.base_url}/api/worker/jobs/{job_id}/preflight",
                    json={
                        "preflight": report,
                        "inspect_duration_sec": inspect_sec,
                        "detected_version": detected_ver,
                        "active_engine": report.get("engine"),
                        "active_blender_version": report.get("blender_version") or resolved_ver,
                        "log_tail": "\n".join(logs),
                    },
                    timeout=30,
                )
                resp.raise_for_status()
                next_status = resp.json().get("next_status")
                log_line(f"Pre-flight done in {inspect_sec}s -> next_status={next_status}")
                self.heartbeat("idle", None)
        except Exception as exc:
            err_msg = str(exc)
            log_line(f"[PRE-FLIGHT ERROR] {err_msg}")
            self.fail_job(job_id, err_msg, "\n".join(logs))
            self.heartbeat("idle", None)

    def process_job(self, job: dict) -> None:
        job_id = job["id"]
        t_job_start = time.monotonic()
        print(f"\n=== Rendering job: {job['name']} ({job_id}) ===", flush=True)
        logs: deque[str] = deque(maxlen=150)

        def log_line(msg: str) -> None:
            print(msg, flush=True)
            logs.append(msg)

        try:
            with tempfile.TemporaryDirectory(prefix=f"skyloom_{job_id[:8]}_") as tmp:
                workdir = Path(tmp)
                output_dir = workdir / "out"
                output_dir.mkdir(parents=True, exist_ok=True)

                self.heartbeat("downloading", job_id)
                self.report_progress(job_id, status="downloading", progress_pct=10, progress_detail="Downloading input file...")
                blend_path, detected_ver, resolved_ver, blender_bin = self._prepare_blend_input(job, workdir, log_line)

                render_type = job.get("render_type") or "still"
                output_format = (job.get("output_format") or "PNG").upper()
                output_pattern = str(output_dir / ("frame_####" if render_type == "animation" else "render_####"))

                # Restore any existing animation PNG checkpoints from R2 for crash-safe resume
                restored_frames: set[str] = set()
                if render_type == "animation":
                    existing = self.list_checkpoint_frames(job_id)
                    if existing:
                        self.report_progress(
                            job_id,
                            status="downloading",
                            progress_pct=18,
                            progress_detail=f"Resuming: restoring {len(existing)} frame(s) from R2...",
                        )
                        for fname in existing:
                            if self.download_checkpoint_frame(job_id, fname, output_dir / fname):
                                restored_frames.add(fname)
                        log_line(f"Resumed from R2 checkpoints: restored {len(restored_frames)} frame(s)")

                override_cfg = {
                    "mode": "render",
                    "render_type": render_type,
                    "engine_override": job.get("engine_override"),
                    "samples_override": job.get("samples_override"),
                    "resolution_scale": job.get("resolution_scale"),
                    "output_format": output_format,
                    "frame_single": job.get("frame_single"),
                    "frame_start": job.get("frame_start"),
                    "frame_end": job.get("frame_end"),
                    "output_path": output_pattern,
                    "run_render": True,
                }

                cmd = [
                    str(blender_bin),
                    "-b",
                    "--factory-startup",
                    "--disable-autoexec",
                    "--python-exit-code",
                    "1",
                    str(blend_path),
                    "-P",
                    str(self.override_script),
                    "--",
                    json.dumps(override_cfg),
                ]
                use_egl = self._needs_eevee_context(job) and self._has_nvidia_egl()
                use_xvfb = self._should_use_xvfb(job)
                if use_xvfb:
                    cmd = ["xvfb-run", "-a", *cmd]

                self.heartbeat("rendering", job_id)
                self.report_progress(
                    job_id,
                    status="rendering",
                    progress_pct=20,
                    progress_detail=f"Starting Blender ({'EGL GPU' if use_egl else 'Xvfb' if use_xvfb else 'CUDA/OptiX'})...",
                    detected_version=detected_ver,
                    active_blender_version=resolved_ver,
                    log_tail="\n".join(logs),
                )

                log_line(f"Running ({'EGL GPU' if use_egl else 'Xvfb' if use_xvfb else 'headless'}): " + " ".join(cmd))
                proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                    env=self._build_render_env(use_egl),
                )

                scene_info: dict = {}
                last_report = 0.0
                cancelled = False
                current_pct = 20
                current_detail = "Rendering..."
                frame_times: list[float] = []
                last_frame_ts: Optional[float] = None
                sec_per_frame: Optional[float] = None
                eta_sec: Optional[int] = None

                fra_re = re.compile(r"Fra:(\d+)")
                saved_re = re.compile(r"Saved:\s*'.*?((?:frame|render)_(\d+)\.(?:png|jpg|jpeg|exr))'", re.IGNORECASE)
                sample_re = re.compile(r"Sample\s+(\d+)/(\d+)")
                ckpt_pool = ThreadPoolExecutor(max_workers=2) if render_type == "animation" else None
                uploaded_ckpt: set[str] = set(restored_frames)

                try:
                    assert proc.stdout is not None
                    for raw_line in proc.stdout:
                        line = raw_line.rstrip()
                        if not line:
                            continue
                        logs.append(line)

                        if line.startswith("SKYLOOM_INFO:"):
                            try:
                                scene_info = json.loads(line.split("SKYLOOM_INFO:", 1)[1])
                            except Exception:
                                pass
                            continue

                        m_fra = fra_re.search(line)
                        m_saved = saved_re.search(line)
                        m_sample = sample_re.search(line)
                        if render_type == "animation" and (m_fra or m_saved):
                            cur_f = int(m_saved.group(2) if m_saved else m_fra.group(1))
                            fs = int(scene_info.get("frame_start", cur_f))
                            fe = int(scene_info.get("frame_end", cur_f))
                            total_f = max(1, fe - fs + 1)
                            done_f = max(1, cur_f - fs + 1)
                            frac = max(0.0, min(1.0, done_f / total_f))
                            current_pct = 20 + int(frac * 70)
                            current_detail = f"Frame {cur_f} ({done_f}/{total_f})"

                            if m_saved:
                                saved_name = m_saved.group(1)
                                saved_path = output_dir / saved_name
                                if ckpt_pool and saved_name.lower().startswith("frame_") and saved_name.lower().endswith(".png"):
                                    if saved_name not in uploaded_ckpt and saved_path.exists():
                                        uploaded_ckpt.add(saved_name)
                                        ckpt_pool.submit(self.upload_checkpoint_frame, job_id, saved_path)

                                now_ts = time.monotonic()
                                if last_frame_ts is not None:
                                    delta = now_ts - last_frame_ts
                                    if 0.05 < delta < 3600:
                                        frame_times.append(delta)
                                        recent = frame_times[-10:]
                                        sec_per_frame = sum(recent) / len(recent)
                                        remaining = max(0, total_f - done_f)
                                        eta_sec = int(sec_per_frame * remaining)
                                last_frame_ts = now_ts
                        elif m_sample:
                            s_cur, s_tot = int(m_sample.group(1)), max(1, int(m_sample.group(2)))
                            current_pct = 20 + int((s_cur / s_tot) * 70)
                            current_detail = f"Sample {s_cur}/{s_tot}"

                        now = time.monotonic()
                        if now - last_report >= 4.0:
                            last_report = now
                            est_cu = ((now - t_job_start) / 3600.0) * self.cu_per_hour
                            hb = self.heartbeat("rendering", job_id)
                            cancelled = self.report_progress(
                                job_id,
                                status="rendering",
                                progress_pct=current_pct,
                                progress_detail=current_detail,
                                active_engine=scene_info.get("engine"),
                                active_blender_version=scene_info.get("blender_version") or resolved_ver,
                                sec_per_frame=sec_per_frame,
                                eta_sec=eta_sec,
                                est_cu=est_cu,
                                log_tail="\n".join(logs),
                            )
                            if cancelled or hb.get("stop_requested"):
                                log_line("Stop/Cancel requested by operator. Terminating Blender...")
                                proc.terminate()
                                break
                finally:
                    if ckpt_pool:
                        ckpt_pool.shutdown(wait=True)

                ret = proc.wait()
                if cancelled:
                    self.heartbeat("idle", None)
                    return
                if ret != 0:
                    raise RuntimeError(f"Blender exited with code {ret}")

                rendered_files = sorted([p for p in output_dir.iterdir() if p.is_file()])
                if not rendered_files:
                    raise RuntimeError("Blender finished without producing any output files.")

                safe_base = re.sub(r"[^A-Za-z0-9._-]+", "_", job["name"]).strip("_") or "render"
                if render_type == "animation":
                    if output_format == "MP4":
                        fps = float(scene_info.get("fps") or 24.0)
                        final_path = workdir / f"{safe_base}.mp4"
                        self.report_progress(job_id, status="uploading_output", progress_pct=92, progress_detail="Encoding MP4 with ffmpeg...")
                        ffmpeg_cmd = [
                            "ffmpeg",
                            "-y",
                            "-framerate",
                            str(fps),
                            "-pattern_type",
                            "glob",
                            "-i",
                            str(output_dir / "frame_*.png"),
                            "-c:v",
                            "libx264",
                            "-pix_fmt",
                            "yuv420p",
                            "-crf",
                            "18",
                            str(final_path),
                        ]
                        subprocess.check_call(ffmpeg_cmd)
                        final_name = final_path.name
                    else:
                        final_path = workdir / f"{safe_base}_frames.zip"
                        self.report_progress(job_id, status="uploading_output", progress_pct=92, progress_detail="Zipping frame sequence...")
                        with zipfile.ZipFile(final_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                            for rf in rendered_files:
                                zf.write(rf, arcname=rf.name)
                        final_name = final_path.name
                else:
                    final_path = rendered_files[0]
                    final_name = f"{safe_base}{final_path.suffix.lower()}"

                est_cu = ((time.monotonic() - t_job_start) / 3600.0) * self.cu_per_hour
                self.heartbeat("uploading", job_id)
                self.report_progress(
                    job_id,
                    status="uploading_output",
                    progress_pct=96,
                    progress_detail=f"Uploading {final_name}...",
                    active_engine=scene_info.get("engine"),
                    active_blender_version=scene_info.get("blender_version") or resolved_ver,
                    sec_per_frame=sec_per_frame,
                    est_cu=est_cu,
                    log_tail="\n".join(logs),
                )
                self.upload_output(job_id, final_path, final_name, "\n".join(logs), est_cu)
                log_line(f"Job completed successfully: {final_name} ({final_path.stat().st_size} bytes, ~{est_cu:.3f} CU)")
                self.heartbeat("idle", None)
        except Exception as exc:
            err_msg = str(exc)
            log_line(f"[ERROR] {err_msg}")
            self.fail_job(job_id, err_msg, "\n".join(logs))
            self.heartbeat("idle", None)

    def run_forever(
        self,
        exit_when_idle: bool = False,
        max_idle_seconds: int = 30,
        warm_grace_seconds: int = 90,
    ) -> None:
        print(
            f"Skyloom worker '{self.worker_id}' online | GPU: {self.gpu_name} ({self.vram_gb} GB, ~{self.cu_per_hour} CU/hr) | Server: {self.base_url}",
            flush=True,
        )
        idle_since: Optional[float] = None
        try:
            while True:
                hb = self.heartbeat("idle", None)
                if hb.get("stop_requested"):
                    print(f"Graceful stop requested for '{self.worker_id}'. Exiting cleanly.", flush=True)
                    self.heartbeat("offline", None)
                    break

                try:
                    job, mode, awaiting_count = self.claim_job()
                except Exception as exc:
                    print(f"[claim error] {exc}", flush=True)
                    time.sleep(self.poll_interval)
                    continue

                if not job:
                    if exit_when_idle:
                        allowed_idle = warm_grace_seconds if awaiting_count > 0 else max_idle_seconds
                        if idle_since is None:
                            idle_since = time.monotonic()
                            if awaiting_count > 0:
                                print(
                                    f"{awaiting_count} job(s) awaiting approval — holding VM warm for {allowed_idle}s...",
                                    flush=True,
                                )
                        elif time.monotonic() - idle_since >= allowed_idle:
                            print(f"Queue idle for {allowed_idle}s. Exiting worker '{self.worker_id}'.", flush=True)
                            self.heartbeat("offline", None)
                            break
                    time.sleep(self.poll_interval)
                    continue

                idle_since = None
                if mode == "inspect":
                    self.inspect_job(job)
                else:
                    self.process_job(job)
        except KeyboardInterrupt:
            self.heartbeat("offline", None)
            print("Worker stopped.", flush=True)


if __name__ == "__main__":
    url = os.environ["SKYLOOM_URL"]
    key = os.environ["WORKER_API_KEY"]
    drive = os.environ.get("USE_DRIVE_CACHE", "0") == "1"
    exit_idle = os.environ.get("EXIT_WHEN_IDLE", "0") == "1"
    max_idle = int(os.environ.get("MAX_IDLE_SECONDS", "30"))
    warm_grace = int(os.environ.get("WARM_GRACE_SECONDS", "90"))
    worker_id = os.environ.get("WORKER_ID") or f"colab-{socket.gethostname()[:8]}-{uuid.uuid4().hex[:4]}"
    worker = SkyloomWorker(base_url=url, api_key=key, worker_id=worker_id, use_drive_cache=drive)
    worker.run_forever(exit_when_idle=exit_idle, max_idle_seconds=max_idle, warm_grace_seconds=warm_grace)
