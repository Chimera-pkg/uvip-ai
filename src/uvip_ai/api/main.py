
from __future__ import annotations

import sys
from pathlib import Path

# Ensure project root is in sys.path for submodule imports  
PROJECT_ROOT = Path(__file__).parent.parent.parent.resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import logging
import json
import os
import shutil
import time
import threading
import uuid
from datetime import datetime, timedelta
from typing import Dict, Optional, Any
import cv2  # OpenCV for image processing
from fastapi import BackgroundTasks

import fastapi
from fastapi import FastAPI, UploadFile, File, HTTPException, Form
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import httpx

# Setup logging — tampil di journalctl -u uvip -f
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s: %(message)s"
)
logger = logging.getLogger("uvip_ai")

# PVI scorer: 8 indeks penelitian -> 4 skor perception_prediction.
from uvip_ai.scoring.pvi_scorer import (  # noqa: E402
    INDEX_KEYS,
    indices_from_pct_by_class,
)
# Tuning skor per-request (bobot/anchor/skala + profil tersimpan).
from uvip_ai.scoring import profiles as scoring_profiles  # noqa: E402
from uvip_ai.utils.storage import (  # noqa: E402
    MASKS_DIR,
    RESULTS_DIR,
    SEGMENTATION_DIR,
    TEMP_DIR,
    UPLOADS_DIR,
    VIDEOS_DIR,
    guess_suffix,
    output_path,
    rel_path,
    save_upload,
    timestamp_ms,
    upload_url as url_for,
    write_json_atomic,
)

# ─── Background Task Storage (video processing) ─────────────────────────────
video_tasks: dict = {}
video_tasks_lock = threading.Lock()
TASK_CLEANUP_HOURS = 168  # 7 hari
from uvip_ai.pipeline.evaluator import get_loaded_model, get_seg_model

# Status akhir sebuah task: tidak akan berubah lagi, aman untuk dibersihkan
TERMINAL_STATUSES = ("completed", "failed", "finished")


def _cleanup_old_tasks():
    """Hapus task data yang sudah selesai lebih dari TASK_CLEANUP_HOURS.

    Aman dipanggil kapan saja: task yang belum selesai / data lama yang tidak
    lengkap akan dilewati, bukan memunculkan KeyError.
    """
    now_ts = time.time()
    cutoff_seconds = TASK_CLEANUP_HOURS * 3600
    to_remove = []
    with video_tasks_lock:
        for tid, tdata in list(video_tasks.items()):
            if tdata.get("status") not in TERMINAL_STATUSES:
                continue
            # finished_at = kapan task selesai; created_at = fallback (task lama)
            ts = tdata.get("finished_at") or tdata.get("created_at")
            if not isinstance(ts, (int, float)):
                continue
            if (now_ts - ts) > cutoff_seconds:
                to_remove.append(tid)
        for tid in to_remove:
            del video_tasks[tid]
    for tid in to_remove:
        logger.info("Cleaned up old task: %s", tid)


app = fastapi.FastAPI(title="UVIP-AI API", version="0.1.0")

# LLM gateway (9router). Dulu proses Bun terpisah (llm/server.mjs, port 8787);
# sekarang menempel di API utama supaya ikut tampil di /docs. Prefix /llm.
from uvip_ai.llm import router as llm_router  # noqa: E402
from uvip_ai.llm.cors import LLMCorsMiddleware  # noqa: E402
# `from uvip_ai.llm import router` mengambil objek APIRouter (lihat
# llm/__init__.py), jadi fungsi helper diambil dari modulnya langsung.
from uvip_ai.llm.router import advise_photo as llm_advise  # noqa: E402
from uvip_ai.llm.router import result_context as llm_result_context  # noqa: E402
from uvip_ai.api.scoring import router as scoring_router  # noqa: E402

app.include_router(llm_router)
# Tuning skor (slider/bobot/profil) - CPU-only, tanpa model ML.
app.include_router(scoring_router)

# CORS hanya untuk /llm/* (meniru shim Bun lama). Sengaja TIDAK global supaya
# endpoint upload/proses video tidak ikut bisa dipanggil lintas-origin.
app.add_middleware(LLMCorsMiddleware, prefix="/llm")

# Serve static files dari uploads/ — ABSOLUTE ke repo root.
# Dulu relatif (Path("uploads")) sehingga restart dari cwd berbeda bikin file
# "hilang" (tertulis di folder lain, diserve dari folder lain). Sekarang satu
# lokasi pasti untuk semua modul (lihat utils/storage.py).
uploads_dir = UPLOADS_DIR
uploads_dir.mkdir(parents=True, exist_ok=True)


@app.get("/uploads/{rel_path:path}")
async def serve_upload(rel_path: str):
    """Serve file uploads/ TANPA cache + dengan range support.

    Cache-Control: no-store — browser/proxy selalu unduh ulang, tidak ada
    304. File video tidak pernah dioverwrite (nama unik video_<id>.mp4) dan
    tidak pernah dihapus, jadi yang diserve selalu file asli di disk.
    Catatan: 206 Partial Content akan TETAP muncul — itu bukan cache, itu
    cara browser streaming video (minta per potong supaya bisa seek).
    """
    from fastapi.responses import FileResponse
    safe = (uploads_dir / rel_path.lstrip("/")).resolve()
    if uploads_dir not in safe.parents and safe != uploads_dir:
        raise HTTPException(status_code=403, detail="Forbidden")
    if not safe.is_file():
        raise HTTPException(status_code=404, detail="File not found")
    suffix = safe.suffix.lower()
    media_type = {
        ".mp4": "video/mp4", ".webm": "video/webm", ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg", ".png": "image/png", ".json": "application/json",
    }.get(suffix, "application/octet-stream")
    return FileResponse(
        str(safe), media_type=media_type,
        headers={
            "Cache-Control": "no-store, max-age=0",
            "Accept-Ranges": "bytes",
        },
    )


# Build stamp - bukti versi kode yang benar-benar jalan (lihat GET /health)
BUILD_STAMP = "legacy-names-v20"

# Binary ffmpeg yang sudah terbukti bisa encode (diisi oleh _encode_h264_frames)
_ffmpeg_exe_cache: Optional[str] = None

@app.get("/health")
async def health():
    return {"status": "ok", "timestamp": datetime.utcnow().isoformat(),
            "build": BUILD_STAMP, "encode_path": "jpg_frames->libx264",
            "scoring_version": scoring_profiles.SCORING_VERSION,
            "ffmpeg_in_use": _ffmpeg_exe_cache,
            "encode_selftest": _encode_selftest.get("status"),
            **_host_info()}


@app.get("/health/ffmpeg")
async def health_ffmpeg():
    """Diagnosa: binary ffmpeg mana yang benar-benar bisa encode, dan lewat
    filter/encoder mana.

    Diuji pada frame genap DAN ganjil: frame video sumber bisa beresolusi
    ganjil dan itu salah satu penyebab libx264 gagal dibuka.
    """
    import tempfile
    import numpy as np
    rows = []
    with tempfile.TemporaryDirectory() as td:
        even = Path(td) / "even.jpg"
        odd = Path(td) / "odd.jpg"
        if not cv2.imwrite(str(even), np.zeros((64, 64, 3), dtype=np.uint8)):
            return {"error": "cv2.imwrite gagal - OpenCV bermasalah"}
        cv2.imwrite(str(odd), np.zeros((65, 63, 3), dtype=np.uint8))
        for exe in _ffmpeg_candidates():
            ok_even, det_even = _probe_ffmpeg(exe, even)
            ok_odd, det_odd = _probe_ffmpeg(exe, odd)
            h264_even, det_h264 = _probe_ffmpeg(exe, even, h264_only=True)
            rows.append({
                "path": exe, "version": _ffmpeg_version(exe),
                "encoders": _ffmpeg_encoders(exe),
                "encode_ok": ok_even, "detail": det_even,
                "h264_ok": h264_even, "h264_detail": det_h264,
                "odd_dims_ok": ok_odd, "odd_dims_detail": det_odd,
            })
    return {"build": BUILD_STAMP, "candidates": rows,
            "filter_chains": [n for n, _ in FILTER_CHAINS],
            "encode_attempts": [f"{e} {' '.join(o)}" for e, o in ENCODE_ATTEMPTS],
            "ffmpeg_in_use": _ffmpeg_exe_cache,
            "startup_selftest": _encode_selftest,
            "hint": "encode_ok=false di semua kandidat -> "
                    "apt-get update && apt-get install -y --reinstall ffmpeg. "
                    "h264_ok=false di semua kandidat berarti task video GAGAL "
                    "dengan jelas (mpeg4 SENGAJA tidak ditulis karena tidak "
                    "playable di Chrome/Firefox <video>); perbaiki dengan "
                    "ffmpeg distro (apt-get install -y ffmpeg) atau "
                    "pip install imageio-ffmpeg."}


class ProcessRequest(BaseModel):
    """Payload request (jika bukan multipart)."""

    url: Optional[str] = None
    is_offline_sync: bool = False


def _resolve_scoring(tuning: Optional[str], profile: Optional[str]) -> dict:
    """Form field ``tuning``/``profile`` -> spec scorer.

    Error tuning = kesalahan klien (422), profil hilang = 404. Tanpa keduanya
    mengembalikan default, jadi perilaku lama tidak berubah.
    """
    try:
        return scoring_profiles.resolve(tuning=tuning, profile=profile)
    except scoring_profiles.TuningError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except KeyError:
        raise HTTPException(
            status_code=404, detail=f"profil '{profile}' tidak ditemukan") from None



def _ffmpeg_candidates() -> list:
    """Daftar binary ffmpeg yang mungkin dipakai, urut prioritas.

    Urutan: (1) binary yang sudah TERBUKTI bisa encode (hasil self-test/probe
    sebelumnya), (2) ffmpeg distro /usr/bin/ffmpeg, (3) binary static
    imageio-ffmpeg.

    ffmpeg distro didahulukan karena paket distro hampir selalu punya libx264
    yang sehat. Binary static imageio-ffmpeg bisa punya libx264 rusak
    (persis kasus di server: `h264_ok: false`) — dulu binary inilah yang
    dicoba pertama, sehingga setiap task membuang waktu di encoder rusak
    sebelum jatuh ke ffmpeg distro.
    """
    cands = []
    if _ffmpeg_exe_cache and Path(_ffmpeg_exe_cache).exists():
        cands.append(_ffmpeg_exe_cache)
    sys_ff = shutil.which("ffmpeg")
    if sys_ff and sys_ff not in cands:
        cands.append(sys_ff)
    try:
        from imageio_ffmpeg import get_ffmpeg_exe
        exe = get_ffmpeg_exe()
        if exe and Path(exe).exists() and exe not in cands:
            cands.append(exe)
    except Exception as exc:  # ImportError / RuntimeError / dll.
        logger.warning("imageio-ffmpeg tidak tersedia: %s", exc)
    return cands


def _host_info() -> dict:
    """Ringkasan device & resource host - untuk memastikan GPU benar terpakai.

    Device di-resolve saat model di-load (bukan saat import), jadi di sini
    dilaporkan dari settings + status cache model. Berguna untuk membedakan
    "GPU tidak terbaca" dari "kode jalan di CPU".
    """
    info: dict = {}
    try:
        from uvip_ai.config import settings
        info["device_setting"] = settings.uvip_device
        info["device_resolved"] = settings.resolve_device()
        info["fp16"] = settings.uvip_use_fp16
    except Exception as exc:
        info["device_error"] = str(exc)
    # Device yang BENAR-BENAR dipakai model. settings.resolve_device() hanya
    # bilang "cuda tersedia", padahal model bisa turun ke CPU (probe kernel
    # gagal, dsb). Tanpa ini, /health bisa melaporkan "cuda" sementara inferensi
    # jalan di CPU -> diagnosis jadi salah arah.
    model_cache = get_loaded_model()
    if model_cache is not None:
        info["model_device"] = getattr(model_cache, "_device", "unknown")
        _dt = getattr(model_cache, "_dtype", None)
        if _dt is not None:
            info["model_dtype"] = str(_dt).replace("torch.", "")
    else:
        info["model_device"] = "not_loaded_yet"
    try:
        import torch
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
            cap = torch.cuda.get_device_capability(0)
            info["gpu_capability"] = f"sm_{cap[0]}{cap[1]}"
            info["vram_total_gb"] = round(
                torch.cuda.get_device_properties(0).total_memory / 1024**3, 1)
        else:
            info["gpu"] = None
            info["gpu_note"] = (
                "torch.cuda.is_available()=False -> jalan di CPU. Cek: "
                "nvidia-smi, driver NVIDIA, dan build torch (+cuXXX).")
    except Exception as exc:
        info["gpu_error"] = str(exc)
    try:
        import psutil
        vm = psutil.virtual_memory()
        info["cpu_count"] = os.cpu_count()
        info["ram_total_gb"] = round(vm.total / 1024**3, 1)
        info["ram_available_gb"] = round(vm.available / 1024**3, 1)
        info["disk_free_gb"] = round(shutil.disk_usage(str(uploads_dir)).free / 1024**3, 1)
        info["encoder_threads"] = _resolve_encoder_threads()
    except Exception as exc:
        info["host_error"] = str(exc)
    # Batas thread proses. EAGAIN saat ffmpeg membuat thread hampir selalu
    # berasal dari sini (atau RAM habis), bukan dari ffmpeg-nya sendiri.
    try:
        import resource
        soft, hard = resource.getrlimit(resource.RLIMIT_NPROC)
        info["nproc_limit"] = [soft if soft != resource.RLIM_INFINITY else "inf",
                               hard if hard != resource.RLIM_INFINITY else "inf"]
    except Exception:
        pass
    for cg in ("/sys/fs/cgroup/pids.max",
               "/sys/fs/cgroup/pids/pids.max"):
        try:
            if Path(cg).exists():
                info["cgroup_pids_max"] = Path(cg).read_text().strip()
                break
        except Exception:
            pass
    try:
        info["threads_now"] = len(os.listdir("/proc/self/task"))
    except Exception:
        pass
    return info


def _resolve_encoder_threads() -> int:
    """Jumlah thread libx264/filter berdasarkan CPU & RAM yang tersedia.

    Server kecil (mis. Vast.ai Xeon E5-2620 v3 + RAM ~9GB) gagal dengan
    "[Parsed_scale_2] Failed to configure output pad ... Resource temporarily
    unavailable" + "Error while opening encoder". Itu EAGAIN: proses tidak bisa
    membuat thread lagi karena RAM/thread-limit. libx264 membuat ~1.5 thread per
    core, dan tiap thread butuh stack + frame buffer. Jadi jumlah thread
    dibatasi oleh RAM tersedia (~40MB per thread), bukan hanya jumlah core.
    """
    import os
    cores = os.cpu_count() or 2
    try:
        import psutil
        avail_mb = psutil.virtual_memory().available / 1024**2
        mem_cap = max(1, int(avail_mb // 40))
    except Exception:
        mem_cap = 2  # konservatif kalau psutil tidak ada
    return max(1, min(4, cores, mem_cap))


# libx264 menolak dimensi ganjil ("width not divisible by 2"). Semua encode
# H.264 lewat filter ini supaya frame beresolusi ganjil tetap bisa diproses.
PAD_FILTER = "pad=ceil(iw/2)*2:ceil(ih/2)*2"

# Rantai filter yang dicoba berurutan. libx264 menolak dimensi ganjil
# ("width not divisible by 2"), jadi chain pertama memaksa dimensi genap.
# Subsampling yuv420p sendiri sudah dipasang lewat `-pix_fmt yuv420p` di
# command line, jadi tidak perlu diulang di setiap chain.
#
# `scale=out_range=tv` menormalkan rentang warna ke limited/TV range. Tanpa ini
# ffmpeg memilih yuvj420p (full-range) karena sumbernya JPG - format yang sudah
# deprecated di ffmpeg 7 dan ditandai "pc" di ffprobe. Limited range adalah
# bentuk standar untuk H.264. Chain kedua tetap ada kalau build tertentu tidak
# punya filter `scale` yang mendukung out_range.
FILTER_CHAINS = [
    ("pad+range+format", f"{PAD_FILTER},format=yuv420p,scale=out_range=tv"),
    ("pad+format", f"{PAD_FILTER},format=yuv420p"),
    ("none", None),
]

# Encoder H.264 saja. mpeg4 SENGAJA tidak ada di daftar: VLC muter mpeg4
# tapi Chrome/Firefox (<video>) tidak. Fallback mpeg4 = task "sukses" yang
# tidak bisa diplay di web. Kalau semua H.264 gagal, task GAGAL dengan jelas.
#
# Percobaan 1 = H.264 "normal": preset veryfast + CRF 23 + profil High (default
# libx264) + yuv420p. Ini kombinasi yang diterima Chrome, Firefox, Safari, Edge,
# Android, iOS, dan VLC. Percobaan 2 hanya jaring kalau CRF ditolak build
# tertentu. libopenh264 TIDAK dipakai: tidak ada di binary imageio-ffmpeg
# maupun ffmpeg distro, jadi hanya memperpanjang pesan error.
ENCODE_ATTEMPTS = [
    ("libx264", ["-preset", "veryfast", "-crf", "23"]),
    ("libx264", ["-preset", "veryfast", "-b:v", "4M"]),
]

# Bukti codec di dalam file hasil encode. Chrome/Firefox hanya mau H.264 (avc1)
# di dalam MP4; mpeg4 "sukses" di ffmpeg tapi mati di <video>. OpenCV melaporkan
# fourcc yang berbeda-beda antar versi/platform ('h264', 'avc1', 'X264'), jadi
# dicocokkan sebagai substring tanpa peduli huruf besar/kecil.
_H264_TAGS = ("h264", "avc1", "x264", "264")


def _is_h264(codec: str) -> bool:
    c = (codec or "").lower()
    return any(tag in c for tag in _H264_TAGS)


# Hasil self-test encoder saat startup (dilihat di GET /health).
_encode_selftest: dict = {"status": "pending"}


def _ffmpeg_version(exe: str) -> str:
    """Baris pertama `ffmpeg -version` (untuk diagnosa)."""
    import subprocess
    try:
        r = subprocess.run([exe, "-version"], capture_output=True, timeout=30)
        return (r.stdout.decode(errors="ignore").splitlines() or ["?"])[0]
    except Exception as exc:
        return f"gagal ambil versi: {exc}"


def _run_ffmpeg(cmd: list, timeout: int = 300) -> tuple:
    """Jalankan ffmpeg. Return (ok: bool, stderr_ringkas: str).

    stderr diringkas head+tail. Penyebab asli libx264 gagal dibuka
    ("height not divisible by 2", "Cannot allocate memory", dst.) ada di
    AWAL output; memotong ekor saja (err[-400:]) justru membuangnya dan
    menyisakan ringkasan generik "Generic error in an external library" -
    itu yang membuat kegagalan lama tidak bisa didiagnosa.
    """
    import subprocess
    try:
        r = subprocess.run(cmd, capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return False, f"timeout {timeout}s"
    err = r.stderr.decode(errors="ignore").strip()
    if r.returncode == 0:
        return True, err[-400:]
    if not err:
        return False, f"exit {r.returncode} tanpa stderr"
    if len(err) <= 900:
        return False, err
    return False, f"[HEAD] {err[:400]} ... [TAIL] {err[-400:]}"


def _ffmpeg_encoders(exe: str) -> list:
    """Encoder video yang tersedia di binary ini (untuk diagnosa libx264 hilang)."""
    import subprocess
    try:
        r = subprocess.run([exe, "-hide_banner", "-encoders"],
                           capture_output=True, timeout=30)
        text = r.stdout.decode(errors="ignore")
    except Exception as exc:
        return [f"gagal: {exc}"]
    wanted = ("libx264", "libopenh264", "h264", "mpeg4", "libx265")
    found = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0].startswith("V"):
            name = parts[1]
            if any(w in name for w in wanted):
                found.append(name)
    return found


def _probe_ffmpeg(exe: str, sample_frame: Path, fps: float = 25.0,
                  h264_only: bool = False) -> tuple:
    """Bukti binary ini BENAR-BENAR bisa encode dari 1 frame JPG.

    Return (ok: bool, detail: str). Beberapa build ffmpeg (mis. di container)
    punya libx264 yang gagal dibuka walau `-version` normal, jadi `-version`
    saja tidak cukup sebagai bukti.

    h264_only=True melewatkan jaring mpeg4, sehingga "ok" di sini berarti
    H.264 benar-benar tersedia (bukan sekadar bisa encode apa saja).

    Urutan filter/encoder di sini HARUS sama dengan encode asli, supaya
    encoder yang sehat tidak dianggap rusak hanya karena beda filter.
    """
    import tempfile
    last = ""
    # Probe pakai batas thread yang sama dengan encode asli, supaya
    # /health/ffmpeg melaporkan hasil yang benar-benar akan terjadi.
    _nth = _resolve_encoder_threads()
    attempts = [a for a in ENCODE_ATTEMPTS
                if a[0].startswith("lib")] if h264_only else ENCODE_ATTEMPTS
    with tempfile.TemporaryDirectory() as td:
        for chain_name, vf in FILTER_CHAINS:
            for enc, enc_opts in attempts:
                out = Path(td) / "probe.mp4"
                cmd = [exe, "-y", "-loglevel", "error", "-hide_banner"]
                if _nth > 0:
                    cmd += ["-threads", str(_nth), "-filter_threads", "1"]
                cmd += ["-framerate", f"{fps}", "-i", str(sample_frame)]
                if vf:
                    cmd += ["-vf", vf]
                cmd += ["-frames:v", "1", "-c:v", enc, "-pix_fmt", "yuv420p",
                        *enc_opts, str(out)]
                ok, detail = _run_ffmpeg(cmd, timeout=120)
                if ok and out.exists() and out.stat().st_size > 0:
                    return True, (f"ok enc={enc} filter={chain_name} "
                                  f"({out.stat().st_size} byte)")
                last = f"enc={enc} filter={chain_name}: {detail}"
    return False, last or "tidak ada kombinasi yang berhasil"


def _startup_encode_selftest() -> None:
    """Tes encode 1 frame saat startup; hasilnya di GET /health.

    Tujuannya memisahkan dua kelas kegagalan: "ffmpeg di server memang tidak
    bisa encode" (terlihat di sini sebelum ada upload) vs "gagal karena frame
    video tertentu" (baru terlihat saat task jalan).
    """
    import tempfile
    import numpy as np
    global _encode_selftest
    try:
        with tempfile.TemporaryDirectory() as td:
            probe = Path(td) / "selftest.jpg"
            if not cv2.imwrite(str(probe), np.zeros((64, 64, 3), dtype=np.uint8)):
                _encode_selftest = {"status": "error",
                                    "error": "cv2.imwrite gagal"}
                return
            results = {}
            winner = None
            for exe in _ffmpeg_candidates():
                ok, detail = _probe_ffmpeg(exe, probe, h264_only=True)
                results[exe] = {"ok": ok, "detail": detail,
                                "h264": ok,
                                "version": _ffmpeg_version(exe)}
                logger.info("Self-test encode H.264 %s: %s", exe,
                            detail if ok else f"GAGAL - {detail}")
                if ok and winner is None:
                    winner = exe
            # Kunci binary yang sudah terbukti sehat, supaya task video pertama
            # tidak membuang waktu di binary yang libx264-nya rusak.
            if winner:
                global _ffmpeg_exe_cache
                _ffmpeg_exe_cache = winner
                logger.info("ffmpeg dipakai: %s (lolos self-test H.264)", winner)
            _encode_selftest = {
                "status": "ok" if winner else "failed",
                "h264_available": bool(winner),
                "winner": winner,
                "results": results,
            }
            if _encode_selftest["status"] == "failed":
                logger.error(
                    "SEMUA ffmpeg gagal encode H.264 saat startup. Task video "
                    "akan GAGAL (bukan turun ke mpeg4) sampai ini diperbaiki: "
                    "apt-get update && apt-get install -y --reinstall ffmpeg, "
                    "atau pastikan imageio-ffmpeg terpasang "
                    "(pip install imageio-ffmpeg)")
    except Exception as exc:  # jangan sampai bikin app gagal start
        _encode_selftest = {"status": "error", "error": str(exc)}
        logger.warning("Self-test encode error: %s", exc)


@app.on_event("startup")
async def _on_startup() -> None:
    import threading
    # di thread terpisah: startup tidak boleh menunggu ffmpeg
    threading.Thread(target=_startup_encode_selftest, daemon=True).start()


def _encode_h264_frames(frames_dir: Path, fps: float, dst: Path) -> None:
    """Encode urutan JPG -> MP4 H.264 (browser-playable). TANPA fallback mpeg4.

    Keputusan sadar 2026-09-30: mpeg4 bisa diputar VLC tapi TIDAK oleh
    Chrome/Firefox <video> — fallback itu menghasilkan task "completed" yang
    tidak bisa diplay di kondisi normal. Jadi kalau seluruh H.264 gagal,
    fungsi ini raise RuntimeError (task jadi "failed" dengan pesan jelas)
    alih-alih menulis file mpeg4 yang menipu.
    """
    global _ffmpeg_exe_cache

    # fps invalid (0/NaN/inf) bikin libx264 gagal buka encoder - paksa ke rentang aman
    try:
        fps = float(fps)
    except (TypeError, ValueError):
        fps = 0.0
    if not (0.1 <= fps <= 120):
        fps = 25.0

    frames = sorted(frames_dir.glob("f_*.jpg"))
    if not frames:
        raise RuntimeError(f"tidak ada frame JPG di {frames_dir}")
    n_frames = len(frames)
    pattern = str(frames_dir / "f_%06d.jpg")

    candidates = _ffmpeg_candidates()
    if not candidates:
        raise RuntimeError(
            "ffmpeg tidak ditemukan. Install: apt-get install -y ffmpeg "
            "atau pip install --force-reinstall imageio-ffmpeg")

    h264_attempts = ENCODE_ATTEMPTS  # semuanya libx264 (lihat ENCODE_ATTEMPTS)

    problems = []

    def _try(exe: str, enc: str, enc_opts: list, vf, chain_name: str,
             nthreads: int = 0) -> bool:
        global _ffmpeg_exe_cache
        cmd = [exe, "-y", "-loglevel", "error", "-hide_banner"]
        # Batasi thread ffmpeg & libx264. Tanpa ini, server RAM kecil kena
        # EAGAIN ("Resource temporarily unavailable") saat membuat thread.
        if nthreads > 0:
            cmd += ["-threads", str(nthreads), "-filter_threads", "1"]
        cmd += ["-framerate", f"{fps:.6f}", "-i", pattern]
        if vf:
            cmd += ["-vf", vf]
        cmd += ["-c:v", enc, "-pix_fmt", "yuv420p", "-r", f"{fps:.6f}",
                # Tag range/ruang warna eksplisit. Sumber JPG itu full-range
                # (yuvj420p), dan tanpa tag ini ffmpeg bisa menulis "unknown"
                # sehingga pemutar menebak rentang warna. H.264 yang benar
                # untuk web adalah limited/TV range + bt709.
                "-color_range", "tv", "-colorspace", "bt709",
                "-color_primaries", "bt709", "-color_trc", "bt709",
                *enc_opts, "-movflags", "+faststart", str(dst)]
        logger.info("ffmpeg: %s", " ".join(cmd))
        ok, detail = _run_ffmpeg(cmd, timeout=900)
        if ok and dst.exists() and dst.stat().st_size > 0:
            # Cek codec: ffmpeg bisa exit 0 tapi menulis codec lain. File non-H.264
            # = "sukses" palsu (mati di <video>), jadi jangan diterima.
            codec = _video_codec(dst)
            if not _is_h264(codec):
                detail = f"codec hasil '{codec}' bukan H.264"
                logger.warning("encode ditolak enc=%s filter=%s: %s",
                               enc, chain_name, detail)
                problems.append(f"{exe} [enc={enc},filter={chain_name}] {detail}")
                return False
            # cache hanya diisi setelah encode TERBUKTI berhasil
            _ffmpeg_exe_cache = exe
            logger.info("Encode sukses: %s enc=%s codec=%s filter=%s (%d frame, %d byte)",
                        exe, enc, codec, chain_name, n_frames, dst.stat().st_size)
            return True
        logger.warning("encode gagal enc=%s filter=%s: %s", enc, chain_name, detail)
        problems.append(
            f"{exe} [enc={enc},filter={chain_name}] "
            f"[{_ffmpeg_version(exe)}]: {detail}")
        return False

    # Sesi 1 = default (semua core). Sesi 2 = thread dibatasi: penyelamat untuk
    # server RAM kecil yang gagal EAGAIN saat ffmpeg/libx264 membuat thread.
    passes = [(0, "default")]
    limited = _resolve_encoder_threads()
    if limited > 0:
        passes.append((limited, f"threads={limited}"))
    for nthreads, pass_name in passes:
        logger.info("Encode pass: %s", pass_name)
        # Tahap 1: H.264 di semua binary dulu.
        for exe in candidates:
            ok, detail = _probe_ffmpeg(exe, frames[0], fps)
            logger.info("Probe %s [%s]: %s", exe, _ffmpeg_version(exe),
                        detail if ok else f"GAGAL - {detail}")
            for chain_name, vf in FILTER_CHAINS:
                for enc, enc_opts in h264_attempts:
                    if _try(exe, enc, enc_opts, vf, chain_name, nthreads):
                        return

    # Tidak ada Tahap 2. mpeg4 SENGAJA tidak pernah ditulis: file mpeg4 bisa
    # "sukses" di ffmpeg dan tetap bisa dibuka OpenCV, tapi Chrome/Firefox
    # <video> menolaknya (MEDIA_ERR_SRC_NOT_SUPPORTED). Itu menghasilkan task
    # "completed" yang videonya mati di web — persis bug yang pernah terjadi.
    # Kalau semua H.264 gagal, lebih baik task "failed" dengan pesan jelas.
    raise RuntimeError(
        f"semua ffmpeg gagal encode H.264 (fps={fps}, frames={n_frames}). "
        + " || ".join(problems)
        + " || Cek GET /health/ffmpeg lalu: apt-get update && "
          "apt-get install -y --reinstall ffmpeg, atau pip install imageio-ffmpeg")


def _video_codec(path: Path) -> str:
    """Nama codec video di dalam file (mis. 'h264', 'mpeg4', 'vp90').

    Dipakai sebagai bukti nyata codec yang tertulis, karena `ffmpeg` bisa
    exit 0 sementara OpenCV tetap bisa membuka file non-H.264. Mengembalikan
    string kosong kalau tidak bisa dibaca.
    """
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            return ""
        fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
        return "".join(chr((fourcc >> (8 * i)) & 0xFF) for i in range(4)).strip("\x00")
    finally:
        cap.release()


def _verify_playable(path: Path) -> tuple[int, int]:
    """Buka file hasil seperti browser/player. Return (w, h). Raise kalau tidak playable.

    Dua syarat, keduanya wajib:
    1. Bisa dibuka & dibaca sebagai video (file tidak corrupt/0-byte).
    2. Codec-nya H.264. Syarat kedua ini yang dulu hilang: `mpeg4` lolos
       syarat (1) karena OpenCV bisa decode mpeg4, padahal Chrome/Firefox
       <video> menolaknya. Itu sebabnya video "completed" tapi tidak bisa
       diputar di web.
    """
    if not path.exists() or path.stat().st_size == 0:
        raise RuntimeError(f"video output kosong: {path}")
    codec = _video_codec(path)
    if not _is_h264(codec):
        raise RuntimeError(
            f"video bukan H.264 (codec terbaca: '{codec or 'tidak terbaca'}') "
            f"-> tidak bisa diputar Chrome/Firefox: {path.name}")
    cap = cv2.VideoCapture(str(path))
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise RuntimeError(f"video tidak bisa di-decode: {path.name}")
    return frame.shape[1], frame.shape[0]

def _is_excel_metrics(metrics: Optional[dict]) -> bool:
    """True bila ``metrics`` memuat 8 indeks Excel.

    Jalur foto mengirim hasil ``infer(excel_mode=True)``. Jalur video mengirim
    ``None`` - dan SEBELUMNYA bisa juga mengirim 5 metrik urban, yang membuat
    semua indeks terbaca 0 -> seluruh skor jatuh ke batas bawah 1.0.
    """
    return bool(metrics) and all(key in metrics for key in INDEX_KEYS)


def build_unified_metrics(pct_by_class: dict, seg_shape, processing_time_ms: int,
                          metrics: Optional[dict] = None,
                          scoring: Optional[dict] = None) -> dict:
    """Format metrics unified — sama persis untuk foto & video.

    Skor persepsi TIDAK lagi dihitung dengan rumus hardcoded (yang selalu
    mentok 10). Skor diambil dari PVI scorer berbasis 8 indeks penelitian.

    ``metrics`` = hasil ``seg.infer(excel_mode=True)["metrics"]`` (jalur FOTO).
    Bila tidak memuat 8 indeks (jalur VIDEO), indeks diturunkan dari
    ``pct_by_class`` lewat fallback rasio di ``pvi_scorer``.

    ``scoring`` = hasil ``scoring_profiles.resolve(...)``. Tanpa argumen ini
    hasilnya identik dengan default lama; dengan tuning, respons memuat blok
    audit ``scoring`` (bobot efektif, anchor, nilai mentah, ``at_bound``) dan
    ``perception_prediction_baseline`` sebagai pembanding default.
    """
    green_pct = pct_by_class.get('vegetation', 0) + pct_by_class.get('tree', 0)
    building_pct = pct_by_class.get('building', 0)
    road_pct = pct_by_class.get('road', 0)
    sky_pct = pct_by_class.get('sky', 0)
    sidewalk_pct = pct_by_class.get('sidewalk', 0)
    excel = _is_excel_metrics(metrics)
    indices = metrics if excel else indices_from_pct_by_class(pct_by_class)
    scoring = scoring or {}
    scored = scoring_profiles.score_indices(
        indices,
        scoring.get("tuning"),
        profile=scoring.get("profile", "default"),
        normalized=scoring.get("normalized", False),
        warnings=scoring.get("warnings"),
    )
    result = {
        "segmentation_results": {
            "green_coverage_pct": round(green_pct, 4),
            "building_coverage_pct": round(building_pct, 4),
            "walkability_ratio": round(sidewalk_pct / (road_pct + sidewalk_pct + 0.01), 4),
            "visual_clutter_index": round(1 - (green_pct / 100), 4),
            "sky_visibility_pct": round(sky_pct, 4),
        },
        "perception_prediction": scored["perception_prediction"],
        "scoring": scored["scoring"],
        "shap_values": [],
        "metrics_source": {
            "indices_source": "segformer_excel" if excel else "pct_ratio_fallback",
            "pct_by_class": {k.replace(" ", "_"): round(v, 2) for k, v in pct_by_class.items()},
            "seg_map_shape": list(seg_shape),
            "class_count": len(pct_by_class),
        },
        "_processing_time_ms": processing_time_ms,
    }
    if "perception_prediction_baseline" in scored:
        result["perception_prediction_baseline"] = scored["perception_prediction_baseline"]
    return result


def post_process(path: Path, title: str,
                 latitude: Optional[float] = None,
                 longitude: Optional[float] = None,
                 scoring: Optional[dict] = None) -> dict:
    """Run full pipeline AI pada foto -> return unified result with saved files.

    Semua artefak ditulis FLAT dengan nama lama
    ``<prefix>_<nama_upload>_<uuid4>_<epoch_ms>``::

        uploads/segmentation/seg_<nama_upload>_<uuid4>_<epoch_ms>.jpg
        uploads/segmentation/overlay_<nama_upload>_<uuid4>_<epoch_ms>.jpg
        uploads/masks/mask_<nama_upload>_<uuid4>_<epoch_ms>.jpg
        uploads/results/result_<nama_upload>_<uuid4>_<epoch_ms>.json

    ``latitude``/``longitude`` = posisi kiriman klien (perangkat, saat upload).
    Nilai ini HANYA dipakai bila file foto tidak punya GPS EXIF, dan ditandai
    ``source="client_upload"`` supaya asal-usul titik di peta bisa diaudit.

    ``scoring`` = tuning skor ter-resolve (``scoring_profiles.resolve``).
    ``None`` = default, identik dengan sebelum fitur tuning ada.
    """
    start_time = time.time()
    title = (title or "").strip() or path.stem
    try:
        import numpy as np
        from uvip_ai.pipeline.video_processor import CITYSCAPES_TO_DISPLAY, display_color_bgr
        from PIL import Image as PILImage
        from uvip_ai.utils.exif import read_capture_location

        # Load model (cached singleton - jangan bikin instance baru per request,
        # itu memuat ulang 1.2 GB bobot dari disk setiap foto masuk).
        seg = get_seg_model()
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Cannot read image: {path}")

        # Run inference
        # PENTING: cv2.imread() menghasilkan BGR, sedangkan SegFormer dilatih
        # dengan RGB. Tanpa konversi ini, prediksi meleset (mis. building
        # 24.98% vs 27.92%). Jalur video sudah benar - disamakan di sini.
        # `image` tetap BGR untuk mask/overlay di bawah (tidak diubah).
        result = seg.infer(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), excel_mode=True)
        seg_map = result["seg_map"]
        metrics = result["metrics"]
        pct_by_class = result["pct_by_class"]

        # Nama artefak mengikuti skema lama: turunan memakai stem file original
        # (yang sudah berisi UUID upload) + satu timestamp epoch untuk semua
        # artefak foto ini.
        source_stem = path.stem
        stamp = timestamp_ms()
        seg_path = output_path(SEGMENTATION_DIR, "seg_", source_stem, ".jpg", stamp)
        mask_path = output_path(MASKS_DIR, "mask_", source_stem, ".jpg", stamp)
        overlay_path = output_path(SEGMENTATION_DIR, "overlay_", source_stem, ".jpg", stamp)
        result_path = output_path(RESULTS_DIR, "result_", source_stem, ".json", stamp)

        # Color-coded segmentation map (BGR, OpenCV) — warna palet TAMPILAN
        # (sama dengan legend frontend), bukan CITYSCAPES_COLORS lama.
        seg_bgr = np.zeros((seg_map.shape[0], seg_map.shape[1], 3), dtype=np.uint8)
        for class_id in CITYSCAPES_TO_DISPLAY:
            mask = seg_map == class_id
            if np.any(mask):
                seg_bgr[mask] = display_color_bgr(class_id)

        pil_seg = PILImage.fromarray(seg_bgr[..., ::-1])  # BGR -> RGB untuk simpan
        pil_seg.save(str(seg_path))
        logger.info("💾 Segmentation saved: %s", seg_path)

        # Privacy mask: pertahankan seluruh kelas STATIS, blur objek bergerak
        # (orang, pengendara, kendaraan). ID2LABEL Cityscapes: 0 road,
        # 1 sidewalk, 2 building, 3 wall, 4 fence, 5 pole, 6 traffic light,
        # 7 traffic sign, 8 vegetation, 9 terrain, 10 sky, lalu 11-18 adalah
        # person/rider/car/truck/bus/train/motorcycle/bicycle.
        # Versi lama memakai [0, 1, 2, 6, 7, 8] sehingga wall/fence/pole ikut
        # diblur padahal statis.
        keep_classes = np.isin(seg_map, np.arange(11))  # semua kelas statis
        blurred = cv2.GaussianBlur(image, (5, 5), 0)
        masked_image = np.where(keep_classes[..., None], image, blurred)
        cv2.imwrite(str(mask_path), masked_image)
        logger.info("🛡️ Privacy mask saved: %s", mask_path)

        # Create overlay (original + segmentation blend), tetap BGR.
        overlay = cv2.addWeighted(image, 0.6, seg_bgr, 0.4, 0)
        pil_overlay = PILImage.fromarray(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
        pil_overlay.save(str(overlay_path))
        logger.info("🎨 Overlay saved: %s", overlay_path)

        unified = build_unified_metrics(
            pct_by_class, seg_map.shape,
            int((time.time() - start_time) * 1000), metrics=metrics,
            scoring=scoring)

        # Lokasi pengambilan: EXIF/sidecar diutamakan. Fallback ke koordinat
        # kiriman klien (posisi perangkat saat upload) dan diberi label
        # sumbernya, supaya backend/dashboard bisa membedakan keduanya.
        capture_location = read_capture_location(path)
        if capture_location is None and latitude is not None and longitude is not None:
            capture_location = {
                "latitude": round(float(latitude), 7),
                "longitude": round(float(longitude), 7),
                "source": "client_upload",
                "captured_at": None,
                "altitude_m": None,
                "direction_deg": None,
            }

        result_response = {
            "photo_id": title,
            "privacy_masked_url": url_for(mask_path),
            "segmentation_url": url_for(seg_path),
            "segmentation_overlay_url": url_for(overlay_path),
            "original_image_url": url_for(path),
            "result_url": url_for(result_path),
            "result_path": rel_path(result_path),
            "capture_location": capture_location,
            **unified,
        }

        write_json_atomic(result_path, result_response)
        logger.info("📄 Results saved: %s", result_path)
        logger.info("✅ Processing complete")
        return result_response
    except HTTPException:
        raise
    except Exception as e:
        import traceback
        logger.error("Processing error: %s\n%s", str(e), traceback.format_exc())
        raise HTTPException(status_code=500, detail=str(e))


def _run_video_task(task_id: str, video_path: Path,
                    fps: Optional[float], overlay_alpha: float,
                    photo_id: Optional[str]):
    # Sync (bukan async): Starlette menjalankannya di threadpool, jadi infer
    # PyTorch yang blocking tidak membekukan event loop (status/result 404/202
    # palsu). Jangan jadikan async lagi tanpa executor.
    """Background task untuk process video frame-by-frame dengan segmentation."""
    try:
        from uvip_ai.pipeline.video_processor import (
            VideoProcessor,
            apply_rotation,
            prepare_upright_capture,
        )
        # seg_model via get_seg_model() for caching and CUDA probe

        with video_tasks_lock:
            video_tasks[task_id]["status"] = "processing"
            video_tasks[task_id]["phase"] = "initializing"

        # Initialize models (lazy load) — use cached instance with CUDA probe
        logger.info("Loading models for video task %s...", task_id)
        t0 = time.time()
        seg_model = get_seg_model()
        logger.info("Model ready for task %s in %.0fs", task_id, time.time() - t0)
        processor = VideoProcessor(output_dir=str(VIDEOS_DIR))

        # Open video & pastikan orientasi tegak (honor metadata rotasi HP)
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")

        rotation_deg = prepare_upright_capture(video_path, cap)
        raw_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        raw_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        upright_w, upright_h = (raw_h, raw_w) if rotation_deg in (90, 270) else (raw_w, raw_h)

        original_fps = cap.get(cv2.CAP_PROP_FPS)
        if not (isinstance(original_fps, (int, float)) and original_fps > 0 and original_fps < 1000):
            original_fps = 25.0
        target_fps = fps if (isinstance(fps, (int, float)) and fps > 0 and fps < 1000) else original_fps
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        with video_tasks_lock:
            video_tasks[task_id]["total_frames"] = total_frames
            video_tasks[task_id]["phase"] = "processing_0"
            video_tasks[task_id]["video_info"] = {
                "original_fps": original_fps,
                "target_fps": target_fps,
                "width": upright_w,
                "height": upright_h,
                "rotation_applied": rotation_deg,
            }

        # Frame TIDAK ditahan di RAM. Server kecil (RAM ~9GB) OOM/EAGAIN kalau
        # 408 frame 1080p disimpan sekaligus (~2.5GB per salinan, x2 dengan
        # overlay). Tulis tiap overlay JPG ke disk tepat setelah dibuat.
        frames_dir = TEMP_DIR / f"frames_{task_id}"
        frames_dir.mkdir(parents=True, exist_ok=True)
        frame_size = None

        # Cek ruang disk SEBELUM mulai: server Vast.ai bisa cuma sisa ~2GB.
        est_bytes = max(1, total_frames) * 400 * 1024  # ~400KB/frame JPG 1080p
        free = shutil.disk_usage(str(frames_dir)).free
        if free < est_bytes + 200 * 1024 * 1024:
            raise RuntimeError(
                f"disk hampir penuh: sisa {free/1024**2:.0f}MB, perkiraan butuh "
                f"{est_bytes/1024**2:.0f}MB + 200MB. Kosongkan disk server dulu.")

        # Process frames (sampling excel_mode=True tiap ~1 detik agar 8 indeks UVI setara foto)
        frame_idx = 0
        frame_pcts = []
        sampled_metrics = []
        sample_stride = max(1, int(round(target_fps)))
        start_time = time.time()
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame = apply_rotation(frame, rotation_deg)
            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            use_excel = (frame_idx % sample_stride == 0)
            result = seg_model.infer(image, max_resolution=768, excel_mode=use_excel)
            seg_map = result["seg_map"]
            frame_pcts.append(result.get("pct_by_class", {}))
            if use_excel and _is_excel_metrics(result.get("metrics")):
                sampled_metrics.append(result["metrics"])
            overlay = processor.create_overlay(frame, seg_map, alpha=overlay_alpha)
            if not cv2.imwrite(str(frames_dir / f"f_{frame_idx:06d}.jpg"), overlay,
                               [cv2.IMWRITE_JPEG_QUALITY, 92]):
                raise RuntimeError(f"gagal tulis frame {frame_idx} ke {frames_dir}")
            if frame_size is None:
                frame_size = overlay.shape[:2]

            # Update progress
            with video_tasks_lock:
                video_tasks[task_id]["frames_processed"] = frame_idx + 1

            if frame_idx % 10 == 0:
                logger.info("Task %s: frame %d/%s", task_id, frame_idx, total_frames)
                with video_tasks_lock:
                    video_tasks[task_id]["phase"] = f"processing_{frame_idx}_{total_frames}"

            frame_idx += 1

        cap.release()
        n_frames_processed = frame_idx

        # Combine frames to video
        with video_tasks_lock:
            video_tasks[task_id]["phase"] = "combining_frames"

        if n_frames_processed == 0:
            raise ValueError("No frames processed")
        VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
        output_video_path = VIDEOS_DIR / f"video_{task_id}.mp4"
        # VideoWriter+mp4v unreliable di server (file 0-byte/raw corrupt -> ffmpeg
        # "received no packets"). Frame sudah ditulis ke disk sebagai JPG ->
        # encode JPG->H264 langsung (streaming, tanpa menahan frame di RAM).
        try:
            _encode_h264_frames(frames_dir, target_fps, output_video_path)
            vw, vh = _verify_playable(output_video_path)
            logger.info("Video %s playable: %dx%d", output_video_path.name, vw, vh)
        except Exception:
            # Jangan hapus frame kalau gagal - biar bisa diperiksa di server
            logger.error("Encode video gagal. Frame JPG disimpan di %s", frames_dir)
            raise
        else:
            shutil.rmtree(frames_dir, ignore_errors=True)

        # Prepare result
        processing_time_ms = int((time.time() - start_time) * 1000)
        video_url = url_for(output_video_path)
        video_codec = _video_codec(output_video_path)
        n = max(1, len(frame_pcts))
        class_keys = sorted({k for p in frame_pcts for k in p})
        avg_pct = {k: sum(p.get(k, 0.0) for p in frame_pcts) / n for k in class_keys}
        h, w = frame_size if frame_size else (0, 0)
        avg_metrics = None
        if sampled_metrics:
            avg_metrics = {}
            trim = max(1, len(sampled_metrics) // 10) if len(sampled_metrics) >= 5 else 0
            for k in INDEX_KEYS:
                vals = sorted(float(m[k]) for m in sampled_metrics)
                if trim:
                    vals = vals[trim:-trim]
                avg_metrics[k] = sum(vals) / len(vals)
        unified = build_unified_metrics(avg_pct, (h, w), processing_time_ms, metrics=avg_metrics)
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        result_path = RESULTS_DIR / f"result_video_{task_id}.json"
        result_response = {
            "status": "completed",
            "task_id": task_id,
            "filename": video_tasks[task_id]["filename"],
            "video_url": video_url,
            "video_overlay_url": video_url,
            "original_video_url": url_for(video_path),
            "result_url": url_for(result_path),
            "result_path": rel_path(result_path),
            "video_codec": video_codec,
            "video_playable_in_browser": _is_h264(video_codec),
            "total_frames": n_frames_processed,
            "frames_processed": n_frames_processed,
            "video_info": video_tasks[task_id]["video_info"],
            "created_at": video_tasks[task_id]["created_at"],
            "processing_time_ms": processing_time_ms,
            **unified,
        }
        write_json_atomic(result_path, result_response)
        logger.info("📄 Video results saved: %s", result_path)
        with video_tasks_lock:
            video_tasks[task_id]["status"] = "completed"
            video_tasks[task_id]["phase"] = "completed"
            video_tasks[task_id]["result"] = result_response
            video_tasks[task_id]["finished_at"] = time.time()

        logger.info("✅ Video task %s completed: %s frames in %dms",
                    task_id, n_frames_processed, processing_time_ms)

        # Post to backend if photo_id provided (sync worker: jalankan coroutine via asyncio.run)
        if photo_id:
            import asyncio
            asyncio.run(_post_result_to_backend(photo_id, result_response))

    except Exception as e:
        import traceback
        logger.error("❌ Video task %s failed: %s\n%s", task_id, str(e), traceback.format_exc())

        with video_tasks_lock:
            video_tasks[task_id]["status"] = "failed"
            video_tasks[task_id]["phase"] = "failed"
            video_tasks[task_id]["error"] = str(e)
            video_tasks[task_id]["finished_at"] = time.time()

@app.post("/ai/process-video")
async def process_video(
    file: UploadFile = File(...),
    photo_id: Optional[str] = Form(None),
    fps: Optional[float] = Form(None),
    overlay_alpha: float = Form(0.5),
    background_tasks: BackgroundTasks = None,
):
    """Process video → segmentation overlay (async). Return task_id immediately, poll /ai/process-video/status/{task_id} for progress."""
    import asyncio

    _cleanup_old_tasks()

    task_id = str(uuid.uuid4())[:8]
    upload_stem = Path(file.filename or "").stem.strip()
    upload_stem = upload_stem or (photo_id or "").strip() or "video"
    video_path = await asyncio.to_thread(
        save_upload, file.file, "originals", upload_stem,
        guess_suffix(file.filename, file.content_type, "video"),
    )

    with video_tasks_lock:
        video_tasks[task_id] = {
            "status": "queued",
            "phase": "queued",
            "filename": file.filename,
            "total_frames": None,
            "frames_processed": 0,
            "video_info": None,
            "result": None,
            "error": None,
            "created_at": time.time(),
            "finished_at": None,
        }

    background_tasks.add_task(_run_video_task, task_id, video_path,
                              fps, overlay_alpha, photo_id)
    logger.info("Task %s queued: %s", task_id, file.filename)

    return JSONResponse({
        "task_id": task_id,
        "status": "queued",
        "status_url": f"/ai/process-video/status/{task_id}",
        "result_url": f"/ai/process-video/result/{task_id}",
    })


@app.get("/ai/process-video/status/{task_id}")
async def video_task_status(task_id: str):
    """Poll progress untuk task video."""
    with video_tasks_lock:
        task = video_tasks.get(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="Task not found")

    progress = None
    if task["total_frames"] and task["total_frames"] > 0:
        progress = round(task["frames_processed"] / task["total_frames"] * 100, 1)

    return {
        "task_id": task_id,
        "status": task["status"],
        "phase": task["phase"],
        "filename": task["filename"],
        "total_frames": task["total_frames"],
        "frames_processed": task["frames_processed"],
        "progress_pct": progress,
        "error": task["error"],
    }


@app.get("/ai/process-video/result/{task_id}")
async def video_task_result(task_id: str):
    """Download hasil video setelah task selesai."""
    with video_tasks_lock:
        task = video_tasks.get(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="Task not found")
    if task["status"] == "processing" or task["status"] == "queued":
        raise HTTPException(status_code=202, detail="Task still processing")
    if task["status"] == "failed":
        raise HTTPException(status_code=500, detail=task["error"])
    return JSONResponse(task["result"])


@app.get("/ai/process-video/tasks")
async def list_video_tasks(status: Optional[str] = None):
    """List semua video tasks. Optional filter by status: queued, processing, completed, failed."""
    with video_tasks_lock:
        tasks_copy = video_tasks.copy()

    result = []
    for task_id, task in tasks_copy.items():
        if status and task["status"] != status:
            continue

        progress = None
        if task["total_frames"] and task["total_frames"] > 0:
            progress = round(task["frames_processed"] / task["total_frames"] * 100, 1)

        task_info = {
            "task_id": task_id,
            "status": task["status"],
            "phase": task["phase"],
            "filename": task["filename"],
            "total_frames": task["total_frames"],
            "frames_processed": task["frames_processed"],
            "progress_pct": progress,
            "error": task["error"],
            "created_at": task["created_at"],
            "finished_at": task.get("finished_at"),
        }

        if task["status"] == "completed" and task.get("result"):
            task_info["video_url"] = task["result"].get("video_url")
            task_info["processing_time_ms"] = task["result"].get("processing_time_ms")

        result.append(task_info)

    result.sort(key=lambda x: x["created_at"], reverse=True)
    return result


async def _post_result_to_backend(photo_id: str, result: dict):
    """Kirim hasil segmentasi ke backend-uvip untuk disimpan ke DB."""
    from uvip_ai.config import settings
    if not settings.uvip_api_base_url or not photo_id:
        return

    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            await client.post(
                f"{settings.uvip_api_base_url}/segmentation-results/",
                json={"photo_id": photo_id, **result},
                headers={"Authorization": f"Bearer {settings.uvip_api_token}"} if settings.uvip_api_token else {},
            )
            logger.info("📤 Callback ke backend berhasil: photo_id=%s", photo_id)
    except Exception as e:
        logger.error("❌ Callback ke backend gagal: %s", e)


@app.post("/ai/process")
async def process_photo(
    file: UploadFile = File(...),
    photo_id: str = Form(""),
    latitude: Optional[float] = Form(None),
    longitude: Optional[float] = Form(None),
    tuning: Optional[str] = Form(None),
    profile: Optional[str] = Form(None),
    background_tasks: BackgroundTasks = BackgroundTasks(),
):
    """Process foto jalan → return masking, segmentasi, prediksi, explainability.

    ``tuning`` (JSON bobot/anchor/skala) dan ``profile`` (nama profil
    tersimpan) mengubah cara skor dihitung; keduanya opsional dan tanpa
    keduanya perilaku sama seperti sebelumnya.
    """
    start = time.time()
    scoring = _resolve_scoring(tuning, profile)
    logger.info("📥 Foto masuk: %s (size: %s, photo_id: %s)", file.filename, file.size, photo_id)
    try:
        # Nama file original mengikuti skema lama: <stem upload>_<uuid4>.
        upload_stem = Path(file.filename or "").stem.strip()
        upload_stem = upload_stem or (photo_id or "").strip() or "photo"
        title = (photo_id or "").strip() or upload_stem
        path = save_upload(
            file.file, "originals", upload_stem,
            guess_suffix(file.filename, file.content_type, "photo"),
        )
        logger.info("💾 Foto disimpan: %s", path)

        logger.info("⚙️  Memproses: %s ...", file.filename)
        result = post_process(path, title, latitude=latitude, longitude=longitude,
                              scoring=scoring)

        elapsed = (time.time() - start) * 1000
        logger.info("✅ Selesai: %s — %.0fms", file.filename, elapsed)

        # Callback ke backend di background (tidak blocking response)
        if photo_id:
            background_tasks.add_task(_post_result_to_backend, photo_id, result)

        return JSONResponse(result)
    except HTTPException:
        raise
    except Exception as e:
        elapsed = (time.time() - start) * 1000
        logger.error("❌ Gagal: %s — %s (%.0fms)", file.filename, str(e), elapsed)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ai/advise", summary="Foto → segmentasi + skor PVI → rekomendasi LLM (satu langkah)")
async def ai_advise(
    file: UploadFile = File(...),
    photo_id: str = Form(""),
    latitude: Optional[float] = Form(None),
    longitude: Optional[float] = Form(None),
    location: Optional[str] = Form(None),
    context: Optional[str] = Form(None),
    model: Optional[str] = Form(None),
    detail: str = Form("high"),
    tuning: Optional[str] = Form(None),
    profile: Optional[str] = Form(None),
    weights: Optional[str] = Form(None, description="JSON 5 bobot prioritas 0..1 (opsional)"),
    background_tasks: BackgroundTasks = BackgroundTasks(),
):
    """Satu langkah: foto → segmentasi + skor PVI → rekomendasi LLM.

    Gabungan ``/ai/process`` dan ``/llm/advise``: metrik dan skor diambil
    langsung dari hasil pipeline (``result_context``), jadi klien tidak perlu
    menyalin angka dari respons segmentasi ke parameter prompt.

    Beda dengan ``/ai/process``: respons memuat ``advice`` (diagnosis,
    masalah, rekomendasi objektif persona "umum", prompt gambar, caveat) dan
    ``advice_context`` (model, durasi, parse_ok). Callback ke backend tidak
    menyertakan ``advice`` karena itu artefak tampilan, bukan data DB.

    ``tuning``/``profile`` mengubah skor yang dikirim ke LLM **dan** yang
    tersimpan di respons. ``weights`` (JSON 5 bobot prioritas) mengarahkan
    urutan/penekanan rekomendasi; kalau kosong, rekomendasi seimbang (otomatis).
    """
    start = time.time()
    scoring = _resolve_scoring(tuning, profile)
    # Parse & sanitasi bobot prioritas (mode "manual"); kosong = otomatis.
    weights_parsed: Optional[dict] = None
    if weights and weights.strip():
        try:
            raw_weights = json.loads(weights)
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=422,
                                detail=f"parameter 'weights' bukan JSON valid: {exc}")
        if not isinstance(raw_weights, dict):
            raise HTTPException(status_code=422,
                                detail="parameter 'weights' harus objek JSON")
        clean_weights: dict = {}
        for k in llm_router.ADVISE_WEIGHT_KEYS:
            v = raw_weights.get(k)
            if v is None:
                continue
            try:
                clean_weights[k] = min(max(float(v), 0.0), 1.0)
            except (TypeError, ValueError):
                raise HTTPException(status_code=422,
                                    detail=f"weights['{k}'] harus angka 0..1")
        weights_parsed = clean_weights or None
    logger.info("📥 Foto masuk (advise): %s (photo_id: %s)", file.filename, photo_id)
    try:
        upload_stem = Path(file.filename or "").stem.strip()
        upload_stem = upload_stem or (photo_id or "").strip() or "photo"
        title = (photo_id or "").strip() or upload_stem
        path = save_upload(
            file.file, "originals", upload_stem,
            guess_suffix(file.filename, file.content_type, "photo"),
        )
        result = post_process(path, title, latitude=latitude, longitude=longitude,
                              scoring=scoring)

        metrics, scores = llm_result_context(result)
        loc = location
        if not loc:
            cap = result.get("capture_location")
            if isinstance(cap, dict) and cap.get("latitude") is not None:
                loc = (f"{float(cap['latitude']):.5f}, "
                       f"{float(cap['longitude']):.5f} (EXIF)"
                       if cap.get("source") == "exif_gps"
                       else f"{float(cap['latitude']):.5f}, {float(cap['longitude']):.5f}")

        block = await llm_advise(
            image_bytes=path.read_bytes(),
            filename=file.filename,
            metrics=metrics,
            scores=scores,
            weights=weights_parsed,
            location=loc,
            context=context,
            model=model,
            detail=detail,
        )
        result["advice"] = block["advice"]
        result["advice_context"] = block["context"]

        elapsed = (time.time() - start) * 1000
        logger.info("✅ Advise selesai: %s — %.0fms (llm %dms, model %s, parse_ok %s)",
                    file.filename, elapsed, block["elapsed_ms"],
                    block["model_used"], block["parse_ok"])

        if photo_id:
            # advice/advice_context hanya untuk klien, bukan untuk DB.
            payload = {k: v for k, v in result.items()
                       if k not in ("advice", "advice_context")}
            background_tasks.add_task(_post_result_to_backend, photo_id, payload)

        return JSONResponse(result)
    except HTTPException:
        raise
    except Exception as e:
        elapsed = (time.time() - start) * 1000
        logger.error("❌ Gagal (advise): %s — %s (%.0fms)", file.filename, str(e), elapsed)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/ai/geojson/results")
def results_geojson(limit: int = 500):
    """FeatureCollection dari file hasil di ``uploads/results`` (mode lokal).

    Endpoint ini membaca arsip JSON yang ditulis ``post_process``, bukan
    database. Untuk aplikasi produksi pakai
    ``GET /street-photos/geojson`` di backend-uvip (sumbernya PostGIS,
    mencakup semua foto termasuk yang belum diproses AI).

    Hanya hasil yang punya ``capture_location`` yang muncul - tanpa koordinat
    titik tidak bisa ditempatkan di peta.
    """
    results_dir = uploads_dir / "results"
    files: list[Path] = []
    if results_dir.is_dir():
        files.extend(results_dir.glob("result_*.json"))
    if not files:
        return JSONResponse({"type": "FeatureCollection", "features": []})

    files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    features = []
    for json_file in files:
        if len(features) >= limit:
            break
        try:
            data = json.loads(json_file.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        location = data.get("capture_location") or {}
        lat = location.get("latitude")
        lon = location.get("longitude")
        if lat is None or lon is None:
            continue
        scores = data.get("perception_prediction") or {}
        features.append({
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [float(lon), float(lat)]},
            "properties": {
                "result_file": json_file.name,
                "result_path": rel_path(json_file),
                "capture_source": location.get("source"),
                "captured_at": location.get("captured_at"),
                "beauty_score": scores.get("beauty_score"),
                "safety_score": scores.get("safety_score"),
                "comfort_score": scores.get("comfort_score"),
                "uvi_score": scores.get("uvi_score"),
                "segmentation_overlay_url": data.get("segmentation_overlay_url"),
                "privacy_masked_url": data.get("privacy_masked_url"),
                "original_image_url": data.get("original_image_url"),
                "processing_time_ms": data.get("_processing_time_ms"),
            },
        })

    return JSONResponse(
        content={"type": "FeatureCollection", "features": features},
        media_type="application/geo+json",
    )


@app.post("/")
async def serverless_root(payload: dict = None):
    """Root handler for RunPod Queue Serverless"""
    if payload is None:
        return JSONResponse(status_code=400, content={"error": "No payload"})
    
    try:
        from src.uvip_ai.runpod_serverless import runpod_serverless
        return JSONResponse(content=runpod_serverless(payload))
    except Exception as e:
        logger.error(f"Serverless error: {e}", exc_info=True)
        return JSONResponse(status_code=500, content={"error": str(e)})                                                                                
                         

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)
