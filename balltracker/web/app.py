"""The website: FastAPI app with a background job queue.

    POST /api/throw        start a random-throw job        -> {"id": ...}
    POST /api/radar        start a simulated-radar job     -> {"id": ...}
    POST /api/upload       start a job on an uploaded clip -> {"id": ...}
    GET  /api/jobs/<id>    poll: queued | running | done | error
    GET  /files/<id>/<f>   the finished video / charts

Jobs run one at a time on a single worker thread: tracking is CPU-heavy, matplotlib is
not thread-safe, and a small Fly machine would fall over under parallel jobs.
"""

from __future__ import annotations

import os
import shutil
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")          # no windows on a server

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from .service import JobError, Tuning, run_radar_throw, run_random_throw, run_uploaded_video

DATA_DIR = Path(os.environ.get("JOBS_DIR", "/tmp/balltracker-jobs"))
MAX_UPLOAD_BYTES = 30 * 1024 * 1024
MAX_WAITING = 4                  # jobs queued + running; beyond this, ask the visitor to retry
KEEP_SECONDS = 3600              # finished jobs are deleted after an hour

app = FastAPI(title="Ball tracker")
pool = ThreadPoolExecutor(max_workers=1)
jobs: dict[str, dict] = {}
lock = threading.Lock()


def _waiting() -> int:
    return sum(j["status"] in ("queued", "running") for j in jobs.values())


def _cleanup() -> None:
    # Delete old jobs' folders and forget them.
    now = time.time()
    with lock:
        old = [k for k, j in jobs.items() if j["status"] in ("done", "error") and now - j["created"] > KEEP_SECONDS]
        for k in old:
            jobs.pop(k)
    for k in old:
        shutil.rmtree(DATA_DIR / k, ignore_errors=True)


def _start(work, *args) -> dict:
    # Register a job and hand it to the worker thread.
    _cleanup()
    with lock:
        if _waiting() >= MAX_WAITING:
            raise HTTPException(503, "The server is busy. Try again in a minute.")
        job_id = uuid.uuid4().hex[:12]
        jobs[job_id] = {"status": "queued", "created": time.time()}

    def run():
        jobs[job_id]["status"] = "running"
        try:
            result = work(DATA_DIR / job_id, *args)
            jobs[job_id].update(status="done", **result)
        except JobError as e:
            jobs[job_id].update(status="error", error=str(e))
        except Exception:
            jobs[job_id].update(status="error", error="Something went wrong while tracking.")
            raise

    pool.submit(run)
    return {"id": job_id}


def _upload_job(out: Path, video: Path) -> dict:
    try:
        return run_uploaded_video(video, out)
    finally:
        shutil.rmtree(video.parent, ignore_errors=True)   # keep only the results


class ThrowRequest(BaseModel):
    # Every field is optional; the ranges stop silly values (and slow jobs) at the door.
    seed: int | None = Field(None, ge=0, le=999_999)
    delay_ms: float | None = Field(None, ge=0, le=500)
    slew_dps: float | None = Field(None, ge=20, le=720)
    lookahead_ms: float | None = Field(None, ge=0, le=500)
    meas_sigma_m: float | None = Field(None, ge=0.001, le=0.1)
    jerk_sigma: float | None = Field(None, ge=0.1, le=100)


@app.post("/api/throw")
def throw(req: ThrowRequest | None = None) -> dict:
    req = req or ThrowRequest()
    tuning = Tuning(req.delay_ms, req.slew_dps, req.lookahead_ms, req.meas_sigma_m, req.jerk_sigma)
    return _start(run_random_throw, req.seed, tuning)


@app.post("/api/radar")
def radar() -> dict:
    return _start(run_radar_throw)


@app.post("/api/upload")
async def upload(file: UploadFile = File(...)) -> dict:
    # Stream to disk, counting bytes, so a huge file is refused early instead of filling memory.
    if _waiting() >= MAX_WAITING:
        raise HTTPException(503, "The server is busy. Try again in a minute.")
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in (".mp4", ".mov", ".avi", ".mkv", ".webm"):
        raise HTTPException(400, "Please upload an .mp4, .mov, .avi, .mkv or .webm file.")
    job_dir = DATA_DIR / ("up-" + uuid.uuid4().hex[:12])
    job_dir.mkdir(parents=True, exist_ok=True)
    path = job_dir / f"upload{suffix}"
    size = 0
    with path.open("wb") as f:
        while chunk := await file.read(1 << 20):
            size += len(chunk)
            if size > MAX_UPLOAD_BYTES:
                f.close()
                shutil.rmtree(job_dir, ignore_errors=True)
                raise HTTPException(413, f"File too large (limit {MAX_UPLOAD_BYTES >> 20} MB).")
            f.write(chunk)
    return _start(_upload_job, path)


@app.get("/api/jobs/{job_id}")
def job(job_id: str) -> dict:
    if job_id not in jobs:
        raise HTTPException(404, "Unknown or expired job.")
    return jobs[job_id]


@app.get("/files/{job_id}/{name}")
def files(job_id: str, name: str) -> FileResponse:
    # `jobs` membership + a bare file name stop anyone reading outside the job folder.
    if job_id not in jobs or name != Path(name).name:
        raise HTTPException(404)
    path = DATA_DIR / job_id / name
    if not path.is_file():
        raise HTTPException(404)
    return FileResponse(path)


@app.get("/healthz")
def health() -> dict:
    return {"ok": True}


app.mount("/static", StaticFiles(directory=Path(__file__).parent / "static"), name="static")


@app.get("/about", response_class=HTMLResponse)
def about() -> str:
    return (Path(__file__).parent / "about.html").read_text(encoding="utf-8")


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return (Path(__file__).parent / "index.html").read_text(encoding="utf-8")
