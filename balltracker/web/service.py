"""One function per thing the website can do. No web code in here.

Both jobs reuse the existing `aim` pipeline (the same code the CLI runs), so the
website and the command line can never disagree. Each job writes into its own
folder and returns the file names plus the printed report.
"""

from __future__ import annotations

import contextlib
import io
import random
import shutil
import subprocess
from argparse import Namespace
from dataclasses import replace
from pathlib import Path

from ..config import Config, default_config

MAX_SECONDS = 15.0          # longer uploads are refused: detection is the slow part
MAX_FRAMES = 1800           # 15 s at 120 fps
MAX_SIDE_PX = 1280          # bigger frames are refused rather than silently resized


class JobError(Exception):
    """A problem the visitor can fix (bad file, too long ...). The message is shown to them."""


def random_throw_config(seed: int | None = None) -> Config:
    # A fake throw with a random path: launch speed and angle (and noise) vary,
    # so every click gives a different arc. The ranges keep the ball in frame
    # most of the time (frame is 5.1 m x 2.9 m, ball starts near the left edge).
    #
    # Parameters:
    #     seed: makes the throw repeatable; None picks a fresh one.
    # Output: a full Config whose synthetic section is randomised.
    seed = random.randrange(1_000_000) if seed is None else seed
    rng = random.Random(seed)
    cfg = default_config()
    syn = replace(cfg.synthetic,
                  seed=seed,
                  launch_speed_mps=rng.uniform(4.5, 7.5),
                  launch_angle_deg=rng.uniform(35.0, 70.0),
                  start_pos_m=(rng.uniform(0.2, 0.8), rng.uniform(0.8, 1.5)),
                  drag_per_m=rng.uniform(0.0, 0.04))
    return replace(cfg, synthetic=syn)


def _args(out: Path, video: str | None, render: Path) -> Namespace:
    # The flags `run_aim` reads, set the way the CLI would set them.
    return Namespace(video=video, out=str(out), render=str(render), no_show=True, px_per_m=None,
                     playback_fps=None, label_data=None, fps=None, seed=None)


def _ffmpeg() -> str | None:
    # A system ffmpeg if there is one, else the binary bundled with the imageio-ffmpeg
    # pip package, so the same code works on a laptop and in the Docker image.
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def _to_h264(src: Path) -> Path:
    # OpenCV writes mp4v, which browsers will not play. Re-encode to H.264 with ffmpeg.
    ffmpeg = _ffmpeg()
    if not ffmpeg:
        return src
    dst = src.with_name(src.stem + "_web.mp4")
    done = subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", str(src), "-c:v", "libx264",
                           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(dst)])
    if done.returncode != 0:
        return src
    src.unlink()
    return dst


def check_video(path: Path) -> None:
    # Refuse files OpenCV can't read or that are too big to process quickly.
    #
    # Parameters:
    #     path: the saved upload.
    # Output: None; raises JobError with a friendly message otherwise.
    import cv2

    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise JobError("Could not read that file as a video. Try an .mp4 or .mov.")
        n = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        w, h = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    finally:
        cap.release()
    if max(w, h) > MAX_SIDE_PX:
        raise JobError(f"Video is {int(w)}x{int(h)}; the limit is {MAX_SIDE_PX} px on the long side.")
    if n > MAX_FRAMES or (n / fps) > MAX_SECONDS:
        raise JobError(f"Video is too long: the limit is {MAX_SECONDS:g} seconds.")


def _run(cfg: Config, args: Namespace, out: Path) -> dict:
    # Run the aim command, capture what it prints, and list what it produced.
    from ..__main__ import run_aim

    out.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = run_aim(cfg, args)
    # Drop the "saved to <server path>" lines; visitors don't need our folder names.
    report = "".join(line for line in buf.getvalue().splitlines(keepends=True)
                     if not line.startswith(("Video saved", "Plot saved")))
    if code != 0:
        raise JobError("The video had no readable frames." if args.video else "The simulation failed.")
    video = _to_h264(Path(args.render))
    stem = Path(args.video).stem if args.video else "synthetic"
    return {"report": report, "video": video.name,
            "charts": [p.name for p in (out / f"aim_{stem}.png", out / f"results_{stem}.png") if p.exists()]}


def run_random_throw(out: Path, seed: int | None = None) -> dict:
    # Job 1: generate a random throw and track it.
    #
    # Parameters:
    #     out:  this job's own folder (created if missing).
    #     seed: optional, for a repeatable throw.
    # Output: {"report": text, "video": file name, "charts": [file names]}; files are inside `out`.
    cfg = random_throw_config(seed)
    return _run(cfg, _args(out, None, out / "synthetic_side_by_side.mp4"), out)


def run_uploaded_video(video: Path, out: Path) -> dict:
    # Job 2: track a ball in an uploaded clip.
    #
    # Parameters:
    #     video: the saved upload; checked before the slow part.
    #     out:   this job's own folder.
    # Output: same shape as run_random_throw. Raises JobError on a bad file.
    check_video(video)
    return _run(default_config(), _args(out, str(video), out / f"{video.stem}_side_by_side.mp4"), out)


def run_radar_throw(out: Path, seed: int | None = None) -> dict:
    # Job 3: the SIMULATED radar watching a random throw. Produces the camera |
    # range-Doppler | radar-screen video, plus the accuracy and tracking charts.
    #
    # Parameters:
    #     out:  this job's own folder (created if missing).
    #     seed: optional, for a repeatable throw.
    # Output: same shape as run_random_throw.
    from ..__main__ import run_radar_charts, run_radar_show, run_radar_track

    cfg = random_throw_config(seed)
    out.mkdir(parents=True, exist_ok=True)
    args = Namespace(out=str(out), no_show=True, substeps=6, frame=8)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        for step in (run_radar_track, run_radar_charts, run_radar_show):
            if step(cfg, args) != 0:
                raise JobError("The radar simulation failed.")
    report = "".join(line for line in buf.getvalue().splitlines(keepends=True)
                     if not line.startswith(("Video saved", "Plot saved", "Snapshot saved")))
    video = _to_h264(out / "radar_view.mp4")
    return {"report": report, "video": video.name,
            "charts": [n for n in ("radar_track.png", "radar_charts.png") if (out / n).exists()]}
