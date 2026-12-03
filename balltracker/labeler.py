"""Stage 7: hand-label the ball to get ground truth.

    python -m balltracker label data/videos/1.mp4 --count 100

For each chosen frame, click the ball's CENTRE, then any point on its EDGE
(that gives the radius, which the hit-rate metric needs).

    n / space  next frame          b  back
    v          ball not visible    r  redo this frame
    q          save and quit       (also saved after every change)

The detector's answer is deliberately NOT drawn: if you could see it, you would
tend to click where it says, and the "ground truth" would no longer be an
independent check on it.

Frames you never decide on are simply left out of the file. "Not visible" IS
recorded, because it is a fact about the frame (a detection there is false).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np

WINDOW = "label: click centre then edge | n next, b back, v not visible, r redo, q quit"


def labels_path(video_path: str, folder: str = "data/labels") -> Path:
    # Where a video's labels live: <folder>/<video name>.json.
    #
    # Input: a video path and a folder.
    # Output: the Path of its label file (may not exist yet).
    return Path(folder) / f"{Path(video_path).stem}.json"


def choose_frames(start: int, end: int, count: int) -> list[int]:
    # Pick up to `count` frame numbers spread evenly over [start, end].
    #
    # Spreading them out samples the whole flight; labelling 100 consecutive
    # slow-mo frames would only cover a fraction of a second.
    #
    # Input: first and last frame (inclusive) and how many are wanted.
    # Output: a sorted list of distinct ints. Raises ValueError for an empty
    #         range or count < 1.
    if end < start or count < 1:
        raise ValueError("need start <= end and count >= 1")
    n = min(count, end - start + 1)
    return sorted({int(round(f)) for f in np.linspace(start, end, n)})


class LabelSession:
    """Which frame we are on and what has been labelled. No window code here,
    so it can be unit-tested.

    labels maps frame number -> {"u", "v", "r"} in pixels, or None for
    "ball not visible"."""

    def __init__(self, frames: list[int], labels: dict[int, dict | None] | None = None):
        # Input: the frames to visit and any labels from an earlier run.
        # Output: a session positioned at the first frame not yet labelled.
        self.frames = list(frames)
        self.labels = dict(labels or {})
        self.index = next((i for i, f in enumerate(self.frames) if f not in self.labels), 0)
        self.centre: tuple[float, float] | None = None    # first click, waiting for the edge

    @property
    def frame(self) -> int:
        # The frame number currently shown.
        return self.frames[self.index]

    def click(self, u: float, v: float) -> bool:
        # First click = centre, second = a point on the edge. A click on an
        # already-labelled frame starts that frame over.
        #
        # Input: a pixel position.
        # Output: True if this click completed a label (so it should be saved).
        if self.centre is None:
            self.labels.pop(self.frame, None)
            self.centre = (float(u), float(v))
            return False
        radius = math.hypot(u - self.centre[0], v - self.centre[1])
        if radius < 1.0:                       # double-click on the same spot
            return False
        self.labels[self.frame] = {"u": self.centre[0], "v": self.centre[1], "r": radius}
        self.centre = None
        return True

    def not_visible(self) -> None:
        # Record that the ball can't be seen in this frame, then move on.
        self.labels[self.frame] = None
        self.step(1)

    def redo(self) -> None:
        # Forget this frame's label and any half-finished click.
        self.labels.pop(self.frame, None)
        self.centre = None

    def step(self, delta: int) -> None:
        # Move forward (+1) or back (-1), stopping at the ends.
        self.index = min(max(self.index + delta, 0), len(self.frames) - 1)
        self.centre = None


def save_labels(path: str | Path, video: str, labels: dict[int, dict | None]) -> None:
    # Write the label file (JSON object keys must be strings).
    #
    # Input: the output path, the video's name and the labels.
    # Output: nothing; writes the file, creating parent folders.
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"video": Path(video).name,
            "frames": {str(k): labels[k] for k in sorted(labels)}}
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
    tmp.replace(path)                      # a crash mid-write can't destroy old labels


def load_labels(path: str | Path) -> dict[int, dict | None]:
    # Read a label file written by save_labels.
    #
    # Input: a file path.
    # Output: {frame number: label or None}; empty if the file doesn't exist.
    path = Path(path)
    if not path.exists():
        return {}
    return {int(k): v for k, v in json.loads(path.read_text(encoding="utf-8"))["frames"].items()}


def run_labeler(video_path: str, count: int = 100, start: int = 0, end: int | None = None) -> int:
    # Open the labelling window.
    #
    # Input: the video, how many frames to label and the frame range to sample.
    # Output: exit code (0 = success, 1 = couldn't open the video or bad range).
    #         Writes data/labels/<video>.json.
    cap = cv2.VideoCapture(video_path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not cap.isOpened() or n <= 0:
        print(f"Could not open {video_path}")
        return 1
    try:
        frames = choose_frames(max(start, 0), n - 1 if end is None else min(end, n - 1), count)
    except ValueError as exc:
        print(f"Bad frame range (video has {n} frames): {exc}")
        return 1

    path = labels_path(video_path)
    session = LabelSession(frames, load_labels(path))

    def save() -> None:
        save_labels(path, video_path, session.labels)

    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN and session.click(x, y):
            save()

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(WINDOW, on_mouse)
    shown, image = None, None
    while True:
        if session.frame != shown:
            cap.set(cv2.CAP_PROP_POS_FRAMES, session.frame)
            ok, image = cap.read()
            if not ok:
                print(f"Could not read frame {session.frame}")
                break
            shown = session.frame
        view = image.copy()
        label = session.labels.get(session.frame)
        status = "unlabelled"
        if session.centre is not None:
            cv2.drawMarker(view, tuple(map(int, session.centre)), (0, 255, 0), cv2.MARKER_CROSS, 8, 1)
            status = "now click the edge"
        elif label is not None:
            centre = (int(label["u"]), int(label["v"]))
            cv2.circle(view, centre, int(round(label["r"])), (0, 255, 0), 1)
            cv2.drawMarker(view, centre, (0, 255, 0), cv2.MARKER_CROSS, 8, 1)
            status = "labelled"
        elif session.frame in session.labels:
            status = "not visible"
        done = sum(f in session.labels for f in session.frames)
        text = f"{session.index + 1}/{len(frames)} (frame {session.frame}) {status} | {done} done"
        cv2.putText(view, text, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow(WINDOW, view)

        key = cv2.waitKey(20) & 0xFF
        if key == ord("q") or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            break
        if key in (ord("n"), ord(" ")):
            session.step(1)
        elif key == ord("b"):
            session.step(-1)
        elif key == ord("v"):
            session.not_visible()
            save()
        elif key == ord("r"):
            session.redo()
            save()
    cap.release()
    cv2.destroyAllWindows()
    save()
    visible = sum(v is not None for v in session.labels.values())
    print(f"Saved {len(session.labels)} labelled frames ({visible} with the ball visible) to {path}")
    return 0
