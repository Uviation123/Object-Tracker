"""Interactive HSV range tuner: slide until only the ball is white in the mask.

    python -m balltracker hsv data/videos/1.mp4

Left = the frame, right = the colour mask. When you press q it prints the
numbers to paste into DetectionConfig (or pass as --hsv-lower / --hsv-upper).
"""

from __future__ import annotations

import cv2
import numpy as np

from .config import DetectionConfig

WINDOW = "hsv tuner (q = quit and print values)"


def run_hsv_tool(video_path: str, cfg: DetectionConfig) -> int:
    # Open a window with trackbars to tune the HSV range on a video.
    #
    # Parameters:
    #     video_path: path to the video file.
    #     cfg:        starting values for the sliders.
    # Input: a video path and the current detection config.
    # Output: exit code as an int (0 = success, 1 = video couldn't be opened).
    #         Prints the tuned values on exit.
    cap = cv2.VideoCapture(video_path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not cap.isOpened() or n <= 0:
        print(f"Could not open {video_path}")
        return 1

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    names = [("H low", cfg.hsv_lower[0], 179), ("S low", cfg.hsv_lower[1], 255),
             ("V low", cfg.hsv_lower[2], 255), ("H high", cfg.hsv_upper[0], 179),
             ("S high", cfg.hsv_upper[1], 255), ("V high", cfg.hsv_upper[2], 255)]
    for name, start, top in names:
        cv2.createTrackbar(name, WINDOW, start, top, lambda _: None)
    cv2.createTrackbar("frame", WINDOW, 0, max(n - 1, 1), lambda _: None)

    while True:
        cv2.setTrackbarPos("frame", WINDOW, cv2.getTrackbarPos("frame", WINDOW))
        cap.set(cv2.CAP_PROP_POS_FRAMES, cv2.getTrackbarPos("frame", WINDOW))
        ok, frame = cap.read()
        if not ok:
            break
        lo = np.array([cv2.getTrackbarPos(k, WINDOW) for k in ("H low", "S low", "V low")])
        hi = np.array([cv2.getTrackbarPos(k, WINDOW) for k in ("H high", "S high", "V high")])
        mask = cv2.inRange(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV), lo, hi)
        both = np.hstack([frame, cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)])
        cv2.imshow(WINDOW, both)
        if cv2.waitKey(30) & 0xFF == ord("q"):
            print(f"hsv_lower = {tuple(int(x) for x in lo)}")
            print(f"hsv_upper = {tuple(int(x) for x in hi)}")
            print("Red ball? Tune the low-hue end (H near 0) first, then run again for H near 179"
                  " and use the result as hsv_lower2 / hsv_upper2.")
            break
    cap.release()
    cv2.destroyAllWindows()
    return 0
