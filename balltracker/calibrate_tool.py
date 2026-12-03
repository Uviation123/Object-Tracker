"""Click-to-calibrate window: click two points a known distance apart.

    python -m balltracker calibrate data/videos/1.mp4 --length-m 0.2794

Click the two ends of the object (e.g. the long edge of a sheet of paper), press
Enter to accept, r to redo, q to cancel. Use the slider to find a clear frame.
"""

from __future__ import annotations

import cv2

WINDOW = "calibrate: click 2 points, Enter = accept, r = redo, q = cancel"


def pick_two_points(video_path: str, start_frame: int = 0) -> tuple[tuple[float, float], tuple[float, float]] | None:
    # Show a frame and let the user click two points.
    #
    # Parameters:
    #     video_path:  path to the video.
    #     start_frame: first frame to show (the slider can change it).
    # Input: a video path.
    # Output: ((u1, v1), (u2, v2)) in pixels, or None if cancelled or the video
    #         couldn't be opened.
    cap = cv2.VideoCapture(video_path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not cap.isOpened() or n <= 0:
        print(f"Could not open {video_path}")
        return None
    points: list[tuple[float, float]] = []

    def on_mouse(event, x, y, *_):
        # Collect up to two left-clicks.
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 2:
            points.append((float(x), float(y)))

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(WINDOW, on_mouse)
    cv2.createTrackbar("frame", WINDOW, min(start_frame, max(n - 1, 0)), max(n - 1, 1), lambda _: None)
    result = None
    while True:
        cap.set(cv2.CAP_PROP_POS_FRAMES, cv2.getTrackbarPos("frame", WINDOW))
        ok, frame = cap.read()
        if not ok:
            break
        for p in points:
            cv2.circle(frame, (int(p[0]), int(p[1])), 5, (0, 255, 0), -1)
        if len(points) == 2:
            cv2.line(frame, tuple(map(int, points[0])), tuple(map(int, points[1])), (0, 255, 0), 1)
            d = ((points[1][0] - points[0][0]) ** 2 + (points[1][1] - points[0][1]) ** 2) ** 0.5
            cv2.putText(frame, f"{d:.1f} px  (Enter to accept)", (12, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow(WINDOW, frame)
        key = cv2.waitKey(30) & 0xFF
        if key == ord("r"):
            points.clear()
        elif key == ord("q"):
            break
        elif key in (13, 10) and len(points) == 2:
            result = (points[0], points[1])
            break
    cap.release()
    cv2.destroyAllWindows()
    return result
