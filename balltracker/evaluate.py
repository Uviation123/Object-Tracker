"""Stage 9: score a run against hand labels (ground truth).

Without labels, "error" is measured against the detector's own output, so a
detector that locks onto the wrong object still looks fine. Here every number
is measured against what a person clicked.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .aiming import MODES
from .calibration import PixelScale
from .gimbal import CameraModel, angle_distance_deg
from .metrics import AimStats, ErrorStats, aim_stats, error_stats, prediction_error_cm


@dataclass(frozen=True)
class Evaluation:
    visible: int                    # labelled frames with the ball visible
    hidden: int                     # labelled "not visible"
    found: int                      # visible frames where the detector reported something
    correct: int                    # ...and its centre was inside the labelled ball
    false_alarms: int               # hidden frames where the detector reported something
    centre_err_px: ErrorStats       # detector centre vs label, correct detections only
    aim: dict[str, AimStats]        # gimbal vs label, per mode
    forecast_cm: ErrorStats         # Kalman forecast vs label
    hold_cm: ErrorStats             # "ball stays put" baseline vs label


def evaluate(log: dict[str, np.ndarray], labels: dict[int, dict | None], camera: CameraModel,
             scale: PixelScale, shift: int) -> Evaluation:
    # Compare a pipeline log with hand labels.
    #
    # Parameters:
    #     log:    from run_pipeline on a real video (truth_m holds the DETECTIONS).
    #     labels: {frame number: {"u","v","r"} or None for not visible}.
    #             Frame numbers past the end of the log are ignored.
    #     camera: pixels -> angles.
    #     scale:  pixels <-> metres.
    #     shift:  forecast horizon in frames.
    # Input: one run and its labels.
    # Output: an Evaluation.
    n = len(log["t"])
    detected_px = scale.to_pixels(log["truth_m"])
    truth_m = np.full((n, 2), np.nan)
    radius = np.full(n, np.nan)
    errors = {m: np.full(n, np.nan) for m in MODES}
    centre_err = []
    visible = hidden = found = false_alarms = 0

    for i, label in labels.items():
        if not 0 <= i < n:
            continue
        seen = not np.isnan(detected_px[i, 0])
        if label is None:
            hidden += 1
            false_alarms += seen
            continue
        visible += 1
        truth_m[i] = scale.to_world(np.array([label["u"], label["v"]]))
        radius[i] = camera.angular_radius_deg(label["r"])
        direction = camera.pixel_to_angles(label["u"], label["v"])
        for m in MODES:
            if not np.isnan(log[m][i, 0]):
                errors[m][i] = angle_distance_deg(direction, tuple(log[m][i]))
        if seen:
            found += 1
            d = float(np.hypot(detected_px[i, 0] - label["u"], detected_px[i, 1] - label["v"]))
            if d <= label["r"]:
                centre_err.append(d)

    return Evaluation(
        visible, hidden, found, len(centre_err), int(false_alarms), error_stats(np.array(centre_err)),
        {m: aim_stats(errors[m], radius) for m in MODES},
        error_stats(prediction_error_cm(log["pred_m"], truth_m, shift)),
        error_stats(prediction_error_cm(log["hold_m"], truth_m, shift)),
    )


def format_report(ev: Evaluation) -> str:
    # Input: an Evaluation. Output: a printable multi-line summary.
    lines = [f"\nAgainst hand labels ({ev.visible} frames with the ball, {ev.hidden} without)",
             f"  Detector  found the ball in {ev.correct} of {ev.visible}; "
             f"wrong object in {ev.found - ev.correct}; false alarms {ev.false_alarms} of {ev.hidden}"]
    if ev.correct:
        lines.append(f"            centre error median {ev.centre_err_px.median:.1f} px")
    for m, st in ev.aim.items():
        lines.append(f"  {m:<8}  " + (f"hit rate {st.hit_rate:4.0%} of {st.n} frames, median error "
                                      f"{st.median_deg:.2f} deg" if st.n else "no frames to score"))
    for name, st in (("Kalman", ev.forecast_cm), ("hold", ev.hold_cm)):
        lines.append(f"  forecast {name:<7}" + (f"median {st.median:.1f} cm ({st.n} forecasts)"
                                                if st.n else "no labelled frame pairs to score"))
    return "\n".join(lines)
