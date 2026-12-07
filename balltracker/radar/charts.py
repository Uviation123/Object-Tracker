"""R8: matplotlib charts of what the SIMULATED radar reported versus the truth."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from ..config import RadarConfig, RadarSceneConfig
from ..plots import COLORS, GRID, INK_2, apply_style
from .interface import RadarFrame
from .params import RadarParams
from .scene import BallTrack3D, true_polar


def compare_with_truth(frames: list[RadarFrame], track: BallTrack3D, scene: RadarSceneConfig) -> dict[str, np.ndarray]:
    # Line up each frame's strongest detection with the true ball state at the same moment.
    #
    # Parameters:
    #     frames: RadarFrames from any RadarSource (detections carry their own timestamps).
    #     track:  the ball's true 3D path.
    #     scene:  uses radar_pos_m.
    # Input: radar output and the truth behind it.
    # Output: dict of (K,) arrays, one entry per frame: t (frame start), and
    #         det_range / det_speed / det_angle (NaN where nothing was detected) and
    #         true_range / true_speed / true_angle at the detection time (or the frame's
    #         mid-time when there is none). Speed positive = approaching; angles in degrees.
    keys = ("t", "det_range", "det_speed", "det_angle", "true_range", "true_speed", "true_angle")
    out = {k: [] for k in keys}
    for f in frames:
        det = max(f.detections, key=lambda d: d.snr_db) if f.detections else None
        t_truth = det.t if det else f.t + 0.00288                 # mid-frame time for the default timing
        state = track.state_at(min(max(t_truth, 0.0), track.duration))
        r, v, a = true_polar(state[0], state[1], scene.radar_pos_m)
        out["t"].append(f.t)
        out["true_range"].append(r), out["true_speed"].append(v), out["true_angle"].append(a)
        out["det_range"].append(det.range_m if det else np.nan)
        out["det_speed"].append(det.speed_mps if det else np.nan)
        out["det_angle"].append(det.angle_deg if det else np.nan)
    return {k: np.array(v, dtype=float) for k, v in out.items()}


def plot_radar_accuracy(cmp: dict[str, np.ndarray], params: RadarParams, rcfg: RadarConfig,
                        save_path: str | Path | None = None) -> plt.Figure:
    # Detected vs true range, speed and angle (top row) and the errors (bottom row).
    #
    # Parameters:
    #     cmp:       the dict from compare_with_truth.
    #     params:    derived numbers; one range / speed bin is drawn as a grey band on the error plots.
    #     rcfg:      uses angle_fft_size (one padded angle step).
    #     save_path: PNG to write; None = don't save.
    # Input: the comparison data.
    # Output: the matplotlib Figure (caller shows or closes it).
    apply_style()
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.6), sharex=True)
    angle_step = float(np.degrees(np.arcsin(2.0 / rcfg.angle_fft_size)))     # one zero-padded step at broadside
    specs = [("range", "Range", "m", 100.0, "cm", params.range_resolution_m),
             ("speed", "Speed toward radar", "m/s", 1.0, "m/s", params.speed_resolution_mps),
             ("angle", "Angle", "deg", 1.0, "deg", angle_step)]
    t = cmp["t"]
    for col, (key, title, unit, scale, err_unit, one_bin) in enumerate(specs):
        det, true = cmp[f"det_{key}"], cmp[f"true_{key}"]
        top, bot = axes[0, col], axes[1, col]
        top.plot(t, true, color=COLORS["truth"], label="truth")
        top.plot(t, det, "o", ms=4, color=COLORS["measured"], label="radar detection")
        miss = np.isnan(det)
        if miss.any():
            top.plot(t[miss], true[miss], "x", color=COLORS["missed"], label=f"missed ({miss.sum()})")
        top.set(title=title, ylabel=unit)
        err = (det - true) * scale
        rms = np.sqrt(np.nanmean(err ** 2))
        bot.axhspan(-one_bin * scale, one_bin * scale, color=GRID, lw=0, label="one bin")
        bot.axhline(0, color=INK_2, lw=0.8)
        bot.plot(t, err, "o-", ms=3, lw=1, color=COLORS["measured"])
        bot.set(title=f"{title} error · RMS {rms:.2f} {err_unit}", xlabel="time (s)", ylabel=f"error ({err_unit})")
    axes[0, 0].legend(fontsize=8)
    axes[1, 0].legend(fontsize=8, loc="upper right")
    fig.suptitle("SIMULATED radar: detections vs truth", x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=130)
    return fig
