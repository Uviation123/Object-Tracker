"""Matplotlib charts. Stage 1 adds the synthetic-throw plot; stage 8 adds results charts.

One shared style keeps every chart in the README looking like one set:
a fixed color per meaning (blue = truth, orange = measurements, ...),
thin lines, light gridlines and a legend whenever there are 2+ series.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.ticker

import matplotlib.pyplot as plt
import numpy as np

from .synthetic import SyntheticThrow

# Fixed color per *meaning*, reused in every chart (never cycled).
COLORS = {
    "truth": "#2a78d6",      # blue
    "measured": "#eb6834",   # orange
    "filtered": "#1baf7a",   # aqua   (Kalman output, stage 3+)
    "predicted": "#6250d6",  # violet (look-ahead, stage 5+)
    "missed": "#898781",     # muted grey
}
INK, INK_2, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7", "#fcfcfb"


def apply_style() -> None:
    # Set matplotlib's global rcParams to the project look (colors, grid, fonts).
    #
    # Parameters: none.
    # Input: nothing (call before creating a figure).
    # Output: nothing returned; matplotlib's global style is changed.
    matplotlib.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK_2, "axes.titlecolor": INK,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "xtick.color": INK_2, "ytick.color": INK_2, "text.color": INK,
        "lines.linewidth": 2.0, "legend.frameon": False,
        "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"],
        "axes.titleweight": "bold", "axes.titlesize": 11, "axes.titlelocation": "left",
    })


def plot_synthetic(throw: SyntheticThrow, save_path: str | Path | None = None) -> plt.Figure:
    # Left: the throw in world coordinates. Right: measurement error over time.
    #
    # Parameters:
    #     throw:     the SyntheticThrow to plot (from generate_throw()).
    #     save_path: where to write the PNG; parent folders are created.
    #                None = don't save, just return the figure.
    # Input: a simulated throw and an optional output file path.
    # Output: the matplotlib Figure (the caller shows or closes it).
    apply_style()
    fig, (ax_path, ax_err) = plt.subplots(1, 2, figsize=(12, 4.6),
                                          gridspec_kw={"width_ratios": [1.5, 1]})
    det, miss = throw.detected, ~throw.detected

    # --- trajectory
    ax_path.plot(*throw.meas[det].T, "o", ms=3, color=COLORS["measured"], alpha=0.45, mew=0,
                 label=f"Detections ({det.sum()})", zorder=2)
    ax_path.plot(*throw.true_pos.T, color=COLORS["truth"], lw=1.5, label="True path", zorder=3)
    ax_path.plot(*throw.true_pos[miss].T, "x", ms=6, mew=1.5, color=COLORS["missed"],
                 label=f"Missed frames ({miss.sum()})", zorder=4)
    w_m, h_m = (throw.scale.px_to_m(p) for p in throw.frame_size_px)
    ax_path.add_patch(plt.Rectangle((0, 0), w_m, h_m, fill=False, ls="--", lw=1,
                                    ec=COLORS["missed"]))
    ax_path.text(w_m, h_m, " camera frame", va="top", ha="right", color=INK_2, fontsize=8)
    ax_path.set(xlabel="x (m)", ylabel="height (m)", aspect="equal",
                title=f"Synthetic throw · {throw.fps:g} fps · {throw.n_frames} frames")
    ax_path.legend(loc="lower center", fontsize=8)

    # --- measurement error (what the Kalman filter will have to smooth out)
    err_cm = np.linalg.norm(throw.meas - throw.true_pos, axis=1) * 100   # NaN where missed
    ax_err.plot(throw.t, err_cm, color=COLORS["measured"], lw=1.2, label="Detection error")
    for t_miss in throw.t[miss]:
        ax_err.axvspan(t_miss - throw.dt / 2, t_miss + throw.dt / 2, color=GRID, lw=0)
    ax_err.plot([], [], "s", color=GRID, label="Missed frame")       # legend proxy
    ax_err.set(xlabel="time (s)", ylabel="error (cm)", ylim=(0, None),
               title=f"Detection error · mean {np.nanmean(err_cm):.2f} cm")
    ax_err.legend(loc="upper right", fontsize=8)

    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=130)
    return fig


def plot_kalman(throw: SyntheticThrow, result: dict[str, np.ndarray],
                gravity: float = 9.81, save_path: str | Path | None = None) -> plt.Figure:
    # Four panels showing what the Kalman filter does to a synthetic throw.
    #   top-left:     the path: truth vs raw detections vs filtered estimate
    #   top-right:    position error over time, raw detections vs filter
    #   bottom-left:  the filter's own estimate of gravity (ay) converging
    #   bottom-right: how unsure the filter is (1 sigma), growing in gaps
    #
    # Parameters:
    #     throw:     the SyntheticThrow that was filtered.
    #     result:    the dict returned by kalman.filter_throw(throw, cfg).
    #     gravity:   true gravity in m/s^2, drawn as the reference line.
    #     save_path: where to write the PNG; None = don't save.
    # Input: a throw, the filter's output for it and an optional file path.
    # Output: the matplotlib Figure (the caller shows or closes it).
    apply_style()
    fig, ((ax_path, ax_err), (ax_g, ax_sig)) = plt.subplots(2, 2, figsize=(12, 8.4))
    det, miss = throw.detected, ~throw.detected
    pos, active = result["pos"], result["active"]

    def shade_gaps(ax):
        # Grey bands behind frames where the detector found nothing.
        for t_miss in throw.t[miss & throw.in_frame]:
            ax.axvspan(t_miss - throw.dt / 2, t_miss + throw.dt / 2, color=GRID, lw=0)

    # --- path
    ax_path.plot(*throw.meas[det].T, "o", ms=3, color=COLORS["measured"], alpha=0.4, mew=0,
                 label="Detections", zorder=2)
    ax_path.plot(*throw.true_pos.T, color=COLORS["truth"], lw=1.5, label="True path", zorder=3)
    ax_path.plot(*pos[active].T, color=COLORS["filtered"], lw=1.8, label="Kalman estimate", zorder=4)
    ax_path.set(xlabel="x (m)", ylabel="height (m)", aspect="equal", title="Path")
    ax_path.legend(loc="lower center", fontsize=8)

    # --- error
    raw_cm = np.linalg.norm(throw.meas - throw.true_pos, axis=1) * 100
    filt_cm = np.linalg.norm(pos - throw.true_pos, axis=1) * 100
    shade_gaps(ax_err)
    ax_err.plot(throw.t, raw_cm, color=COLORS["measured"], lw=1.0, alpha=0.7, label="Raw detection")
    ax_err.plot(throw.t, filt_cm, color=COLORS["filtered"], lw=1.8, label="Kalman estimate")
    ax_err.set(xlabel="time (s)", ylabel="position error (cm)", ylim=(0, None),
               title=f"Error · raw {np.nanmean(raw_cm):.2f} cm → filtered "
                     f"{np.nanmean(filt_cm[len(filt_cm) // 5:]):.2f} cm (after warm-up)")
    ax_err.legend(loc="upper right", fontsize=8)

    # --- learned gravity
    shade_gaps(ax_g)
    ax_g.axhline(-gravity, color=COLORS["truth"], lw=1.2, ls="--", label=f"True gravity (-{gravity})")
    ax_g.plot(throw.t, result["acc"][:, 1], color=COLORS["filtered"], lw=1.8, label="Estimated ay")
    ax_g.set(xlabel="time (s)", ylabel="vertical acceleration (m/s²)",
             ylim=(-gravity * 2.2, gravity * 0.6), title="Learned gravity")
    ax_g.legend(loc="lower right", fontsize=8)

    # --- uncertainty
    shade_gaps(ax_sig)
    ax_sig.semilogy(throw.t, result["sigma"][:, 0] * 100, color=COLORS["filtered"], lw=1.8,
                    label="Filter uncertainty (1σ)")
    ax_sig.set(xlabel="time (s)", ylabel="position σ (cm)",
               title="Uncertainty grows while the ball is hidden")
    ax_sig.set_yticks([0.4, 0.6, 1, 2, 3])
    ax_sig.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax_sig.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax_sig.legend(loc="upper right", fontsize=8)

    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=130)
    return fig


def plot_gimbal(step: np.ndarray, cmd_t: float, chase: dict[str, np.ndarray],
                delay_ms: float, slew_dps: float, save_path: str | Path | None = None) -> plt.Figure:
    # Three panels showing the two gimbal limits (delay and slew).
    #   left:   step response: command a 30 deg turn, watch the delay then the ramp
    #   middle: chasing the ball, pan angle: the gimbal lags the ball
    #   right:  chasing the ball, tilt angle
    #
    # Parameters:
    #     step:     (N, 3) array of (time, pan, tilt) from commanding one big turn.
    #     cmd_t:    time the step command was issued, in seconds.
    #     chase:    dict with t, ball_pan, ball_tilt, gim_pan, gim_tilt (each (N,)).
    #     delay_ms: gimbal command delay, for the title.
    #     slew_dps: gimbal max turn speed, for the title.
    #     save_path: where to write the PNG; None = don't save.
    # Input: simulated gimbal logs and the settings that produced them.
    # Output: the matplotlib Figure (the caller shows or closes it).
    apply_style()
    fig, (ax_s, ax_p, ax_t) = plt.subplots(1, 3, figsize=(15, 4.4))

    ax_s.axvline(cmd_t, color=COLORS["missed"], lw=1, ls=":")
    ax_s.axvline(cmd_t + delay_ms / 1000, color=COLORS["missed"], lw=1, ls=":")
    ax_s.plot(step[:, 0], np.where(step[:, 0] >= cmd_t, 30.0, 0.0), color=COLORS["truth"], lw=1.4,
              label="Commanded pan")
    ax_s.plot(step[:, 0], step[:, 1], color=COLORS["filtered"], label="Gimbal pan")
    ax_s.set(xlabel="time (s)", ylabel="pan (deg)",
             title=f"Step response · {delay_ms:g} ms delay, {slew_dps:g}°/s limit")
    ax_s.legend(loc="lower right", fontsize=8)

    for ax, key, name in ((ax_p, "pan", "Pan"), (ax_t, "tilt", "Tilt")):
        ax.plot(chase["t"], chase[f"ball_{key}"], color=COLORS["truth"], lw=1.4, label="Ball direction")
        ax.plot(chase["t"], chase[f"gim_{key}"], color=COLORS["filtered"], label="Gimbal (chasing)")
        lag = np.nanmean(np.abs(chase[f"ball_{key}"] - chase[f"gim_{key}"]))
        ax.set(xlabel="time (s)", ylabel=f"{key} (deg)", title=f"{name} · mean lag {lag:.2f}°")
        ax.legend(loc="best", fontsize=8)

    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=130)
    return fig


def plot_aim(log: dict[str, np.ndarray], hit_radius_deg: float, delay_ms: float, lead_ms: float,
             save_path: str | Path | None = None) -> plt.Figure:
    # Chase vs predict: pan, tilt and angular error over time.
    #
    # Parameters:
    #     log:            dict with t, ball (N,2), chase (N,2), predict (N,2) (pan, tilt
    #                     in degrees; NaN where unknown) and err_chase, err_predict (N,).
    #     hit_radius_deg: the ball's angular radius, drawn as the "on target" band.
    #     delay_ms:       gimbal delay, for the title.
    #     lead_ms:        predict mode's look-ahead, for the title.
    #     save_path:      where to write the PNG; None = don't save.
    # Input: per-frame logs of both gimbals and the ball.
    # Output: the matplotlib Figure (the caller shows or closes it).
    apply_style()
    fig, (ax_p, ax_t, ax_e) = plt.subplots(1, 3, figsize=(15, 4.4))
    t = log["t"]
    for ax, k, name in ((ax_p, 0, "Pan"), (ax_t, 1, "Tilt")):
        ax.plot(t, log["ball"][:, k], color=COLORS["truth"], lw=1.4, label="Ball direction")
        ax.plot(t, log["chase"][:, k], color=COLORS["measured"], lw=1.6, label="Chase")
        ax.plot(t, log["predict"][:, k], color=COLORS["predicted"], lw=1.6, label="Predict")
        ax.set(xlabel="time (s)", ylabel=f"{name.lower()} (deg)", title=name)
        ax.legend(loc="best", fontsize=8)
    mc, mp = np.nanmean(log["err_chase"]), np.nanmean(log["err_predict"])
    ax_e.axhspan(0, hit_radius_deg, color=GRID, lw=0, label="On target (within ball radius)")
    ax_e.plot(t, log["err_chase"], color=COLORS["measured"], lw=1.6, label=f"Chase · mean {mc:.2f}°")
    ax_e.plot(t, log["err_predict"], color=COLORS["predicted"], lw=1.6, label=f"Predict · mean {mp:.2f}°")
    ax_e.set(xlabel="time (s)", ylabel="angle to ball (deg)", ylim=(0, None),
             title=f"Aiming error · {delay_ms:g} ms delay, {lead_ms:g} ms look-ahead")
    ax_e.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=130)
    return fig


def plot_results(log: dict[str, np.ndarray], stats: dict, gravity: float = 9.81,
                 save_path: str | Path | None = None) -> plt.Figure:
    # The headline numbers: hit rate per mode, and the filter's gravity estimate.
    #
    # Parameters:
    #     log:       the pipeline log (uses t and acc).
    #     stats:     {mode: AimStats} for "chase" and "predict".
    #     gravity:   reference value in m/s^2.
    #     save_path: where to write the PNG; None = don't save.
    # Input: the run's log and summary.
    # Output: the matplotlib Figure (the caller shows or closes it).
    apply_style()
    fig, (ax_h, ax_g) = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw={"width_ratios": [1, 2]})
    rates = [np.nan_to_num(stats[m].hit_rate) * 100 for m in ("chase", "predict")]
    bars = ax_h.bar(["Chase", "Predict"], rates, color=[COLORS["measured"], COLORS["predicted"]], width=0.6)
    ax_h.bar_label(bars, fmt="%.0f%%", padding=3)
    ax_h.set(ylabel="frames on target (%)", ylim=(0, 110), title="Hit rate")

    ax_g.axhline(-gravity, color=COLORS["truth"], lw=1.2, ls="--", label=f"Gravity (-{gravity})")
    ax_g.plot(log["t"], log["acc"][:, 1], color=COLORS["filtered"], label="Estimated ay")
    ax_g.set(xlabel="time (s)", ylabel="vertical acceleration (m/s²)",
             ylim=(-gravity * 2.2, gravity * 0.6), title="Learned gravity")
    ax_g.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=130)
    return fig
