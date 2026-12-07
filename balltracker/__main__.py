"""Command-line entry point:  python -m balltracker <command> [options]

Subcommands (like `git commit`, `git push`) keep each tool's options separate:
    track      run the full pipeline on a video file or the webcam
    synth      generate and plot a fake throw (no footage needed)
    kalman     run the Kalman filter on a fake throw and plot the result
    aim        compare chase vs predict aiming (fake throw or real video)
    gimbal     show the gimbal's delay and slew limit on a fake throw
    detect     run only the ball detector on a video, save an annotated copy
    hsv        interactive HSV range tuner
    calibrate  set the scale from any object of known size (or the ball itself) to get metres-per-pixel
    label      click-to-label ground truth frames
    radar      SIMULATED FMCW radar: params, signal, map, detect, track, charts, show
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace

from .config import Config, default_config


def add_hsv_flags(p: argparse.ArgumentParser) -> None:
    # Add the four optional HSV-range flags (each takes three integers H S V).
    #
    # Parameters:
    #     p: the (sub)parser to add the flags to.
    # Input: an argparse parser.
    # Output: nothing; the parser is modified in place.
    for flag in ("hsv-lower", "hsv-upper", "hsv-lower2", "hsv-upper2"):
        p.add_argument(f"--{flag}", type=int, nargs=3, metavar=("H", "S", "V"),
                       help="override the ball's HSV range (H 0-179, S/V 0-255)")
    p.add_argument("--red", action="store_true",
                   help="preset: dark red ball (both red hue ranges); explicit --hsv-* flags still win")


def build_parser() -> argparse.ArgumentParser:
    # Build the CLI parser with its subcommands (track, synth, calibrate, label).
    #
    # Parameters: none.
    # Input: nothing.
    # Output: a configured argparse.ArgumentParser.
    parser = argparse.ArgumentParser(prog="balltracker", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    track = sub.add_parser("track", help="track a ball in a video or the webcam")
    src = track.add_mutually_exclusive_group(required=True)
    src.add_argument("video", nargs="?", help="path to a video file")
    src.add_argument("--webcam", action="store_true", help="use the live webcam")
    track.add_argument("--labels", help="ground-truth JSON (default: data/labels/<video>.json if it exists)")
    track.add_argument("--fps", type=float, help="override the video's fps")
    track.add_argument("--delay-ms", type=float, help="gimbal command delay")
    track.add_argument("--slew-dps", type=float, help="gimbal max turn speed (deg/s)")
    track.add_argument("--lookahead-ms", type=float, help="predict-mode lead time")
    track.add_argument("--out", default="outputs", help="output folder")
    track.add_argument("--camera", type=int, help="webcam number (default 0)")
    track.add_argument("--px-per-m", type=float, help="scale (default: saved calibration)")
    track.add_argument("--playback-fps", type=float, help="playback speed of the output video (default 10)")
    track.add_argument("--no-show", action="store_true", help="save charts without opening windows")
    track.add_argument("--no-fallback", action="store_true", help="colour only, no background subtraction")
    add_hsv_flags(track)

    synth = sub.add_parser("synth", help="generate and plot a fake throw")
    synth.add_argument("--seed", type=int, help="random seed")
    synth.add_argument("--render", metavar="VIDEO", help="also render frames to this video file")
    synth.add_argument("--no-show", action="store_true", help="save the plot without opening a window")
    synth.add_argument("--out", default="outputs", help="output folder")

    rad = sub.add_parser("radar", help="SIMULATED FMCW radar tools")
    rad.add_argument("action", choices=["params", "signal", "map", "detect", "track", "charts", "show"],
                     help="params: print resolutions and limits; signal: simulate one frame and plot the raw data; "
                          "map: range-Doppler map before/after clutter removal; "
                          "detect: run the whole throw and compare detections with the truth; "
                          "track: feed the detections to the Kalman filter and plot; "
                          "charts: detected vs true range, speed, angle; "
                          "show: video of camera + range-Doppler + radar screen")
    rad.add_argument("--substeps", type=int, default=6, help="video frames per radar frame for `show` (slow motion)")
    rad.add_argument("--frame", type=int, default=8, help="radar frame number for `signal`")
    rad.add_argument("--no-show", action="store_true", help="save the plot without opening a window")
    rad.add_argument("--out", default="outputs", help="output folder")

    kal = sub.add_parser("kalman", help="run the Kalman filter on a fake throw and plot it")
    kal.add_argument("--seed", type=int, help="random seed")
    kal.add_argument("--meas-sigma", type=float, help="filter's assumed detection noise (m)")
    kal.add_argument("--jerk-sigma", type=float, help="filter's process noise (m/s^3)")
    kal.add_argument("--no-show", action="store_true", help="save the plot without opening a window")
    kal.add_argument("--out", default="outputs", help="output folder")

    gim = sub.add_parser("gimbal", help="gimbal chasing the ball: fake throw (default) or a real VIDEO")
    gim.add_argument("video", nargs="?", help="a real video; omit to use a fake throw")
    gim.add_argument("--px-per-m", type=float, help="scale for a real video (default: fallback, uncalibrated)")
    gim.add_argument("--seed", type=int, help="random seed")
    gim.add_argument("--delay-ms", type=float, help="gimbal command delay")
    gim.add_argument("--slew-dps", type=float, help="gimbal max turn speed (deg/s)")
    gim.add_argument("--render", metavar="VIDEO", help="also save a video of the gimbal chasing the ball")
    gim.add_argument("--playback-fps", type=float,
                     help="playback speed of the output video (default 30 for a fake throw, 10 for real video)")
    gim.add_argument("--fps", type=float, help="override a real video's fps")
    gim.add_argument("--no-show", action="store_true", help="save the plot without opening a window")
    gim.add_argument("--out", default="outputs", help="output folder")
    gim.add_argument("--no-fallback", action="store_true", help="colour only, no background subtraction")
    add_hsv_flags(gim)

    aim = sub.add_parser("aim", help="compare chase vs predict aiming: fake throw (default) or a real VIDEO")
    aim.add_argument("video", nargs="?", help="a real video; omit to use a fake throw")
    aim.add_argument("--px-per-m", type=float, help="scale for a real video (default: fallback, uncalibrated)")
    aim.add_argument("--seed", type=int, help="random seed (fake throw)")
    aim.add_argument("--fps", type=float, help="override a real video's fps")
    aim.add_argument("--delay-ms", type=float, help="gimbal command delay")
    aim.add_argument("--slew-dps", type=float, help="gimbal max turn speed (deg/s)")
    aim.add_argument("--lookahead-ms", type=float, help="predict-mode lead time (default: the gimbal delay)")
    aim.add_argument("--render", metavar="VIDEO", help="save a side-by-side chase | predict video")
    aim.add_argument("--playback-fps", type=float,
                     help="playback speed of --render (default 30 for a fake throw, 10 for real video)")
    aim.add_argument("--no-fallback", action="store_true", help="colour only, no background subtraction")
    aim.add_argument("--no-show", action="store_true", help="save the plot without opening a window")
    aim.add_argument("--out", default="outputs", help="output folder")
    add_hsv_flags(aim)

    detect = sub.add_parser("detect", help="run only the ball detector on a video")
    detect.add_argument("video")
    detect.add_argument("--out", default="outputs", help="output folder")
    detect.add_argument("--no-fallback", action="store_true", help="colour only, no background subtraction")
    add_hsv_flags(detect)

    hsv = sub.add_parser("hsv", help="interactive HSV range tuner")
    hsv.add_argument("video")
    add_hsv_flags(hsv)

    cal = sub.add_parser("calibrate", help="set the scale (px per metre) from any object of known size")
    cal.add_argument("video")
    cal.add_argument("--length-m", type=float,
                     help="real distance between the two points you click, in metres (e.g. 0.2794 = long edge of US Letter)")
    cal.add_argument("--points", type=float, nargs=4, metavar=("U1", "V1", "U2", "V2"),
                     help="give the two pixel points directly instead of clicking")
    cal.add_argument("--ball-diameter-cm", type=float,
                     help="no reference object: use the detected ball size instead (tennis ball = 6.7)")
    cal.add_argument("--frame", type=int, default=0, help="frame to show when clicking")
    cal.add_argument("--no-fallback", action="store_true", help="colour only, no background subtraction")
    add_hsv_flags(cal)

    label = sub.add_parser("label", help="hand-label ball positions")
    label.add_argument("video")
    label.add_argument("--count", type=int, default=100, help="frames to label")
    label.add_argument("--start", type=int, default=0, help="first frame to sample (e.g. when the throw begins)")
    label.add_argument("--end", type=int, help="last frame to sample (default: end of video)")

    return parser


def apply_overrides(cfg: Config, args: argparse.Namespace) -> Config:
    # Command-line flags win over config.py defaults.
    #
    # `dataclasses.replace` returns a modified *copy*, so the defaults are never
    # mutated, which is safer than assigning attributes in place.
    #
    # Parameters:
    #     cfg:  the base Config (normally default_config()) to copy and modify.
    #     args: parsed command-line flags. Flags that weren't given are None
    #           and are ignored.
    # Input: the default config plus the user's command-line flags.
    # Output: a new Config with the flags applied (the original is unchanged).
    if getattr(args, "fps", None) is not None:
        cfg = replace(cfg, video=replace(cfg.video, fps_override=args.fps))
    if getattr(args, "delay_ms", None) is not None:
        cfg = replace(cfg, gimbal=replace(cfg.gimbal, delay_ms=args.delay_ms))
    if getattr(args, "slew_dps", None) is not None:
        cfg = replace(cfg, gimbal=replace(cfg.gimbal, max_slew_dps=args.slew_dps))
    if getattr(args, "lookahead_ms", None) is not None:
        cfg = replace(cfg, aiming=replace(cfg.aiming, lookahead_ms=args.lookahead_ms))
    if getattr(args, "seed", None) is not None:
        cfg = replace(cfg, synthetic=replace(cfg.synthetic, seed=args.seed))
    if getattr(args, "red", False):
        cfg = replace(cfg, detection=replace(cfg.detection, hsv_lower=(0, 100, 40), hsv_upper=(8, 255, 255),
                                             hsv_lower2=(170, 100, 40), hsv_upper2=(179, 255, 255)))
    for name in ("hsv_lower", "hsv_upper", "hsv_lower2", "hsv_upper2"):
        value = getattr(args, name, None)
        if value is not None:
            cfg = replace(cfg, detection=replace(cfg.detection, **{name: tuple(value)}))
    if getattr(args, "meas_sigma", None) is not None:
        cfg = replace(cfg, kalman=replace(cfg.kalman, meas_sigma_m=args.meas_sigma))
    if getattr(args, "jerk_sigma", None) is not None:
        cfg = replace(cfg, kalman=replace(cfg.kalman, process_jerk_sigma=args.jerk_sigma))
    if getattr(args, "no_fallback", False):
        cfg = replace(cfg, detection=replace(cfg.detection, use_bg_subtraction_fallback=False))
    return cfg


def run_kalman(cfg: Config, args: argparse.Namespace) -> int:
    # Run the `kalman` command: filter a synthetic throw, print accuracy numbers
    # and save a four-panel chart.
    #
    # Parameters:
    #     cfg:  full Config; cfg.synthetic and cfg.kalman are used.
    #     args: parsed flags: args.out (output folder), args.no_show.
    # Input: the config and the `kalman` command's flags.
    # Output: exit code as an int (0 = success). Writes outputs/kalman_throw.png.
    from pathlib import Path

    import matplotlib.pyplot as plt
    import numpy as np

    from .kalman import filter_throw
    from .plots import plot_kalman
    from .synthetic import generate_throw

    throw = generate_throw(cfg.synthetic)
    res = filter_throw(throw, cfg.kalman)
    warm = np.arange(throw.n_frames) >= throw.n_frames // 5       # skip start-up
    raw_cm = np.linalg.norm(throw.meas - throw.true_pos, axis=1)[throw.detected] * 100
    filt_cm = np.linalg.norm(res["pos"] - throw.true_pos, axis=1)[warm] * 100
    vel_err = np.linalg.norm(res["vel"] - throw.true_vel, axis=1)[warm]
    print(f"Filter noise settings: detection sigma = {cfg.kalman.meas_sigma_m * 100:.1f} cm "
          f"(true {cfg.synthetic.noise_sigma_m * 100:.1f} cm), jerk sigma = {cfg.kalman.process_jerk_sigma:g}")
    print(f"Position error: raw {raw_cm.mean():.2f} cm -> filtered {np.nanmean(filt_cm):.2f} cm")
    print(f"Velocity error: median {np.nanmedian(vel_err):.2f} m/s")
    print(f"Estimated gravity (2nd half): {np.nanmedian(res['acc'][throw.n_frames // 2:, 1]):.2f} m/s^2 "
          f"(true -{cfg.synthetic.gravity_mps2})")
    print(f"Track active in {res['active'].sum()} of {throw.n_frames} frames")

    png = Path(args.out) / "kalman_throw.png"
    fig = plot_kalman(throw, res, cfg.synthetic.gravity_mps2, png)
    print(f"Plot saved: {png}")
    if args.no_show:
        plt.close(fig)
    else:
        plt.show()
    return 0


def run_gimbal_video(cfg: Config, args: argparse.Namespace) -> int:
    # Run the whole chain on a REAL video, one frame at a time:
    #   detect ball -> pixels to metres -> Kalman filter -> aim angle -> simulated gimbal -> overlay.
    # The gimbal "chases": it aims at the Kalman-filtered ball position.
    #
    # There is no ground truth for a real clip, so "error" here is the angle
    # between the gimbal and the DETECTED ball (only on frames where one was found).
    #
    # Parameters:
    #     cfg:  full Config (detection, kalman, gimbal, video, calibration sections).
    #     args: parsed flags: args.video, args.out, args.px_per_m, args.playback_fps.
    # Input: the config and the `gimbal` command's flags.
    # Output: exit code as an int (0 = success, 1 = video couldn't be opened).
    #         Writes outputs/gimbal_<name>.mp4 as a side effect.
    from pathlib import Path

    import cv2
    import numpy as np

    from .calibration import PixelScale, calibration_path, load_calibration
    from .detector import BallDetector
    from .gimbal import CameraModel, SimulatedGimbal, angle_distance_deg
    from .kalman import KalmanFilter
    from .overlay import draw_gimbal_view

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print(f"Could not open {args.video}")
        return 1
    fps = cfg.video.fps_override or cap.get(cv2.CAP_PROP_FPS)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if fps in cfg.video.suspicious_fps:
        print(f"Warning: file says {fps:g} fps. If this was slow-mo, pass --fps 240 (or 120).")
    saved = None if args.px_per_m else load_calibration(calibration_path(args.video))
    if saved:
        print(f"Using saved calibration: {saved:.0f} px/m ({calibration_path(args.video)})")
    px_per_m = args.px_per_m or saved or cfg.calibration.fallback_px_per_m
    if not (args.px_per_m or saved):
        print(f"Warning: no calibration, assuming {px_per_m:g} px/m. Angles are fine, but "
              f"metres, speeds and the filter's noise settings are only approximate.")

    scale = PixelScale(px_per_m, h)
    cam = CameraModel.from_config(cfg.gimbal, w, h)
    detector = BallDetector(cfg.detection)
    kf = KalmanFilter(cfg.kalman)
    gimbal = None
    dt = 1.0 / fps

    out_path = Path(args.out) / f"gimbal_{Path(args.video).stem}.mp4"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"),
                             args.playback_fps or min(fps, 10.0), (w, h))

    trail, errors, n_frames, n_det, n_hit = [], [], 0, 0, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = n_frames * dt
        det = detector.detect(frame)
        z = scale.to_world(np.array([det.u, det.v])) if det else None
        active = kf.step(dt, z)
        n_det += det is not None

        if active:
            target = cam.pixel_to_angles(*scale.to_pixels(kf.position))
            if gimbal is None:
                gimbal = SimulatedGimbal(cfg.gimbal, initial=target)
                gimbal.update(t)
            gimbal.command(*target, t)
            gimbal.update(t)

        if gimbal is None:
            writer.write(frame)
        else:
            aim = cam.angles_to_pixel(*gimbal.angles)
            trail = (trail + [aim])[-40:]
            if det is not None:
                ball_px, label = (det.u, det.v), "chase"
                err = angle_distance_deg(cam.pixel_to_angles(det.u, det.v), gimbal.angles)
                hit = err <= cam.angular_radius_deg(det.radius_px)
                errors.append(err)
                n_hit += hit
            else:
                ball_px, label, hit = tuple(scale.to_pixels(kf.position)), "chase (ball not detected)", False
                err = angle_distance_deg(cam.pixel_to_angles(*ball_px), gimbal.angles)
            writer.write(draw_gimbal_view(frame, aim, ball_px, err, hit, trail, label))
        n_frames += 1
    cap.release()
    writer.release()

    print(f"Frames: {n_frames} at {fps:g} fps, ball detected in {n_det}")
    if errors:
        e = np.array(errors)
        print(f"Gimbal vs detected ball: mean error {e.mean():.1f} deg, worst {e.max():.1f} deg, "
              f"on target in {n_hit} of {len(e)} frames")
    print(f"Gimbal: {cfg.gimbal.delay_ms:g} ms delay, {cfg.gimbal.max_slew_dps:g} deg/s limit")
    print(f"Video saved: {out_path}")
    return 0


def run_calibrate(cfg: Config, args: argparse.Namespace) -> int:
    # Run the `calibrate` command: work out pixels-per-metre and save it next to
    # the labels, where `aim` and `gimbal` find it automatically.
    #
    # Three ways, no yardstick required:
    #   1. click two points on any object of known length (--length-m)
    #   2. pass the two points directly (--points, plus --length-m)
    #   3. use the ball's own size (--ball-diameter-cm)
    #
    # Parameters:
    #     cfg:  full Config (detection settings used for the ball method).
    #     args: parsed flags.
    # Input: the config and the `calibrate` command's flags.
    # Output: exit code as an int (0 = success, 1 = failure). Writes
    #         data/labels/<video>_calibration.json.
    import cv2
    import numpy as np

    from .calibration import calibration_path, save_calibration, scale_from_ball, scale_from_points

    path = calibration_path(args.video)
    if args.ball_diameter_cm:
        from .detector import BallDetector

        cap = cv2.VideoCapture(args.video)
        if not cap.isOpened():
            print(f"Could not open {args.video}")
            return 1
        det = BallDetector(cfg.detection)
        radii = []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            d = det.detect(frame)
            if d is not None and d.method == "color":
                radii.append(d.radius_px)
        cap.release()
        if not radii:
            print("The ball was never detected, so its size can't be measured. Tune the colour first (try --red).")
            return 1
        px_per_m = scale_from_ball(radii, args.ball_diameter_cm / 100.0)
        spread = (np.percentile(radii, 90) - np.percentile(radii, 10)) / np.median(radii)
        save_calibration(path, px_per_m, "ball", ball_diameter_cm=args.ball_diameter_cm,
                         median_radius_px=float(np.median(radii)), detections=len(radii))
        print(f"Ball radius {np.median(radii):.1f} px over {len(radii)} detections "
              f"(10-90% spread {spread:.0%}) -> {px_per_m:.0f} px/m")
        print("Accuracy is limited by the ball's real size and motion blur; a ruler-measured object is better.")
    else:
        if not args.length_m:
            print("Tell me the real length between the two points: --length-m 0.2794 "
                  "(metres). Common sizes: US Letter 0.2159 x 0.2794, A4 0.210 x 0.297, credit card 0.0856.")
            return 1
        if args.points:
            p1, p2 = (args.points[0], args.points[1]), (args.points[2], args.points[3])
        else:
            from .calibrate_tool import pick_two_points

            picked = pick_two_points(args.video, args.frame)
            if picked is None:
                print("Cancelled; nothing saved.")
                return 1
            p1, p2 = picked
        try:
            px_per_m = scale_from_points(p1, p2, args.length_m)
        except ValueError as exc:
            print(f"Can't calibrate: {exc}")
            return 1
        save_calibration(path, px_per_m, "points", points=[list(p1), list(p2)], reference_length_m=args.length_m)
        print(f"{np.hypot(p2[0] - p1[0], p2[1] - p1[1]):.1f} px = {args.length_m:g} m -> {px_per_m:.0f} px/m")
    print(f"Saved: {path}  (`aim` and `gimbal` will use it automatically)")
    return 0


def _aim_source(cfg: Config, args: argparse.Namespace):
    # Where the `aim` command gets its frames from: a fake throw or a real video.
    #
    # Parameters:
    #     cfg:  full Config.
    #     args: parsed flags (args.video, args.px_per_m ...).
    # Input: the config and the command's flags.
    # Output: (w, h, fps, scale, frames, cleanup) or None if the video can't be opened.
    #         `frames` yields (frame, z, ball_px, ball_radius_px) per frame:
    #         z = detected position in metres or None; ball_px = the ball's
    #         position in pixels used as "truth" (the exact position for a fake
    #         throw, the detection for a real video, None if unknown).
    #         `cleanup` is called when done.
    import cv2
    import numpy as np

    from .calibration import PixelScale

    if not args.video:
        from .synthetic import generate_throw, render_frames

        throw = generate_throw(cfg.synthetic)
        truth = throw.scale.to_pixels(throw.true_pos)
        r_px = throw.scale.m_to_px(throw.ball_radius_m)

        def synthetic_frames():
            for frame, (_, _, z), p in zip(render_frames(throw, cfg.synthetic), throw.measurements(), truth):
                yield frame, z, (float(p[0]), float(p[1])), r_px

        w, h = throw.frame_size_px
        return w, h, throw.fps, throw.scale, synthetic_frames(), lambda: None

    from .detector import BallDetector

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print(f"Could not open {args.video}")
        return None
    fps = cfg.video.fps_override or cap.get(cv2.CAP_PROP_FPS)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if fps in cfg.video.suspicious_fps:
        print(f"Warning: file says {fps:g} fps. If this was slow-mo, pass --fps 240 (or 120).")
    from .calibration import calibration_path, load_calibration

    if not args.px_per_m:
        saved = load_calibration(calibration_path(args.video))
        if saved:
            args.px_per_m = saved                # downstream code treats it as given
            print(f"Using saved calibration: {saved:.0f} px/m ({calibration_path(args.video)})")
    px_per_m = args.px_per_m or cfg.calibration.fallback_px_per_m
    if not args.px_per_m:
        print(f"Warning: no calibration, assuming {px_per_m:g} px/m (angles are fine; metres are approximate)."
              f" Run `calibrate` to fix this.")
    scale = PixelScale(px_per_m, h)
    detector = BallDetector(cfg.detection)

    def video_frames():
        while True:
            ok, frame = cap.read()
            if not ok:
                return
            det = detector.detect(frame)
            z = scale.to_world(np.array([det.u, det.v])) if det else None
            yield frame, z, ((det.u, det.v) if det else None), (det.radius_px if det else 0.0)

    return w, h, fps, scale, video_frames(), cap.release


def run_aim(cfg: Config, args: argparse.Namespace) -> int:
    # Run the `aim` command: the SAME detections drive a "chase" gimbal and a
    # "predict" gimbal; print how close each stays to the ball, draw a chart,
    # and optionally render a video with both crosshairs.
    #
    # Parameters:
    #     cfg:  full Config.
    #     args: parsed flags.
    # Input: the config and the `aim` command's flags.
    # Output: exit code as an int (0 = success, 1 = video couldn't be opened).
    #         Writes outputs/aim_<name>.png (and the video if --render).
    from pathlib import Path

    import cv2
    import matplotlib.pyplot as plt
    import numpy as np

    from .aiming import MODES
    from .gimbal import CameraModel
    from .metrics import FrameTimer, aim_stats, error_stats, horizon_frames, prediction_error_cm
    from .overlay import SideBySide
    from .pipeline import run_pipeline
    from .plots import plot_aim, plot_results

    src = _aim_source(cfg, args)
    if src is None:
        return 1
    w, h, fps, scale, frames, cleanup = src
    cam = CameraModel.from_config(cfg.gimbal, w, h)
    dt = 1.0 / fps
    horizon_s = cfg.metrics.prediction_horizon_ms / 1000.0

    writer, on_frame = None, None
    if args.render:
        Path(args.render).parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(args.render, cv2.VideoWriter_fourcc(*"mp4v"),
                                 args.playback_fps or (30.0 if not args.video else min(fps, 10.0)), (2 * w, h))
        view = SideBySide(cfg.overlay.trail_length)

        def on_frame(frame, result):
            writer.write(view.draw(frame, result))

    timer = FrameTimer()
    # A fake throw's detection is simulated, so only the filter + aiming are timed.
    log, lead_s = run_pipeline(cfg, frames, w, h, fps, scale, timer=timer,
                               time_source=bool(args.video), on_frame=on_frame)
    cleanup()
    if writer:
        writer.release()
        print(f"Video saved: {args.render}")
    if not len(log["t"]):
        print("The video has no readable frames.")
        return 1

    radius = log["radius"]
    r_deg = float(np.nanmean(radius)) if not np.all(np.isnan(radius)) else 0.0
    print(f"Gimbal: {cfg.gimbal.delay_ms:g} ms delay, {cfg.gimbal.max_slew_dps:g} deg/s limit;"
          f" predict looks {lead_s * 1000:g} ms ahead; ball radius {r_deg:.2f} deg")

    print("\nAiming (angle between gimbal and ball; on target = within the ball's radius)")
    for m in MODES:
        st = aim_stats(log[f"err_{m}"], radius)
        print(f"  {m:<8} hit rate {st.hit_rate:4.0%} of {st.n} frames | error mean {st.mean_deg:5.2f}, "
              f"median {st.median_deg:5.2f}, worst {st.worst_deg:5.2f} deg")

    k = horizon_frames(horizon_s, fps)
    kf_err = error_stats(prediction_error_cm(log["pred_m"], log["truth_m"], k))
    hold_err = error_stats(prediction_error_cm(log["hold_m"], log["truth_m"], k))
    print(f"\nForecast {k} frames (~{k * dt * 1000:.0f} ms) ahead, error in cm"
          f"{' (at the assumed 400 px/m)' if args.video and not args.px_per_m else ''}")
    print(f"  Kalman   median {kf_err.median:6.2f}, mean {kf_err.mean:6.2f}, 95% under {kf_err.p95:6.2f}  ({kf_err.n} forecasts)")
    print(f"  hold     median {hold_err.median:6.2f}, mean {hold_err.mean:6.2f}, 95% under {hold_err.p95:6.2f}  (ball assumed to stay put)")

    what = "read + detect + filter + aim" if args.video else "filter + aim only (detection is simulated)"
    print(f"\nSpeed: {timer.mean_ms:.2f} ms/frame -> {timer.fps:,.0f} fps ({what}); video is {fps:g} fps"
          f" -> {'real-time capable' if timer.fps >= fps else 'TOO SLOW for real time'}")

    name = Path(args.video).stem if args.video else "synthetic"
    png = Path(args.out) / f"aim_{name}.png"
    fig = plot_aim(log, r_deg, cfg.gimbal.delay_ms, lead_s * 1000, png)
    print(f"Plot saved: {png}")
    if getattr(args, "label_data", None):
        from .evaluate import evaluate, format_report

        print(format_report(evaluate(log, args.label_data, cam, scale, k)))

    results_png = Path(args.out) / f"results_{name}.png"
    stats = {m: aim_stats(log[f"err_{m}"], radius) for m in MODES}
    gravity = None if args.video else cfg.synthetic.gravity_mps2
    fig2 = plot_results(log, stats, gravity or 9.81, results_png)
    print(f"Plot saved: {results_png}")
    if args.no_show:
        plt.close(fig)
        plt.close(fig2)
    else:
        plt.show()
    return 0


def run_track(cfg: Config, args: argparse.Namespace) -> int:
    # Run the `track` command: the whole chain on a real video. Writes the
    # side-by-side video and charts, and scores against hand labels if present.
    #
    # Input: the config and the `track` command's flags.
    # Output: exit code as an int (0 = success, 1 = failure).
    from pathlib import Path

    from .labeler import labels_path, load_labels

    if args.webcam:
        return run_webcam(cfg, args)
    path = Path(args.labels) if args.labels else labels_path(args.video)
    if args.labels and not path.exists():          # fail before the slow part
        print(f"Label file not found: {path}")
        return 1
    args.label_data = load_labels(path)
    if args.label_data:
        print(f"Scoring against {len(args.label_data)} labelled frames from {path}")
    else:
        print("No hand labels: accuracy below is measured against the detector itself.")
    args.render = str(Path(args.out) / f"{Path(args.video).stem}_side_by_side.mp4")
    return run_aim(cfg, args)


def run_webcam(cfg: Config, args: argparse.Namespace) -> int:
    # Run `track --webcam`: live chase | predict window until q / Esc, then a summary.
    #
    # Input: the config and the `track` command's flags.
    # Output: exit code as an int (0 = success, 1 = no camera / no frames).
    import cv2
    import numpy as np

    from .aiming import MODES
    from .calibration import PixelScale, calibration_path, load_calibration
    from .detector import BallDetector
    from .metrics import FrameTimer, aim_stats
    from .overlay import SideBySide
    from .pipeline import run_pipeline
    from .webcam import webcam_frames

    index = cfg.video.webcam_index if args.camera is None else args.camera
    cap = cv2.VideoCapture(index)
    ok, first = cap.read() if cap.isOpened() else (False, None)
    if not ok:
        print(f"Could not read from camera {index}. Is another app using it? Try --camera 1.")
        cap.release()
        return 1
    h, w = first.shape[:2]
    saved = load_calibration(calibration_path("webcam"))
    px_per_m = args.px_per_m or saved or cfg.calibration.fallback_px_per_m
    if not (args.px_per_m or saved):
        print(f"No calibration, assuming {px_per_m:g} px/m (pass --px-per-m for real metres).")
    scale = PixelScale(px_per_m, h)

    window = "balltracker: q or Esc to stop"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    view = SideBySide(cfg.overlay.trail_length)
    quit_requested = False

    def on_frame(frame, result):
        nonlocal quit_requested
        cv2.imshow(window, view.draw(frame, result))
        if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
            quit_requested = True

    # 30 fps is a placeholder: every webcam frame carries its own timestamp.
    frames = webcam_frames(cap, BallDetector(cfg.detection), scale, lambda: quit_requested)
    timer = FrameTimer()
    try:
        log, lead_s = run_pipeline(cfg, frames, w, h, 30.0, scale, timer=timer,
                                   time_source=False, on_frame=on_frame)
    finally:
        cap.release()
        cv2.destroyAllWindows()

    if len(log["t"]) < 2:
        print("Too few frames to summarise.")
        return 1
    gaps_ms = np.diff(log["t"]) * 1000
    print(f"{len(log['t'])} frames in {log['t'][-1]:.1f} s: camera delivered "
          f"{1000 / np.median(gaps_ms):.0f} fps (frame gap median {np.median(gaps_ms):.0f} ms, "
          f"worst {gaps_ms.max():.0f} ms)")
    print(f"Filter + aim: {timer.mean_ms:.2f} ms/frame; predict looks {lead_s * 1000:g} ms ahead")
    for m in MODES:
        st = aim_stats(log[f"err_{m}"], log["radius"])
        if st.n:
            print(f"  {m:<8} hit rate {st.hit_rate:4.0%} of {st.n} frames, median error {st.median_deg:.2f} deg "
                  f"(against the detector)")
    return 0


def run_gimbal(cfg: Config, args: argparse.Namespace) -> int:
    # Run the `gimbal` command: (1) command one big turn and plot the response,
    # (2) make the gimbal CHASE a Kalman-filtered synthetic throw (aim at where
    # the ball is now) and plot how far it lags behind.
    #
    # Parameters:
    #     cfg:  full Config; cfg.synthetic, cfg.kalman and cfg.gimbal are used.
    #     args: parsed flags: args.out (output folder), args.no_show.
    # Input: the config and the `gimbal` command's flags.
    # Output: exit code as an int (0 = success). Writes outputs/gimbal_demo.png.
    from pathlib import Path

    import matplotlib.pyplot as plt
    import numpy as np

    from .gimbal import CameraModel, SimulatedGimbal, angle_distance_deg
    from .kalman import filter_throw
    from .plots import plot_gimbal
    from .synthetic import generate_throw

    if args.video:
        return run_gimbal_video(cfg, args)

    g_cfg = cfg.gimbal
    dt = 1 / cfg.synthetic.fps

    # 1) step response: at t = 0.05 s command a 30 degree pan.
    g = SimulatedGimbal(g_cfg)
    step = []
    for i in range(int(0.6 / dt)):
        t = i * dt
        if i == int(0.05 / dt):
            g.command(30.0, 0.0, t)
        step.append((t, *g.update(t)))
    step = np.array(step)

    # 2) chase: aim at the filtered ball position every frame.
    throw = generate_throw(cfg.synthetic)
    res = filter_throw(throw, cfg.kalman)
    cam = CameraModel.from_config(g_cfg, *throw.frame_size_px)
    n = throw.n_frames
    truth_px = throw.scale.to_pixels(throw.true_pos)
    ball = np.array([cam.pixel_to_angles(*p) for p in truth_px])
    est_px = throw.scale.to_pixels(res["pos"])
    first = int(np.argmax(res["active"]))
    gim = SimulatedGimbal(g_cfg, initial=tuple(ball[first]))
    gim_angles = np.full((n, 2), np.nan)
    for i in range(first, n):
        t = float(throw.t[i])
        if res["active"][i]:
            gim.command(*cam.pixel_to_angles(*est_px[i]), t)
        gim_angles[i] = gim.update(t)
    chase = {"t": throw.t, "ball_pan": ball[:, 0], "ball_tilt": ball[:, 1],
             "gim_pan": gim_angles[:, 0], "gim_tilt": gim_angles[:, 1]}

    err = np.array([angle_distance_deg(tuple(ball[i]), tuple(gim_angles[i])) for i in range(first, n)])
    ball_r_deg = cam.angular_radius_deg(throw.scale.m_to_px(throw.ball_radius_m))
    print(f"Camera: {cam.width_px}x{cam.height_px}, {cam.hfov_deg:g}° x {cam.vfov_deg:.1f}° field of view, "
          f"focal length {cam.focal_px:.0f} px")
    print(f"Gimbal: {g_cfg.delay_ms:g} ms delay, {g_cfg.max_slew_dps:g}°/s limit")
    print(f"Chasing the ball: mean angular error {err.mean():.2f}°, worst {err.max():.2f}° "
          f"(the ball itself spans {ball_r_deg:.2f}° in radius)")
    print(f"-> chasing almost never points AT the ball; predicting ahead (stage 5) fixes that.")

    if args.render:
        import cv2

        from .overlay import draw_gimbal_view
        from .synthetic import render_frames

        Path(args.render).parent.mkdir(parents=True, exist_ok=True)
        w, h = throw.frame_size_px
        writer = cv2.VideoWriter(args.render, cv2.VideoWriter_fourcc(*"mp4v"), args.playback_fps or 30.0, (w, h))
        trail = []
        for i, frame in enumerate(render_frames(throw, cfg.synthetic)):
            if np.isnan(gim_angles[i, 0]):
                writer.write(frame)
                continue
            aim = cam.angles_to_pixel(*gim_angles[i])
            trail = (trail + [aim])[-40:]
            err_i = angle_distance_deg(tuple(ball[i]), tuple(gim_angles[i]))
            writer.write(draw_gimbal_view(frame, aim, tuple(truth_px[i]), err_i, err_i <= ball_r_deg,
                                          trail, "chase"))
        writer.release()
        print(f"Video saved: {args.render}")

    png = Path(args.out) / "gimbal_demo.png"
    fig = plot_gimbal(step, 0.05, chase, g_cfg.delay_ms, g_cfg.max_slew_dps, png)
    print(f"Plot saved: {png}")
    if args.no_show:
        plt.close(fig)
    else:
        plt.show()
    return 0


def run_detect(cfg: Config, args: argparse.Namespace) -> int:
    # Run the `detect` command: detect the ball in every frame of a video, save
    # an annotated copy, and print how often it was found.
    #
    # Parameters:
    #     cfg:  full Config; cfg.detection and cfg.video are used.
    #     args: parsed flags: args.video (input path), args.out (output folder).
    # Input: the config and the `detect` command's flags.
    # Output: exit code as an int (0 = success, 1 = video couldn't be opened).
    #         Writes outputs/detect_<name>.mp4 as a side effect.
    from pathlib import Path

    import cv2
    import numpy as np

    from .detector import BallDetector, draw_detection

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print(f"Could not open {args.video}")
        return 1
    fps = cfg.video.fps_override or cap.get(cv2.CAP_PROP_FPS)
    if fps in cfg.video.suspicious_fps:
        print(f"Warning: file says {fps:g} fps. If this was slow-mo, pass --fps 240 (or 120).")
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out_path = Path(args.out) / f"detect_{Path(args.video).stem}.mp4"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    detector = BallDetector(cfg.detection)
    dets = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        det = detector.detect(frame)
        dets.append(det)
        writer.write(draw_detection(frame, det))
    cap.release()
    writer.release()

    found = [d for d in dets if d is not None]
    by_bg = sum(d.method == "background" for d in found)
    print(f"Frames: {len(dets)}, ball found in {len(found)} ({len(found) / max(len(dets), 1):.0%}); "
          f"{by_bg} via background fallback")
    if found:
        print(f"Median radius: {np.median([d.radius_px for d in found]):.1f} px")
    print(f"Annotated video: {out_path}")
    return 0


def run_synth(cfg: Config, args: argparse.Namespace) -> int:
    # Run the `synth` command: generate a fake throw, print stats, save/show a plot.
    #
    # Parameters:
    #     cfg:  full Config; only cfg.synthetic is used here.
    #     args: parsed flags: args.out (output folder), args.render (video path
    #           or None), args.no_show (save the plot without opening a window).
    # Input: the config and the `synth` command's flags.
    # Output: exit code as an int (0 = success). Also prints stats and writes
    #         a PNG (and optionally a video) as side effects.
    # Imported here, not at the top: `--help` stays instant and commands
    # only load the libraries they need (matplotlib is slow to import).
    from pathlib import Path

    import matplotlib.pyplot as plt

    from .plots import plot_synthetic
    from .synthetic import generate_throw, write_video

    throw = generate_throw(cfg.synthetic)
    miss = ~throw.detected
    print(f"Frames: {throw.n_frames} at {throw.fps:g} fps (dt = {throw.dt * 1000:.2f} ms), "
          f"flight time {throw.t[-1]:.2f} s")
    print(f"Missed: {miss.sum()} frames ({miss.mean():.0%}), "
          f"of which off-screen: {(~throw.in_frame).sum()}")
    print(f"Apex height: {throw.true_pos[:, 1].max():.2f} m")

    out = Path(args.out)
    png = out / "synthetic_throw.png"
    fig = plot_synthetic(throw, png)
    print(f"Plot saved: {png}")
    if args.render:
        print(f"Rendering {throw.n_frames} frames ...")
        Path(args.render).parent.mkdir(parents=True, exist_ok=True)
        write_video(throw, args.render, cfg.synthetic)
        print(f"Video saved: {args.render}")
    if args.no_show:
        plt.close(fig)
    else:
        plt.show()
    return 0


def run_radar_signal(cfg: Config, args: argparse.Namespace) -> int:
    # Run `radar signal`: simulate one radar frame of the lifted throw, print the
    # truth (what the later stages must recover) and plot the raw data.
    #
    # Parameters:
    #     cfg:  full Config (uses synthetic, radar, radar_scene).
    #     args: args.frame (radar frame number), args.out, args.no_show.
    # Input: config and flags.
    # Output: exit code 0. Prints truth numbers, saves outputs/radar_signal.png.
    from pathlib import Path

    import matplotlib.pyplot as plt
    import numpy as np

    from .radar.params import derive_params
    from .radar.scene import lift_throw, radar_frame_times, true_polar
    from .radar.signal_sim import ball_target, simulate_frame, static_targets
    from .synthetic import generate_throw

    rc, sc = cfg.radar, cfg.radar_scene
    params = derive_params(rc)
    track = lift_throw(generate_throw(cfg.synthetic), sc)
    times = radar_frame_times(track, rc.frame_rate_hz)
    k = min(max(args.frame, 0), len(times) - 1)
    ball = ball_target(track, float(times[k]), sc)
    rng_m, v, ang = true_polar(ball.pos, ball.vel, sc.radar_pos_m)
    cube = simulate_frame(rc, params, sc, [ball, *static_targets(sc)], np.random.default_rng(sc.seed + k))

    print(f"Radar frame {k} of {len(times)} (t = {times[k]:.2f} s), cube shape {cube.shape}")
    print(f"TRUTH  range {rng_m:.2f} m (range bin {rng_m / params.range_resolution_m:.1f}), "
          f"speed toward radar {v:.2f} m/s (Doppler step {-4 * np.pi * v * rc.chirp_period_s / params.wavelength_m:+.3f} rad/chirp), "
          f"angle {ang:+.1f} deg")

    from .plots import apply_style
    apply_style()
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    ax[0].plot(cube[0, 0].real, lw=0.8, label="I"); ax[0].plot(cube[0, 0].imag, lw=0.8, label="Q")
    ax[0].set(title="One chirp, antenna 0 (beat signal)", xlabel="sample", ylabel="amplitude"); ax[0].legend()
    n_bin = int(round(rng_m / params.range_resolution_m))
    ax[1].plot(np.angle(cube[0, :, n_bin]), ".-", lw=0.6)
    ax[1].set(title=f"Phase at range bin {n_bin}, over chirps", xlabel="chirp", ylabel="phase (rad)")
    ax[2].imshow(20 * np.log10(np.abs(cube[0]) + 1e-12), aspect="auto", cmap="viridis")
    ax[2].set(title="Raw |cube| (dB), antenna 0", xlabel="sample", ylabel="chirp")
    fig.tight_layout()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "radar_signal.png", dpi=120)
    print(f"Plot saved: {out / 'radar_signal.png'}")
    if not args.no_show:
        plt.show()
    return 0


def run_radar_charts(cfg: Config, args: argparse.Namespace) -> int:
    # Run `radar charts`: detected vs true range, speed and angle over the throw.
    #
    # Parameters:
    #     cfg:  full Config.  args: args.out, args.no_show.
    # Input: config and flags.
    # Output: exit code 0. Saves outputs/radar_charts.png.
    from pathlib import Path

    import matplotlib.pyplot as plt

    from .radar.charts import compare_with_truth, plot_radar_accuracy
    from .radar.scene import lift_throw
    from .radar.simulated import SimulatedRadar
    from .synthetic import generate_throw

    track = lift_throw(generate_throw(cfg.synthetic), cfg.radar_scene)
    radar = SimulatedRadar(cfg.radar, cfg.radar_scene, cfg.cfar, track)
    cmp = compare_with_truth(list(radar.frames()), track, cfg.radar_scene)
    png = Path(args.out) / "radar_charts.png"
    plot_radar_accuracy(cmp, radar.params, cfg.radar, png)
    print(f"Plot saved: {png}")
    if not args.no_show:
        plt.show()
    return 0


def run_radar_show(cfg: Config, args: argparse.Namespace) -> int:
    # Run `radar show`: one video with the camera view, the range-Doppler heatmap and the
    # radar screen side by side. Each radar frame is shown for `--substeps` video frames
    # (slow motion), so the radar-screen sweep animates smoothly.
    #
    # Parameters:
    #     cfg:  full Config.  args: args.out, args.no_show, args.substeps.
    # Input: config and flags.
    # Output: exit code 0. Saves outputs/radar_view.mp4 and a snapshot outputs/radar_view.png;
    #         opens a window unless --no-show (press q to close).
    from pathlib import Path

    import cv2
    import numpy as np

    from .radar.scene import lift_throw, true_polar
    from .radar.simulated import SimulatedRadar
    from .radar.viz import RadarScreen, camera_panel, compose, range_doppler_image, sweep_angle
    from .synthetic import generate_throw, render_frames

    throw = generate_throw(cfg.synthetic)
    track = lift_throw(throw, cfg.radar_scene)
    radar = SimulatedRadar(cfg.radar, cfg.radar_scene, cfg.cfar, track)
    rc, sc, p = cfg.radar, cfg.radar_scene, radar.params
    recorded = [(f, radar.last_power.copy()) for f in radar.frames()]
    cam_frames = render_frames(throw, cfg.synthetic)
    cam_index, cam_frame = -1, None
    screen = RadarScreen(p.max_range_m)
    fps_out, height = 30.0, 480
    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
    video_path, png_path = out_dir / "radar_view.mp4", out_dir / "radar_view.png"
    writer, snapshot = None, None
    half = rc.n_chirps / 2 * rc.chirp_period_s
    slow = args.substeps / fps_out / radar.frame_period_s

    for k, (frame, power) in enumerate(recorded):
        t_mid = frame.t + half
        state = track.state_at(min(t_mid, track.duration))
        r, v, a = true_polar(state[0], state[1], sc.radar_pos_m)
        r_mid = r                                              # state is already at mid-frame
        screen.add_frame(frame.detections)
        heat = range_doppler_image(power, p, rc, frame.detections, truth=(r_mid, v))
        for s in range(args.substeps):
            frac = s / args.substeps
            idx = min(int(round((frame.t + frac * radar.frame_period_s) / throw.dt)), throw.n_frames - 1)
            while cam_index < idx:                              # camera frames, streamed in order
                cam_frame, cam_index = next(cam_frames), cam_index + 1
            ball_px = tuple(throw.scale.to_pixels(throw.true_pos[idx:idx + 1])[0])
            det_x_px = None
            if frame.detections:
                d = max(frame.detections, key=lambda d: d.snr_db)
                x_m = sc.radar_pos_m[0] + d.range_m * np.sin(np.radians(d.angle_deg))
                det_x_px = float(throw.scale.to_pixels(np.array([[x_m, 0.0]]))[0, 0])
            ang, direction = sweep_angle(k + frac)
            panels = [camera_panel(cam_frame, ball_px, det_x_px, height),
                      heat,
                      screen.render(ang, direction, frac, truth=(r, a))]
            view = compose(panels, height)
            cv2.putText(view, f"slow motion x{slow:.1f}   t = {t_mid:.2f} s   radar frame {k + 1}/{len(recorded)}",
                        (12, height - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            if writer is None:
                writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps_out,
                                         (view.shape[1], view.shape[0]))
                if not writer.isOpened():
                    raise OSError(f"Could not open video writer for {video_path}")
            writer.write(view)
            if k == len(recorded) // 2 and s == 0:
                snapshot = view
            if not args.no_show:
                cv2.imshow("simulated radar", view)
                if cv2.waitKey(int(1000 / fps_out)) & 0xFF == ord("q"):
                    break
    if writer is not None:
        writer.release()
    if not args.no_show:
        cv2.destroyAllWindows()
    if snapshot is not None:
        cv2.imwrite(str(png_path), snapshot)
    print(f"Video saved: {video_path}  (camera | range-Doppler | radar screen, slow motion x{slow:.1f})")
    print(f"Snapshot saved: {png_path}")
    return 0


def run_radar_track(cfg: Config, args: argparse.Namespace) -> int:
    # Run `radar track`: radar detections -> Kalman filter in the (x, z) plane, compared
    # with the truth (and, as a reference, the camera-only filter's x error).
    #
    # Parameters:
    #     cfg:  full Config.  args: args.out, args.no_show.
    # Input: config and flags.
    # Output: exit code 0. Prints RMS errors, saves outputs/radar_track.png.
    from pathlib import Path

    import matplotlib.pyplot as plt
    import numpy as np

    from .kalman import filter_throw
    from .radar.scene import lift_throw
    from .radar.simulated import SimulatedRadar
    from .radar.tracking import track_radar
    from .synthetic import generate_throw

    throw = generate_throw(cfg.synthetic)
    track = lift_throw(throw, cfg.radar_scene)
    radar = SimulatedRadar(cfg.radar, cfg.radar_scene, cfg.cfar, track)
    out = track_radar(radar, cfg.radar, cfg.radar_scene.radar_pos_m, cfg.radar_track)
    t = out["t"]
    truth = np.array([np.interp(t, track.t, track.pos[:, i]) for i in (0, 2)]).T
    tvel = np.array([np.interp(t, track.t, track.vel[:, i]) for i in (0, 2)]).T

    def rms(a):
        return np.sqrt(np.nanmean(a ** 2, axis=0))
    raw, filt = rms(out["meas"] - truth), rms(out["pos"] - truth)
    bias = np.nanmean(out["meas"] - truth, axis=0)
    vel = rms(out["vel"][3:] - tvel[3:])
    cam = filter_throw(throw, cfg.kalman)
    cam_x = rms((cam["pos"][:, 0] - throw.true_pos[:, 0])[:, None])[0]
    print(f"SIMULATED radar, {len(t)} frames at {cfg.radar.frame_rate_hz:.0f} fps, track active in {out['active'].sum()}")
    print(f"position RMS error [x, z] cm:  raw radar {raw[0] * 100:.1f}, {raw[1] * 100:.1f}   "
          f"after Kalman {filt[0] * 100:.1f}, {filt[1] * 100:.1f}")
    print(f"z bias from the unseen height: {bias[1] * 100:+.1f} cm (a filter cannot average a bias away)")
    print(f"velocity RMS error [vx, vz] (after 3 frames): {vel[0]:.2f}, {vel[1]:.2f} m/s")
    print(f"reference: camera-only filter x error {cam_x * 100:.1f} cm at {throw.fps:g} fps "
          f"(the camera sees x and height, the radar sees x and depth)")

    from .plots import COLORS, apply_style
    apply_style()
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    for a, i, name in ((ax[0], 0, "x (sideways)"), (ax[1], 1, "z (depth)")):
        a.plot(track.t, track.pos[:, 2 * i], color=COLORS["truth"], label="truth")
        a.plot(t, out["meas"][:, i], ".", color=COLORS["measured"], label="radar detection")
        a.plot(t, out["pos"][:, i], color=COLORS["filtered"], label="Kalman")
        a.set(title=name, xlabel="time (s)", ylabel="metres")
    ax[0].legend()
    ax[2].plot(t, tvel[:, 1], color=COLORS["truth"], label="truth vz")
    ax[2].plot(t, out["vel"][:, 1], color=COLORS["filtered"], label="Kalman vz")
    ax[2].plot(t, tvel[:, 0], "--", color=COLORS["truth"], label="truth vx")
    ax[2].plot(t, out["vel"][:, 0], "--", color=COLORS["filtered"], label="Kalman vx")
    ax[2].set(title="velocity", xlabel="time (s)", ylabel="m/s"); ax[2].legend(fontsize=8)
    fig.tight_layout()
    outdir = Path(args.out); outdir.mkdir(parents=True, exist_ok=True)
    fig.savefig(outdir / "radar_track.png", dpi=120)
    print(f"Plot saved: {outdir / 'radar_track.png'}")
    if not args.no_show:
        plt.show()
    return 0


def run_radar_detect(cfg: Config, args: argparse.Namespace) -> int:
    # Run `radar detect`: replay the whole throw through the SIMULATED radar and print
    # every detection next to the truth, plus error statistics.
    #
    # Parameters:
    #     cfg:  full Config.  args: unused flags (kept for a uniform signature).
    # Input: config.
    # Output: exit code 0. Prints a table and summary.
    import numpy as np

    from .radar.scene import lift_throw, true_polar
    from .radar.simulated import SimulatedRadar
    from .synthetic import generate_throw

    track = lift_throw(generate_throw(cfg.synthetic), cfg.radar_scene)
    radar = SimulatedRadar(cfg.radar, cfg.radar_scene, cfg.cfar, track)
    p = radar.params
    print("SIMULATED radar. Per frame: measured | truth   (range m, speed m/s toward radar, angle deg)")
    errs, missed, extra = [], 0, 0
    for f in radar.frames():
        for det in f.detections:
            pos, vel = track.state_at(det.t)
            r, v, a = true_polar(pos, vel, cfg.radar_scene.radar_pos_m)
            errs.append((det.range_m - r, det.speed_mps - v, det.angle_deg - a))
            print(f"t={det.t:5.3f}  {det.range_m:6.2f} {det.speed_mps:+6.2f} {det.angle_deg:+6.1f}  |  "
                  f"{r:6.2f} {v:+6.2f} {a:+6.1f}   snr {det.snr_db:4.1f} dB")
        missed += not f.detections
        extra += max(len(f.detections) - 1, 0)
    e = np.array(errs)
    print(f"{len(e)} detections, {missed} frames with none, {extra} extra detections")
    print(f"error RMS: range {np.sqrt((e[:, 0] ** 2).mean()) * 100:.1f} cm (bin {p.range_resolution_m * 100:.1f} cm), "
          f"speed {np.sqrt((e[:, 1] ** 2).mean()):.2f} m/s (bin {p.speed_resolution_mps:.2f}), "
          f"angle {np.sqrt((e[:, 2] ** 2).mean()):.1f} deg (max {np.abs(e[:, 2]).max():.1f})")
    return 0


def run_radar_map(cfg: Config, args: argparse.Namespace) -> int:
    # Run `radar map`: the range-Doppler map of one frame, before and after clutter removal.
    #
    # Parameters:
    #     cfg:  full Config (uses synthetic, radar, radar_scene).
    #     args: args.frame (radar frame number), args.out, args.no_show.
    # Input: config and flags.
    # Output: exit code 0. Saves outputs/radar_map.png (the ball is circled at its true
    #         range and speed) and prints the truth.
    from pathlib import Path

    import matplotlib.pyplot as plt
    import numpy as np

    from .radar.params import derive_params
    from .radar.processing import (cfar_detect, doppler_fft, range_doppler_power, range_fft,
                                   remove_static_clutter, speed_axis)
    from .radar.scene import lift_throw, radar_frame_times, true_polar
    from .radar.signal_sim import ball_target, simulate_frame, static_targets
    from .synthetic import generate_throw

    rc, sc = cfg.radar, cfg.radar_scene
    params = derive_params(rc)
    track = lift_throw(generate_throw(cfg.synthetic), sc)
    times = radar_frame_times(track, rc.frame_rate_hz)
    k = min(max(args.frame, 0), len(times) - 1)
    ball = ball_target(track, float(times[k]), sc)
    cube = simulate_frame(rc, params, sc, [ball, *static_targets(sc)], np.random.default_rng(sc.seed + k))
    rng_m, v, ang = true_polar(ball.pos, ball.vel, sc.radar_pos_m)
    # The map shows the ball at its MID-frame range (it moves during the 5.8 ms frame).
    mid_range = rng_m - v * rc.n_chirps / 2 * rc.chirp_period_s
    print(f"Radar frame {k} (t = {times[k]:.2f} s). TRUTH: range {mid_range:.2f} m (mid-frame), "
          f"speed toward radar {v:.2f} m/s, angle {ang:+.1f} deg")

    profiles = range_fft(cube)
    maps = {"after range + Doppler FFT": doppler_fft(profiles),
            "after clutter removal": doppler_fft(remove_static_clutter(profiles))}
    speeds = speed_axis(rc.n_chirps, params.speed_resolution_mps)
    detections = cfar_detect(range_doppler_power(maps["after clutter removal"]), cfg.cfar)
    for d, r in detections:
        print(f"  CFAR detection: range {r * params.range_resolution_m:.2f} m, speed {speeds[d]:+.2f} m/s")
    if len(detections) == 0:
        print("  CFAR: no detections")

    from .plots import apply_style
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), sharey=True)
    for ax, (title, m) in zip(axes, maps.items()):
        db = 20 * np.log10(np.abs(m[0]) + 1e-12)
        # Each panel is scaled to its own peak: the wall is far stronger than the ball,
        # so a shared scale would hide the ball in the right-hand panel.
        im = ax.imshow(db, aspect="auto", cmap="viridis", vmin=db.max() - 45, vmax=db.max(),
                       extent=[0, params.max_range_m, speeds[-1], speeds[0]])
        ax.plot(mid_range, v, "o", mfc="none", mec="white", ms=16, mew=1.5)
        ax.set(title=title, xlabel="range (m)")
        peak = np.unravel_index(np.argmax(db), db.shape)
        print(f"  {title}: strongest cell at range {peak[1] * params.range_resolution_m:.2f} m, "
              f"speed {speeds[peak[0]]:+.2f} m/s")
        fig.colorbar(im, ax=ax, label="dB")
    axes[0].set_ylabel("speed toward radar (m/s)")
    if len(detections):
        axes[1].plot(detections[:, 1] * params.range_resolution_m, speeds[detections[:, 0]],
                     "x", color="red", ms=9, mew=2, label="CFAR detection")
        axes[1].legend(loc="upper right")
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "radar_map.png", dpi=120)
    print(f"Plot saved: {out / 'radar_map.png'}")
    if not args.no_show:
        plt.show()
    return 0


def main(argv: list[str] | None = None) -> int:
    # Program entry point: parse arguments, build the config, dispatch the command.
    #
    # Parameters:
    #     argv: command-line arguments without the program name, e.g.
    #           ["synth", "--seed", "7"]. None = read from sys.argv
    #           (passing a list lets tests call main() directly).
    # Input: the command and its flags as a list of strings.
    # Output: exit code as an int (0 = success).
    args = build_parser().parse_args(argv)
    cfg = apply_overrides(default_config(), args)

    if args.command == "synth":
        return run_synth(cfg, args)

    if args.command == "radar":
        from .radar.params import derive_params, format_report
        if args.action == "params":
            print(format_report(cfg.radar, derive_params(cfg.radar)))
            return 0
        if args.action == "map":
            return run_radar_map(cfg, args)
        if args.action == "detect":
            return run_radar_detect(cfg, args)
        if args.action == "track":
            return run_radar_track(cfg, args)
        if args.action == "charts":
            return run_radar_charts(cfg, args)
        if args.action == "show":
            return run_radar_show(cfg, args)
        return run_radar_signal(cfg, args)
    if args.command == "kalman":
        return run_kalman(cfg, args)
    if args.command == "gimbal":
        return run_gimbal(cfg, args)
    if args.command == "aim":
        return run_aim(cfg, args)
    if args.command == "calibrate":
        return run_calibrate(cfg, args)
    if args.command == "detect":
        return run_detect(cfg, args)
    if args.command == "hsv":
        from .hsv_tool import run_hsv_tool
        return run_hsv_tool(args.video, cfg.detection)

    if args.command == "label":
        from .labeler import run_labeler
        return run_labeler(args.video, args.count, args.start, args.end)

    return run_track(cfg, args)          # argparse guarantees the command is "track"


if __name__ == "__main__":
    sys.exit(main())
