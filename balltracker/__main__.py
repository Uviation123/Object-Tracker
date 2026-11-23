"""Command-line entry point:  python -m balltracker <command> [options]

Subcommands (like `git commit`, `git push`) keep each tool's options separate:
    track      run the full pipeline on a video file or the webcam
    synth      generate and plot a fake throw (no footage needed)
    calibrate  click the yardstick ends to get metres-per-pixel
    label      click-to-label ground truth frames
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace

from .config import Config, default_config


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="balltracker", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    track = sub.add_parser("track", help="track a ball in a video or the webcam")
    src = track.add_mutually_exclusive_group(required=True)
    src.add_argument("video", nargs="?", help="path to a video file")
    src.add_argument("--webcam", action="store_true", help="use the live webcam")
    track.add_argument("--labels", help="ground-truth JSON for accuracy metrics")
    track.add_argument("--fps", type=float, help="override the video's fps")
    track.add_argument("--delay-ms", type=float, help="gimbal command delay")
    track.add_argument("--slew-dps", type=float, help="gimbal max turn speed (deg/s)")
    track.add_argument("--lookahead-ms", type=float, help="predict-mode lead time")
    track.add_argument("--out", default="outputs", help="output folder")

    synth = sub.add_parser("synth", help="generate and plot a fake throw")
    synth.add_argument("--seed", type=int, help="random seed")
    synth.add_argument("--render", metavar="VIDEO", help="also render frames to this video file")

    cal = sub.add_parser("calibrate", help="click the yardstick ends")
    cal.add_argument("video")

    label = sub.add_parser("label", help="hand-label ball positions")
    label.add_argument("video")
    label.add_argument("--count", type=int, default=100, help="frames to label")

    return parser


def apply_overrides(cfg: Config, args: argparse.Namespace) -> Config:
    """Command-line flags win over config.py defaults.

    `dataclasses.replace` returns a modified *copy*, so the defaults are never
    mutated, which is safer than assigning attributes in place."""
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
    return cfg


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = apply_overrides(default_config(), args)

    # Each command is wired up in the stage that builds it.
    not_yet = {"synth": 1, "label": 7, "calibrate": 7, "track": 9}
    print(f"'{args.command}' is not implemented yet (arrives in stage {not_yet[args.command]}).")
    print(f"Loaded config OK: delay={cfg.gimbal.delay_ms} ms, slew={cfg.gimbal.max_slew_dps} deg/s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
