"""All adjustable settings in one place.

Why dataclasses instead of a YAML/JSON file?
  * No extra dependency (project rule: only opencv, numpy, matplotlib).
  * Type hints + comments live right next to each value.
  * Your editor autocompletes `cfg.gimbal.delay_ms`, and typos fail loudly
    instead of silently reading a missing key.

Each pipeline stage receives only its own section (e.g. the gimbal gets a
`GimbalConfig`), so modules don't depend on settings they don't use.

Units convention used across the whole project:
  * distance  -> metres (m)   (converted from pixels via the yardstick)
  * time      -> seconds (s)  (config uses ms where that reads more naturally)
  * angles    -> degrees (deg)
"""

from __future__ import annotations

from dataclasses import dataclass, field

# A yardstick is exactly 36 inches.
YARDSTICK_LENGTH_M = 0.9144


@dataclass
class VideoConfig:
    # None = trust the fps stored in the video file. Set this if your phone
    # saved a 240 fps slow-mo clip with 30 fps playback metadata.
    fps_override: float | None = None
    # If the file reports one of these, it is probably a slow-mo clip that was
    # "conformed" to normal playback speed -> we print a warning.
    suspicious_fps: tuple[float, ...] = (24.0, 25.0, 30.0)
    webcam_index: int = 0


@dataclass
class CalibrationConfig:
    reference_length_m: float = YARDSTICK_LENGTH_M
    # Used only when no calibration file exists for a video (e.g. webcam).
    fallback_px_per_m: float = 400.0


@dataclass
class DetectionConfig:
    # OpenCV HSV ranges: H is 0-179 (not 0-359), S and V are 0-255.
    # Defaults suit a bright orange ball; tune with the HSV helper (stage 2).
    hsv_lower: tuple[int, int, int] = (5, 120, 120)
    hsv_upper: tuple[int, int, int] = (25, 255, 255)
    # Red wraps around H=0/179; set a second range if your ball is red.
    hsv_lower2: tuple[int, int, int] | None = None
    hsv_upper2: tuple[int, int, int] | None = None
    morph_kernel_px: int = 5          # opening/closing to remove speckle
    min_radius_px: float = 3.0        # reject tiny blobs (noise)
    max_radius_px: float = 120.0      # reject huge blobs (e.g. a red car)
    min_circularity: float = 0.55     # 4*pi*area/perimeter^2, 1.0 = perfect circle
    use_bg_subtraction_fallback: bool = True
    bg_history: int = 200             # frames MOG2 uses to learn the background
    bg_var_threshold: float = 32.0


@dataclass
class KalmanConfig:
    # Measurement noise: how far (std dev) a detection typically is from the
    # true centre. ~1 cm is realistic for a well-detected ball.
    meas_sigma_m: float = 0.01
    # Process noise: how much the acceleration is allowed to wander
    # (jerk intensity). Explained properly in stage 3.
    process_jerk_sigma: float = 5.0
    # Initial uncertainty of velocity / acceleration when a track starts.
    init_vel_sigma: float = 10.0      # m/s
    init_acc_sigma: float = 20.0      # m/s^2
    # After this many missed detections in a row, drop the track.
    max_missed_frames: int = 15


@dataclass
class GimbalConfig:
    delay_ms: float = 100.0           # command latency (processing + actuation)
    max_slew_dps: float = 200.0       # top turning speed, degrees per second
    # Camera field of view, used to convert pixels <-> angles (pinhole model).
    # ~66 deg horizontal is typical for a phone main camera in 16:9 video.
    camera_hfov_deg: float = 66.0


@dataclass
class AimingConfig:
    # How far ahead "predict" mode aims. None = automatic (gimbal delay plus
    # an allowance for slewing), clamped into [min, max].
    lookahead_ms: float | None = None
    min_lookahead_ms: float = 100.0
    max_lookahead_ms: float = 200.0


@dataclass
class MetricsConfig:
    # Horizon for "prediction error in cm" (predicted at t vs truth at t+h).
    prediction_horizon_ms: float = 150.0


@dataclass
class OverlayConfig:
    trail_length: int = 40            # frames of past positions to draw
    predicted_path_s: float = 0.4     # how far into the future to draw the arc
    gif_fps: int = 15
    gif_width_px: int = 640


@dataclass
class SyntheticConfig:
    fps: float = 240.0
    duration_s: float = 1.2
    start_pos_m: tuple[float, float] = (0.3, 1.2)   # x right, y UP, from bottom-left
    launch_speed_mps: float = 6.0
    launch_angle_deg: float = 55.0
    gravity_mps2: float = 9.81
    # Air drag: a_drag = -k * |v| * v. k = 0.5*rho*Cd*A/m ≈ 0.02 /m for a
    # tennis ball. Real balls DO slow down, so the Kalman filter's
    # constant-acceleration model is slightly wrong, just like in reality.
    # Set 0 for perfect textbook physics.
    drag_per_m: float = 0.02
    noise_sigma_m: float = 0.008                     # detection jitter
    dropout_rate: float = 0.05                       # random single missed frames
    n_dropout_bursts: int = 2                        # occlusion-like gaps
    burst_length: int = 12                           # frames per gap
    seed: int = 42                                   # reproducible tests
    # Rendering (for testing the detector without real footage)
    frame_size_px: tuple[int, int] = (1280, 720)     # (width, height)
    px_per_m: float = 250.0                          # frame = 5.1 m x 2.9 m
    ball_radius_m: float = 0.033                     # tennis ball
    ball_color_bgr: tuple[int, int, int] = (0, 140, 255)  # orange (OpenCV is BGR)
    sensor_noise_sigma: float = 3.0                  # per-pixel grain, 0-255 scale


@dataclass
class Config:
    video: VideoConfig = field(default_factory=VideoConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    kalman: KalmanConfig = field(default_factory=KalmanConfig)
    gimbal: GimbalConfig = field(default_factory=GimbalConfig)
    aiming: AimingConfig = field(default_factory=AimingConfig)
    metrics: MetricsConfig = field(default_factory=MetricsConfig)
    overlay: OverlayConfig = field(default_factory=OverlayConfig)
    synthetic: SyntheticConfig = field(default_factory=SyntheticConfig)


def default_config() -> Config:
    # Fresh config object. Fresh each call, so one test changing a value
    # can never leak into another test.
    #
    # Parameters: none.
    # Input: nothing.
    # Output: a new Config with every section at its default values.
    return Config()
