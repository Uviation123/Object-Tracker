"""R1b: generate the signal a real radar chip would record (the "data cube").

We do NOT simulate the 60 GHz wave (that would need ~120 GS/s). We simulate
what is left after the receiver MIXES the echo with the outgoing chirp: the
"beat" signal, a complex tone per chirp. (Complex = I and Q channels, as on the
IWR6843.)

THE MATH, for one target and one chirp
  Round trip path L = |tx -> target| + |target -> rx|   (~ 2R)
  Echo delay      tau = L / c
  Beat signal  s[n] = a * exp(j * 2*pi * ( L/lambda  +  S*tau * t_n ))     t_n = n / fs
                                   ^ phase A            ^ frequency B
  B: tone of frequency f_beat = S*tau = S*L/c. THE RANGE INFORMATION: the FFT
     over the n samples (R2) peaks at the bin matching f_beat.
  A: the carrier phase 2*pi*L/lambda. A mm of range change swings it a lot,
     because lambda is only 4.8 mm. THE SPEED INFORMATION: chirp to chirp, the
     target moves v*Tc closer, L shrinks by 2*v*Tc, so the phase steps by
         dphi = -2*pi * 2*v*Tc / lambda = -4*pi*v*Tc / lambda     (v > 0 approaching)
     Across 128 chirps that is a rotating phasor = a tone along the chirp axis;
     the Doppler FFT (R3) turns its frequency into speed.
  Antennas: rx k sits k*(lambda/2) along x, so L differs slightly per antenna ->
     phase step between neighbours of  -pi * sin(angle)  (R6 recovers the angle).

APPROXIMATIONS (all standard):
  * stop-and-hop: the target does not move during one 40 us ramp, only between
    chirps (it moves < 0.3 mm in a ramp, far below one range bin).
  * constant velocity inside one 5.8 ms frame (position/velocity taken at the
    frame start).
  * point targets, no multipath, no antenna pattern.

ECHO STRENGTH (radar equation): received power ~ RCS / R^4, so amplitude
~ sqrt(RCS) / R^2. We pin the scale with one number: the ball at the reference
range has a given SNR per raw sample; everything else follows.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..config import RadarConfig, RadarSceneConfig
from .params import SPEED_OF_LIGHT, RadarParams
from .scene import BallTrack3D


@dataclass(frozen=True)
class PointTarget:
    """One reflector. Velocity (0, 0, 0) = fixed (ground, wall)."""
    pos: np.ndarray   # (3,) metres at the frame start
    vel: np.ndarray   # (3,) m/s
    rcs_m2: float


def static_targets(scene: RadarSceneConfig) -> list[PointTarget]:
    # The fixed reflectors from the config (ground patches, wall).
    #
    # Parameters:
    #     scene: uses clutter = ((x, y, z, rcs), ...).
    # Input: scene settings.
    # Output: a list of PointTarget with zero velocity.
    return [PointTarget(np.array(c[:3], float), np.zeros(3), c[3]) for c in scene.clutter]


def simulate_frame(cfg: RadarConfig, params: RadarParams, scene: RadarSceneConfig,
                   targets: list[PointTarget], rng: np.random.Generator) -> np.ndarray:
    # Simulate one radar frame: the raw samples from every antenna.
    #
    # Parameters:
    #     cfg:     radar settings (timing, sample counts, antennas).
    #     params:  derived numbers (wavelength, slope).
    #     scene:   radar position and echo-strength settings.
    #     targets: everything that reflects (ball + fixed reflectors), positions
    #              given at the frame start.
    #     rng:     random generator for the receiver noise (reproducible).
    # Input: the scene description for one frame.
    # Output: complex array (n_rx, n_chirps, n_samples), the "data cube".
    lam, slope, c = params.wavelength_m, params.slope_hz_per_s, SPEED_OF_LIGHT
    radar = np.asarray(scene.radar_pos_m, float)
    # rx k is k half-wavelengths along +x from rx 0; tx sits at rx 0.
    rx_pos = radar + np.outer(np.arange(cfg.n_rx), [lam / 2.0, 0.0, 0.0])      # (n_rx, 3)
    t_chirp = np.arange(cfg.n_chirps) * cfg.chirp_period_s                     # (M,)
    t_n = np.arange(cfg.n_samples) / cfg.sample_rate_hz                        # (N,)
    ref_amp = scene.noise_sigma * 10.0 ** (scene.ball_snr_db_at_ref / 20.0)

    cube = np.zeros((cfg.n_rx, cfg.n_chirps, cfg.n_samples), dtype=complex)
    for tg in targets:
        p = tg.pos[None, :] + tg.vel[None, :] * t_chirp[:, None]               # (M, 3) per chirp
        r_tx = np.linalg.norm(p - radar, axis=1)                               # (M,)
        r_rx = np.linalg.norm(p[None, :, :] - rx_pos[:, None, :], axis=2)      # (K, M)
        path = r_tx[None, :] + r_rx                                            # (K, M) round trip L
        amp = ref_amp * np.sqrt(tg.rcs_m2 / scene.ball_rcs_m2) * (scene.ref_range_m / (path / 2.0)) ** 2
        phase_carrier = 2.0 * np.pi * path / lam                               # (K, M)
        f_beat = slope * path / c                                              # (K, M) Hz
        cube += (amp * np.exp(1j * phase_carrier))[:, :, None] * np.exp(
            2j * np.pi * f_beat[:, :, None] * t_n[None, None, :])

    sigma = scene.noise_sigma / np.sqrt(2.0)       # split equally between I and Q
    cube += sigma * (rng.standard_normal(cube.shape) + 1j * rng.standard_normal(cube.shape))
    return cube


def ball_target(track: BallTrack3D, t: float, scene: RadarSceneConfig) -> PointTarget | None:
    # The ball as a radar target at time t.
    #
    # Parameters:
    #     track: the ball's 3D path.  t: frame start time in seconds.
    #     scene: uses ball_rcs_m2.
    # Input: path and time.
    # Output: a PointTarget, or None if the ball is not in flight at t.
    state = track.state_at(t)
    return None if state is None else PointTarget(state[0], state[1], scene.ball_rcs_m2)
