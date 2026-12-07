"""R0: what the radar can see, derived from its settings.

An FMCW radar sends a "chirp": a tone whose frequency ramps linearly with time
(slope S = B / ramp_time, in Hz/s). The echo from a target at range R comes
back 2R/c seconds late. Mixing echo with the outgoing chirp leaves a constant
"beat" tone of frequency

    f_beat = S * (2R / c)            (delay x slope)

so measuring a frequency measures distance. Everything below follows from that
one line plus the phase change from chirp to chirp (Doppler), derived in R1.

THE FOUR HEADLINE NUMBERS
  Range resolution   dR    = c / (2 * B_s)        B_s = bandwidth actually sampled
  Max range          Rmax  = fs * c / (2 * S)     beat tone must stay below fs
                           = N_samples * dR       (same thing, see below)
  Speed resolution   dv    = lambda / (2 * N_chirps * Tc)
  Max speed          vmax  = lambda / (4 * Tc)

Why those? Range: two targets are separable when their beat tones differ by
more than one FFT bin, 1/T_sampled; with f = 2SR/c that is dR = c/(2*S*T_s)
= c/(2*B_s). Speed: a target moving v changes the round-trip path by 2*v*Tc per
chirp, i.e. a phase step of 4*pi*v*Tc/lambda. Phase is only known modulo 2*pi, and
we need to tell +v from -v, so |step| < pi  ->  vmax = lambda/(4*Tc). The Doppler
FFT over N chirps has bins of 2*pi/N rad/chirp, which gives dv.

WHY NOT SAMPLE THE WHOLE SWEEP: 256 samples over the full 4 GHz would give only
256 * 3.75 cm = 9.6 m. Real radars start the ADC after the ramp starts and stop
before it ends, so B_s < B. Here: B_s = S * N_samples / fs.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..config import RadarConfig

SPEED_OF_LIGHT = 299_792_458.0  # m/s


@dataclass(frozen=True)
class RadarParams:
    """Derived radar numbers. All SI units (Hz, s, m, m/s)."""
    wavelength_m: float
    slope_hz_per_s: float
    sampled_bandwidth_hz: float
    range_resolution_m: float
    max_range_m: float
    speed_resolution_mps: float
    max_speed_mps: float
    frame_active_s: float          # time spent chirping inside one frame
    max_beat_hz: float             # beat tone of a target at max_range_m


def derive_params(cfg: RadarConfig) -> RadarParams:
    # Turn the radar settings into resolutions and limits.
    #
    # Parameters:
    #     cfg: RadarConfig (frequencies, chirp timing, sample counts).
    # Input: the settings.
    # Output: a RadarParams. Raises ValueError if the timing is impossible
    #         (samples do not fit inside the ramp, chirps overlap, frame too short).
    sample_window_s = cfg.n_samples / cfg.sample_rate_hz
    if sample_window_s > cfg.ramp_time_s:
        raise ValueError(f"{cfg.n_samples} samples at {cfg.sample_rate_hz:.3g} Hz take "
                         f"{sample_window_s:.3g} s, longer than the {cfg.ramp_time_s:.3g} s ramp")
    if cfg.ramp_time_s > cfg.chirp_period_s:
        raise ValueError("ramp is longer than the chirp period (chirps would overlap)")
    frame_active_s = cfg.n_chirps * cfg.chirp_period_s
    if frame_active_s > 1.0 / cfg.frame_rate_hz:
        raise ValueError("chirps do not fit inside one frame period")

    centre_hz = cfg.start_freq_hz + cfg.bandwidth_hz / 2.0
    wavelength = SPEED_OF_LIGHT / centre_hz
    slope = cfg.bandwidth_hz / cfg.ramp_time_s
    sampled_bw = slope * sample_window_s
    return RadarParams(
        wavelength_m=wavelength,
        slope_hz_per_s=slope,
        sampled_bandwidth_hz=sampled_bw,
        range_resolution_m=SPEED_OF_LIGHT / (2.0 * sampled_bw),
        max_range_m=cfg.sample_rate_hz * SPEED_OF_LIGHT / (2.0 * slope),
        speed_resolution_mps=wavelength / (2.0 * cfg.n_chirps * cfg.chirp_period_s),
        max_speed_mps=wavelength / (4.0 * cfg.chirp_period_s),
        frame_active_s=frame_active_s,
        max_beat_hz=cfg.sample_rate_hz,
    )


def format_report(cfg: RadarConfig, p: RadarParams) -> str:
    # Human-readable summary of the radar, for the `radar params` command.
    #
    # Parameters:
    #     cfg: the settings. p: the derived numbers from derive_params(cfg).
    # Input: both objects.
    # Output: a multi-line string.
    return "\n".join([
        "SIMULATED FMCW radar (IWR6843-style, 60 GHz), no hardware involved",
        f"  sweep            {cfg.start_freq_hz / 1e9:.1f} GHz + {cfg.bandwidth_hz / 1e9:.1f} GHz "
        f"in {cfg.ramp_time_s * 1e6:.0f} us  (slope {p.slope_hz_per_s / 1e12:.0f} MHz/us)",
        f"  sampled          {cfg.n_samples} samples @ {cfg.sample_rate_hz / 1e6:.1f} MHz "
        f"= {p.sampled_bandwidth_hz / 1e9:.2f} GHz of the sweep",
        f"  chirps / frame   {cfg.n_chirps} every {cfg.chirp_period_s * 1e6:.0f} us "
        f"= {p.frame_active_s * 1e3:.2f} ms active, {cfg.frame_rate_hz:.0f} frames/s",
        f"  wavelength       {p.wavelength_m * 1e3:.2f} mm",
        f"  range resolution {p.range_resolution_m * 100:.2f} cm",
        f"  max range        {p.max_range_m:.2f} m",
        f"  speed resolution {p.speed_resolution_mps:.2f} m/s",
        f"  max speed        +/-{p.max_speed_mps:.2f} m/s",
    ])
