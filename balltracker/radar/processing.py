"""Radar signal processing: raw data cube -> range -> Doppler -> clutter -> CFAR -> angle.

Cube layout everywhere:  (antenna, chirp, sample)  ->  after R2: (antenna, chirp, range bin).

======================================================================================
R2  RANGE FFT   <- YOURS TO WRITE
======================================================================================
What we have: for every chirp, 256 complex samples of a sum of tones (one per
reflector, plus noise):

    x[n] = sum_i  a_i * exp(j * 2*pi * f_i * n / fs)          f_i = S * L_i / c

What we want: the f_i, because f_i = 2*S*R_i/c tells us the distance R_i.

The Discrete Fourier Transform does exactly that:

    X[k] = sum_{n=0}^{N-1}  x[n] * exp(-j * 2*pi * k * n / N)          k = 0 .. N-1

Each X[k] is "how much of x looks like a tone of frequency k * fs / N". A pure
tone with f = f_i makes |X[k]| peak at  k = f_i * N / fs.  Substituting
f_i = 2*S*R/c and B_s = S*N/fs:

    k = 2*S*R*N / (c*fs) = R / dR       with   dR = c / (2*B_s) = 4.68 cm

So bin k <-> range k * dR. (This is why max range = N * dR: N bins.)

Questions to answer before coding:
  1. Complex vs real input. Our samples are complex (I and Q), so frequencies run
     0 .. fs with no mirror image: ALL 256 bins are useful, no fftshift, no
     "keep half". (A real-only ADC would waste half the bins on mirror images.)
  2. Which axis? The FFT must run along the SAMPLE axis (last), once for every
     antenna and every chirp. np.fft.fft(x, axis=...) does all of them in one call.
  3. Resolution = 1 / (time sampled): bins are fs/N = 31 kHz apart; two reflectors
     closer than ~1 bin blur together. Longer sampling or more bandwidth = finer.

LEAKAGE AND WINDOWS (why the `window` argument exists)
  The DFT assumes the 256 samples repeat forever. A tone that does not complete a
  whole number of cycles in the window gets chopped at the edges, and its energy
  smears into neighbouring bins as a sinc shape: the first side lobe is only
  -13 dB, decaying slowly (6 dB per octave). Our wall is ~20 dB stronger than the
  ball, and rectangular-window leakage from it can bury the ball's tone.
  Fix: multiply the samples by a window that fades to ~0 at both ends before the
  FFT. A Hann window (np.hanning(N)) has side lobes below -31 dB falling at
  18 dB per octave. The price: the main lobe is ~1.5x wider (slightly blurrier
  range) and the peak is about half as tall (the window's average is 0.5).
  Rule of thumb in radar: take the blur, lose the leakage.

Contract for range_fft below is in its docstring; tests/test_radar_range.py checks it.

======================================================================================
R3  DOPPLER FFT   <- YOURS TO WRITE
======================================================================================
After the range FFT, bin r of chirp m holds the echo of whatever sits at range bin r.
Fix one range bin and look at it over the 128 chirps. For a target there, moving
at v toward the radar, each chirp the path shrinks 2*v*Tc, so the phase steps by

    dphi = -4*pi*v*Tc / lambda          (R1: negative because it approaches)

    y[m] = a * exp(j*phi0) * exp(j * m * dphi)          m = 0 .. M-1  (M = 128 chirps)

That is again a pure tone, now along the CHIRP axis, with "frequency"
dphi / (2*pi) cycles per chirp. Same tool, second time: an FFT over m puts its
peak in bin  k = dphi * M / (2*pi) = -2*v*Tc*M / lambda = -v / dv,
where dv = lambda / (2*M*Tc) = 0.42 m/s is the speed resolution (bin width).
Resolution again = 1 / (time observed): watching 128 chirps (5.8 ms) separates speeds
0.42 m/s apart; the sample spacing Tc sets the max speed (phase must stay in +-pi).

Three details:
  1. Axis: the FFT runs along axis 1 (chirps), for every antenna and every range bin.
     The result is the RANGE-DOPPLER MAP: rows = speed, columns = range.
  2. np.fft.fft orders bins as 0, 1, ..., M/2-1, -M/2, ..., -1 (positive frequencies
     first, then negative). For a map you want speed increasing smoothly, with zero
     speed in the middle, so apply np.fft.fftshift along the chirp axis: zero speed
     then sits at index M/2.
  3. Sign: from the formula above, bin k means speed -k*dv: approaching targets land on
     NEGATIVE frequency bins. We keep the FFT output honest (no flipping inside
     doppler_fft) and let `speed_axis` below carry the sign, so index i of the shifted
     output <-> speed -(i - M/2) * dv, and "toward the radar" is positive m/s.
  Window: the same leakage story as in R2, now along the chirps (the wall is strong
  and sits at zero speed). Hann again by default.

Pipeline order:  range_fft -> remove_static_clutter -> doppler_fft  (see R4 below).

======================================================================================
R5  CFAR DETECTION   (written by Claude at your request; read it until you can defend it)
======================================================================================
The map now has the ball as a bright spot in noise. How bright is "bright enough"?
A fixed threshold fails: the noise level changes with the settings, the antenna gain,
the temperature... set it low and noise spikes become false detections; set it high
and distant (weak) balls vanish. CFAR = Constant False Alarm Rate: the threshold
FOLLOWS the local noise level so the false-alarm probability stays constant.

Cell-averaging CFAR (CA-CFAR), for every "cell under test" (CUT):
    +-------------------------------+
    |  T T T T T T T T T T T T T    |   T = training cells: measure the local noise
    |  T G G G G G T ... (window)   |   G = guard cells: skipped, because a real
    |  T G G CUT G G T              |       target's energy leaks into its neighbours
    |  T G G G G G T                |       (Hann main lobe) and would inflate the
    |  T T T T T T T T T T T T T    |       noise estimate and hide itself
    +-------------------------------+
    noise     = mean power of the training cells
    threshold = alpha * noise
    detection = power(CUT) > threshold

Where does alpha come from? Detection works on POWER |X|^2. X is a sum of many
random noise samples, so it is complex Gaussian, and its power is exponentially
distributed:  P(power > x) = exp(-x / mean). Averaging N training cells gives the
noise estimate; working out the probability that a noise-only CUT exceeds
alpha * estimate gives (a standard result)

        Pfa = (1 + alpha / N) ** (-N)     ->     alpha = N * (Pfa ** (-1/N) - 1)

Example: N = 332 cells, Pfa = 1e-6  ->  alpha = 14.1 (+11.5 dB over the noise level).
Pfa is per cell: the map has 32768 cells, so 1e-6 gives ~0.03 false alarms a frame.
Note the price of a low Pfa: the ball must be 11.5 dB above the noise to be seen.
(Caveat: the theory assumes independent cells. The Hann window correlates neighbours,
so the real false-alarm rate is a bit different. Tests check it is the right order.)

Antennas: detection runs on the POWER SUMMED over the 4 antennas (non-coherent
integration): the noise averages down a little and the ball adds up.

Edges: the Doppler axis wraps (speed +max and -max are neighbours: aliasing is
circular), so training windows wrap around it. The range axis does not wrap, so
cells too close to the range edges to have a full window are simply not tested.

One ball lights up several neighbouring cells (its main lobe). We keep only the
strongest hit within +-peak_halfwidth cells: one ball, one detection.

Speed trick: the sum over a window comes from an "integral image" (a 2D running
sum): any rectangle sum is 4 lookups, so the cost does not depend on window size.
"""

from __future__ import annotations

import numpy as np

from ..config import CFARConfig, RadarConfig
from .interface import Detection
from .params import RadarParams


def range_fft(cube: np.ndarray, window: bool = True) -> np.ndarray:
    # Turn raw samples into range profiles: one FFT along the sample axis.
    #
    # Parameters:
    #     cube:   complex array (n_antennas, n_chirps, n_samples), raw beat samples.
    #     window: True = multiply the samples by a Hann window first (np.hanning),
    #             False = plain rectangular (no window).
    # Input: the raw data cube from signal_sim.simulate_frame.
    # Output: complex array of the SAME shape, (n_antennas, n_chirps, n_range_bins);
    #         bin k <-> range k * range_resolution. The input must not be modified.
    #
    # Step 1 (optional): window. np.hanning(N) is a 1D array of N weights rising
    # 0 -> 1 -> 0. Multiplying a (antenna, chirp, N) cube by a (N,) array lines it
    # up with the LAST axis (numpy broadcasting), so every chirp of every antenna
    # gets the same window. `cube * w` makes a new array, so the input is untouched.
    # Step 2: np.fft.fft(..., axis=-1) runs one length-N FFT per (antenna, chirp),
    # along the sample axis. Bin k comes out as range k * dR.
    samples = cube
    if window:
        samples = cube * np.hanning(cube.shape[-1])
    return np.fft.fft(samples, axis=-1)


def remove_static_clutter(range_profiles: np.ndarray) -> np.ndarray:
    # R4: delete everything that does not change from chirp to chirp.
    #
    # Why this works: a fixed reflector (ground, wall) returns the SAME complex value in
    # a given range bin on every chirp: its phase step is 0, i.e. zero speed. The average
    # over the 128 chirps of a constant is that constant, so subtracting the average
    # cancels it exactly. A moving ball's value rotates (step -4*pi*v*Tc/lambda), so
    # over the 128 chirps it sums to ~0, its average is ~0, and subtracting it changes
    # nothing. Noise is random: its average is ~0 too, so it survives untouched.
    # (This is the standard "zero-Doppler nulling" / mean subtraction.)
    #
    # Order matters: do it on the range profiles BEFORE doppler_fft. After a Hann
    # window the constant is no longer constant, and the subtraction would leave a
    # residue that leaks into nearby speed bins.
    #
    # COST: anything with near-zero speed toward the radar is removed too. A ball
    # whose speed is within roughly one speed bin (0.42 m/s) of zero is attenuated or
    # lost. That is why the throw was lifted to 3D (it has real radial speed).
    #
    # Parameters:
    #     range_profiles: complex array (n_antennas, n_chirps, n_range_bins), range_fft output.
    # Input: range profiles for every chirp.
    # Output: new array, same shape, each (antenna, range bin) with its mean over the
    #         chirp axis (axis 1) removed. The input is not modified.
    return range_profiles - range_profiles.mean(axis=1, keepdims=True)


def doppler_fft(cube: np.ndarray, window: bool = True) -> np.ndarray:
    # Turn range profiles into the range-Doppler map: one FFT along the chirp axis.
    #
    # Parameters:
    #     cube:   complex array (n_antennas, n_chirps, n_range_bins), the output of range_fft.
    #     window: True = multiply by a Hann window along the chirps first, False = none.
    # Input: range profiles for every chirp.
    # Output: complex array of the SAME shape, (n_antennas, n_doppler_bins, n_range_bins).
    #         Axis 1 is shifted (np.fft.fftshift) so zero speed is at index n_chirps // 2;
    #         index i <-> speed speed_axis(...)[i]. The input must not be modified.
    #
    # Step 1 (optional): window along the chirps. The cube is (antenna, chirp, range bin),
    # so the chirp axis is axis 1. np.hanning(M) alone has shape (M,) and would line up
    # with the LAST axis (range bins): wrong. [:, None] turns it into a (M, 1) column,
    # which numpy lines up with axis 1 and repeats across every range bin (and antenna).
    # Step 2: np.fft.fft(..., axis=1) = one length-M FFT per (antenna, range bin), along
    # the chirps. Bin k is the speed -k * dv (see the R3 notes at the top of this file).
    # Step 3: fftshift along axis 1 (note: `axes`, plural) moves zero speed to index M // 2.
    samples = cube
    if window:
        samples = cube * np.hanning(cube.shape[1])[:, None]
    return np.fft.fftshift(np.fft.fft(samples, axis=1), axes=1)


def speed_axis(n_chirps: int, speed_resolution_mps: float) -> np.ndarray:
    # Speed in m/s of every Doppler bin of doppler_fft's output (axis 1).
    #
    # Parameters:
    #     n_chirps:             number of chirps = number of Doppler bins (M).
    #     speed_resolution_mps: bin width dv from RadarParams.
    # Input: the FFT length and the bin width.
    # Output: (M,) array, index M // 2 is 0 m/s. The sign is flipped on purpose
    #         (see the R3 notes): index 0 is +max speed (approaching), the last
    #         index is just short of -max speed (receding).
    return -(np.arange(n_chirps) - n_chirps // 2) * speed_resolution_mps


# ----------------------------------------------------------------------------------- R5

def range_doppler_power(rd_map: np.ndarray) -> np.ndarray:
    # Detection input: power summed over the antennas.
    #
    # Parameters:
    #     rd_map: complex (n_antennas, n_doppler, n_range), doppler_fft output.
    # Input: the range-Doppler map for every antenna.
    # Output: real array (n_doppler, n_range) = sum over antennas of |value|^2.
    return (np.abs(rd_map) ** 2).sum(axis=0)


def cfar_alpha(n_train: int, pfa: float) -> float:
    # The threshold multiplier that gives a chosen false-alarm probability.
    #
    # Parameters:
    #     n_train: number of training cells averaged for the noise estimate.
    #     pfa:     wanted probability that a noise-only cell crosses the threshold.
    # Input: the two numbers.
    # Output: alpha in  threshold = alpha * noise_estimate  (derivation: R5 notes above).
    return float(n_train * (pfa ** (-1.0 / n_train) - 1.0))


def cfar_n_train(cfg: CFARConfig) -> int:
    # How many training cells each CFAR window averages.
    #
    # Parameters:
    #     cfg: guard and training half-widths.
    # Input: the CFAR settings.
    # Output: (whole window area) - (guard window area, including the cell under test).
    hd, hr = cfg.guard_doppler + cfg.train_doppler, cfg.guard_range + cfg.train_range
    return (2 * hd + 1) * (2 * hr + 1) - (2 * cfg.guard_doppler + 1) * (2 * cfg.guard_range + 1)


def _window_sums(power: np.ndarray, half_d: int, half_r: int) -> np.ndarray:
    # Sum of `power` over a (2*half_d+1) x (2*half_r+1) window centred on every cell,
    # using an integral image. Doppler (axis 0) wraps around; range (axis 1) does not,
    # so only centres with a full window are returned.
    #
    # Parameters:
    #     power:  (n_doppler, n_range) real array.
    #     half_d: window half-height in Doppler cells.  half_r: half-width in range cells.
    # Input: the power map and the window size.
    # Output: (n_doppler, n_range - 2*half_r) array; column c is the window centred on
    #         range bin c + half_r.
    rows, cols = power.shape
    padded = np.pad(power, ((half_d, half_d), (0, 0)), mode="wrap")
    s = np.zeros((padded.shape[0] + 1, cols + 1))
    s[1:, 1:] = padded.cumsum(axis=0).cumsum(axis=1)       # s[i, j] = sum of padded[:i, :j]
    h, w = 2 * half_d + 1, 2 * half_r + 1
    # rectangle sum = bottom-right - top-right - bottom-left + top-left
    return s[h:, w:] - s[:rows, w:] - s[h:, : cols - w + 1] + s[:rows, : cols - w + 1]


def cfar_mask(power: np.ndarray, cfg: CFARConfig) -> tuple[np.ndarray, np.ndarray]:
    # Cell-averaging CFAR: which cells are above their own local noise threshold?
    #
    # Parameters:
    #     power: (n_doppler, n_range) real array, e.g. range_doppler_power(...).
    #     cfg:   guard / training sizes (half-widths) and pfa.
    # Input: the power map.
    # Output: (hits, threshold), both (n_doppler, n_range). hits is bool. threshold is
    #         NaN where the cell has no full window (near the range edges): untested, never a hit.
    hd, hr = cfg.guard_doppler + cfg.train_doppler, cfg.guard_range + cfg.train_range
    big = _window_sums(power, hd, hr)                          # guard + training + CUT
    small = _window_sums(power, cfg.guard_doppler, cfg.guard_range)     # guard + CUT
    off = hr - cfg.guard_range                                 # line the narrower window up
    small = small[:, off: off + big.shape[1]]
    n_train = cfar_n_train(cfg)
    noise = (big - small) / n_train
    thr = np.full(power.shape, np.nan)
    thr[:, hr: power.shape[1] - hr] = cfar_alpha(n_train, cfg.pfa) * noise
    hits = np.zeros(power.shape, dtype=bool)
    hits[:, hr: power.shape[1] - hr] = power[:, hr: power.shape[1] - hr] > thr[:, hr: power.shape[1] - hr]
    return hits, thr


def cfar_detect(power: np.ndarray, cfg: CFARConfig) -> np.ndarray:
    # CFAR plus peak picking: one detection per target.
    #
    # Parameters:
    #     power: (n_doppler, n_range) real array, e.g. range_doppler_power(...).
    #     cfg:   CFAR sizes, pfa and peak_halfwidth.
    # Input: the power map.
    # Output: (K, 2) int array of (doppler_bin, range_bin), strongest first. A hit is
    #         kept only if no other cell within +-peak_halfwidth is stronger (the Doppler
    #         axis wraps around, the range axis does not).
    hits, _ = cfar_mask(power, cfg)
    rows, cols = power.shape
    k = cfg.peak_halfwidth
    kept = []
    for d, r in np.argwhere(hits):
        d_idx = np.arange(d - k, d + k + 1) % rows
        r_idx = np.arange(max(r - k, 0), min(r + k + 1, cols))
        if power[d, r] >= power[np.ix_(d_idx, r_idx)].max():
            kept.append((d, r))
    kept.sort(key=lambda c: -power[c])
    return np.array(kept, dtype=int).reshape(-1, 2)


# ----------------------------------------------------------------------------------- R6

def estimate_angle(antenna_values: np.ndarray, fft_size: int = 64) -> float:
    # The third FFT: angle of arrival from the same cell seen by the 4 antennas.
    #
    # THE MATH. The antennas sit d = lambda/2 apart along x. A target in direction u =
    # sin(angle) is slightly closer to the rightmost antenna, so antenna k sees the
    # echo with an extra phase of  -2*pi*k*d*u/lambda = -pi*k*u  (R1 test checks this):
    #     v[k] = A * exp(-j*pi*u*k),   k = 0..3.
    # That is a tone along the ANTENNA axis, of frequency f = -u/2 cycles per antenna.
    # Same trick a third time: FFT over k, find the peak. Bin m of a length-Nf FFT is
    # f = m/Nf, so (using fftshift to order bins from -Nf/2) u = sin(angle) = -2*m/Nf.
    #
    # HOW GOOD CAN IT BE? Only 4 samples: the FFT's own resolution is 1/4 cycle/antenna,
    # i.e. a main lobe about 0.5 wide in sin(angle) (~29 deg at broadside). Zero-padding
    # to Nf = 64 does NOT add resolution (two targets 15 deg apart still merge); it only
    # interpolates the peak position, giving finer angle steps for a SINGLE target.
    # Noise limits the accuracy; the tests measure it. No window: with 4 samples it
    # would only blur, and we expect one target per range-Doppler cell.
    #
    # Parameters:
    #     antenna_values: complex (n_antennas,), the cell's value on each antenna.
    #     fft_size:       zero-padded FFT length (>= n_antennas).
    # Input: one cell across the antennas.
    # Output: angle in degrees, positive toward +x.
    spectrum = np.abs(np.fft.fftshift(np.fft.fft(antenna_values, n=fft_size)))
    m = int(np.argmax(spectrum)) - fft_size // 2                  # signed bin number
    sin_angle = np.clip(-2.0 * m / fft_size, -1.0, 1.0)
    return float(np.degrees(np.arcsin(sin_angle)))


def detect_frame(cube: np.ndarray, rcfg: RadarConfig, params: RadarParams, cfar_cfg: CFARConfig,
                 t_start: float) -> tuple[list[Detection], np.ndarray]:
    # The whole processing chain for one frame: raw cube -> list of detections.
    #
    #   range FFT -> clutter removal -> Doppler FFT -> CFAR -> angle FFT -> Detection list
    #
    # Parameters:
    #     cube:     complex (n_rx, n_chirps, n_samples), from signal_sim.simulate_frame.
    #     rcfg:     radar settings (chirp timing, angle FFT size).
    #     params:   derived numbers (range and speed resolution).
    #     cfar_cfg: CFAR settings.
    #     t_start:  time of the first chirp, seconds.
    # Input: one frame of raw data.
    # Output: (detections, power_map). Each Detection is stamped at the MIDDLE of the
    #         frame's chirps: the ball moves during the 5.8 ms, and range/speed from the
    #         map describe it at that moment. power_map is the (n_doppler, n_range)
    #         power used for detection (for plotting).
    rd = doppler_fft(remove_static_clutter(range_fft(cube)))
    power = range_doppler_power(rd)
    cells = cfar_detect(power, cfar_cfg)
    _, thr = cfar_mask(power, cfar_cfg)
    alpha_db = 10.0 * np.log10(cfar_alpha(cfar_n_train(cfar_cfg), cfar_cfg.pfa))
    speeds = speed_axis(rcfg.n_chirps, params.speed_resolution_mps)
    t_mid = t_start + rcfg.n_chirps / 2.0 * rcfg.chirp_period_s
    detections = []
    for d, r in cells:
        snr_db = 10.0 * np.log10(power[d, r] / thr[d, r]) + alpha_db   # power / noise estimate
        detections.append(Detection(t=t_mid, range_m=float(r * params.range_resolution_m),
                                    speed_mps=float(speeds[d]),
                                    angle_deg=estimate_angle(rd[:, d, r], rcfg.angle_fft_size),
                                    snr_db=float(snr_db)))
    return detections, power
