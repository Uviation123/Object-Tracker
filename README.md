# Ball tracker

Tracks a thrown ball, predicts where it will be, and aims a simulated gimbal at it.
Pure Python with only `numpy`, `opencv-python` and `matplotlib`.

- **Detector**: HSV colour mask (with a background-subtraction fallback) finds the ball in each frame.
- **Kalman filter**: smooths the noisy detections, learns gravity, predicts the future.
- **Simulated gimbal**: command delay and a turn-speed limit, so aiming has to be done *ahead* of the ball.
- **Chase vs predict**: aim where the ball is now, or where it will be after the gimbal's delay; compared side by side.
- **Simulated radar** (this README's second half): a software FMCW radar that feeds the same filter.

```
python -m venv .venv && .venv\Scripts\activate && pip install -r requirements.txt
python -m balltracker --help            # all commands
python -m balltracker synth             # fake throw, no footage needed
python -m unittest discover -s tests    # all tests
```

---

# Simulated radar

> **THIS RADAR IS SIMULATED.** There is no radar hardware, no recorded radar data and no
> TI software here. The code *generates* the signal a 60 GHz FMCW radar chip would record,
> then *processes* it the way the chip's firmware does. The parameters are modelled on the
> TI IWR6843, but nothing in this repository has been measured on a real device.

![camera, range-Doppler map and radar screen](docs/radar_view.png)

*Left to right: camera (orange line = where the radar says the ball is sideways; the radar
cannot see height), range-Doppler map with the CFAR detection circled, radar screen.
`python -m balltracker radar show` writes this as a video.*

## What is simulated, and what is not

| Simulated | Not modelled |
|---|---|
| The beat signal after mixing (complex tone per chirp, I and Q) | The 60 GHz carrier itself |
| Phase change chirp to chirp from the ball's speed | Antenna patterns, beam shape |
| 4 receive antennas, half a wavelength apart | Multipath, ground bounce of the ball |
| Echo power falling as 1/R^4 (radar equation) | ADC quantisation, phase noise, TX-RX leakage |
| Receiver noise; fixed ground and wall reflectors | Moving clutter, several balls |
| The ball's 3D path (the 2D throw plus constant depth speed) | Real ball radar cross-section measurements (we use pi r^2) |

## Radar settings

`python -m balltracker radar params` prints these (settings in `RadarConfig`, `config.py`).

| Setting | Value |
|---|---|
| Sweep | 60 GHz + 4 GHz in 40 us (slope 100 MHz/us); wavelength 4.84 mm |
| Samples | 256 per chirp at 8 MHz (samples 32 us of the ramp = 3.2 GHz) |
| Chirps | 128 per frame, one every 45 us (5.8 ms active), 20 frames/s |
| **Range resolution** | **4.68 cm** |
| **Max range** | **11.99 m** |
| **Speed resolution** | **0.42 m/s** |
| **Max speed** | **+/-26.86 m/s** |

Why only 3.2 of the 4 GHz are sampled: 256 samples over the full sweep would reach only
256 x 3.75 cm = 9.6 m. Sampling part of the ramp (as real radars do) trades a little
resolution for the required 10+ m range.

## Pipeline

```
ball path -> beat signal -> range FFT -> clutter removal -> Doppler FFT -> CFAR -> angle FFT -> detections
              (R1)            (R2)         (R4)               (R3)         (R5)    (R6)          -> Kalman (R7)
```

| Step | The idea |
|---|---|
| Beat signal | Echo delay tau = L/c; after mixing, a tone of frequency S*tau (range) whose phase 2*pi*L/lambda steps by -4*pi*v*Tc/lambda each chirp (speed). |
| Range FFT | FFT over the 256 samples; bin k means range k x 4.68 cm. Hann window against leakage from the strong wall. |
| Clutter removal | Subtract the mean over chirps per range bin: fixed reflectors cancel exactly, the moving ball survives. |
| Doppler FFT | FFT over the 128 chirps; bin = speed. Output is the range-Doppler map. |
| CFAR | Cell-averaging 2D CFAR: threshold = alpha x local noise, alpha = N(Pfa^(-1/N) - 1), so the false-alarm rate stays constant without a hand-tuned threshold. |
| Angle FFT | The 4 antennas see a phase step of -pi*sin(angle); a zero-padded FFT across them finds it. |

Every function's docstring explains its math. Start with `balltracker/radar/params.py`
and the long comment at the top of `balltracker/radar/processing.py`.

## Accuracy (simulated throw, 24 radar frames)

`python -m balltracker radar detect` / `radar charts`:

| | RMS error | Bin size |
|---|---|---|
| Range | 1.5 cm | 4.7 cm |
| Speed toward radar | 0.14 m/s | 0.42 m/s |
| Angle | 0.6 deg (max 1.3) | 1.8 deg (zero-padded step) |

![detected vs true](docs/radar_charts.png)

The ball is detected in all 24 frames with no false alarms. Detections feed the Kalman
filter (`radar track`), tracking in the radar's (x, depth) plane:

| | x (sideways) | z (depth) |
|---|---|---|
| Raw radar position error | 7.2 cm | 6.1 cm |
| After Kalman filter | 5.2 cm | 6.5 cm |

For comparison the camera-only filter gets 0.4 cm in x at 240 fps. The radar's value is
**depth**, which a single camera cannot see.

## Known limits (found while building it)

- **No height.** The antenna row is horizontal, so it measures sin(angle) = dx/range only.
  Range mixes height and depth; assuming the ball is at the radar's height makes depth read
  about h^2/(2z) too high (a +4.5 cm average bias here). A filter averages away noise, not bias.
- **Zero radial speed is invisible.** Clutter removal also deletes a ball with ~0 m/s toward the radar.
  That is why the 2D throw gets a depth speed (`ball_vz_mps`); set it to 0 and the ball vanishes.
- **Range migration above ~12 m/s.** The ball moves more than a range bin during one 5.8 ms frame, so the
  speed estimate degrades to ~1.5 bins. Irrelevant for this throw (about 4 m/s toward the radar); tested.
- **4 antennas = coarse angle.** A main lobe about 29 degrees wide: fine for one target, cannot separate two.
  Zero-padding interpolates the peak; it does not add resolution.
- **The radar-screen sweep is cosmetic.** This radar senses all angles every frame; the sweeping line only
  gives the display its familiar look.
- The Doppler speed is reported but not yet fed to the Kalman filter (it would need an extended filter, and
  it depends on the unseen height).

## Commands

| Command | What it shows |
|---|---|
| `radar params` | resolutions and limits |
| `radar signal [--frame N]` | the raw simulated samples of one frame |
| `radar map [--frame N]` | range-Doppler map before / after clutter removal, CFAR detection marked |
| `radar detect` | every detection next to the truth, plus error statistics |
| `radar track` | Kalman filter on the detections (position, velocity) |
| `radar charts` | detected vs true range, speed, angle |
| `radar show [--substeps N]` | video: camera + range-Doppler map + radar screen |

All take `--no-show` (save only) and `--out DIR`.

## Swapping in a real TI radar

Everything downstream talks to the `RadarSource` protocol and `Detection` objects in
`balltracker/radar/interface.py`:

```python
Detection(t, range_m, speed_mps, angle_deg, snr_db)   # speed > 0 = approaching, angle > 0 = toward +x
class RadarSource:  frame_period_s: float;  def frames(self) -> Iterator[RadarFrame]
```

`SimulatedRadar` (`radar/simulated.py`) implements it by generating and processing signals.
A driver for a real IWR6843 board would implement the same two members by reading the
board's serial output (its demo firmware already runs the FFTs, clutter removal, CFAR and
angle estimation on-chip and reports detected points per frame). The Kalman adapter
(`radar/tracking.py`), charts and displays would not change. That driver is **not written**,
and the simulated numbers above say nothing about how a real board would perform.

## Layout

```
balltracker/radar/
  params.py      resolutions and limits          interface.py   Detection, RadarSource (swap point)
  scene.py       3D ball path, ground truth      simulated.py   SimulatedRadar
  signal_sim.py  beat-signal generator           tracking.py    detections -> Kalman filter
  processing.py  FFTs, clutter, CFAR, angle      viz.py         heatmap, radar screen, panels
  charts.py      accuracy charts
tests/test_radar_*.py
```
