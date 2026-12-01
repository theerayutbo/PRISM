# Cabled loops, 2026-11-30

Measured on real converters. **Not an MPT measurement**: no coil, no specimen, no object response.

## Setup

Transmitter: STEMlab 125-14, board A, OUT1. Passive Y, then a T to board B IN1 (LV) and, through 30 dB, to an
RTL-SDR. Board A OUT2 stays on the other leg of the Y, silent. IQ application on both boards, 250 kS/s around
29.0 MHz, 2048-sample periods, at most 0.01 of full scale, bursts under 4 s, independent clocks on all three
units. The baseband periods come from PRISM: three stepped tones, a ten-tone multisine, a logarithmic chirp, a
bipolar pulse.

The board must be identified by its MAC address before any transmission. The addresses had swapped after a
restart, and the first tone (0.01 of full scale, about 3 s) left an unconnected output of board B. The check was
added and every later burst used the stated path.

## Results

| Quantity | Board B IN1 | RTL-SDR |
|---|---|---|
| tone over noise in the capture band | 37.5 dB | 12.7 dB |
| clock against the transmitter | +11.12 ppm | -4.23 ppm |
| clock change over the 40 s sequence | -0.010 ppm | -0.018 ppm |
| gain at 1.95, 11.96, 60.06 kHz offset | 0.1565, 0.1565, 0.1561 | not flat, AGC off, 8 bits |
| amplitude spread over 0.2 s segments | 0.02 to 0.08 % | 0.2 to 0.4 % |
| worst line outside the tone, single tone | -82 dBc, noise limited | -64 dBc, noise limited |
| worst unexcited line, multisine | **-31 dBc** | **-31 dBc** |
| pulse lines, flatness over the strong lines | 0.05 dB | 0.16 dB |

Both receivers see the same multisine products, so they arise in the transmit chain. Folding one period and
comparing it with what was sent gives an error of nearly constant size (6 to 8 percent of the peak, which is
about 5 to 6 steps of the 14-bit DAC at this level) whatever the waveform. It rotates low-level parts by 10 to
40 degrees and leaves a constant-envelope tone untouched. Error vector: multisine 7.2 %, chirp 2.9 %, pulse
2.2 %. The cause is not established; a mid-scale transition of the DAC once per carrier half cycle would look
like this.

## What it says about PRISM

- The multisine evidence, run on these captures, reports odd-order distortion at 3.4 % with a significance of
  136 and refuses the record. That is the right answer. The same code on the record without clock correction
  reports clock drift and 11.23 ppm, against 11.12 ppm from the independent line fit; after correction it reports
  0.04 ppm.
- A single tone does not show this error. Multi-tone, chirp and pulse methods need an amplitude-linearity check
  (gain and phase against envelope) before H9, at the drive level that will be used. This is now part of H8 in the
  [commissioning list](../unified-commissioning.md).
- Nothing follows for currents in a coil or for tensor accuracy; the low band was measured later, see below. The receivers were
  compared with the commanded period, not with a measured current, so no transfer impedance was formed.
- `LIVE_WAVEFORM_RELEASED` stays False. The test script is an operator tool outside this repository.

## Low band, same day: 122 Hz to 100 kHz

Same cables, without the RTL-SDR. The IQ application on both boards is tuned to 62.5 kHz, which is 512 lines of
the 122 Hz period grid, so the lines of a real PRISM period leave OUT1 at their own frequencies. Peak of the IQ
signal at most 0.02 of full scale, bursts under 5 s, boards identified by MAC. Two limits: the carrier phase of
the application is unknown, so all lines share one unknown phase and time-domain shapes are not asserted; and the
commanded period is the only reference, there is no current channel.

| Quantity | Result |
|---|---|
| clock, board B against A | +11.01 ppm (tones 12 kHz and above, multisine), 0.001 ppm left after correction |
| gain at 0.12, 1.95, 12.0, 59.9, 90.0 kHz (0.02) | 0.101, 0.094, 0.094, 0.095, 0.097 |
| amplitude spread over 0.2 s segments, tones | 0.02 to 0.07 % |
| 12 kHz tone, harmonics 2 to 7 | -45, -29, -43, -32, -54, -39 dBc |
| 59.9 and 90.0 kHz tones, worst other line below 100 kHz | -65, -66 dBc (their harmonics lie outside) |

Ten-tone multisine against drive:

| Peak of IQ signal, full scale | gain | worst unexcited line | odd-order distortion reported by PRISM |
|---|---|---|---|
| 0.005 | 0.076 | -7.8 dBc | 52 % (significance 74) |
| 0.010 | 0.088 | -15.9 dBc | 18 % (66) |
| 0.020 | 0.091 | -23.9 dBc | 6.9 % (47) |

The error falls by 8 dB per doubling of the drive and the gain rises with it, as with an error of nearly fixed
size around zero output. In the 29 MHz data the strongest 20 unexcited lines seen by board B and by the RTL-SDR
agree to 3 degrees and 0.0 % median amplitude (coherence 0.997): two unrelated receivers, so the error is made in
the transmit chain of board A. The offset scan at the end of this page locates it: a step at DAC code zero.

What follows for PRISM:

- Below 0.02 of full scale this output, driven by this application, cannot carry multisine, chirp or pulse waveforms for MPT. The limit of
  0.02 in these tests is a bench rule, not a PRISM drive level. H8 has to be passed at the real drive level, and
  the result must not be extrapolated from here.
- Stepped sine hides the error at 60 and 90 kHz, where the harmonics fall outside the band, and shows it at 12 kHz.
- The evidence code refuses every one of these records, which is right. With 0.3 % as the limit, the worst line
  has to be below -50 dBc.

## Transmitter swapped: board B sends

The owner moved one Y leg from A OUT1 to B OUT1. Board B now transmits into its own IN1 and, through 30 dB, into
the RTL-SDR; everything else is unchanged. On one board a tone also leaks inside from OUT1 to IN1, so the path was
judged by the RTL-SDR, which has no such leak: its level is within 2 dB of the run with board A.

| Quantity | Board A sends | Board B sends |
|---|---|---|
| clock, B IN1 against the transmitter | +11.01 ppm | 0.0000 ppm (same board) |
| clock, RTL-SDR against the transmitter | -4.23 ppm | -15.25 ppm |
| 12 kHz tone at 0.02, harmonics 2, 3, 5 | -45, -29, -32 dBc | -37, -33, -36 dBc |
| multisine 29 MHz at 0.01, worst line, B IN1 and RTL-SDR | -31.3, -31.4 dBc | -28.6, -29.7 dBc |
| low-band multisine, worst line at 0.005 / 0.01 / 0.02 | -7.8 / -15.9 / -23.9 dBc | -5.7 / -11.9 / -21.5 dBc |
| PRISM odd-order evidence at 0.005 / 0.01 / 0.02 | 52 / 18 / 6.9 % | 74 / 37 / 9.9 % |
| 20 strongest products, RTL-SDR against B IN1 | coherence 0.997 | coherence 0.998 |

- The clocks close to their drift: -4.23 - 11.01 = -15.24 ppm (the low-band value, nearest in time; the 29 MHz run
  hours earlier had +11.12), measured -15.25. With a shared clock the estimator reports zero.
- Both transmit chains have the error, B somewhat more. So it is not a fault of one board. It is common to the
  board type or to the application, and these data cannot tell which; the next section sends the same period with
  the stock generator.
- In the low band the gain of B at 0.12 to 12 kHz is 10 to 15 percent below its gain at 90 kHz; for A all five
  tones lie within 4 percent of that.

## Stock generator over SCPI, 1 to 100 kHz (2026-12-01)

Board A OUT1 driven by its own SCPI generator, arbitrary buffer read at 8 or 64 clocks per sample, one finite burst
of 5.5 s per waveform, at most 20 mV peak. Board B receives with the same IQ application as before. 27 records, then
12 with the receiver tuned elsewhere. Settings and the stored waveform were read back before every burst and both
outputs read back as off after it. A 2.005 s burst was measured to last 2.0 s. The owner stated the cables as unchanged.

Same ten lines and same period shape as the low-band run above, one receiver, one output, other day part. A nominal
0.02 of full scale from the IQ application arrives as strongly as 7.7 mV from the generator, so rows are matched by
received level, not by the nominal setting:

| Source | received strongest line | worst unsent line | same, absolute | all unsent lines |
|---|---|---|---|---|
| IQ application 0.005 | 59e-6 | -7.8 dBc | 24e-6 | -1.4 dBc |
| IQ application 0.010 | 119e-6 | -15.9 dBc | 19e-6 | -8.9 dBc |
| IQ application 0.020 | 246e-6 | -23.9 dBc | 16e-6 | -16.7 dBc |
| stock generator 4.8 mV | 155e-6 | -38.6 dBc | 1.8e-6 | -31.1 dBc |
| stock generator 9.7 mV | 307e-6 | -38.4 dBc | 3.7e-6 | -33.3 dBc |
| stock generator 19.4 mV | 611e-6 | -30.6 dBc | 18e-6 | -29.2 dBc |

- At a similar received level the generator is 14 to 23 dB cleaner. An earlier version of this page concluded that
  the error belongs to the IQ application. That conclusion was wrong: see the offset scan below.
- The generator is not clean enough either. The -50 dBc that the 0.3 % limit needs is missed by 11 to 19 dB, and
  at 19.4 mV even-order lines appear around 33 kHz (-30.6 dBc; -30.7 on repeat). They stay put when the receiver is
  tuned to 62.5, 80, 100, 150 and 200 kHz, so they are not made by its mixer. The offset scan below explains them.

| Waveform, 20 mV | Result |
|---|---|
| multisine 24 lines, 0.954 to 100.0 kHz | amplitude 0.50 dB peak to peak, phase 0.56 degrees rms, worst unsent line -31.4 dBc |
| multisine 105 lines, 0.954 to 100.1 kHz | amplitude 0.63 dB peak to peak, phase 0.73 degrees rms |
| PWM 0.95 to 122 kHz in octaves, duty 50 and 25 % | harmonics above a tenth of the strongest: within 1.1 dB peak to peak and 1.4 degrees rms of theory |
| PWM, lines that theory says are absent, below 100 kHz | -55.8 dBc or lower (fourteen of sixteen -66 or lower) |
| PWM, same, 180 to 250 kHz | up to -33.5 dBc |

- A two-level signal hides a static nonlinearity: it maps two levels to two levels. Clean PWM harmonics therefore
  say nothing about the linearity of this output.
- The PWM excess sits on even harmonics between 180 and 250 kHz, steady over the record, and also stays put with the
  receiver tuning. Its origin is not established. It lies above the 100 kHz of this test.
- There is no coil, no current channel and no object. This is not an MPT measurement and opens no hardware gate.

## Where the error sits: back to back, OUT2 and an offset scan (2026-12-01)

First the same ten-line period again, generator, then IQ application, then generator, within six minutes, OUT1, same
received level (59 to 64, 117 to 124, 243 to 247 e-6), same analysis for both:

| Source | about 60e-6 | about 122e-6 | about 246e-6 |
|---|---|---|---|
| generator, before / after | -28.5 / -28.6 | -37.0 / -36.7 | -41.6 / -42.0 |
| IQ application, six runs, carrier 31, 62 and 78 kHz | -6.3 to -9.9 | -15.2 to -16.7 | -20.5 to -24.9 |
| generator, OUT2 | -34.7 | -37.8 | -35.2 |

(worst unsent line, dBc.) The difference is repeatable. It does not name the cause, because the idle output differs
too: B sees 6.0e-3 more DC with the IQ application, 12.9 mV at the outputs. A step sgn(v - v0) fitted to the unsent
lines puts v0 at zero for the IQ application and, for the generator, 7.25 mV (OUT1, sign open in this fit) and
-5.25 mV (OUT2) from its idle point. 7.25 + 5.25 = 12.5 mV, the DC difference: the generator shifts both outputs by
its calibration, the IQ application does not.

The test is to move the offset. Signal 3.77 mV peak, sum of all unsent lines below 100 kHz, output-referred:

| Generator offset | OUT1 | OUT2 |
|---|---|---|
| -16 to -10 mV (OUT2: -16 to -8) | 82 to 121 uV | 105 to 178 uV |
| step region: -8, -7, -6 (OUT2: -6, -5, -4) mV | 292, 307, 262 uV | 386, 431, 366 uV |
| from -4 (OUT2: -2) to +16 mV | 55 to 71 uV | 56 to 91 uV |

| IQ application, 0.004 full scale (1.5 mV peak), DC at A from idle | all unsent lines |
|---|---|
| 0 (two runs) | 707, 708 uV |
| +2.2, +2.2, -6.0, -6.5, -6.6 mV | 69, 67, 29, 37, 45 uV |
| +1.4, -1.7, +3.8 mV | 298, 142, 171 uV |

- The error follows the output code, not the application. It appears in the generator as soon as the offset puts the
  signal across one code (0.7 mV step on OUT1, 1.0 mV on OUT2) and leaves the IQ application when a small DC moves
  its signal off that code. The code is where the IQ application idles, so it is taken to be DAC code zero.
- It is not a code of B's converter: B's DC at the step is 20.5, 19.7 and 23.1 e-3 in the three cases.
- The generator looked cleaner only because its calibration offset kept small signals away from the code. At 19 mV
  its signal crosses it, one-sided, which gives the even-order lines reported above.
- The lines near 33 kHz. A one-sided step makes even lines (measured 87 % of the unsent power, step alone 75 to
  83 %), but an instantaneous step explains only 45 % of the power and not its concentration at 30 to 40 kHz
  (164 uV measured, 65 uV predicted on OUT1). With one smooth frequency response behind the step it explains 80 to
  94 % of the held-out lines (every fourth line; scrambled phases give about 0) for the generator at 19 mV on both
  outputs, for the offset scan and for the IQ application at 0.01 and 0.02. The response is alike in all of them: about 0.5 at 5 kHz, 1.6 to 2.3 near 35 kHz,
  1 at 70 kHz and above. The path to B is flat within 0.5 dB, so the peak belongs to the error. What makes it is not
  established. The IQ application at 0.004 does not fit (0.05): there the error is about as large as the signal.
- The step in the IQ application is larger (about 1.0 to 1.6 mV) than in the generator (0.7 to 1.0 mV) by a factor
  of about two. This is not explained. One unchecked possibility is that both outputs move in that application.
- What sits behind the step (converter, its supply or reference, the code interface) is not established. B was shown
  to have the same error with the IQ application; C and D were not tested, nor was any board at a larger drive.
- For PRISM: keep the signal off code zero with an offset, and measure the step at the real drive level. Nothing here
  is an MPT measurement and no gate changes.

## Offset test of the 33 kHz lines (2026-12-01)

Written before the run: if the step model is right, the lines drop once the offset takes the signal off code zero
(9.69 mV peak: +2.4 mV on OUT1, +4.4 mV on OUT2; 19.39 mV peak: +12.1 and +14.1 mV), and the unsent lines become
odd when the signal is centred on it. Offset plus peak at most 20 mV in the first part and 35 mV in the second, on
the owner's word. Sum of unsent lines below 100 kHz, output-referred (noise 21 uV); line at 33.14 kHz:

| Case | OUT1 | OUT2 |
|---|---|---|
| 9.69 mV, offset 0 (two runs) | 89, 90 uV, -38.0 and -37.8 dBc | 207, 206 uV, -30.4 and -30.2 dBc |
| 9.69 mV, offset past the predicted point (+4 and +5 to +10 mV) | 57 to 66 uV, -39.9 to -46.1 dBc | 59 to 68 uV, -38.6 to -48.4 dBc |
| 9.69 mV, centred on the step (-7 / -5 mV), even / odd | 78 / 221 uV | 70 / 315 uV |
| 19.39 mV, offset 0 (two runs) | 281, 280 uV, -30.7 dBc | 351, 353 uV, -29.7 and -29.6 dBc |
| 19.39 mV, offset +15 mV (34.4 mV in all) | 104 uV, -38.5 dBc | 104 uV, -39.0 dBc |

- At 9.69 mV the prediction holds: the excess falls to the 57 to 68 uV that remain, near the predicted point. A model
  with the response fitted at offset 0 only predicts the other crossings without a free number (OUT2 -5 mV: even/odd
  89/308 predicted, 72/315 measured; -7 mV: 276/154 against 263/151). It misses in size on OUT1 from -5 to -7 mV by
  8 to 20 %.
- At 19.39 mV it holds only in part. Unsent power falls by 86 % (OUT1) and 91 % (OUT2) at +15 mV, but gradually and
  not to the floor. 104 uV remain, mostly even lines, and 33.14 kHz is still the strongest of them.
- The model fails at -15 mV, where the signal crosses the code from the other side: 253 and 240 uV predicted, 155 and
  162 uV measured.
- So the step is the main source and not the only one. A remaining part grows with the drive (about 60 uV at 9.7 mV,
  104 uV at 19.4 mV) and lies around 30 to 40 kHz as well. Its origin is not established. A fixed step shrinks
  relative to a larger drive; this part need not, so it has to be measured at the PRISM drive.
- With the offset set, the worst line is -38 to -48 dBc. The -50 dBc of the 0.3 % limit is still not met at
  these levels. The statement in an earlier version that the 33 kHz lines are fully explained is withdrawn.

