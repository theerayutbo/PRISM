# Cabled RF loop, 2026-11-30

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
- Nothing follows for the band below 100 kHz, for currents in a coil, or for tensor accuracy. The receivers were
  compared with the commanded period, not with a measured current, so no transfer impedance was formed.
- `LIVE_WAVEFORM_RELEASED` stays False. The test script is an operator tool outside this repository.
