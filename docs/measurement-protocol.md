# Measurement protocol — draft, hardware unvalidated

## Fixed-pose stepped sine first
Use a rigid nonconductive fixture with TX and RX loop planes parallel and known coil centres. Keep object exterior, lift-off, orientation, cable routing and temperature controlled. Characterize probe impedance and safe drive before connection. Verify ADC range, actual load, grounding, current sensor bandwidth and phase; do not use a floating shunt with grounded SMA inputs. Use approved attenuation/protection as needed. Do not connect TX and RX ports via a passive tee for mono-coil operation. Do not assume a voltage setting equals coil current. Record actual current using a characterized sensing chain, and RX voltage simultaneously. Software alone cannot prevent analog saturation.

For each qualified frequency, allow settling, capture synchronized channels and fit sin/cos plus DC. With exp(+j omega t) convention, H=V_rx/I_tx (ohms). Use H_sample-H_air with matched current measurement and background. Monitor calibration drift and record repeated air measurements before and after blocks. Use calibrated complex gain and reference standards; a single scalar ferrite factor is not assumed valid across MHz. The induced-voltage factor is proportional to j omega with sign depending on winding convention.

## Records
One record per capture: specimen_id, material_family, alloy_grade (or unknown), conductivity_S_m (measurement and uncertainty or null), shape, external_dimensions_m, wall_thickness_m, temperature_C, session_id, calibration_id, frequency_Hz, sample_rate_Hz, TX/RX pose and uncertainties, trigger timestamp, raw rx_volts, raw tx_current_A, clipping flags. Save raw data immutable, and derived data separately. Exclude invalid captures using predefined quality rules; do not drop difficult materials after observing labels.

## Optical scanning
Two distinct fiducials: table reference and rigid sensor head. Calibrate intrinsics and marker dimensions, measure marker-to-coil rigid transforms, align camera and acquisition clocks, quantify latency. Step-and-measure first; continuous scan only after validating timestamp/pose errors. Each frequency needs sufficient spatial diversity; do not assume sweep and motion give rank six at every frequency. Use actual poses, not mandatory grid resampling.

## Tensor inversion
Calibrated observation y_i = h_rx_i^T M h_tx_i, with real field-per-amp vectors in the quasi-static approximation. Divide out appropriate known frequency/current/instrument factors first. Symmetric M has six independent components. Test rank and conditioning, propagate uncertainty, inspect residuals and validate against known sphere. Coil fields must be modeled/calibrated separately. Do not apply low-frequency dipole model blindly to close or high-frequency measurements.

## TD and NFC
TD acquisition is a separate hardware-qualified mode, not automatically enabled. Measure current turn-off, protection recovery and usable time gates. NFC phone APIs do not supply general analog samples; external module is a later exploratory track, not required for initial research.
