# Literature review — initial evidence map (2026-11-28)

## Research question
Can higher-frequency EMI reduce sensitivity to enclosed cavities without sacrificing the ability to distinguish non-ferrous metal families? Treat this as an untested hypothesis; no novelty or performance claims yet.

## Literature
| Source | Established contribution | Implication / limitation for PRISM |
|---|---|---|
| Özdeğer et al. (2021), Measuring the Magnetic Polarizability Tensor Using an Axial Multi-Coil Geometry, [DOI](https://doi.org/10.1109/JSEN.2021.3088809) | Uniform-field axial coil apparatus for MPT measurement | FD baseline; compact PCB loops have different fields and require new calibration. |
| Özdeğer et al. (2023), Measuring the Magnetic Polarizability Tensor of Non-Symmetrical Metallic Objects, [DOI](https://doi.org/10.1109/JSEN.2023.3296439) | MPT measurement for asymmetric specimens | Validate the full tensor rather than assuming diagonal response. |
| Ledger & Lionheart (2020), The spectral properties of the magnetic polarizability tensor for metallic object characterisation, [DOI](https://doi.org/10.1002/mma.5830) | Spectral dependence and asymptotic behaviour of MPT | Conductivity and geometry jointly affect response; high conductivity limits may reduce discrimination; topology matters. Eddy-current asymptotics do not license arbitrarily high frequency. |
| Ledger et al. (2021), Identification of metallic objects using spectral magnetic polarizability tensor signatures: Object characterisation and invariants, [DOI](https://doi.org/10.1002/nme.6688) | Rotationally invariant descriptors from spectral tensors | Compare invariants against raw response; rotation invariance is not shape invariance. |
| Wilson et al. (2022), Identification of metallic objects using spectral magnetic polarizability tensor signatures: Object classification, [DOI](https://doi.org/10.1002/nme.6927) | Spectral MPT classification | Use specimen-disjoint comparisons and avoid claiming direct transfer to measured scrap. |
| Šimić, Ambruš & Bilas (2023), Inversion-Based Magnetic Polarizability Tensor Measurement From Time-Domain EMI Data, [DOI](https://doi.org/10.1109/TIM.2023.3293556) | Mono-coil pulse induction, synchronous EM pose tracking and nonlinear inversion; simulation comparison through relaxation spectra | Inspires optional TD and pose-referenced scans; not evidence that PCB loops or camera tracking work. Comparison uses normalized eigenvalues. |
| FOERSTER, [conductivity measurement](https://info.foerstergroup.com/en/en-us/portable-meter-to-measure-the-electrical-conductivity-of-non-ferromagnetic-metals), [measurement frequencies](https://info.foerstergroup.com/sigmatest-demo-measurement-of-the-electrical-conductivity-of-non-ferromagnetic-metals-0) | Commercial complex-impedance conductivity instrument with frequencies up to 960 kHz for thin specimens | Industrial precedent for reduced thickness influence, not evidence of arbitrary-shape classification. Manufacturer evidence, not peer-reviewed. |

## Physics and gaps
For a homogeneous good conductor in the planar half-space approximation, skin depth delta = 1/sqrt(pi*f*mu*sigma). The field amplitude decays approximately exp(-depth/delta). Three skin depths is a heuristic, not a guarantee of cavity insensitivity for finite objects, open shells, seams or sharp curvature. For sufficiently thin walls, sheet conductance sigma*d creates ambiguity. At high frequency, surface impedance scales as sqrt(omega*mu/sigma), but its contribution can become small relative to the total signal; the bulk response can approach a conductivity-insensitive limit. Check quasi-static model validity, parasitic coupling, calibration and resonances before interpreting results.

A comparison must distinguish exterior geometry, enclosed voids, open topology, thickness, alloy conductivity, temperature, lift-off and orientation. Raw, complex and tensor features from the same recording do not constitute independent physical measurements. Broadband pulse and sine data need not give equivalent practical bandwidth/SNR. Test whether classification requires MPT inversion, rather than assume it.

## Evidence status
Initial focused narrative review, not a systematic search. The cited literature motivates the hypotheses; it does not establish a successful frequency band or prove novelty. Extend with a reproducible database search, inclusion criteria, DOI verification and a structured extraction table before manuscript submission. No licensed PDFs or unpublished datasets are redistributed.
