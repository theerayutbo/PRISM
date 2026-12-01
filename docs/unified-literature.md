# Literature used by the unified platform

No paper or figure is stored in this repository. Equations are implemented from the cited
source or from standard theory and are validated numerically here.

| Reference | What PRISM takes from it | What PRISM adds or changes |
|---|---|---|
| Simic, Ambrus, Bilas (2023), IEEE TIM 72, 6504211, DOI 10.1109/TIM.2023.3293556 | DSRF by NNLS, FD-to-TD, Eq. 22 pulse factor, NLS with nonnegative eigenvalues, NRMSE with a 1 percent gate threshold | free c0, grid refinement, uncertainty, identifiability limits, tensor fit without common eigenvectors, measured current, TD-to-FD |
| Ambrus, Simic, Vasic, Bilas (2021), IEEE TIM 70, 9505613 | multi-turn elliptic-integral coil field; typical close-range tracking errors | coil model used as an independent forward model |
| Desjardins, Krause, Clapham (2015), NDT&E Int. 75, 8-14, DOI 10.1016/j.ndteint.2015.04.008 | coil current is set by the circuit and the target under voltage drive | lumped TX/RX circuit with MPT loading |
| Sophian, Tian, Fan (2017), Chin. J. Mech. Eng. 30, 500-514, DOI 10.1007/s10033-017-0122-4 | pulse width and spectrum, lift-off as a nuisance | pulse width as an optimised parameter |
| Kim et al. (2025), J. Sens. Sci. Technol. 34, 251-260, DOI 10.46670/JSST.2025.34.4.251 | triaxial induction receiver, noise density as the receiver specification | `triaxial_rx` geometry, per-root-hertz noise model |
| Pal, Kant (2020), Computer Networks 181, 107548, DOI 10.1016/j.comnet.2020.107548 | near-field range and medium attenuation | `mqs_domain` flags only |
| Wait (1951) | permeable conducting sphere | exact pole series used as truth |
| Schroeder (1970), IEEE Trans. Inf. Theory 16 | multisine phase rule | clipping plus p-norm refinement |
| Cardoso, Souloumiac (1996) | Jacobi joint diagonalisation | common-frame test |
| Ledger, Lionheart (2020), DOI 10.1002/mma.5830 | spectral properties of the MPT | passivity check on imported sweeps |
| Elgy, Ledger (2024), Engineering Computations 41(10) | MPT-Calculator sweeps used as numerical reference | scaling, PCHIP forward data |

Wait, Schroeder, Cardoso and Souloumiac, Ledger and Lionheart, and Elgy and Ledger are cited
for standard techniques. They were not re-read for this work; the first six were.
