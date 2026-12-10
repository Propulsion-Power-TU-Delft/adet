# Eckardt impellers O (radial) and A (30 deg backsweep)

Measurements by D. Eckardt; both sources below are secondary.

## Used by `adet.tools.data`

- `config_EckardtO.txt`, `config_EckardtA.txt`: TurboSim validation inputs,
  copied from `input/validation/` of that repository (GPL-3.0).
- `eckardt_speedlines.csv`: total-total pressure ratio and efficiency, converted
  from `TurboSim/data/Validation/*.pkl`. The two were digitized at different
  mass flows, so a row holds one or the other. The 18 krpm efficiency of rotor O
  is a placeholder in the source and is left out.
- `eckardt_paper_geometry.csv`: only for what TurboSim does not define
  (meridional and camber lengths, inlet meridional angle).

## Cross-check

`eckardt_paper_*.csv`: Table 1 and Figs. 9-12 (digitized) of Kus et al.,
Energies 2021, 14, 8545, https://doi.org/10.3390/en14248545 (CC BY 4.0). An
empty `eta_tt` there is a marker hidden under the paper's model curves.

Against `eckardt_speedlines.csv`, interpolated at the paper's mass flows:

| | rms difference | largest |
|---|---|---|
| pressure ratio, A / O | 0.014 / 0.020 | 0.031 / 0.043 |
| efficiency, A / O | 0.005 / 0.002 | 0.014 / 0.004 |

The paper's pressure ratios are higher by 0.012-0.017 on average.

The geometries differ. Paper values against TurboSim's:

| | A paper | A TurboSim | O paper | O TurboSim |
|---|---|---|---|---|
| inlet blade angle hub/mid/shroud [deg] | 39.3/56/62.6 | 40/53/63 | 31.7/55/62.6 | 33/50/63 |
| exit width [mm] | 26 | 26.7 | 26 | 26.7 |
| tip clearance, inlet/exit [mm] | 0.5 | 0.19/0.235 | 0.5 | 0.372 |
| inlet blade thickness [mm] | 3.4 | 2.5 | 2.7 | 2.5 |

TurboSim narrows the vaneless diffuser to 13.6 mm at its exit (r = 338 mm).
