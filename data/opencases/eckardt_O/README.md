# Eckardt impeller O: measured speedlines

Stage performance of the Eckardt impeller O (air, 20 radial-ending blades,
beta_2b = 0 deg, vaneless diffuser), used by `src/adet/examples/eckardt_O.py`.

## Files

| File | Columns | Units |
|---|---|---|
| `pressure_ratio_tt.csv` | `speed_rpm`, `mass_flow_kg_s`, `pr_tt` | rpm, kg/s, - |
| `efficiency_tt.csv` | `speed_rpm`, `mass_flow_kg_s`, `eta_s04` | rpm, kg/s, - |
| `pressure_ratio_tt_throttle_ring.csv` | `speed_rpm`, `mass_flow_kg_s`, `pr_tt` | rpm, kg/s, - |
| `efficiency_tt_throttle_ring.csv` | `speed_rpm`, `mass_flow_kg_s`, `eta_tt` | rpm, kg/s, - |

The `_throttle_ring` files are the stage with the throttle ring at the diffuser
outlet (see "Throttle-ring data" below); the other two are the DFVLR map, which
extends beyond the throttle-ring curve (see "Test configuration" below).

Speeds and mass flows are corrected:

```math
n_\mathrm{corr} = \frac{n}{\sqrt{\theta_0}}, \qquad
\dot{m}_\mathrm{corr} = \frac{\dot{m}\,\sqrt{\theta_0}}{\delta_0}
```

with the inlet total temperature and pressure

```math
\theta_0 = \frac{T_{t0}}{T_\mathrm{ref}}, \qquad \delta_0 = \frac{p_{t0}}{p_\mathrm{ref}}
```

where the reference is the standard inlet state of Eckardt (1977)

```math
T_\mathrm{ref} = 288.1\,\mathrm{K}, \qquad p_\mathrm{ref} = 1.0133\,\mathrm{bar}
```

## Source

Both files come from the DFVLR compressor map of impeller O ("DFVLR 5/77,
RV-Kennfeld, Laufrad O") in Fig. 3 of

Japikse, D. (1987). A critical evaluation of three centrifugal compressors with
pedigree data sets: Part 5 - Studies in component performance. *Transactions of
the ASME, Journal of Turbomachinery*, 109, 1-9.

Japikse cites for the maps Trültzsch, K.-J. and Eckardt, D. (1977),
*Radialverdichter*, Forschungsberichte Verbrennungskraftmaschinen, Heft 237, and
acknowledges the assistance of Dr. Eckardt throughout the work.

**Pressure ratio** (10000 to 18000 rpm, 30 points): pi_t,04 = p_t4 / p_t0 at the
measured points (symbols) of the map. Station 4 is the traverse over the
diffuser width at R/R_2 = 1.687 (Eckardt, D., Trültzsch, K.-J. and Weimann, W.
(1977), NASA translation of *Vergleichende Strömungsuntersuchungen an drei
Radialverdichter-Laufrädern mit konventionellen Meßverfahren*, Sec. 4, p. 48-49).
All 30 points lie on the symbols of the 300 dpi scan of the map (calibration
residual <= 0.028 kg/s, 0.0034).

**Efficiency** eta_s,04 (30 points, at the pressure-ratio points): the map gives
the isentropic efficiency only as iso-efficiency lines (0.80 ... 0.90, step
0.02). The map only bounds each value between two contours, so the uncertainty is up to
half the band, 0.01.

Eckardt (1977) defines the efficiency as
eta_i,04 = T_t0 [(p_t4 / p_t0)^((kappa - 1) / kappa) - 1] / (T_t4 - T_t0)
(perfect gas, measured total temperatures).

## Notes

- Test configuration. Eckardt, Trültzsch and Weimann (1977), NASA translation,
  Sec. 4.2 and 4.4, pp. 38 and 46-49: the tangential outlet pipes distorted the
  diffuser pressure field around the circumference (up to 15 %, at 16000 rpm,
  5.7 kg/s). An adjustable throttle ring at R/R_2 = 1.91, "designed in such a way
  that in its narrowest cross-section a critical state appears", decouples the
  vaneless diffuser from downstream (distortion below 2.5 %). With the ring the
  measurable range ends at the "throttle ring curve" (Fig. 4.9, curve B), and
  the surge limit moves to lower mass flow by about 25-35 % of the original map
  width (Fig. 4.8). Fig. 4.9, the map "with built-in throttle ring", has 4 test
  points per speed (10000 to 18000 rpm) between the rotating-stall limit (curve
  A) and the throttle-ring curve; each speedline continues dashed beyond curve B.
  Japikse (1987, p. 2) states that Eckardt used the ring (his Fig. 1), but not
  the configuration of his map.
- The DFVLR map is, by inference, the stage without the throttle ring: the
  first 4 points per speed lie on the test points of Fig. 4.9 (mass flow within
  0.05 kg/s at 10000 to 14000 rpm, except the first point at 12000 rpm, 3.39 vs
  3.27 kg/s), but the last 2 points per speed lie beyond the throttle-ring curve,
  which the ring does not allow; at 10000 and 12000 rpm the fifth point lies on
  the end of the dashed continuation (5.92 vs 5.87 kg/s, 6.15 vs 6.2 kg/s).
  Fig. 4.9 read from the 300 dpi scan rendered at 400 dpi, about +-0.03 kg/s and
  +-0.01. The pressure ratio of the map is close to Fig. 4.9 at 10000 and 12000
  rpm (within 0.011), lower at higher speed: 0.01 to 0.03 at 14000 rpm, 0.024 to
  0.035 at 16000 rpm, 0.03 to 0.09 at 18000 rpm. Eckardt (1977) Table 6.1 gives
  3.81 / 6.07, 5.31, 4.53 / 7.40 kg/s for five of the test points, matching the
  map within 0.024 kg/s.

## Throttle-ring data

`pressure_ratio_tt_throttle_ring.csv` and `efficiency_tt_throttle_ring.csv`: the
stage with the throttle ring. The highest mass flow of each speed is the
throttle-ring curve of Eckardt (1977) Fig. 4.9 (4.60 / 5.33 / 6.11 / 6.99 kg/s vs
the last test point 4.58 / 5.25 / 6.06 / 6.91 kg/s, 10000 to 16000 rpm), and
the pressure ratio lies within 0.02 of Fig. 4.9 (reading accuracy about 0.01).
The 10 points per speed at nearly even mass-flow steps, more than the 4 test
points of Fig. 4.9, suggest values taken along the speedlines rather than test
points; at 10000 and 12000 rpm the first 1 to 3 points lie below the first test
point of Fig. 4.9 (2.31 vs 2.79 kg/s at 10000 rpm).

Source: the measured points (symbols) of Fig. 4.7 (a) and (b), impeller O, of

Meroni, A. (2018). *Design and Optimization of Turbomachinery for Thermodynamic
Cycles Utilizing Low-Temperature Heat Sources* (PhD thesis, Technical University
of Denmark, DCAMM Special Report No. S251), p. 98, Fig. 4.7, "From Ref. [315]";
local copy `src/adet/examples/test/papers/meroni2018.pdf`.
