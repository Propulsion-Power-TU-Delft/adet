# Eckardt impeller O: measured speedlines

Stage performance of the Eckardt impeller O (air, 20 radial-ending blades,
beta_2b = 0 deg, vaneless diffuser), used by `src/adet/examples/eckardt_O.py`.

## Files

| File | Columns | Units |
|---|---|---|
| `pressure_ratio_tt.csv` | `speed_rpm`, `mass_flow_kg_s`, `pr_tt` | rpm, kg/s, - |
| `efficiency_tt.csv` | `speed_rpm`, `mass_flow_kg_s`, `eta_s04` | rpm, kg/s, - |

Speeds and mass flows are corrected: n / sqrt(theta_0) and
m sqrt(theta_0) / delta_0, with theta_0 = T_t0 / 288.1 K and
delta_0 = p_t0 / 1.0133 bar (Eckardt 1977, see below).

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

- Test configuration: Eckardt (1977) measured impeller O with a throttle ring
  near the diffuser outlet (Fig. 4.9 there, 4 points per speed between the
  rotating-stall limit and the throttle-ring curve). Japikse's map does not
  state its configuration. At 10000 to 14000 rpm, the test points of Eckardt's
  Fig. 4.9 that could be located (14 of 20, digitized from the NASA
  translation) coincide with points of Japikse's map within about 0.05 kg/s
  and 0.02 in pressure ratio, except the first point at 12000 rpm (3.26 vs
  3.39 kg/s); Table 6.1 there gives 3.81 / 6.07, 5.31, 4.53 / 7.40 kg/s for five
  of them, matching Japikse's map within 0.024 kg/s. The last 2 points per speed
  of Japikse's map lie beyond the throttle-ring curve. At 18000 rpm Eckardt's
  Fig. 4.9 shows a pressure ratio about 0.08 to 0.09 higher than Japikse's map,
  at 16000 rpm about 0.03.
