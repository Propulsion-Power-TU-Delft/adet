# Eckardt impeller B: measured speedlines

Stage performance of the Eckardt impeller B (air, 20 blades, backswept,
beta_2b = -40 deg, mixed-flow inlet, vaneless diffuser).

## Files

| File | Columns | Units |
|---|---|---|
| `pressure_ratio_tt.csv` | `speed_rpm`, `mass_flow_kg_s`, `pr_tt` | rpm, kg/s, - |
| `efficiency_tt.csv` | `speed_rpm`, `mass_flow_kg_s`, `eta_tt` | rpm, kg/s, - |

Speeds and mass flows are corrected:

```math
n_\mathrm{corr} = \frac{n}{\sqrt{\theta_0}}, \qquad
\dot{m}_\mathrm{corr} = \frac{\dot{m}\,\sqrt{\theta_0}}{\delta_0}
```

with the inlet total temperature and pressure

```math
\theta_0 = \frac{T_{t0}}{T_\mathrm{ref}}, \qquad \delta_0 = \frac{p_{t0}}{p_\mathrm{ref}}
```

where the reference is the standard inlet state of Eckardt, D., Trültzsch, K.-J.
and Weimann, W. (1977), NASA translation of *Vergleichende
Strömungsuntersuchungen an drei Radialverdichter-Laufrädern mit konventionellen
Meßverfahren*, Sec. 4.4, p. 49

```math
T_\mathrm{ref} = 288.1\,\mathrm{K}, \qquad p_\mathrm{ref} = 1.0133\,\mathrm{bar}
```

## Source

Both files come from the DFVLR compressor map of impeller A ("DFVLR 5/77,
RV-Kennfeld, Laufrad A") in Fig. 3 of

Japikse, D. (1987). A critical evaluation of three centrifugal compressors with
pedigree data sets: Part 5 - Studies in component performance. *Transactions of
the ASME, Journal of Turbomachinery*, 109, 1-9.

Japikse cites for the maps Trültzsch, K.-J. and Eckardt, D. (1977),
*Radialverdichter*, Forschungsberichte Verbrennungskraftmaschinen, Heft 237, and
acknowledges the assistance of Dr. Eckardt throughout the work.

**Pressure ratio** (10000 to 16000 rpm, 20 points): pi_t,04 at the measured
points (symbols) of the map. All 20 points lie on the symbols of the 300 dpi
scan of the map (calibration residual <= 0.028 kg/s, 0.0027). Station 4: the
diffuser traverse location (Japikse 1987, nomenclature).

**Efficiency** eta_s,04: the map gives it only as iso-efficiency lines 
(0.80 ... 0.90, step 0.02). The uncertainty is up to half the band, 0.01.