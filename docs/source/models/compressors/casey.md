# Casey and Rusch preliminary design

*Module:* {py:mod}`adet.losses.compressors.casey`

Lecture 8, slides 16-19 and 51-63. Polytropic efficiency correlation
$\eta_p(\phi_{t1}, M_{u2})$ (slide 59), optimal inlet tip angle (slides 55-56),
Wiesner slip (slide 57) and diffuser pressure recovery (slide 60).

- `CaseyEfficiencyLoss` converts $\eta_p$ into entropy generation,
  $ds=(1-\eta_p)dh_t/T$, so the network $\eta_{tt}$ follows the correlation.
- `casey_row_equations(loss, slip)` and `casey_row_bound_cond(...)` build the
  impeller `BladeRow` set-up; `loss='detailed'` uses `ImpellerLossSum`.
- NumPy helpers: `casey_eta_p`, `optimal_inlet`, `casey_rusch_map`,
  `casey_preliminary_design`.
