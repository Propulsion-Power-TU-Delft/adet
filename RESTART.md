# RESTART — Traupel turbine GUI + Casey compressor GUI

Status notes for the next runner (human or Claude). Branch: `feat_gui`.

## Goal
Two interactive design-loop GUIs, with the underlying models added first to `adet.losses` through the equation API:
1. Single-stage axial turbine, Traupel loss model (`pdfs/Lecture 5 - Axial Turbines.pdf`, pp. 82-92; charts digitized).
2. Centrifugal compressor, Casey methodology (`pdfs/Lecture 8 - Radial Compressors.pdf`, pp. 16-19, 44-63).

## Layout
| Piece | Path |
|---|---|
| Traupel chart data (digitized CSV) | `data/traupel/` |
| Chart look-up (CasADi + numpy) | `src/adet/losses/turbines/traupel_charts.py` |
| Traupel loss classes | `src/adet/losses/turbines/traupel.py` |
| Casey loss/equation classes + numpy helpers | `src/adet/losses/compressors/casey.py` |
| Shared GUI framework | `src/adet/gui/design/common.py` |
| Turbine backend / app | `src/adet/gui/design/turbine_backend.py`, `turbine_app.py` |
| Compressor backend / app | `src/adet/gui/design/compressor_backend.py`, `compressor_app.py` |
| Launcher | `uv run run_design_gui.py turbine\|compressor` |
| Docs | `docs/source/models/turbines/traupel.md`, `docs/source/models/compressors/casey.md` |
| Examples | `src/adet/examples/traupel_stage.py`, `casey_compressor_design.py` |

## Workflow notes
- Original plan: see "Status" below. Work was split across 6 agents (charts, Traupel losses, Casey losses, GUI common, turbine GUI, compressor GUI) with exclusive file ownership.
- Run `uv run ruff format <file>` and `uv run ty check <file>` after each edit (CLAUDE.md).
- Headless GUI checks: `QT_QPA_PLATFORM=offscreen`, `widget.grab().save(png)`.
- Fixed pre-existing bug: `gui/row_backend.py` imported removed `adet.fluid.ideal_eos` (now `algebraic_eos`).
- Root `run_gui.py` still imports non-existent `adet.gui.gui_app` (real entry: `adet.gui.run_gui`); left untouched.

## Status (at commit)
Done and verified (128 tests pass; both apps build, solve and render offscreen):
- Traupel charts digitized (7 charts) + `traupel_charts.py`; Traupel loss classes + `traupel_equations()`; turbine backend/app (Smith chart, triangles, meridional, camber lines, losses, results). Default fluid CoolProp Air.
- Casey helpers/equations in `casey.py` (efficiency correlation, optimal inlet, map, Wiesner slip, diffuser recovery); compressor backend/app (Casey-Rusch map, triangles, meridional, losses, results).
- Shared framework `gui/design/common.py`, launcher `run_design_gui.py`.

Traupel book pass (`pdfs/Traupel_ThermischeTurbomaschinen.pdf`, section 8.4, PDF pp. 420-437):
- The lecture's `eps_te` chart is Traupel's mean glide ratio (Gleitzahl), NOT a TE loss. zeta_TE now follows book eqs. 8.4(7)-(9): zeta_h (base pressure, nomogram Abb. 8.4.5 digitized -> `data/traupel/zeta_h.csv`, zeta_h = 0.28 Delta_a Y(x), elliptic Re onset 8e4..1.5e5) + zeta_C (Carnot). `te_ref_ratio` removed.
- Book eq. 8.4(11) confirms zeta_2D0 = zeta_p0 and F*s/h.
- New: `TraupelThreeDLossAxialGap` (book zeta_a = 0.04 delta_a/(l sin a1), eq. 8.4(13), `n1.geo.AxialGap`), `traupel_equations(annulus_model='axial_gap')`.
- New: `TraupelTipClearanceLoss` + `TraupelEntropyLossTip` (eqs. 8.4(19)-(20), K_delta chart Abb. 8.4.16 digitized by eye -> `data/traupel/k_delta.csv`; `n1.geo.TipClearance`, `n1.oth.ZetaTip`, `Ds_leakage`), `traupel_equations(tip_clearance=True)`; BCs via `traupel_bound_cond(tip_clearance=, axial_gap=)`.
- Docs: `traupel.md` updated; `casey.md` added to compressor toctree and `losses.rst`. 131 tests pass.

Known gaps / next steps:
1. Traupel remaining assumptions: zeta_SW (weak normal shock; book suggests chi_M=1 below M=1 for flared annuli + jet-deflection loss of section 6.13, not modelled); chi_M a/b (lecture curves differ from the book's curves 1-4, Abb. 8.4.5 top right: not digitized); `c_by_t_opt` 15/20/25 labels (book Abb. 8.4.1 is the same figure, still ambiguous); `chi_re` roughness curves continued flat; default annulus model still the CdProfile dissipation. Not implemented from the book: short-blade correction 8.4(16), fan loss zeta_f (Abb. 8.4.7), labyrinth/shrouded leakage 8.4(24)-(27), lacing wires, disc friction/ventilation. GUI does not expose tip clearance / axial gap yet.
2. Traupel does not converge with an ideal gas; multi-span CO2 can fail in kinsol; default Traupel solidity gives Zweifel ~0.56 (warning shows by default).
3. Casey: `casey_rusch_map` is analytic (qualitative vs slide 18). R134a case gives Mu2 1.52-1.57, Mw1 1.02-1.09 vs lecture 1.56/1.02; ns/Ds 0.84/3.3 vs slide 0.95/2.3 (slide inconsistent with psi=0.64). `detailed` impeller-loss mode untested. Missing: `casey_compressor_design.py` example. `examples/centr_compr_design.py` BladeSpeed bound (500 m/s) too low for the fuel-cell case.
4. `sol_to_dict` boundary-condition properties go stale after parameter changes (compressor backend works around it; check turbine).
5. GUI: left panel clipped at fluid/loss-switch widgets (`common.py`); not yet run on a real display with the launcher (`uv run run_design_gui.py turbine|compressor`); offscreen shows tofu glyphs only because of missing fonts.
