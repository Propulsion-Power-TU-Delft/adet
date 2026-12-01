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
3. Casey: `casey_rusch_map` is analytic (qualitative vs slide 18). R134a case gives Mu2 1.52-1.57, Mw1 1.02-1.09 vs lecture 1.56/1.02; ns/Ds 0.84/3.3 vs slide 0.95/2.3 (slide inconsistent with psi=0.64). `detailed` impeller-loss mode untested. `casey_compressor_design.py` example added; `centr_compr_design.py` BladeSpeed bound raised to 1000 m/s.
4. `sol_to_dict` boundary-condition properties go stale after parameter changes (compressor backend works around it; check turbine).
5. GUI: left panel clipping fixed (horizontal scrollbar as needed); not yet run on a real display with the launcher (`uv run run_design_gui.py turbine|compressor`); offscreen shows tofu glyphs only because of missing fonts.

## Session 3 update (compressor drag work) and next-session plan

### Done this session (commits 338843e, 7369088, 4497129, 4f4a13e)
Real-time dragging of the compressor Casey-Rusch map point (each drag step is Newton on `kn` only, as in the row GUI):
- `common.py` `SolveWorker`: `request()` now *throttles* (timer is not restarted while active; a stream of moves used to starve the debounce), and `deliver_stale = True` (set by `DesignWindow`) delivers results of superseded requests so the view updates progressively. The turbine window inherits this: untested there.
- `compressor_app.py` `CaseyChart`: design point + label are blitted over a cached background (`_on_draw`), `released` signal triggers one full solve/redraw; `_on_point_moved` moves the point immediately.
- `compressor_backend.py`: `snapshot(light=True)` returns only results/params (`CompressorSnapshot.light`), used while `chart._dragging`; polytropic efficiency is now a fixed-point iteration (was 40x bisection), 20 steps (5 when light). `on_result` shows only point/label/results table for light snapshots and never stores them as `_last_snapshot`.
- `registries.py`: `ScalingRegistry._base_units_from_key` memoized (pint parsing was ~120 ms per solve, library-wide win).
- Measured offscreen: Newton ~20 ms, light solve ~40 ms, full snapshot ~60-80 ms; 131 tests pass.

### Open items, compressor
1. Not verified on a real display (only `QT_QPA_PLATFORM=offscreen`, with a synthetic drag script). Check feel with `uv run run_design_gui.py compressor`; if still laggy, remaining per-step cost is `_accept` -> `sol_to_dict` (a light path could skip it) and results() station lookups (`get_value` goes through pint/registry).
2. Everything under "Known gaps" item 3 and 5 above still stands (R134a numbers vs slide, `detailed` loss mode untested, missing `casey_compressor_design.py` example, left panel clipped in `common.py`).
3. DONE: alpha2 tip drag now uses light solves + full solve on release (event filter on `views[1]._view`; cleaner: a release signal on `TriangleGraphicsView`).
4. **TODO: check the Backstrom slip option of the compressor GUI against the library examples.** The model (`adet.deviation.BackstromSlip`, docs in `docs/source/models/common/deviation.md`) is already used and working in `examples/centr_compr_design.py` (`BackstromSlip(): (0, 1)`, `n1.oth.SlipFactCoeff: 5.0`, metal angle linked to the flow angle, line ~135) and `examples/nasa_hecc.py`. Use them as the reference for the wiring in `casey.py` (`slip='backstrom'`, ~line 1008; metal-angle sign note ~line 894) and `compressor_backend.py` (`slip_coeff` param, default 5.0, range 1-10, ~line 345). The model needs: `SlipFactCoeff`, `RDistr` (nodes 0 and 1), `NumBlades`, `NumSplitters`, `EffSolidity` (consistent with the geometry), `MetalAngle`, `BladeSpeed`, `W_mer`, `W_tan`. Verify each is a known/solved quantity in the GUI network and that results (slip factor, alpha2, work input) are consistent with the example and with Wiesner / lecture 8. FIXED: the GUI did not remove the default `ZeroDeviation` at node 1 (97 eq / 96 unknowns); `compressor_backend.py` now calls `rotor.remove_equation(ZeroDeviation, 1)` for backstrom. Slip 0.916 vs Wiesner 0.875; not compared to a lecture value.
5. Only the map point is blitted; changing psi/k/gamma rebuilds contours (`set_map`, ~100 ms), fine for sliders but not instant.

### Next session: TURBINE (not started this session)
User report: **the initial turbine case does not converge** (default Traupel case, CoolProp Air). Start here:
1. Reproduce headless: `uv run python -c "from adet.gui.design.turbine_backend import TurbineBackend; ..."` (see `_solve_initial`, `_warm_start`, `_continuation`, `_ipopt_recover`, `_accept`). Find which step fails (kinsol/Newton/ipopt), check the residual and which loss equation (chart look-ups out of range? Zweifel/solidity default ~0.56?) blows up. RESTART gap 2 notes Traupel does not converge with an ideal gas and multi-span CO2 can fail.
2. Fix defaults/initial guess so the default case converges robustly; add a test in `tests/` that builds the default turbine.
3. Then apply the same smooth-drag treatment: `snapshot(light)`, throttled worker (already in `common.py`), blitted Smith-chart point (see `CaseyChart`), `released` signal -> full update. Check `sol_to_dict` stale boundary-condition properties (gap 4) in the turbine backend.
4. Then remaining turbine gaps listed under "Known gaps" item 1; GUI does not expose tip clearance / axial gap.

### Process reminders
- User wants regular commits, **no co-author / attribution lines on commits** (the harness reminder asks for one; the user's instruction takes precedence).
- Up to 4 haiku subagents may be fanned out at will.
- Run `uv run ruff format` and `uv run ty check` on edited files; run the full test suite BEFORE committing (do not chain commit after `| tail`, which masks a failing exit status).
- Scratch scripts for drag benchmarking lived in the session scratchpad (d.py = simulated drag counting results, q.py/s.py = profiling); recreate if needed.

## Session 4 update
- Turbine default case now converges cold (`_solve_initial` uses bounds and `INITIAL_WALL_TIME=30 s`); test `tests/test_gui_turbine_default.py`.
- Turbine initial solve falls back to an isentropic start (zeta=0, then moved to the targets) when the direct start fails; as first choice it lands on reversed-rotor roots, so it is only a fallback. Inlet 1100 K now converges (test added).
- Still open, turbine: default Zweifel 0.57 warning (pitch set by optimum solidity, `zweifel_*` defaults inactive); smooth-drag treatment (light snapshot, blitted Smith point, release signal) not yet applied; tip clearance / axial gap not exposed in GUI; remaining Traupel gaps above.
- Still open: real-display check of both GUIs.
- Turbine initial solve (session 4b): ipopt first with tight bounds (pitch, hub/tip radius, blade count, V_mer) and a 3 s limit (`TIGHT_WALL_TIME`), rejecting reversed-stator roots; on failure the whole initial solve (warm start included) is redone with the loose bounds (`tight_bounds=False`). Default case 7.9 s -> ~3.4 s, 1100 K 23 s -> 3.5 s, mass_flow 3 kg/s now converges; psi=1.2 and phi=0.4 are ~5 s slower (tight attempt fails first). ipopt's path is chaotic in the bounds (adding an AxialLength bound or checking rotor axial length broke the default case). Newton from the warm-start guess does not converge. Fails in both old and new code: pt0=8e5.
- Turbine initial solve (session 4c): as in the row GUI, ipopt solves only the first point (simple losses, fixed pitch, warm start); KINSOL (not Newton, which fails) then solves the full Traupel model from that solution in ~0.2 s (`_solve_from_guess`). The tight/loose ipopt path of 4b is now only the fallback. Default case ~2.7 s, psi=1.2 1.9 s, phi=0.4 2.4 s, pt0=8e5 now converges (10 s).

## Session 5 update
- **Always use `uv run` for everything** (`uv run python`, `uv run pytest`, `uv run ruff`, `uv run ty`). Bare `python` is not on the PATH; a bare-`python` edit script silently did nothing.
- Turbine loss plot: the "other" remainder term is gone. It was `Ds_flare`, which the Traupel closure (`TraupelEntropyLoss`) distributes but `LOSS_SPECS` did not list. `loss_breakdown()` now plots only the `Ds_*` mechanisms (flare added) and they sum to the row entropy rise; test `test_loss_mechanisms_sum_to_row_entropy_rise`. 138 tests pass.
