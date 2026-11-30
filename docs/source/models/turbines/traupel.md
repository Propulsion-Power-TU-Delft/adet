# Traupel loss model

Complete empirical loss model for axial turbine rows, based on the chart correlations of W. Traupel (*Thermische Turbomaschinen*) as presented in the TU Delft lecture *Axial Turbines* (slides 85-92). Unlike the Denton models, the loss is a single coefficient per row with explicit dependence on the flow deflection, Reynolds and Mach number, roughness, trailing-edge thickness, aspect ratio and end-wall flare, and the solidity follows from a loading criterion instead of being an input.

| Model | Machine type |
|---|---|
| [Profile, trailing-edge and shock losses](#profile-trailing-edge-and-shock-losses) | Axial |
| [Secondary, annulus and flare losses](#secondary-annulus-and-flare-losses) | Axial |
| [Entropy closure](#entropy-closure) | Axial |
| [Optimal solidity (loading criterion)](#optimal-solidity-loading-criterion) | Axial |

## Definitions

All coefficients are defined with respect to the *ideal kinetic energy* of the row, for a stator and a rotor respectively

$$
\zeta_S = \frac{v_{1,is}^2 - v_1^2}{v_{1,is}^2}, \qquad \zeta_R = \frac{w_{2,is}^2 - w_2^2}{w_{2,is}^2}
$$

and are built from the contributions

$$
\begin{aligned}
\zeta_{2D} &= \zeta_{p0}\,\chi_{Re}\,\chi_{M} + \zeta_{TE} + \zeta_{SW} \\
\zeta_{3D} &= \frac{\zeta_{2D}}{\zeta_{2D,0}}\,F\,\frac{s}{h} + \zeta_{ANS} \\
\zeta_{\epsilon} &= \frac{\Delta h}{h}\,(\zeta_{2D} + \zeta_{3D})\,F_z \\
\zeta_{net} &= \zeta_{2D} + \zeta_{3D} + \zeta_{\epsilon}
\end{aligned}
$$

The classes are written in the relative frame of the row (the absolute frame for a stator), so the same equations serve stators and rotors. The flow angles of the charts are Traupel's, measured from the circumferential direction. With the signed relative flow angles $\beta$ of the network (from the meridional direction) and $\sigma=\mathrm{sign}(\beta_1-\beta_0)$

$$
\alpha_0 = 90^\circ + \sigma\beta_0, \qquad \alpha_1 = 90^\circ - \sigma\beta_1, \qquad \Delta\alpha = |\beta_1-\beta_0|
$$

The charts are digitised in {py:mod}`adet.losses.turbines.traupel_charts` (data in `data/traupel`).

## Profile, trailing-edge and shock losses

*Class:* {py:class}`adet.losses.turbines.traupel.TraupelProfileLoss`

*Machine type:* Axial

*Citation:* Traupel, *Thermische Turbomaschinen*; lecture slides 87-89.

Explicit definitions of the variables `ZetaP0`, `ChiRe`, `ChiMach`, `ZetaProfile`, `ZetaTE`, `ZetaShock` and `Zeta2D`

$$
\begin{aligned}
\zeta_{p0} &= \zeta_{p0}(\alpha_0,\alpha_1), \qquad
\chi_{Re} = \chi_{Re}\!\left(Re,\ 10^3\epsilon/c\right), \quad Re=\frac{\rho_1 w_1 c}{\mu_1} \\
\chi_{M} &= \chi_{M}(M_1), \quad M_1 = \frac{w_1}{a_1} \\
\zeta_{TE} &= \zeta_h + \zeta_C, \qquad \Delta_a = \frac{d_{te}}{s\sin\alpha_1}, \qquad
\zeta_h = 0.28\,\Delta_a\,Y\!\left(\frac{\Delta_a}{\chi_M\chi_{Re}\zeta_{p0}}\right) f_{Re}, \qquad
\zeta_C = \left(\frac{\Delta_a\sin\alpha_1}{1-\Delta_a}\right)^2 \\
\zeta_{SW} = \frac{4}{3(\gamma+1)^2}\,\frac{\left(M_n^2-1\right)_+^3}{M_1^2}, \quad M_n = 1 + k_{sh}(M_1-1)
\end{aligned}
$$

with the chord $c$, the absolute roughness $\epsilon$ (`n1.geo.AbsRoughness`), the trailing-edge thickness $d_{te}$ (`n1.geo.BldThick`) and the pitch $s$.

**Trailing edge (from the book).** The lecture gives no formula for $\zeta_{TE}$; it is taken from Traupel's book, eqs. 8.4(7)-(9) (`pdfs/Traupel_ThermischeTurbomaschinen.pdf`, p. 407-409). $\zeta_h$ is the base-pressure loss read from the nomogram of Abb. 8.4.5 (chart `zeta_h`, digitized; the rays of the nomogram are linear in $\Delta_a$ with slope 0.28), and $f_{Re}$ blends it in elliptically between $Re=8\cdot10^4$ (no effect) and $1.5\cdot10^5$ (full effect). $\zeta_C$ is the Carnot loss of the sudden expansion behind the trailing edge. The $\epsilon$ chart of the lecture (slide 88, right, `eps_te`) is Traupel's mean *glide ratio* (Gleitzahl, a cross-check of $\zeta_{p0}$), not a trailing-edge loss, and is not used.

**Interpretation.** The lecture and the book give no usable formula for $\zeta_{SW}$:

- The shock loss is the weak-shock entropy rise of a normal shock at the effective normal Mach number $M_n$ (zero for $M_1\le1$) with $k_{sh}=0.5$. It can be disabled (`include_shock=False`) because $\chi_M$ already contains part of the effect of the shocks on the measured loss.
- The curve of the Mach chart is selected with `mach_variant` (0 = curve *a*, 1 = curve *b*). The lecture does not say how they differ.

## Secondary, annulus and flare losses

*Class:* {py:class}`adet.losses.turbines.traupel.TraupelThreeDLoss`

*Machine type:* Axial

*Citation:* Traupel, *Thermische Turbomaschinen*; lecture slides 90-91.

$$
\begin{aligned}
\zeta_{sec} &= \frac{\zeta_{2D}}{\zeta_{p0}}\,F\!\left(\Delta\alpha,\frac{W_0}{W_1}\right)\frac{s}{\bar h} \\
\zeta_{ANS} &= 4\,C_d\left(\frac{W_0+W_1}{2W_1}\right)^3\frac{b_{ax}}{\bar h\cos\beta_1} \\
\zeta_{3D} &= \zeta_{sec} + \zeta_{ANS} \\
\zeta_{\epsilon} &= \frac{|h_1-h_0|}{\bar h}\,(\zeta_{2D}+\zeta_{3D})\,F_z(|\epsilon|)
\end{aligned}
$$

$F$ is the flow-turning chart of the lecture (curves of $c_0/c_1$ for a stator and $w_1/w_2$ for a rotor, that is $W_0/W_1$ in the relative frame), $\bar h$ the mean blade height, $b_{ax}$ the axial chord and $\epsilon$ the flare angle of the end walls (`n1.geo.FlareAngle`). The design rule of the lecture is $\epsilon<30^\circ$.

The book's residual loss, eq. 8.4(11), $\zeta_{rest} = (\zeta_p/\zeta_{p0})\,F\,t/l + \zeta_a$, confirms $\zeta_{2D,0}=\zeta_{p0}$ and $F(s/h)$ = $F\cdot s/\bar h$. In the book, $\zeta_a$ is the axial-gap correction, eq. 8.4(13),

$$
\zeta_a = \frac{0.04\,\delta_a}{\bar h\sin\alpha_1}
$$

with $\delta_a$ the axial gap downstream of the row (`n1.geo.AxialGap`): class {py:class}`adet.losses.turbines.traupel.TraupelThreeDLossAxialGap`, `traupel_equations(annulus_model='axial_gap')`. The default `annulus_model='dissipation'` keeps the end-wall boundary-layer dissipation above with $C_d$ (`n1.oth.CdProfile`, 0.002 by default), an assumption.

The book also gives a correction for very short blades, $l/t < (7\ldots10)\sqrt{\zeta_p}$, eq. 8.4(16), which is not implemented.

## Tip clearance

*Class:* {py:class}`adet.losses.turbines.traupel.TraupelTipClearanceLoss`

*Citation:* Traupel, *Thermische Turbomaschinen*, eqs. 8.4(19)-(20), Abb. 8.4.16.

For free-ending (unshrouded) blades

$$
\zeta_{tip} = K_\delta\!\left(\sin\alpha_1,\ \frac{\delta}{c}-0.002,\ \frac{|\Delta W_u|}{W_m}\right)\frac{\max(\delta-0.002\,c,\,0)}{\bar h}\,\frac{D_{gap}}{D_m}
$$

with the radial clearance $\delta$ (`n1.geo.TipClearance`), $D_{gap}$ the tip (rotor) or hub (stator) diameter. $K_\delta$ is the digitized chart `k_delta` (ETH multistage measurements, valid for $\sin\alpha_1 = 0.3\ldots0.5$, extended flat outside). It is enabled with `traupel_equations(..., tip_clearance=True)`, which also swaps the closure for {py:class}`adet.losses.turbines.traupel.TraupelEntropyLossTip` (tip share in `Ds_leakage`). Shrouded rows with labyrinth seals (eqs. 8.4(24)-(27)) are not modelled.

## Entropy closure

*Class:* {py:class}`adet.losses.turbines.traupel.TraupelEntropyLoss`

*Machine type:* Axial

Turns the Traupel coefficient into the static entropy rise that closes the row (it is a `LossApplier`, so it replaces e.g. `TotalPressureLoss`)

$$
\begin{aligned}
w_{is}^2 &= 2\left(h^{r}_{t,0} + \tfrac{U_1^2-U_0^2}{2} - h_{1,is}\right), \qquad h_{1,is}=h(p_1,s_0) \\
h_1 &= h_{1,is} + \zeta_{net}\,\frac{w_{is}^2}{2}, \qquad s_1 = s(h_1,p_1) \\
\Delta s_i &= (s_1-s_0)\,\frac{\zeta_i}{\zeta_{net}}
\end{aligned}
$$

The entropy rise is distributed over `Ds_profile`, `Ds_mixing` (trailing edge), `Ds_shock`, `Ds_secondary`, `Ds_endwall` (annulus) and `Ds_flare`, and `Ds_total` is their sum. It requires {py:class}`adet.equations.definitions.IsentropicProperties` on the row.

## Optimal solidity (loading criterion)

*Class:* {py:class}`adet.losses.turbines.traupel.TraupelOptimalSolidity`

*Machine type:* Axial

*Citation:* lecture slide 92.

The optimal chord-to-pitch ratio $(c/t)_{opt}(\alpha_0,\alpha_1)$ gives the optimal number of blades, written to `n1.geo.NumBladesOpt`

$$
N_{opt} = \frac{2\pi r_m}{t_{opt}} = 2\pi r_m\,\frac{(c/t)_{opt}}{c}
$$

It is an alternative to {py:class}`adet.equations.geometrical.ModifiedZweifel` (the Zweifel coefficient is then not needed). Use {py:class}`adet.equations.geometrical.OptNumBlades` to impose it on `NumBlades`.

## Usage

`traupel_equations` returns the complete set of equations to attach to a row, and `traupel_bound_cond` the boundary conditions that the model needs on the outlet node:

```python
from adet.losses.turbines.traupel import traupel_bound_cond, traupel_equations

stator = BladeRow(
    name='stator',
    shaft=casing,
    bound_cond={
        n1.geo.AspectRatio: 3.0,
        **traupel_bound_cond(abs_roughness=2e-6, te_thickness=0.3e-3),
    },
    extra_equations={
        ZeroDeviation(): 0,  # no incidence
        **traupel_equations('stator', impose_blade_count=True),
    },
)
```

The number of blades must not be given as a boundary condition when `impose_blade_count=True`. The stage example `adet.examples.traupel_stage` solves a stator-rotor stage specified by flow, work and reaction coefficients and sweeps the stage efficiency over the Smith chart: the optimum loading coefficient grows with the flow coefficient, as in the Rolls-Royce line $\psi_{opt}=0.65\sqrt{4\phi^2+1}$ of the lecture.

The coefficients of every row are stored in the variables `ZetaP0`, `ChiRe`, `ChiMach`, `ZetaProfile`, `ZetaTE`, `ZetaShock`, `Zeta2D`, `ZetaSecondary`, `ZetaAnnulus`, `Zeta3D`, `ZetaFlare` and `ZetaTraupel` (`n1.oth`) of the outlet node.
