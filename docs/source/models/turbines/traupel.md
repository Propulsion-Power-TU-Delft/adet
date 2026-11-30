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
\zeta_{TE} &= \epsilon_{te}(\alpha_0,\alpha_1)\,\frac{d_{te}/s}{(d_{te}/s)_{ref}}, \qquad
\zeta_{SW} = \frac{4}{3(\gamma+1)^2}\,\frac{\left(M_n^2-1\right)_+^3}{M_1^2}, \quad M_n = 1 + k_{sh}(M_1-1)
\end{aligned}
$$

with the chord $c$, the absolute roughness $\epsilon$ (`n1.geo.AbsRoughness`), the trailing-edge thickness $d_{te}$ (`n1.geo.BldThick`) and the pitch $s$.

**Interpretation.** The lecture gives the $\zeta_{p0}$, $\chi_{Re}$ and $\chi_M$ charts but no formula for $\zeta_{TE}$ and $\zeta_{SW}$:

- The chart of $\epsilon_{te}$ (slide 88, right) is read as the trailing-edge loss at the reference relative thickness $(d_{te}/s)_{ref}=2\%$, scaled linearly with the actual thickness. The reference is an assumption.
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

**Interpretation.** The annulus loss $\zeta_{ANS}$ has no formula in the lecture; it is modelled as the dissipation of the two end-wall boundary layers with the dissipation coefficient $C_d$ (`n1.oth.CdProfile`, 0.002 by default). The reference $\zeta_{2D,0}$ is taken as the basic profile loss $\zeta_{p0}$, and $F(s/h)$ as the product of the flow-turning factor $F$ and the pitch-to-height ratio.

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
