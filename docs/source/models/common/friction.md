# Wall and disk friction

Skin friction on passage and diffuser walls, disk-face windage, and interspace friction.

| Model | Machine type |
|---|---|
| [Disk friction (Daily and Nece)](#disk-friction-daily-and-nece) | Any |

## Disk friction (Daily and Nece)

*Class:* {py:class}`adet.losses.shared.DiskFricDailyNece`

*Machine type:* Any

*Citation:* Daily & Nece (1960), Chamber dimension effects on induced flow and frictional resistance of enclosed rotating disks, *ASME J. Basic Eng.* 82, 217–230.

Enthalpy loss from disk friction on the back face of an open impeller, smooth
disk and casing, without seal leakage.

$$
\begin{aligned}
\Delta h_{df} &= \frac{C_m\,\rho\,r^2\,U^3}{4\,\dot m} \\
C_m &= \max\left(
\frac{2\pi}{(s/r)\,Re},\;
\frac{3.7\,(s/r)^{1/10}}{Re^{1/2}},\;
\frac{0.08}{(s/r)^{1/6}\,Re^{1/4}},\;
\frac{0.102\,(s/r)^{1/10}}{Re^{1/5}}
\right) \\
Re &= \frac{\rho\,U\,r}{\mu}
\end{aligned}
$$

All quantities are taken at the impeller exit, $s$ being the back clearance. The
four terms are the flow regimes I to IV of the paper, whose $C_m$ refers to both
faces of the disk. The paper misprints the coefficient of regime IV as 0.0102.
