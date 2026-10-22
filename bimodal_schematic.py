#!/usr/bin/env python3
r"""
Numerical evaluation of the flat distributed-source model in
birth_fan_adr_derivation Sec. 9.3.

The progenitor profiles generate distributed maturation rates lambda_rim and
lambda_gonad. Each is convolved with the observed-neuron Green kernel; no
delta-source localization is imposed.

Both kernels carry their no-flux boundary conditions. The neuron kernel is the
finite-interval G_f of Eq. (bimodal-finite-green), built from homogeneous
solutions satisfying no-flux at the rim (y=0) and at the mouth edge (y=y_m),
evaluated with a uniform hazard m_0 (no death zone, m_1 = 0). The gonad
progenitor profile carries the reflecting-rim correction of
Eq. (half-line-green). The infinite-domain results are computed alongside for
comparison.
Output: outputs/birth_fan_adr/bimodal_schematic.{pdf,png}
"""
from __future__ import annotations

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = "outputs/birth_fan_adr/bimodal_schematic.pdf"

# Representative geometry (microns).
R = 1050.0
r_m = 220.0
r_g = 730.0
y_g = R - r_g

# Hidden-progenitor parameters from the Sec. 6 particle-ADR fit (2026-08-26):
# v_P = c, D_P = D, c_diff = k.
FIT_PARAMS_CSV = "outputs/birth_fan_adr/fit/pair_flat_slope/fit_best_params.csv"
_row = pd.read_csv(FIT_PARAMS_CSV).iloc[0]
D_P = float(_row["D"])
v_P = float(_row["c"])
c_diff = float(_row["k"])
q_P = np.sqrt(v_P**2 + 4.0 * D_P * c_diff)
lambda_plus = (v_P + q_P) / (2.0 * D_P)
lambda_minus = (v_P - q_P) / (2.0 * D_P)
gamma = (-v_P + q_P) / (2.0 * D_P)

# Observed-neuron parameters: D [micron^2/h], v [micron/h], m_0 [1/h].
# These imply Green-kernel scales of 52/77 microns.
D = 80.0
v = 0.5
m_0 = 0.02
q_N = np.sqrt(v**2 + 4.0 * D * m_0)
beta_plus = (v + q_N) / (2.0 * D)
beta_minus = (v - q_N) / (2.0 * D)

# Maturation-rate amplitudes [arbitrary common units].
lambda_R = 0.010
lambda_G = 0.030

y = np.linspace(0.0, R - r_m, 4800)
y_m = y[-1]
dy = y[1] - y[0]
r = R - y

# Progenitor profiles. The rim profile already satisfies the rim flux condition;
# the gonad ring source at y_g needs the reflecting-rim image term of
# Eq. (half-line-green), here in the normalization phi_g = q_P * G.
P_rim = np.exp(-gamma * y)
P_gonad_free = np.where(
    y <= y_g,
    np.exp(lambda_plus * (y - y_g)),
    np.exp(lambda_minus * (y - y_g)),
)
P_gonad = P_gonad_free + (abs(lambda_minus) / lambda_plus) * np.exp(
    lambda_minus * y - lambda_plus * y_g
)
birth_rim = lambda_R * P_rim
birth_gonad = lambda_G * P_gonad


def cumulative_trapezoid(values: np.ndarray) -> np.ndarray:
    """Integral from y=0 to each grid point on the uniform grid."""
    result = np.zeros_like(values)
    result[1:] = np.cumsum(0.5 * (values[:-1] + values[1:]) * dy)
    return result


def neuron_green_convolution(birth_rate: np.ndarray) -> np.ndarray:
    """Interior (infinite-domain) kernel of Eq. (bimodal-Ngonad)."""
    outward_integral = cumulative_trapezoid(
        np.exp(-beta_minus * y) * birth_rate
    )
    inward_integral = cumulative_trapezoid(
        (np.exp(-beta_plus * y) * birth_rate)[::-1]
    )[::-1]
    return (
        np.exp(beta_minus * y) * outward_integral
        + np.exp(beta_plus * y) * inward_integral
    ) / q_N


# Finite-interval kernel, Eq. (bimodal-finite-green) with m_d = m_0. u satisfies
# no-flux at the rim, w satisfies no-flux at the mouth edge, and the Wronskian is
# W(s) = a (beta_+ - beta_-) (e^{-beta_+ y_m} - e^{-beta_- y_m}) e^{v s / D}.
a_mode = abs(beta_minus) / beta_plus
u_mode = np.exp(beta_plus * y) + a_mode * np.exp(beta_minus * y)
w_mode = np.exp(beta_plus * (y - y_m)) + a_mode * np.exp(beta_minus * (y - y_m))
wronskian_const = (
    a_mode
    * (beta_plus - beta_minus)
    * (np.exp(-beta_plus * y_m) - np.exp(-beta_minus * y_m))
)
kernel_norm = -D * wronskian_const  # positive


def neuron_finite_convolution(birth_rate: np.ndarray) -> np.ndarray:
    """Evaluate Eq. (bimodal-finite-green) for an arbitrary distributed source."""
    weight = birth_rate * np.exp(-(v / D) * y)
    inner = cumulative_trapezoid(u_mode * weight)
    outer = cumulative_trapezoid((w_mode * weight)[::-1])[::-1]
    return (w_mode * inner + u_mode * outer) / kernel_norm


N_rim = neuron_finite_convolution(birth_rim)
N_gonad = neuron_finite_convolution(birth_gonad)
N_sum = N_rim + N_gonad

N_sum_interior = neuron_green_convolution(birth_rim) + neuron_green_convolution(
    lambda_G * P_gonad_free
)

fig, ax = plt.subplots(figsize=(6.2, 4.0))
ax.plot(r, N_rim, color="0.55", lw=2.0, ls="--", label=r"$N_{\rm rim}$")
ax.plot(r, N_gonad, color="C0", lw=2.0, ls=":", label=r"$N_{\rm gonad}$")
ax.plot(r, N_sum, color="k", lw=2.8, label=r"$N=N_{\rm rim}+N_{\rm gonad}$")

outer = y < 0.5 * (y_g + y_m)
i_pk = int(np.argmax(np.where(outer, N_sum, -np.inf)))
i_pk_interior = int(np.argmax(np.where(outer, N_sum_interior, -np.inf)))
i_trough = int(np.argmin(np.where(y > y[i_pk], N_sum, np.inf)))

print(f"progenitor params (birth-fan fit): v_P={v_P:.3g} um/h, "
      f"D_P={D_P:.3g} um^2/h, c_diff={c_diff:.3g} /h")
print(f"length scales: lambda_+^{{-1}}={1.0/lambda_plus:.1f} um, "
      f"gamma^{{-1}}={1.0/gamma:.1f} um, "
      f"e^{{-lambda_+ y_g}}={np.exp(-lambda_plus * y_g):.3g}, "
      f"C/max P_inf={(gamma/lambda_plus)*np.exp(-lambda_plus*y_g):.3g}")
print(f"outer peak, finite kernel   : r = {r[i_pk]:.1f} um")
print(f"outer peak, interior kernel : r = {r[i_pk_interior]:.1f} um")
print(f"rim value / outer peak      : {N_sum[0] / N_sum[i_pk]:.3f} "
      f"(interior kernel {N_sum_interior[0] / N_sum_interior[i_pk_interior]:.3f})")
print(f"trough                      : r = {r[i_trough]:.1f} um, "
      f"N/N_peak = {N_sum[i_trough] / N_sum[i_pk]:.3f}")
print(f"mouth edge r = {r[-1]:.0f} um     : N/N_peak = "
      f"{N_sum[-1] / N_sum[i_pk]:.3f}, mouth rise above trough = "
      f"{N_sum[-1] / N_sum[i_trough]:.3f}")
i_nrim = int(np.argmax(N_rim))
i_rim_band = int(np.argmax(np.where(y < 0.45 * y_g, N_sum, -np.inf)))
print(f"N_rim max at r = {r[i_nrim]:.1f} um "
      f"(N_rim(0)/peak = {N_rim[0] / N_sum[i_pk]:.3f}, "
      f"N_rim max/peak = {N_rim[i_nrim] / N_sum[i_pk]:.3f})")
print(f"rim-adjacent total max      : r = {r[i_rim_band]:.1f} um, "
      f"N/N_peak = {N_sum[i_rim_band] / N_sum[i_pk]:.3f}")

ax.axvline(r_g, color="C0", ls="-", lw=1.0, alpha=0.5)
ax.annotate(
    rf"total peak: {r[i_pk]:.0f} $\mu$m",
    xy=(r[i_pk], N_sum[i_pk]),
    xytext=(r[i_pk] - 160, N_sum[i_pk] - 0.20),
    fontsize=9,
    ha="right",
    va="top",
    arrowprops=dict(arrowstyle="->", color="k", lw=1.0),
)
ax.text(
    r_g + 8,
    0.02,
    rf"$r_g={r_g:.0f}\,\mu$m",
    color="C0",
    fontsize=9,
    ha="left",
    va="bottom",
    rotation=90,
)

ax.set_xlabel(r"distance from mouth $r$  ($\mu$m)   —   mouth $\leftarrow$   $\rightarrow$ rim")
ax.set_ylabel(r"derived neuron density $N$ (arb.)")
ax.set_title("Distributed-source Green-function profiles")
ax.set_ylim(0.0, None)
ax.legend(loc="upper left", fontsize=8, framealpha=0.9)
ax.margins(x=0.0)

fig.tight_layout()
os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT, dpi=200)
fig.savefig(OUT.replace(".pdf", ".png"), dpi=140)
plt.close(fig)
print("Wrote", OUT, "and", OUT.replace(".pdf", ".png"))
