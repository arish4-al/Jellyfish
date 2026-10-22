#!/usr/bin/env python3
r"""
Reflecting-rim (half-line) Green's function for the flat progenitor problem of
birth_fan_adr_derivation Sec. 4.1, and its effect on the peak of P.

Operator L_P = D_P d_yy - v_P d_y - c_diff, modes exp(lambda_pm y) with
lambda_pm = (v_P +/- q_P) / (2 D_P),  q_P = sqrt(v_P^2 + 4 D_P c_diff).

Claim tested here:
  G_R(y,s) = G_free(y,s) + (|lambda_-| / (lambda_+ q_P)) exp(lambda_- y - lambda_+ s)
is the kernel satisfying the no-flux condition v_P G - D_P G_y = 0 at y = 0, so the
boundary correction is separable (rank one) and carries the pure rim decay
exp(-gamma y). Consequences checked numerically:
  1. G_R(y, 0) reproduces the flux-boundary amplitude A = S_0 / (v_P + D_P gamma);
  2. a point gonad source keeps its P maximum exactly at y_g;
  3. for a distributed source the maximum moves toward the rim by an amount
     suppressed by exp(-lambda_+ y_g).
Each is cross-checked against a finite-difference boundary-value solve. The same
construction is then applied to the observed-neuron kernel of Fig. 1, where the
rim maturation source has weight at s = 0 and the correction is not small.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import solve_banded

D_P = 100.0
v_P = 1.0
c_diff = 0.05
R = 1050.0
r_m = 220.0
r_g = 730.0
y_g = R - r_g
y_m = R - r_m

q_P = np.sqrt(v_P**2 + 4.0 * D_P * c_diff)
lam_p = (v_P + q_P) / (2.0 * D_P)
lam_m = (v_P - q_P) / (2.0 * D_P)
gamma = -lam_m
image_amp = abs(lam_m) / (lam_p * q_P)

print(f"lambda_+ = {lam_p:.6f} /um   (1/lambda_+ = {1/lam_p:.2f} um)")
print(f"lambda_- = {lam_m:.6f} /um   (1/gamma    = {1/gamma:.2f} um)")
print(f"image amplitude prefactor = {image_amp:.6e}")
print()


def g_free(y: np.ndarray, s: float) -> np.ndarray:
    return np.where(
        y <= s,
        np.exp(lam_p * (y - s)),
        np.exp(lam_m * (y - s)),
    ) / q_P


def g_reflecting(y: np.ndarray, s: float) -> np.ndarray:
    return g_free(y, s) + image_amp * np.exp(lam_m * y - lam_p * s)


def solve_bvp(
    source: np.ndarray,
    y: np.ndarray,
    outer_noflux: bool,
    coeffs: tuple[float, float, float] = (D_P, v_P, c_diff),
) -> np.ndarray:
    """Finite-difference solve of D f'' - v f' - k f = -source, no-flux at y = 0.

    outer_noflux selects no-flux (True) or the decaying/Dirichlet condition
    (False) at the inner end y = y_m.
    """
    D_, v_, k_ = coeffs
    n = y.size
    h = y[1] - y[0]
    entries: dict[tuple[int, int], float] = {}
    b = -source.copy()

    for i in range(1, n - 1):
        entries[(i, i - 1)] = D_ / h**2 + v_ / (2.0 * h)
        entries[(i, i)] = -2.0 * D_ / h**2 - k_
        entries[(i, i + 1)] = D_ / h**2 - v_ / (2.0 * h)

    # v f - D f' = 0 at y = 0, second-order one-sided derivative.
    entries[(0, 0)] = v_ + D_ * 1.5 / h
    entries[(0, 1)] = -D_ * 2.0 / h
    entries[(0, 2)] = D_ * 0.5 / h
    b[0] = 0.0

    if outer_noflux:
        entries[(n - 1, n - 1)] = v_ - D_ * 1.5 / h
        entries[(n - 1, n - 2)] = D_ * 2.0 / h
        entries[(n - 1, n - 3)] = -D_ * 0.5 / h
    else:
        entries[(n - 1, n - 1)] = 1.0
    b[-1] = 0.0

    lo = up = 2
    ab = np.zeros((lo + up + 1, n))
    for (i, j), val in entries.items():
        ab[up + i - j, j] = val
    return solve_banded((lo, up), ab, b)


def parabolic_peak(y: np.ndarray, f: np.ndarray) -> float:
    i = int(np.argmax(f))
    if i in (0, y.size - 1):
        return float(y[i])
    h = y[1] - y[0]
    d1 = 0.5 * (f[i + 1] - f[i - 1])
    d2 = f[i + 1] - 2.0 * f[i] + f[i - 1]
    return float(y[i] - h * d1 / d2)


y = np.linspace(0.0, y_m, 40001)
h = y[1] - y[0]

# 1. Boundary source: the reflecting kernel at s = 0 must equal Sec. 4.1.
A_sec41 = 1.0 / (v_P + D_P * gamma)
print("--- rim source (Sec. 4.1 consistency) ---")
print(f"A from flux BC, Eq. (A-flat)        = {A_sec41:.8f}")
print(f"G_R(0,0) from reflecting kernel     = {g_reflecting(np.array([0.0]), 0.0)[0]:.8f}")
print(f"max |G_R(y,0) - A exp(-gamma y)|    = "
      f"{np.max(np.abs(g_reflecting(y, 0.0) - A_sec41 * np.exp(-gamma * y))):.3e}")
print()

# 2. Point gonad source: free vs reflecting kernel vs numerical BVP.
delta = np.zeros_like(y)
delta[np.argmin(np.abs(y - y_g))] = 1.0 / h
P_num = solve_bvp(delta, y, outer_noflux=True)
P_free = g_free(y, y_g)
P_refl = g_reflecting(y, y_g)

print("--- point gonad source at y_g = %.0f um (r = %.0f um) ---" % (y_g, r_g))
print(f"peak of free kernel        y = {parabolic_peak(y, P_free):.4f} um")
print(f"peak of reflecting kernel  y = {parabolic_peak(y, P_refl):.4f} um")
print(f"peak of numerical BVP      y = {parabolic_peak(y, P_num):.4f} um")
print(f"rel. rms(reflecting - BVP) = "
      f"{np.sqrt(np.mean((P_refl - P_num) ** 2)) / np.max(P_num):.3e}")
print(f"image term / peak height   = "
      f"{image_amp * np.exp(-lam_p * y_g) * q_P:.3e}")
print(f"image / free, both at rim  = "
      f"{image_amp * np.exp(-lam_p * y_g) / g_free(np.array([0.0]), y_g)[0]:.3e}"
      "   (O(1) ratio of two exponentially small numbers)")
print()


def cum_trapz(values: np.ndarray) -> np.ndarray:
    out = np.zeros_like(values)
    out[1:] = np.cumsum(0.5 * (values[:-1] + values[1:]) * h)
    return out


def convolve_free(source: np.ndarray) -> np.ndarray:
    inward = cum_trapz(np.exp(-lam_m * y) * source)
    outward = cum_trapz((np.exp(-lam_p * y) * source)[::-1])[::-1]
    return (np.exp(lam_m * y) * inward + np.exp(lam_p * y) * outward) / q_P


def image_coefficient(source: np.ndarray) -> float:
    return float(image_amp * np.trapz(np.exp(-lam_p * y) * source, y))


# 3. Distributed gonad source: does the maximum move?
print("--- distributed gonad source centered at y_g = %.0f um ---" % y_g)
for width in (10.0, 30.0, 60.0, 120.0):
    src = np.exp(-0.5 * ((y - y_g) / width) ** 2)
    src /= np.trapz(src, y)
    P_free_d = convolve_free(src)
    C = image_coefficient(src)
    P_refl_d = P_free_d + C * np.exp(lam_m * y)
    P_bvp = solve_bvp(src, y, outer_noflux=True)
    pk_free = parabolic_peak(y, P_free_d)
    pk_refl = parabolic_peak(y, P_refl_d)
    pk_bvp = parabolic_peak(y, P_bvp)
    print(
        f"width {width:6.1f} um : y_peak free = {pk_free:9.4f}, "
        f"reflecting = {pk_refl:9.4f}, BVP = {pk_bvp:9.4f}  |  "
        f"dy = {pk_refl - pk_free:+.2e} um  ->  dr = {-(pk_refl - pk_free):+.2e} um"
    )
print()

# 4. Amplitude of the separable correction and the analytic shift estimate.
width = 60.0
src = np.exp(-0.5 * ((y - y_g) / width) ** 2)
src /= np.trapz(src, y)
P_free_d = convolve_free(src)
C = image_coefficient(src)
y_star = parabolic_peak(y, P_free_d)
i = int(np.argmin(np.abs(y - y_star)))
curvature = abs((P_free_d[i + 1] - 2 * P_free_d[i] + P_free_d[i - 1]) / h**2)
print(f"separable amplitude C            = {C:.3e}")
print(f"peak height of P_free            = {P_free_d.max():.3e}")
print(f"exp(-lambda_+ y_g)               = {np.exp(-lam_p * y_g):.3e}")
print(f"predicted shift gamma C e^(-gamma y*)/|P''| = "
      f"{gamma * C * np.exp(-gamma * y_star) / curvature:.3e} um (toward rim)")
print()

# 5. Inner (mouth) boundary condition, for comparison.
print("--- sensitivity to the inner boundary condition (same source) ---")
P_in_noflux = solve_bvp(src, y, outer_noflux=True)
P_in_dirichlet = solve_bvp(src, y, outer_noflux=False)
print(f"y_peak with mouth no-flux   = {parabolic_peak(y, P_in_noflux):9.4f} um")
print(f"y_peak with mouth Dirichlet = {parabolic_peak(y, P_in_dirichlet):9.4f} um")
print()

# 6. The same construction for the observed-neuron kernel of Fig. 1, where the
#    rim maturation source has weight at s = 0 and the correction is NOT small.
D, v, m_0 = 80.0, 0.5, 0.02
q_N = np.sqrt(v**2 + 4.0 * D * m_0)
beta_p = (v + q_N) / (2.0 * D)
beta_m = (v - q_N) / (2.0 * D)
lambda_R, lambda_G = 0.010, 0.030

birth_rim = lambda_R * np.exp(-gamma * y)
birth_gonad = lambda_G * np.where(
    y <= y_g, np.exp(lam_p * (y - y_g)), np.exp(lam_m * (y - y_g))
)
birth = birth_rim + birth_gonad


def convolve_free_neuron(source: np.ndarray) -> np.ndarray:
    inward = cum_trapz(np.exp(-beta_m * y) * source)
    outward = cum_trapz((np.exp(-beta_p * y) * source)[::-1])[::-1]
    return (np.exp(beta_m * y) * inward + np.exp(beta_p * y) * outward) / q_N


N_free = convolve_free_neuron(birth)
C_N = abs(beta_m) / (beta_p * q_N) * np.trapz(np.exp(-beta_p * y) * birth, y)
N_refl = N_free + C_N * np.exp(beta_m * y)
N_bvp = solve_bvp(birth, y, outer_noflux=True, coeffs=(D, v, m_0))

print("--- observed-neuron kernel (Fig. 1 parameters) ---")
print(f"1/beta_+ = {1/beta_p:.1f} um, 1/|beta_-| = {1/abs(beta_m):.1f} um")
print(f"separable neuron correction C_N / N_free(0) = {C_N / N_free[0]:.3f}")
for label, prof in (
    ("free kernel        ", N_free),
    ("rim-reflecting     ", N_refl),
    ("BVP, both no-flux  ", N_bvp),
):
    pk = parabolic_peak(y, prof)
    print(f"{label} peak at r = {R - pk:8.2f} um   (rim value / peak "
          f"= {prof[0] / prof.max():.3f})")
