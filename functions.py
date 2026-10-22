import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from collections import defaultdict
from scipy.stats import linregress, spearmanr, gaussian_kde, theilslopes
from scipy.spatial import cKDTree
from scipy.optimize import minimize
from scipy.interpolate import BSpline

PIXEL_TO_MICRONS = 0.6239270976616231
FRAME_TO_MINUTES = 20.0


def _px_to_um(values):
    """Convert pixel coordinates/distances to microns."""
    return np.asarray(values, dtype=float) * PIXEL_TO_MICRONS


def _frame_to_min(values):
    """Convert frame index / lag to minutes."""
    return np.asarray(values, dtype=float) * FRAME_TO_MINUTES


def _frame_delta_to_min(values):
    """Convert frame-count differences to elapsed minutes."""
    return _frame_to_min(values)


def _trapz_compat(y, x):
    """Trapezoid rule ∫ y dx; works on NumPy 1.x (trapz) and 2.x (trapezoid)."""
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    trap = getattr(np, "trapezoid", None)
    if trap is not None:
        return float(trap(y, x))
    return float(np.trapz(y, x))


def convert_to_polar(x, y, x_origin=2228.9666272264203, y_origin=2114.1771551266697):
    """
    Convert Cartesian coordinates (x, y) to polar coordinates (r, theta)
    using a specified origin point.
    
    Parameters:
        x: x-coordinate(s). Can be a scalar, array, or pandas Series.
        y: y-coordinate(s). Can be a scalar, array, or pandas Series.
        x_origin (float): x-coordinate of the origin point. Default: 2228.9666272264203
        y_origin (float): y-coordinate of the origin point. Default: 2114.1771551266697
        
    Returns:
        tuple: (r, theta) where:
            - r: radial distance from origin (scalar or array)
            - theta: angle in radians from positive x-axis (scalar or array)
            If input is a DataFrame, returns a DataFrame with 'r' and 'theta' columns.
    """
    # Convert to numpy arrays for calculation
    x = np.asarray(x)
    y = np.asarray(y)
    
    # Calculate relative positions
    dx = x - x_origin
    dy = y - y_origin
    
    # Calculate radius (distance from origin)
    r = np.sqrt(dx**2 + dy**2)
    
    # Calculate angle using atan2 (handles all quadrants correctly)
    theta = np.arctan2(dy, dx)
    
    return r, theta


def convert_dataframe_to_polar(df, x_col='x', y_col='y', 
                                x_origin=2228.9666272264203, 
                                y_origin=2114.1771551266697,
                                inplace=False):
    """
    Convert x, y columns in a DataFrame to polar coordinates and add 'r' and 'theta' columns.
    
    Parameters:
        df (pd.DataFrame): DataFrame with x and y columns
        x_col (str): Name of the x column. Default: 'x'
        y_col (str): Name of the y column. Default: 'y'
        x_origin (float): x-coordinate of the origin point. Default: 2228.9666272264203
        y_origin (float): y-coordinate of the origin point. Default: 2114.1771551266697
        inplace (bool): If True, modify df in place. If False, return a new DataFrame.
        
    Returns:
        pd.DataFrame: DataFrame with added 'r' and 'theta' columns (if inplace=False)
    """
    if inplace:
        result_df = df
    else:
        result_df = df.copy()
    
    r, theta = convert_to_polar(result_df[x_col], result_df[y_col], 
                                x_origin=x_origin, y_origin=y_origin)
    
    result_df['r'] = r
    result_df['theta'] = theta
    
    return result_df


def detect_global_motion_jump_boundaries(
    df,
    track_col="track_id",
    time_col="t",
    x_col="x",
    y_col="y",
    n_boundaries=4,
    min_tracks=8,
    min_jump_z=4.0,
    min_abs_jump=None,
    min_frame_separation=30,
    require_dt_equals_one=True,
):
    """
    Detect likely overnight boundaries from abrupt global trajectory jumps.

    The key signal is a frame transition `t -> t+1` where many tracks exhibit
    a coherent displacement in the same direction (large median dx,dy).
    """
    required_cols = {track_col, time_col, x_col, y_col}
    missing = required_cols.difference(df.columns)
    if missing:
        raise ValueError(
            f"Missing required columns for jump-boundary detection: {sorted(missing)}"
        )

    work = (
        df[[track_col, time_col, x_col, y_col]]
        .dropna(subset=[track_col, time_col, x_col, y_col])
        .copy()
    )
    if work.empty:
        return pd.DataFrame(
            columns=[
                "t_before",
                "t_after",
                "n_tracks",
                "dx_shift",
                "dy_shift",
                "jump_magnitude",
                "robust_z",
            ]
        )

    work = work.sort_values([track_col, time_col]).reset_index(drop=True)
    g = work.groupby(track_col, sort=False)
    work["_t_next"] = g[time_col].shift(-1)
    work["_x_next"] = g[x_col].shift(-1)
    work["_y_next"] = g[y_col].shift(-1)

    dt = work["_t_next"] - work[time_col]
    step_mask = dt > 0
    if require_dt_equals_one:
        step_mask &= np.isclose(dt.to_numpy(dtype=float), 1.0)

    steps = work.loc[step_mask, [time_col, "_t_next", x_col, y_col, "_x_next", "_y_next"]].copy()
    if steps.empty:
        return pd.DataFrame(
            columns=[
                "t_before",
                "t_after",
                "n_tracks",
                "dx_shift",
                "dy_shift",
                "jump_magnitude",
                "robust_z",
            ]
        )

    steps["dx"] = steps["_x_next"] - steps[x_col]
    steps["dy"] = steps["_y_next"] - steps[y_col]
    by_boundary = (
        steps.groupby([time_col, "_t_next"], sort=True)
        .agg(
            n_tracks=("dx", "size"),
            dx_shift=("dx", "median"),
            dy_shift=("dy", "median"),
        )
        .reset_index()
        .rename(columns={time_col: "t_before", "_t_next": "t_after"})
    )
    by_boundary["jump_magnitude"] = np.hypot(
        by_boundary["dx_shift"].to_numpy(dtype=float),
        by_boundary["dy_shift"].to_numpy(dtype=float),
    )

    mag = by_boundary["jump_magnitude"].to_numpy(dtype=float)
    med_mag = float(np.median(mag))
    mad_mag = float(np.median(np.abs(mag - med_mag)))
    if mad_mag <= 0:
        robust_z = np.zeros_like(mag)
    else:
        robust_z = (mag - med_mag) / (1.4826 * mad_mag)
    by_boundary["robust_z"] = robust_z

    cand = by_boundary.loc[by_boundary["n_tracks"] >= int(min_tracks)].copy()
    if cand.empty:
        return cand

    if min_abs_jump is not None:
        cand = cand.loc[cand["jump_magnitude"] >= float(min_abs_jump)].copy()
    if cand.empty:
        return cand

    if min_jump_z is not None:
        z_pass = cand.loc[cand["robust_z"] >= float(min_jump_z)].copy()
        if not z_pass.empty:
            cand = z_pass

    cand = cand.sort_values("jump_magnitude", ascending=False).reset_index(drop=True)
    selected_rows = []
    selected_times = []
    sep = int(max(0, min_frame_separation))
    for _, row in cand.iterrows():
        t_before = float(row["t_before"])
        if any(abs(t_before - t0) < sep for t0 in selected_times):
            continue
        selected_rows.append(row)
        selected_times.append(t_before)
        if n_boundaries is not None and len(selected_rows) >= int(n_boundaries):
            break

    if not selected_rows:
        return pd.DataFrame(columns=by_boundary.columns)

    out = pd.DataFrame(selected_rows).sort_values("t_before").reset_index(drop=True)
    return out


def plot_motion_jump_boundaries(
    input_csv,
    output_pdf="motion_jump_boundaries.pdf",
    track_col="track_id",
    time_col="t",
    x_col="x",
    y_col="y",
    n_boundaries=4,
    min_tracks=8,
    min_jump_z=4.0,
    min_abs_jump=None,
    min_frame_separation=30,
    require_dt_equals_one=True,
    print_summary=True,
):
    """
    Plot frame-to-frame global jump magnitude and highlight detected boundaries.

    Useful for visual sanity-checking where overnight imaging breaks likely occur.
    """
    df = pd.read_csv(input_csv)
    required_cols = {track_col, time_col, x_col, y_col}
    missing = required_cols.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    work = (
        df[[track_col, time_col, x_col, y_col]]
        .dropna(subset=[track_col, time_col, x_col, y_col])
        .sort_values([track_col, time_col])
        .reset_index(drop=True)
    )
    g = work.groupby(track_col, sort=False)
    work["_t_next"] = g[time_col].shift(-1)
    work["_x_next"] = g[x_col].shift(-1)
    work["_y_next"] = g[y_col].shift(-1)

    dt = work["_t_next"] - work[time_col]
    step_mask = dt > 0
    if require_dt_equals_one:
        step_mask &= np.isclose(dt.to_numpy(dtype=float), 1.0)

    steps = work.loc[step_mask, [time_col, "_t_next", x_col, y_col, "_x_next", "_y_next"]].copy()
    if steps.empty:
        raise ValueError("No valid consecutive steps available for boundary plotting.")

    steps["dx"] = steps["_x_next"] - steps[x_col]
    steps["dy"] = steps["_y_next"] - steps[y_col]
    boundary_df = (
        steps.groupby([time_col, "_t_next"], sort=True)
        .agg(
            n_tracks=("dx", "size"),
            dx_shift=("dx", "median"),
            dy_shift=("dy", "median"),
        )
        .reset_index()
        .rename(columns={time_col: "t_before", "_t_next": "t_after"})
    )
    boundary_df["jump_magnitude"] = np.hypot(
        boundary_df["dx_shift"].to_numpy(dtype=float),
        boundary_df["dy_shift"].to_numpy(dtype=float),
    )

    detected = detect_global_motion_jump_boundaries(
        df,
        track_col=track_col,
        time_col=time_col,
        x_col=x_col,
        y_col=y_col,
        n_boundaries=n_boundaries,
        min_tracks=min_tracks,
        min_jump_z=min_jump_z,
        min_abs_jump=min_abs_jump,
        min_frame_separation=min_frame_separation,
        require_dt_equals_one=require_dt_equals_one,
    )

    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    t_before_min = _frame_to_min(boundary_df["t_before"].to_numpy(dtype=float))
    jump_mag_um = _px_to_um(boundary_df["jump_magnitude"].to_numpy(dtype=float))

    ax0.plot(
        t_before_min,
        jump_mag_um,
        color="tab:blue",
        lw=1.3,
        label="Global median jump magnitude",
    )
    ax0.set_ylabel("Jump magnitude (µm)")
    ax0.grid(alpha=0.25)
    ax0.legend(loc="upper right", frameon=False)

    ax1.plot(
        t_before_min,
        boundary_df["n_tracks"].to_numpy(dtype=float),
        color="tab:gray",
        lw=1.3,
        label="Tracks contributing",
    )
    ax1.set_ylabel("Tracks")
    ax1.set_xlabel("Time before jump (minutes)")
    ax1.grid(alpha=0.25)

    for _, row in detected.iterrows():
        tb = float(_frame_to_min(float(row["t_before"])))
        ax0.axvline(tb, color="tab:red", lw=1.1, alpha=0.85)
        ax1.axvline(tb, color="tab:red", lw=1.1, alpha=0.85)
        ax0.scatter([tb], [float(_px_to_um(float(row["jump_magnitude"])))], color="tab:red", s=28, zorder=5)

    title = (
        f"Detected motion-jump boundaries: {len(detected)} "
        f"(requested {n_boundaries})"
    )
    ax0.set_title(title)
    fig.tight_layout()
    fig.savefig(output_pdf, dpi=300, bbox_inches="tight")
    plt.close(fig)

    if print_summary:
        print(f"Saved boundary diagnostic plot to: {output_pdf}")
        if detected.empty:
            print("No motion-jump boundaries passed detection thresholds.")
        else:
            print("Detected boundaries (t_before -> t_after):")
            for _, row in detected.iterrows():
                print(
                    f"  {int(row['t_before'])} -> {int(row['t_after'])}, "
                    f"|jump|={float(row['jump_magnitude']):.3f}, "
                    f"tracks={int(row['n_tracks'])}, z={float(row['robust_z']):.2f}"
                )

    return boundary_df, detected


def correct_overnight_translation_jumps(
    df,
    track_col="track_id",
    time_col="t",
    x_col="x",
    y_col="y",
    n_expected_gaps=4,
    boundary_times=None,
    min_tracks_for_jump=8,
    min_jump_z=4.0,
    min_abs_jump=None,
    min_boundary_separation=30,
    require_dt_equals_one=True,
):
    """
    Correct global between-day translation jumps caused by long imaging breaks.

    Strategy:
      1) detect day boundaries from motion-jump signatures in trajectories;
      2) split data into contiguous time segments;
      3) use per-boundary global median jump (dx, dy) as the registration shift;
      4) subtract cumulative shifts from later segments.

    Returns
    -------
    corrected_df : pd.DataFrame
        Copy of input with corrected x/y.
    diagnostics_df : pd.DataFrame
        Per-gap diagnostics with estimated shifts and supporting track counts.
    """
    required_cols = {track_col, time_col, x_col, y_col}
    missing = required_cols.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns for gap correction: {sorted(missing)}")

    corrected = df.copy()
    if boundary_times is None:
        boundaries = detect_global_motion_jump_boundaries(
            corrected,
            track_col=track_col,
            time_col=time_col,
            x_col=x_col,
            y_col=y_col,
            n_boundaries=n_expected_gaps,
            min_tracks=min_tracks_for_jump,
            min_jump_z=min_jump_z,
            min_abs_jump=min_abs_jump,
            min_frame_separation=min_boundary_separation,
            require_dt_equals_one=require_dt_equals_one,
        )
    else:
        requested = np.asarray(boundary_times, dtype=float).ravel()
        requested = np.sort(np.unique(requested[np.isfinite(requested)]))
        work = (
            corrected[[track_col, time_col, x_col, y_col]]
            .dropna(subset=[track_col, time_col, x_col, y_col])
            .copy()
            .sort_values([track_col, time_col])
            .reset_index(drop=True)
        )
        g = work.groupby(track_col, sort=False)
        work["_t_next"] = g[time_col].shift(-1)
        work["_x_next"] = g[x_col].shift(-1)
        work["_y_next"] = g[y_col].shift(-1)

        dt = work["_t_next"] - work[time_col]
        step_mask = dt > 0
        if require_dt_equals_one:
            step_mask &= np.isclose(dt.to_numpy(dtype=float), 1.0)

        steps = work.loc[
            step_mask,
            [time_col, "_t_next", x_col, y_col, "_x_next", "_y_next"],
        ].copy()
        if not steps.empty:
            steps["dx"] = steps["_x_next"] - steps[x_col]
            steps["dy"] = steps["_y_next"] - steps[y_col]
            by_boundary = (
                steps.groupby([time_col, "_t_next"], sort=True)
                .agg(
                    n_tracks=("dx", "size"),
                    dx_shift=("dx", "median"),
                    dy_shift=("dy", "median"),
                )
                .reset_index()
                .rename(columns={time_col: "t_before", "_t_next": "t_after"})
            )
        else:
            by_boundary = pd.DataFrame(
                columns=["t_before", "t_after", "n_tracks", "dx_shift", "dy_shift"]
            )

        requested_df = pd.DataFrame({"t_before": requested})
        boundaries = requested_df.merge(by_boundary, on="t_before", how="left")
        boundaries["t_after"] = boundaries["t_after"].fillna(boundaries["t_before"] + 1.0)
        boundaries["n_tracks"] = boundaries["n_tracks"].fillna(0).astype(int)
        boundaries["dx_shift"] = boundaries["dx_shift"].fillna(0.0)
        boundaries["dy_shift"] = boundaries["dy_shift"].fillna(0.0)

    if not boundaries.empty:
        boundaries = boundaries.copy()
        boundaries["boundary_score"] = np.hypot(
            boundaries["dx_shift"].to_numpy(dtype=float),
            boundaries["dy_shift"].to_numpy(dtype=float),
        )

    if boundaries.empty:
        diagnostics = pd.DataFrame(
            columns=[
                "gap_rank",
                "t_before",
                "t_after",
                "gap_size",
                "n_tracks_used",
                "dx_shift",
                "dy_shift",
                "cumulative_dx",
                "cumulative_dy",
                "boundary_score",
            ]
        )
        return corrected, diagnostics

    times = np.sort(corrected[time_col].dropna().astype(float).unique())
    boundaries = boundaries.sort_values("t_before").reset_index(drop=True)
    boundary_times = set(boundaries["t_before"].to_numpy(dtype=float))
    segment_id = np.zeros(times.size, dtype=int)
    current_seg = 0
    for i in range(1, times.size):
        if times[i - 1] in boundary_times:
            current_seg += 1
        segment_id[i] = current_seg
    time_to_segment = {float(t): int(s) for t, s in zip(times, segment_id)}
    corrected["_segment_id"] = corrected[time_col].astype(float).map(time_to_segment).astype(int)

    corrected["_x_corr"] = corrected[x_col].astype(float)
    corrected["_y_corr"] = corrected[y_col].astype(float)

    diagnostics_rows = []
    cumulative_dx = 0.0
    cumulative_dy = 0.0

    n_segments = int(corrected["_segment_id"].max()) + 1
    for boundary_seg in range(n_segments - 1):
        seg_b = boundary_seg + 1

        boundary_row = boundaries.iloc[boundary_seg]
        dx_shift = float(boundary_row.get("dx_shift", 0.0))
        dy_shift = float(boundary_row.get("dy_shift", 0.0))
        n_used = int(boundary_row.get("n_tracks", 0))

        mask_later = corrected["_segment_id"] >= seg_b
        corrected.loc[mask_later, "_x_corr"] = corrected.loc[mask_later, "_x_corr"] - dx_shift
        corrected.loc[mask_later, "_y_corr"] = corrected.loc[mask_later, "_y_corr"] - dy_shift

        cumulative_dx += dx_shift
        cumulative_dy += dy_shift

        gap_row = boundaries.iloc[boundary_seg] if boundary_seg < len(boundaries) else None
        diagnostics_rows.append(
            {
                "gap_rank": int(boundary_seg + 1),
                "t_before": float(gap_row["t_before"]) if gap_row is not None else np.nan,
                "t_after": float(gap_row["t_after"]) if gap_row is not None else np.nan,
                "gap_size": np.nan,
                "n_tracks_used": n_used,
                "dx_shift": dx_shift,
                "dy_shift": dy_shift,
                "cumulative_dx": float(cumulative_dx),
                "cumulative_dy": float(cumulative_dy),
                "boundary_score": (
                    float(gap_row["boundary_score"])
                    if gap_row is not None and "boundary_score" in gap_row.index
                    else np.nan
                ),
            }
        )

    corrected[x_col] = corrected["_x_corr"]
    corrected[y_col] = corrected["_y_corr"]
    corrected = corrected.drop(columns=["_segment_id", "_x_corr", "_y_corr"])
    diagnostics = pd.DataFrame(diagnostics_rows)
    return corrected, diagnostics


def collect_polar_increments(
    df_polar,
    r_min=220.252994495122,
    track_col="track_id",
    time_col="t",
    r_col="r",
    theta_col="theta",
):
    """
    Consecutive-step increments in polar coordinates for SDE fitting.

    The input time column is a frame index; returned dt values are elapsed minutes.
    Angular increments are wrapped to (-π, π]. Pairs with dt <= 0 or r < r_min
    are skipped (small r makes the θ diffusion coefficient singular).
    """
    dt_list, r_list, dr_list, dtheta_list = [], [], [], []
    for _, cell in df_polar.groupby(track_col, sort=False):
        cell = cell.sort_values(time_col).reset_index(drop=True)
        if len(cell) < 2:
            continue
        t = cell[time_col].to_numpy(dtype=float)
        r = cell[r_col].to_numpy(dtype=float)
        th = cell[theta_col].to_numpy(dtype=float)
        dtp_frames = np.diff(t)
        dtp = _frame_delta_to_min(dtp_frames)
        dr = np.diff(r)
        dth = np.diff(th)
        dth = np.arctan2(np.sin(dth), np.cos(dth))
        r0 = r[:-1]
        ok = (dtp_frames > 0) & (r0 >= r_min)
        if not np.any(ok):
            continue
        dt_list.append(dtp[ok])
        r_list.append(r0[ok])
        dr_list.append(dr[ok])
        dtheta_list.append(dth[ok])
    if not dt_list:
        return (
            np.array([]),
            np.array([]),
            np.array([]),
            np.array([]),
        )
    return (
        np.concatenate(dt_list),
        np.concatenate(r_list),
        np.concatenate(dr_list),
        np.concatenate(dtheta_list),
    )


def neg_loglik_polar_sde(params, dt, r, dr, dtheta):
    """
    -log likelihood for Euler–Maruyama steps of:
        dr = (a + b r) dt + sqrt(2 D_r) dW_r
        dθ = (sqrt(2 D_θ)/r) dW_θ
    with independent W_r, W_θ (Itô). Condition on r at the start of each step.
    """
    a, b, log_Dr, log_Dtheta = params
    D_r = np.exp(log_Dr)
    D_theta = np.exp(log_Dtheta)
    mu_r = (a + b * r) * dt
    var_r = 2.0 * D_r * dt
    var_theta = 2.0 * D_theta * dt / (r * r)
    # Gaussian NLL pieces (up to constant 0.5*log(2π) per term, absorbed in optimize)
    nll_r = 0.5 * (np.log(var_r) + (dr - mu_r) ** 2 / var_r)
    nll_theta = 0.5 * (np.log(var_theta) + dtheta ** 2 / var_theta)
    return float(np.sum(nll_r) + np.sum(nll_theta))


def neg_loglik_polar_sde_quadratic_scaled_radial_drift(params, dt, r, dr, dtheta, r_ref):
    """
    -log likelihood for Euler–Maruyama steps of:
        dr = (a + b*(r/r_ref) + c*(r/r_ref)^2) dt + sqrt(2 D_r) dW_r
        dθ = (sqrt(2 D_θ)/r) dW_θ
    with independent W_r, W_θ (Itô). Condition on r at the start of each step.
    """
    a, b, c, log_Dr, log_Dtheta = params
    D_r = np.exp(log_Dr)
    D_theta = np.exp(log_Dtheta)

    u = r / r_ref
    drift_r = a + b * u + c * (u * u)

    mu_r = drift_r * dt
    var_r = 2.0 * D_r * dt
    var_theta = 2.0 * D_theta * dt / (r * r)

    nll_r = 0.5 * (np.log(var_r) + (dr - mu_r) ** 2 / var_r)
    nll_theta = 0.5 * (np.log(var_theta) + dtheta ** 2 / var_theta)
    return float(np.sum(nll_r) + np.sum(nll_theta))


def fit_polar_sde_linear_radial_drift(
    input_csv="no_mouth_neurons_full.csv",
    x_origin=2228.9666272264203,
    y_origin=2114.1771551266697,
    r_min=220.252994495122,
    print_summary=True,
):
    """
    Fit (a, b, D_r, D_θ) by maximum likelihood to trajectories in polar coordinates.

    Model (Itô SDEs, W_r and W_θ independent standard Brownian motions):
        dr_t = (a + b r_t) dt + sqrt(2 D_r) dW_r(t)
        dθ_t = (sqrt(2 D_θ) / r_t) dW_θ(t)

    Discretization: over a step of length Δt from (r, θ), conditional on r,
        Δr ~ Normal((a + b r) Δt, 2 D_r Δt)
        Δθ ~ Normal(0, 2 D_θ Δt / r²)
    with Δθ wrapped to (-π, π] when read from data.

    Parameters
    ----------
    input_csv : str
        CSV with columns track_id, t, x, y (same as MSD polar pipeline).
    x_origin, y_origin : float
        Polar origin (defaults match convert_to_polar).
    r_min : float
        Drop steps with r < r_min so 1/r noise in θ is finite.
    print_summary : bool
        Print fit summary and diagnostics.

    Returns
    -------
    dict with keys: a, b, D_r, D_theta, n_increments, result (scipy.optimize.OptimizeResult),
    and arrays dt, r, dr, dtheta used for the fit.
    Time-dependent parameters are per minute because frame indices are converted
    using FRAME_TO_MINUTES.
    """
    df = pd.read_csv(input_csv)
    df_polar = convert_dataframe_to_polar(df, x_origin=x_origin, y_origin=y_origin)
    dt, r, dr, dtheta = collect_polar_increments(df_polar, r_min=r_min)
    if len(dt) < 10:
        raise ValueError(
            f"Too few polar increments after filtering (n={len(dt)}); check data or lower r_min."
        )

    # Warm start: drift from least squares dr ≈ a*dt + b*r*dt
    X = np.column_stack([dt, r * dt])
    coef, _, rank, _ = np.linalg.lstsq(X, dr, rcond=None)
    if rank < 2:
        coef = np.array([0.0, 0.0])
    a0, b0 = float(coef[0]), float(coef[1])
    mu0 = X @ coef
    resid_r = dr - mu0
    D_r0 = max(float(np.mean(resid_r**2 / (2.0 * dt))), 1e-12)
    D_theta0 = max(
        float(np.mean(dtheta**2 * r**2 / (2.0 * dt))),
        1e-12,
    )

    x0 = np.array([a0, b0, np.log(D_r0), np.log(D_theta0)])
    result = minimize(
        neg_loglik_polar_sde,
        x0,
        args=(dt, r, dr, dtheta),
        method="L-BFGS-B",
    )
    a_hat, b_hat = float(result.x[0]), float(result.x[1])
    D_r_hat = float(np.exp(result.x[2]))
    D_theta_hat = float(np.exp(result.x[3]))

    if print_summary:
        print("Polar SDE MLE (linear radial drift, zero angular drift)")
        print(f"  n_increments = {len(dt)} (r >= {r_min})")
        print(f"  a     = {a_hat:.6g} px/min")
        print(f"  b     = {b_hat:.6g} 1/min")
        print(f"  D_r   = {D_r_hat:.6g} px^2/min")
        print(f"  D_θ   = {D_theta_hat:.6g} px^2/min")
        print(f"  -log L (optimized) = {result.fun:.6g}")
        print(f"  success = {result.success}  message: {result.message}")

    return {
        "a": a_hat,
        "b": b_hat,
        "D_r": D_r_hat,
        "D_theta": D_theta_hat,
        "n_increments": int(len(dt)),
        "result": result,
        "dt": dt,
        "r": r,
        "dr": dr,
        "dtheta": dtheta,
    }


def fit_polar_sde_quadratic_radial_drift(
    input_csv="no_mouth_neurons_full.csv",
    x_origin=2228.9666272264203,
    y_origin=2114.1771551266697,
    r_min=220.252994495122,
    r_ref=None,
    print_summary=True,
):
    """
    Fit (a, b, c, D_r, D_θ) by maximum likelihood to trajectories in polar coordinates.

    Radial drift family:
        dr_t = (a + b*(r_t/r_ref) + c*(r_t/r_ref)^2) dt + sqrt(2 D_r) dW_r(t)
    Tangential increment model matches `fit_polar_sde_linear_radial_drift`:
        dθ_t = (sqrt(2 D_θ) / r_t) dW_θ(t)

    If r_ref is not provided, it is set to median(r) of the filtered increments.
    Time-dependent parameters are per minute because frame indices are converted
    using FRAME_TO_MINUTES.
    """
    df = pd.read_csv(input_csv)
    df_polar = convert_dataframe_to_polar(df, x_origin=x_origin, y_origin=y_origin)
    dt, r, dr, dtheta = collect_polar_increments(df_polar, r_min=r_min)
    if len(dt) < 10:
        raise ValueError(
            f"Too few polar increments after filtering (n={len(dt)}); check data or lower r_min."
        )

    if r_ref is None:
        r_ref_hat = float(np.median(r))
        if r_ref_hat <= 0:
            r_ref_hat = 1.0
    else:
        r_ref_hat = float(r_ref)
        if r_ref_hat <= 0:
            raise ValueError("r_ref must be positive.")

    u = r / r_ref_hat

    # Warm start from least squares: dr ≈ a*dt + b*u*dt + c*u^2*dt
    X = np.column_stack([dt, u * dt, (u * u) * dt])
    coef, _, rank, _ = np.linalg.lstsq(X, dr, rcond=None)
    if rank < 3:
        coef = np.pad(coef, (0, max(0, 3 - len(coef))), mode="constant", constant_values=0.0)
    a0, b0, c0 = float(coef[0]), float(coef[1]), float(coef[2])
    mu0 = X @ coef
    resid_r = dr - mu0
    D_r0 = max(float(np.mean(resid_r**2 / (2.0 * dt))), 1e-12)
    D_theta0 = max(
        float(np.mean(dtheta**2 * r**2 / (2.0 * dt))),
        1e-12,
    )

    x0 = np.array([a0, b0, c0, np.log(D_r0), np.log(D_theta0)])
    result = minimize(
        neg_loglik_polar_sde_quadratic_scaled_radial_drift,
        x0,
        args=(dt, r, dr, dtheta, r_ref_hat),
        method="L-BFGS-B",
    )

    a_hat, b_hat, c_hat = float(result.x[0]), float(result.x[1]), float(result.x[2])
    D_r_hat = float(np.exp(result.x[3]))
    D_theta_hat = float(np.exp(result.x[4]))

    if print_summary:
        print("Polar SDE MLE (quadratic radial drift, zero angular drift)")
        print(f"  n_increments = {len(dt)} (r >= {r_min})")
        print(f"  r_ref = {r_ref_hat:.6g}")
        print(f"  a     = {a_hat:.6g} px/min")
        print(f"  b     = {b_hat:.6g} px/min")
        print(f"  c     = {c_hat:.6g} px/min")
        print(f"  D_r   = {D_r_hat:.6g} px^2/min")
        print(f"  D_θ   = {D_theta_hat:.6g} px^2/min")
        print(f"  -log L (optimized) = {result.fun:.6g}")
        print(f"  success = {result.success}  message: {result.message}")

    return {
        "drift_model": "quadratic_scaled",
        "r_ref": r_ref_hat,
        "a": a_hat,
        "b": b_hat,
        "c": c_hat,
        "D_r": D_r_hat,
        "D_theta": D_theta_hat,
        "n_increments": int(len(dt)),
        "result": result,
        "dt": dt,
        "r": r,
        "dr": dr,
        "dtheta": dtheta,
    }


def simulate_polar_sde_from_real_births(
    input_csv="no_mouth_neurons_full.csv",
    fit_result=None,
    x_origin=2228.9666272264203,
    y_origin=2114.1771551266697,
    r_floor=1.0,
    seed=0,
    print_summary=True,
):
    """
    Initialize each simulated trajectory at the real birth row for that track.

    Birth time is inferred as the smallest observed `t` for each `track_id`,
    and birth location is taken as the corresponding (x, y).

    Propagation uses the same per-track time grid as the real data:
        dt_i = t[i+1] - t[i]
    with frame differences converted to minutes, so variable time steps are supported.
    """
    if fit_result is None:
        fit_result = fit_polar_sde_linear_radial_drift(
            input_csv=input_csv,
            x_origin=x_origin,
            y_origin=y_origin,
            print_summary=print_summary,
        )

    a = float(fit_result["a"])
    D_r = float(fit_result["D_r"])
    D_theta = float(fit_result["D_theta"])

    if "c" in fit_result:
        b = float(fit_result["b"])
        c = float(fit_result["c"])
        r_ref = float(fit_result.get("r_ref", 1.0))

        def drift_r(r_val: float) -> float:
            u = r_val / r_ref
            return a + b * u + c * (u * u)

    else:
        b = float(fit_result["b"])

        def drift_r(r_val: float) -> float:
            return a + b * r_val

    rng = np.random.default_rng(seed)
    df = pd.read_csv(input_csv, usecols=["track_id", "t", "x", "y"])
    df_polar = convert_dataframe_to_polar(df, x_origin=x_origin, y_origin=y_origin)

    sim_rows = []
    grouped = df_polar.groupby("track_id", sort=False)

    for track_id, cell in grouped:
        cell = cell.sort_values("t").reset_index(drop=True)
        if len(cell) < 2:
            continue

        t_obs = cell["t"].to_numpy(dtype=float)
        r_sim = np.empty_like(t_obs, dtype=float)
        theta_sim = np.empty_like(t_obs, dtype=float)

        r_sim[0] = float(cell.loc[0, "r"])
        theta_sim[0] = float(cell.loc[0, "theta"])

        for k in range(len(t_obs) - 1):
            dt_frames = float(t_obs[k + 1] - t_obs[k])
            if dt_frames <= 0:
                # Degenerate/invalid time step; keep the state unchanged.
                r_sim[k + 1] = r_sim[k]
                theta_sim[k + 1] = theta_sim[k]
                continue
            dt = float(_frame_delta_to_min(dt_frames))

            r_start = float(max(r_sim[k], r_floor))
            sigma_r = np.sqrt(2.0 * D_r * dt)
            sigma_theta = np.sqrt(2.0 * D_theta * dt)

            # Itô Euler–Maruyama steps with independent noise terms.
            r_next = r_start + drift_r(r_start) * dt + sigma_r * rng.standard_normal()
            theta_next = theta_sim[k] + (sigma_theta / r_start) * rng.standard_normal()

            r_sim[k + 1] = float(max(r_next, r_floor))
            theta_sim[k + 1] = float(np.arctan2(np.sin(theta_next), np.cos(theta_next)))

        x_sim = x_origin + r_sim * np.cos(theta_sim)
        y_sim = y_origin + r_sim * np.sin(theta_sim)

        for ti, xi, yi, ri, thetai in zip(t_obs, x_sim, y_sim, r_sim, theta_sim):
            sim_rows.append(
                {
                    "track_id": track_id,
                    "t": float(ti),
                    "x": float(xi),
                    "y": float(yi),
                    "r": float(ri),
                    "theta": float(thetai),
                }
            )

    sim_df = pd.DataFrame(sim_rows)
    if print_summary:
        print(
            f"Simulated {sim_df['track_id'].nunique()} tracks from real births "
            f"(r_floor={r_floor})."
        )
    return sim_df


def plot_simulated_polar_sde_from_real_births(
    real_csv="no_mouth_neurons_full.csv",
    fit_result=None,
    x_origin=2228.9666272264203,
    y_origin=2114.1771551266697,
    r_floor=220.252994495122,
    seed=0,
    out_pdf="simulated_polar_sde_birth_initialized.pdf",
    alpha_real=0.10,
    alpha_sim=0.20,
    lw_real=1.0,
    lw_sim=1.0,
    print_summary=True,
):
    """
    Fit (or use) a polar SDE and simulate each track starting from its real birth (min t).

    This function is optimized for plotting: it avoids building a huge intermediate
    DataFrame of simulated points.
    """
    if fit_result is None:
        fit_result = fit_polar_sde_linear_radial_drift(
            input_csv=real_csv,
            x_origin=x_origin,
            y_origin=y_origin,
            print_summary=print_summary,
        )

    a = float(fit_result["a"])
    D_r = float(fit_result["D_r"])
    D_theta = float(fit_result["D_theta"])

    if "c" in fit_result:
        b = float(fit_result["b"])
        c = float(fit_result["c"])
        r_ref = float(fit_result.get("r_ref", 1.0))

        def drift_r(r_val: float) -> float:
            u = r_val / r_ref
            return a + b * u + c * (u * u)

    else:
        b = float(fit_result["b"])

        def drift_r(r_val: float) -> float:
            return a + b * r_val

    rng = np.random.default_rng(seed)

    df = pd.read_csv(real_csv, usecols=["track_id", "t", "x", "y"])
    df_polar = convert_dataframe_to_polar(df, x_origin=x_origin, y_origin=y_origin)

    grouped = df_polar.groupby("track_id", sort=False)

    from matplotlib.collections import LineCollection

    fig, ax = plt.subplots(figsize=(8, 8))
    n_tracks = 0

    real_segs = []
    sim_segs = []

    for _, cell in grouped:
        cell = cell.sort_values("t").reset_index(drop=True)
        if len(cell) < 2:
            continue
        n_tracks += 1

        # Real segments: shape (nseg, 2, 2) where each segment is [[x0,y0],[x1,y1]].
        coords_real = np.column_stack([
            _px_to_um(cell["x"].to_numpy()),
            _px_to_um(cell["y"].to_numpy()),
        ])
        real_segs.append(np.stack([coords_real[:-1], coords_real[1:]], axis=1))

        t_obs = cell["t"].to_numpy(dtype=float)
        r_sim = np.empty_like(t_obs, dtype=float)
        theta_sim = np.empty_like(t_obs, dtype=float)

        r_sim[0] = float(cell.loc[0, "r"])
        theta_sim[0] = float(cell.loc[0, "theta"])

        # Euler–Maruyama propagation on the real time grid.
        for k in range(len(t_obs) - 1):
            dt_frames = float(t_obs[k + 1] - t_obs[k])
            if dt_frames <= 0:
                r_sim[k + 1] = r_sim[k]
                theta_sim[k + 1] = theta_sim[k]
                continue
            dt = float(_frame_delta_to_min(dt_frames))

            r_start = float(max(r_sim[k], r_floor))
            sigma_r = np.sqrt(2.0 * D_r * dt)
            sigma_theta = np.sqrt(2.0 * D_theta * dt)

            r_next = r_start + drift_r(r_start) * dt + sigma_r * rng.standard_normal()
            theta_next = theta_sim[k] + (sigma_theta / r_start) * rng.standard_normal()

            r_sim[k + 1] = float(max(r_next, r_floor))
            theta_sim[k + 1] = float(np.arctan2(np.sin(theta_next), np.cos(theta_next)))

        x_sim = x_origin + r_sim * np.cos(theta_sim)
        y_sim = y_origin + r_sim * np.sin(theta_sim)
        coords_sim = np.column_stack([_px_to_um(x_sim), _px_to_um(y_sim)])
        sim_segs.append(np.stack([coords_sim[:-1], coords_sim[1:]], axis=1))

    if real_segs:
        real_segs = np.concatenate(real_segs, axis=0)
    else:
        real_segs = np.zeros((0, 2, 2), dtype=float)
    if sim_segs:
        sim_segs = np.concatenate(sim_segs, axis=0)
    else:
        sim_segs = np.zeros((0, 2, 2), dtype=float)

    real_lc = LineCollection(real_segs, colors="0.6", linewidths=lw_real, alpha=alpha_real)
    sim_lc = LineCollection(sim_segs, colors="tab:blue", linewidths=lw_sim, alpha=alpha_sim)
    ax.add_collection(real_lc)
    ax.add_collection(sim_lc)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x (µm)")
    ax.set_ylabel("y (µm)")
    ax.set_title("Polar SDE simulation initialized at real births")
    ax.grid(True, alpha=0.25)
    ax.autoscale_view()
    fig.tight_layout()
    fig.savefig(out_pdf, dpi=300, bbox_inches="tight")
    plt.show()

    if print_summary:
        print(f"Simulated and plotted {n_tracks} tracks (r_floor={r_floor}).")

    return out_pdf


def plot_simulated_and_real_trajectories_two_panels_time_colored(
    real_csv="no_mouth_neurons_full.csv",
    fit_result=None,
    x_origin=2228.9666272264203,
    y_origin=2114.1771551266697,
    r_floor=220.252994495122,
    seed=0,
    out_pdf="simulated_vs_real_births_time_colored.pdf",
    simulated_csv_output="simulated_birth_initialized_trajectories.csv",
    # simulated_msd_csv="msd_polar_simulated_birth_initialized.csv",
    simulated_msd_plot_name="msd_polar_simulated_birth_initialized",
    s=3,
    cmap="viridis",
    print_summary=True,
):
    """
    Two-panel plot: real (left) vs simulated (right), points colored by time t.
    """
    if fit_result is None:
        fit_result = fit_polar_sde_linear_radial_drift(
            input_csv=real_csv,
            x_origin=x_origin,
            y_origin=y_origin,
            print_summary=print_summary,
        )

    a = float(fit_result["a"])
    D_r = float(fit_result["D_r"])
    D_theta = float(fit_result["D_theta"])

    if "c" in fit_result:
        b = float(fit_result["b"])
        c = float(fit_result["c"])
        r_ref = float(fit_result.get("r_ref", 1.0))

        def drift_r(r_val: float) -> float:
            u = r_val / r_ref
            return a + b * u + c * (u * u)

    else:
        b = float(fit_result["b"])

        def drift_r(r_val: float) -> float:
            return a + b * r_val

    rng = np.random.default_rng(seed)

    df = pd.read_csv(real_csv, usecols=["track_id", "t", "x", "y"])
    t_min = float(df["t"].min())
    t_max = float(df["t"].max())
    t_min_min = float(_frame_to_min(t_min))
    t_max_min = float(_frame_to_min(t_max))

    df_polar = convert_dataframe_to_polar(df, x_origin=x_origin, y_origin=y_origin)
    grouped = df_polar.groupby("track_id", sort=False)

    real_xs, real_ys, real_ts = [], [], []
    sim_xs, sim_ys, sim_ts = [], [], []
    sim_records = []

    for _, cell in grouped:
        cell = cell.sort_values("t").reset_index(drop=True)
        if len(cell) < 2:
            continue

        t_obs = cell["t"].to_numpy(dtype=float)
        r_sim = np.empty_like(t_obs, dtype=float)
        theta_sim = np.empty_like(t_obs, dtype=float)

        r_sim[0] = float(cell.loc[0, "r"])
        theta_sim[0] = float(cell.loc[0, "theta"])

        # Propagate on the real time grid for this cell.
        for k in range(len(t_obs) - 1):
            dt_frames = float(t_obs[k + 1] - t_obs[k])
            if dt_frames <= 0:
                r_sim[k + 1] = r_sim[k]
                theta_sim[k + 1] = theta_sim[k]
                continue
            dt = float(_frame_delta_to_min(dt_frames))

            r_start = float(max(r_sim[k], r_floor))
            sigma_r = np.sqrt(2.0 * D_r * dt)
            sigma_theta = np.sqrt(2.0 * D_theta * dt)

            r_next = r_start + drift_r(r_start) * dt + sigma_r * rng.standard_normal()
            theta_next = theta_sim[k] + (sigma_theta / r_start) * rng.standard_normal()

            r_sim[k + 1] = float(max(r_next, r_floor))
            theta_sim[k + 1] = float(np.arctan2(np.sin(theta_next), np.cos(theta_next)))

        x_obs = cell["x"].to_numpy(dtype=float)
        y_obs = cell["y"].to_numpy(dtype=float)
        x_sim = x_origin + r_sim * np.cos(theta_sim)
        y_sim = y_origin + r_sim * np.sin(theta_sim)

        real_xs.append(x_obs)
        real_ys.append(y_obs)
        real_ts.append(t_obs)
        sim_xs.append(x_sim)
        sim_ys.append(y_sim)
        sim_ts.append(t_obs)
        sim_records.append(
            pd.DataFrame(
                {
                    "track_id": cell["track_id"].to_numpy(),
                    "t": t_obs,
                    "x": x_sim,
                    "y": y_sim,
                }
            )
        )

    if not real_xs:
        raise ValueError("No trajectories found to plot (check input data).")

    real_x = _px_to_um(np.concatenate(real_xs))
    real_y = _px_to_um(np.concatenate(real_ys))
    real_t = _frame_to_min(np.concatenate(real_ts))

    sim_x = _px_to_um(np.concatenate(sim_xs))
    sim_y = _px_to_um(np.concatenate(sim_ys))
    sim_t = _frame_to_min(np.concatenate(sim_ts))

    # Use a dedicated third column for the colorbar so it can't overlap the right panel.
    fig = plt.figure(figsize=(14, 6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.05], wspace=0.08)
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1], sharex=ax0, sharey=ax0)
    cax = fig.add_subplot(gs[0, 2])

    sc0 = ax0.scatter(real_x, real_y, c=real_t, s=s, cmap=cmap, vmin=t_min_min, vmax=t_max_min)
    sc1 = ax1.scatter(sim_x, sim_y, c=sim_t, s=s, cmap=cmap, vmin=t_min_min, vmax=t_max_min)

    for ax, title in [(ax0, "Real trajectories"), (ax1, "Simulated trajectories")]:
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("x (µm)")
        ax.set_title(title)
        ax.grid(True, alpha=0.25)
    ax0.set_ylabel("y (µm)")
    ax1.tick_params(axis="y", left=False, labelleft=False)

    cbar = fig.colorbar(sc1, cax=cax, label="time (minutes)")
    cbar.set_ticks(np.linspace(t_min_min, t_max_min, 6))
    cbar.ax.tick_params(labelsize=9)
    fig.savefig(out_pdf, dpi=300, bbox_inches="tight")
    plt.show()

    # Save simulated trajectories and run existing polar MSD pipeline on them.
    sim_df = pd.concat(sim_records, ignore_index=True)
    sim_df.to_csv(simulated_csv_output, index=False)
    msd_sim_df = calculate_msd_polar(
        input_csv=simulated_csv_output,
        output_csv=None,
        x_origin=x_origin,
        y_origin=y_origin,
        print_summary=print_summary,
    )
    plot_msd_polar(msd_sim_df, simulated_msd_plot_name)

    if print_summary:
        n_tracks = int(df["track_id"].nunique())
        print(f"Saved {out_pdf}. Plotted real+sim points for {n_tracks} tracks.")
        print(
            "Saved simulated trajectories and MSD outputs to "
            # f"'{simulated_csv_output}', '{simulated_msd_csv}', "
            f"and '{simulated_msd_plot_name}.pdf'."
        )

    return out_pdf


def calculate_msd_polar(
    input_csv='no_mouth_neurons_full.csv',
    output_csv='msd_polar_results.csv',
    output_track_tamsd_csv=None,
    output_track_distribution_csv=None,
    x_origin=2228.9666272264203,
    y_origin=2114.1771551266697,
    lag_round_decimals=6,   # helps bin time lags if t is float
    min_points=2,
    print_summary=True,
    return_track_outputs=False,
    estimate_diffusion=True,
    diffusion_fit_column='msd_total',
    diffusion_d=2,
    diffusion_tau_min=None,
    diffusion_tau_max=None,
    diffusion_min_samples=2,
    output_diffusion_csv=None,
    apply_overnight_gap_correction=False,
    overnight_n_gaps=4,
    overnight_boundary_times=None,
    overnight_min_tracks_for_jump=8,
    overnight_min_jump_z=4.0,
    overnight_min_abs_jump=None,
    overnight_min_boundary_separation=30,
    overnight_require_dt_equals_one=True,
    output_corrected_csv=None,
    output_gap_diagnostics_csv=None,
):
    """
    Polar MSD with a *correct* tangential (scaled angular) MSD based on
    the integrated arc-length coordinate:

      Step increment:    Δsθ[n] = r_mid[n] * wrap(θ[n+1]-θ[n])
      Tangential coord:  sθ[m] = Σ_{n=0..m-1} Δsθ[n]
      Tangential MSD:    <(sθ(t+τ) - sθ(t))^2>

    Also reports:
      - radial MSD: <(r(t+τ)-r(t))^2>
      - detrended radial MSD: Var(r(t+τ)-r(t)) at each lag τ
      - angular MSD raw: <(θ_unwrapped(t+τ)-θ_unwrapped(t))^2>
      - total "polar" MSD: radial + tangential (component sum)

    In addition to the pooled ensemble output, this function now computes:
      - per-track TAMSD curves: δ_i^2(τ) averaged over time origins within each track i
      - distribution of TAMSD across tracks at each lag τ
      - effective diffusion coefficient via linear fit of the ensemble `msd_total`
        slope: D_est = slope / (2*d), with d controlled by `diffusion_d`
        and time lags converted from frames to minutes

    Backward compatibility:
      - default return remains the ensemble MSD dataframe only
      - set return_track_outputs=True to also return per-track, distribution, and diffusion fit dataframes
      - overnight correction is opt-in via `apply_overnight_gap_correction=True`
      - overnight correction uses trajectory motion-jump boundaries (for frame-indexed `t`)
    """

    if print_summary:
        print("Loading data...")
    df = pd.read_csv(input_csv)

    gap_diagnostics_df = pd.DataFrame()
    if apply_overnight_gap_correction:
        if print_summary:
            print("Applying overnight gap correction...")
        df, gap_diagnostics_df = correct_overnight_translation_jumps(
            df=df,
            track_col="track_id",
            time_col="t",
            x_col="x",
            y_col="y",
            n_expected_gaps=overnight_n_gaps,
            boundary_times=overnight_boundary_times,
            min_tracks_for_jump=overnight_min_tracks_for_jump,
            min_jump_z=overnight_min_jump_z,
            min_abs_jump=overnight_min_abs_jump,
            min_boundary_separation=overnight_min_boundary_separation,
            require_dt_equals_one=overnight_require_dt_equals_one,
        )
        if output_corrected_csv is not None:
            df.to_csv(output_corrected_csv, index=False)
        if output_gap_diagnostics_csv is not None and not gap_diagnostics_df.empty:
            gap_diagnostics_df.to_csv(output_gap_diagnostics_csv, index=False)

    if print_summary:
        print("Converting to polar coordinates...")
    df_polar = convert_dataframe_to_polar(df, x_origin=x_origin, y_origin=y_origin)

    grouped = df_polar.groupby('track_id', sort=False)

    msd_r_by_lag = defaultdict(list)
    dr_by_lag = defaultdict(list)  # to compute detrended radial MSD
    msd_s_by_lag = defaultdict(list)          # tangential/arc-length MSD
    msd_theta_raw_by_lag = defaultdict(list)  # raw angular MSD (unwrapped)
    msd_total_by_lag = defaultdict(list)
    track_tamsd_rows = []

    if print_summary:
        print(f"Processing {len(grouped)} cells...")

    total_pairs = 0
    used_tracks = 0

    for track_id, cell_data in grouped:
        cell_data = cell_data.sort_values('t').reset_index(drop=True)
        if len(cell_data) < min_points:
            continue

        t = cell_data['t'].to_numpy(dtype=float)
        r = cell_data['r'].to_numpy(dtype=float)
        theta = cell_data['theta'].to_numpy(dtype=float)

        # Require strictly increasing times
        if np.any(np.diff(t) <= 0):
            # keep only strictly increasing consecutive points
            ok = np.diff(t) > 0
            idx = np.concatenate(([True], ok))  # keep point i if (t_i - t_{i-1}) > 0
            t = t[idx]
            r = r[idx]
            theta = theta[idx]
            if len(t) < min_points:
                continue

        n = len(t)
        if n < 2:
            continue

        # --- Build wrapped per-step angular increments and consistent unwrapped theta ---
        dtheta_step = np.diff(theta)
        dtheta_step = np.arctan2(np.sin(dtheta_step), np.cos(dtheta_step))  # wrap to (-pi, pi]

        theta_unwrapped = np.empty_like(theta, dtype=float)
        theta_unwrapped[0] = theta[0]
        theta_unwrapped[1:] = theta[0] + np.cumsum(dtheta_step)

        # --- Build tangential arc-length coordinate s_theta by trapezoid rule ---
        r_mid = 0.5 * (r[:-1] + r[1:])
        ds_step = r_mid * dtheta_step                 # Δsθ per frame
        s_theta = np.empty_like(r, dtype=float)
        s_theta[0] = 0.0
        s_theta[1:] = np.cumsum(ds_step)

        used_tracks += 1

        # --- Compute MSDs by integer frame-lag, but group by physical time lag ---
        # This avoids O(n^2) inner loops over i,j and ensures tangential MSD is correct.
        track_r_vals_by_lag = defaultdict(list)
        track_dr_vals_by_lag = defaultdict(list)
        track_s_vals_by_lag = defaultdict(list)
        track_th_raw_vals_by_lag = defaultdict(list)
        track_tot_vals_by_lag = defaultdict(list)

        for lag in range(1, n):
            dt = t[lag:] - t[:-lag]
            if lag_round_decimals is not None:
                dt = np.round(dt, lag_round_decimals)

            dr = r[lag:] - r[:-lag]
            dtheta = theta_unwrapped[lag:] - theta_unwrapped[:-lag]
            ds = s_theta[lag:] - s_theta[:-lag]

            msd_r = dr**2
            msd_s = ds**2
            msd_theta_raw = dtheta**2
            msd_total = msd_r + msd_s

            # accumulate by (rounded) time lag
            for lag_t, dr_val, msd_r_val, msd_s_val, msd_th_raw_val, msd_tot_val in zip(
                dt, dr, msd_r, msd_s, msd_theta_raw, msd_total
            ):
                lag_key = float(lag_t)
                dr_by_lag[lag_key].append(float(dr_val))
                msd_r_by_lag[lag_key].append(float(msd_r_val))
                msd_s_by_lag[lag_key].append(float(msd_s_val))
                msd_theta_raw_by_lag[lag_key].append(float(msd_th_raw_val))
                msd_total_by_lag[lag_key].append(float(msd_tot_val))

                track_dr_vals_by_lag[lag_key].append(float(dr_val))
                track_r_vals_by_lag[lag_key].append(float(msd_r_val))
                track_s_vals_by_lag[lag_key].append(float(msd_s_val))
                track_th_raw_vals_by_lag[lag_key].append(float(msd_th_raw_val))
                track_tot_vals_by_lag[lag_key].append(float(msd_tot_val))

            total_pairs += (n - lag)

        # Build per-track TAMSD rows for this trajectory.
        for lag_key in sorted(track_r_vals_by_lag.keys()):
            r_vals_i = np.asarray(track_r_vals_by_lag[lag_key], dtype=float)
            dr_vals_i = np.asarray(track_dr_vals_by_lag[lag_key], dtype=float)
            s_vals_i = np.asarray(track_s_vals_by_lag[lag_key], dtype=float)
            th_raw_vals_i = np.asarray(track_th_raw_vals_by_lag[lag_key], dtype=float)
            tot_vals_i = np.asarray(track_tot_vals_by_lag[lag_key], dtype=float)

            mean_dr_i = float(np.mean(dr_vals_i))
            tamsd_r_det_i = float(np.mean((dr_vals_i - mean_dr_i) ** 2))

            track_tamsd_rows.append({
                'track_id': track_id,
                'time_lag': float(lag_key),
                'tamsd_r': float(np.mean(r_vals_i)),
                'tamsd_r_det': tamsd_r_det_i,
                'tamsd_theta': float(np.mean(s_vals_i)),
                'tamsd_theta_raw': float(np.mean(th_raw_vals_i)),
                'tamsd_total': float(np.mean(tot_vals_i)),
                'n_time_origins': int(r_vals_i.size),
            })

    if used_tracks == 0:
        raise ValueError("No usable tracks found after filtering.")

    if print_summary:
        print(f"Total pairs calculated: {total_pairs}")
        print("Aggregating MSD by time lag...")

    msd_results = []
    for time_lag in sorted(msd_r_by_lag.keys()):
        r_vals = np.asarray(msd_r_by_lag[time_lag], dtype=float)
        dr_vals = np.asarray(dr_by_lag[time_lag], dtype=float)
        s_vals = np.asarray(msd_s_by_lag[time_lag], dtype=float)
        th_raw_vals = np.asarray(msd_theta_raw_by_lag[time_lag], dtype=float)
        tot_vals = np.asarray(msd_total_by_lag[time_lag], dtype=float)

        # radial MSD mean/std over squared displacements
        mean_msd_r = float(np.mean(r_vals))
        std_msd_r = float(np.std(r_vals))

        # detrended radial MSD = Var(dr) at this lag
        mean_dr = float(np.mean(dr_vals))
        msd_r_det_vals = (dr_vals - mean_dr)**2
        mean_msd_r_det = float(np.mean(msd_r_det_vals))
        std_msd_r_det = float(np.std(msd_r_det_vals))

        # tangential (scaled angular) MSD mean/std over squared arc-length displacements
        mean_msd_s = float(np.mean(s_vals))
        std_msd_s = float(np.std(s_vals))

        # raw angular MSD
        mean_msd_theta_raw = float(np.mean(th_raw_vals))
        std_msd_theta_raw = float(np.std(th_raw_vals))

        # total (component-sum) MSD
        mean_msd_total = float(np.mean(tot_vals))
        std_msd_total = float(np.std(tot_vals))

        msd_results.append({
            'time_lag': float(time_lag),
            'msd_r': mean_msd_r,
            'msd_r_det': mean_msd_r_det,
            'msd_theta': mean_msd_s,              # renamed meaning: MSD of arc-length coordinate
            'msd_theta_raw': mean_msd_theta_raw,
            'msd_total': mean_msd_total,
            'std_r': std_msd_r,
            'std_r_det': std_msd_r_det,
            'std_theta': std_msd_s,
            'std_theta_raw': std_msd_theta_raw,
            'std_total': std_msd_total,
            'n_samples': int(r_vals.size),
        })

    msd_df = pd.DataFrame(msd_results).sort_values('time_lag').reset_index(drop=True)
    if output_csv is not None:
        msd_df.to_csv(output_csv, index=False)

    # --- Per-track TAMSD outputs (time-origin averaged within each track) ---
    track_tamsd_df = pd.DataFrame(track_tamsd_rows).sort_values(
        ['time_lag', 'track_id']
    ).reset_index(drop=True)
    if output_track_tamsd_csv is not None and not track_tamsd_df.empty:
        track_tamsd_df.to_csv(output_track_tamsd_csv, index=False)

    # --- Across-track TAMSD distribution at each lag ---
    dist_rows = []
    if not track_tamsd_df.empty:
        for lag_key, g in track_tamsd_df.groupby('time_lag', sort=True):
            row = {'time_lag': float(lag_key), 'n_tracks': int(g['track_id'].nunique())}
            for col in [
                'tamsd_r',
                'tamsd_r_det',
                'tamsd_theta',
                'tamsd_theta_raw',
                'tamsd_total',
            ]:
                vals = g[col].to_numpy(dtype=float)
                row[f'{col}_mean'] = float(np.mean(vals))
                row[f'{col}_std'] = float(np.std(vals))
                row[f'{col}_median'] = float(np.median(vals))
                row[f'{col}_q25'] = float(np.quantile(vals, 0.25))
                row[f'{col}_q75'] = float(np.quantile(vals, 0.75))
            dist_rows.append(row)

    track_tamsd_distribution_df = (
        pd.DataFrame(dist_rows).sort_values('time_lag').reset_index(drop=True)
        if dist_rows
        else pd.DataFrame(columns=['time_lag', 'n_tracks'])
    )
    if (
        output_track_distribution_csv is not None
        and not track_tamsd_distribution_df.empty
    ):
        track_tamsd_distribution_df.to_csv(output_track_distribution_csv, index=False)

    # --- Effective diffusion coefficient from ensemble MSD slope ---
    diffusion_fit_df = pd.DataFrame()
    if estimate_diffusion:
        if diffusion_fit_column not in msd_df.columns:
            raise ValueError(
                f"diffusion_fit_column='{diffusion_fit_column}' not found in msd_df columns: "
                f"{list(msd_df.columns)}"
            )

        tau = _frame_delta_to_min(msd_df['time_lag'].to_numpy(dtype=float))
        y = msd_df[diffusion_fit_column].to_numpy(dtype=float)
        n_samples = msd_df['n_samples'].to_numpy(dtype=float)

        mask = np.isfinite(tau) & np.isfinite(y) & np.isfinite(n_samples)
        mask &= n_samples >= diffusion_min_samples
        if diffusion_tau_min is not None:
            mask &= tau >= float(diffusion_tau_min)
        if diffusion_tau_max is not None:
            mask &= tau <= float(diffusion_tau_max)

        x_fit = tau[mask]
        y_fit = y[mask]

        if x_fit.size >= 2:
            # Linear regression: MSD(tau) ~= slope * tau + intercept
            slope, intercept = np.polyfit(x_fit, y_fit, 1)

            # Standard error estimates (optional; needs >=3 points).
            se_slope = np.nan
            r2 = np.nan
            stderr_D = np.nan
            if x_fit.size >= 3:
                x_bar = float(np.mean(x_fit))
                sxx = float(np.sum((x_fit - x_bar) ** 2))
                if sxx > 0:
                    y_hat = slope * x_fit + intercept
                    ssr = float(np.sum((y_fit - y_hat) ** 2))
                    mse = ssr / float(x_fit.size - 2)
                    se_slope = float(np.sqrt(mse / sxx))

            # R^2 (works for any n>=2, but better with n>2)
            if x_fit.size >= 2:
                y_bar = float(np.mean(y_fit))
                ss_tot = float(np.sum((y_fit - y_bar) ** 2))
                if ss_tot > 0:
                    y_hat = slope * x_fit + intercept
                    ss_res = float(np.sum((y_fit - y_hat) ** 2))
                    r2 = float(1.0 - ss_res / ss_tot)

            diffusion_d = float(diffusion_d)
            if diffusion_d <= 0:
                raise ValueError("diffusion_d must be > 0")

            D_est = float(slope) / float(2.0 * diffusion_d)
            if np.isfinite(se_slope):
                stderr_D = float(se_slope) / float(2.0 * diffusion_d)

            diffusion_fit_df = pd.DataFrame(
                [{
                    'fit_column': diffusion_fit_column,
                    'diffusion_d': float(diffusion_d),
                    'time_unit': 'minutes',
                    'fit_tau_min': float(np.min(x_fit)),
                    'fit_tau_max': float(np.max(x_fit)),
                    'n_points_fit': int(x_fit.size),
                    'slope': float(slope),
                    'intercept': float(intercept),
                    'r2': float(r2) if np.isfinite(r2) else np.nan,
                    'D_est': float(D_est),
                    'D_est_um2_per_min': float(D_est * PIXEL_TO_MICRONS ** 2),
                    'stderr_slope': float(se_slope) if np.isfinite(se_slope) else np.nan,
                    'stderr_D': float(stderr_D) if np.isfinite(stderr_D) else np.nan,
                    'stderr_D_um2_per_min': (
                        float(stderr_D * PIXEL_TO_MICRONS ** 2)
                        if np.isfinite(stderr_D)
                        else np.nan
                    ),
                }]
            )

            if output_diffusion_csv is not None:
                diffusion_fit_df.to_csv(output_diffusion_csv, index=False)
        else:
            # Not enough points to fit.
            diffusion_fit_df = pd.DataFrame(
                [{
                    'fit_column': diffusion_fit_column,
                    'diffusion_d': float(diffusion_d),
                    'time_unit': 'minutes',
                    'n_points_fit': int(x_fit.size),
                    'D_est': np.nan,
                    'D_est_um2_per_min': np.nan,
                }]
            )
            if output_diffusion_csv is not None:
                diffusion_fit_df.to_csv(output_diffusion_csv, index=False)

    if estimate_diffusion and not diffusion_fit_df.empty:
        # Attach diffusion fit to the returned MSD dataframe without changing its type.
        try:
            msd_df.attrs['diffusion_fit'] = diffusion_fit_df.iloc[0].to_dict()
        except Exception:
            pass

    if print_summary:
        print("\nPolar MSD calculation complete!")
        print(f"Tracks used: {used_tracks} / {len(grouped)}")
        print(f"Number of time lags: {len(msd_df)}")
        print(f"Per-track TAMSD rows: {len(track_tamsd_df)}")
        print(f"Track TAMSD distribution lags: {len(track_tamsd_distribution_df)}")
        if estimate_diffusion and not diffusion_fit_df.empty:
            if 'D_est' in diffusion_fit_df.columns and np.isfinite(diffusion_fit_df.loc[0, 'D_est']):
                D_val = float(diffusion_fit_df.loc[0, 'D_est'])
                print(
                    f"Diffusion fit (from {diffusion_fit_column}): "
                    f"D_est={D_val} px^2/min "
                    f"({D_val * PIXEL_TO_MICRONS ** 2} µm^2/min, d={diffusion_d})"
                )
            else:
                print("Diffusion fit: insufficient points or D_est=NaN")
        print("\nFirst 20 rows:")
        print(msd_df.head(20).to_string(index=False))
        if output_csv is not None:
            print(f"\nSaved to: {output_csv}")
        if output_track_tamsd_csv is not None and not track_tamsd_df.empty:
            print(f"Saved per-track TAMSD to: {output_track_tamsd_csv}")
        if (
            output_track_distribution_csv is not None
            and not track_tamsd_distribution_df.empty
        ):
            print(f"Saved TAMSD distribution to: {output_track_distribution_csv}")
        if output_diffusion_csv is not None and not diffusion_fit_df.empty:
            print(f"Saved diffusion fit to: {output_diffusion_csv}")
        if apply_overnight_gap_correction:
            if gap_diagnostics_df.empty:
                print("Overnight gap correction: no qualifying large gaps detected.")
            else:
                print(
                    f"Overnight gap correction: {len(gap_diagnostics_df)} gap(s) corrected "
                    f"(method=motion_jump)."
                )
                if output_corrected_csv is not None:
                    print(f"Saved corrected trajectories to: {output_corrected_csv}")
                if output_gap_diagnostics_csv is not None:
                    print(f"Saved gap diagnostics to: {output_gap_diagnostics_csv}")

    if return_track_outputs:
        return msd_df, track_tamsd_df, track_tamsd_distribution_df, diffusion_fit_df
    return msd_df


def calculate_msd_polar_by_radius(input_csv='no_mouth_neurons_full.csv', output_csv='msd_polar_birth_radius_results.csv',
                                  x_origin=2228.9666272264203, y_origin=2114.1771551266697,
                                  n_groups=None, group_by='birth', print_summary=True):
    """
    Calculates mean squared displacement (MSD) in polar coordinates from a CSV file
    containing columns: 'track_id', 't', 'x', 'y', grouped by each neuron's birth
    radius (radial position at the first time point), end-of-video radius
    (last time point), or birth time (first time point), binned into n_groups.

    For each group, this function calculates:
    1. Radial MSD: MSD_r = <(r(t+τ) - r(t))²>
    2. Scaled Angular MSD: MSD_θ = <(r_avg * (θ(t+τ) - θ(t)))²> where r_avg is the average radius
    3. Angular MSD: MSD_θ_raw = <(θ(t+τ) - θ(t))²> (no normalization, no r_avg)
    4. Total polar MSD: MSD_total = MSD_r + MSD_θ

    Results are saved to a CSV file by default, with one row per group bin and time_lag.

    Parameters:
        input_csv (str): Input CSV file path.
        output_csv (str): Output CSV file path for MSD results.
        x_origin (float): x-coordinate of the origin point for polar conversion.
        y_origin (float): y-coordinate of the origin point for polar conversion.
        n_groups (int or None): Number of bins. Defaults to 10 for radius groups,
                                5 for birth-time groups.
        group_by (str): 'birth', 'end', or 'birth_time'. Default: 'birth'
        print_summary (bool): Whether to print progress and summary output.

    Returns:
        pd.DataFrame: DataFrame containing MSD results with columns:
            - <group>_radius_bin or birth_time_bin: Bin center for group
            - <group>_radius_min or birth_time_min: Lower edge of the bin
            - <group>_radius_max or birth_time_max: Upper edge of the bin
            - time_lag: Time lag τ
            - msd_r: Radial MSD
            - msd_theta: Scaled angular MSD (normalized, with r_avg)
            - msd_theta_raw: Angular MSD (no normalization, no r_avg)
            - msd_total: Total polar MSD (radial + angular)
            - std_r: Standard deviation of radial MSD
            - std_theta: Standard deviation of scaled angular MSD
            - std_theta_raw: Standard deviation of angular MSD
            - std_total: Standard deviation of total MSD
            - n_samples: Number of samples for each time lag
    """
    # Read the CSV file
    if print_summary:
        print("Loading data...")
    df = pd.read_csv(input_csv)

    # Convert to polar coordinates
    if print_summary:
        print("Converting to polar coordinates...")
    df_polar = convert_dataframe_to_polar(df, x_origin=x_origin, y_origin=y_origin)

    if group_by not in {'birth', 'end', 'birth_time'}:
        raise ValueError("group_by must be 'birth', 'end', or 'birth_time'")
    if n_groups is None:
        n_groups = 5 if group_by == 'birth_time' else 10
    if n_groups < 1:
        raise ValueError("n_groups must be >= 1")

    if group_by == 'birth':
        group_values = (
            df_polar.sort_values('t')
            .groupby('track_id')
            .first()['r']
        )
        prefix = 'birth'
        group_label = 'birth-radius'
    elif group_by == 'end':
        group_values = (
            df_polar.sort_values('t')
            .groupby('track_id')
            .last()['r']
        )
        prefix = 'end'
        group_label = 'end-radius'
    else:
        group_values = (
            df_polar.sort_values('t')
            .groupby('track_id')
            .first()['t']
        )
        prefix = 'birth_time'
        group_label = 'birth-time'

    values = group_values.values
    min_val = float(np.min(values))
    max_val = float(np.max(values))
    if min_val == max_val:
        bin_edges = np.array([min_val - 0.5, max_val + 0.5])
    else:
        bin_edges = np.linspace(min_val, max_val, n_groups + 1)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

    group_bins = pd.cut(
        group_values,
        bins=bin_edges,
        include_lowest=True,
        labels=bin_centers
    )
    track_to_bin = group_bins.to_dict()
    bin_center_to_edges = {
        float(center): (float(left), float(right))
        for center, left, right in zip(bin_centers, bin_edges[:-1], bin_edges[1:])
    }

    # Group by track_id to get trajectories for each cell
    grouped = df_polar.groupby('track_id')

    # Dictionary to store MSD values for each time lag within each group bin
    msd_r_by_group = defaultdict(lambda: defaultdict(list))
    msd_theta_by_group = defaultdict(lambda: defaultdict(list))
    msd_theta_raw_by_group = defaultdict(lambda: defaultdict(list))
    msd_total_by_group = defaultdict(lambda: defaultdict(list))

    # Calculate MSD for each cell
    if print_summary:
        print(f"Processing {len(grouped)} cells...")
    cell_count = 0
    total_pairs = 0

    for track_id, cell_data in grouped:
        cell_count += 1
        if print_summary and cell_count % 50 == 0:
            print(f"  Processed {cell_count} cells, {total_pairs} pairs calculated...")

        # Sort by time
        cell_data = cell_data.sort_values('t').reset_index(drop=True)

        # Get polar coordinates
        r_values = cell_data['r'].values
        theta_values = cell_data['theta'].values
        times = cell_data['t'].values

        n_points = len(r_values)

        if n_points < 2:
            continue

        # Group bin for this neuron based on grouping choice
        group_bin = track_to_bin.get(track_id)
        if pd.isna(group_bin):
            continue
        group_bin = float(group_bin)

        # Calculate MSD for all pairs
        for i in range(n_points - 1):
            j_indices = np.arange(i + 1, n_points)

            # Radial displacement
            dr = r_values[j_indices] - r_values[i]
            msd_r = dr**2

            # Angular displacement (handle wrapping around 2π)
            dtheta = theta_values[j_indices] - theta_values[i]
            # Normalize angles to [-π, π] range
            # dtheta = np.arctan2(np.sin(dtheta), np.cos(dtheta))

            # Angular MSD: use average radius for arc length calculation
            r_avg = (r_values[j_indices] + r_values[i]) / 2
            msd_theta = (r_avg * dtheta)**2

            # Raw angular MSD: no normalization, no r_avg multiplication
            dtheta_raw = theta_values[j_indices] - theta_values[i]
            msd_theta_raw = dtheta_raw**2

            # Total polar MSD (sum of radial and angular components)
            msd_total = msd_r + msd_theta

            time_lags = times[j_indices] - times[i]

            for lag, msd_r_val, msd_theta_val, msd_theta_raw_val, msd_total_val in zip(time_lags, msd_r, msd_theta, msd_theta_raw, msd_total):
                msd_r_by_group[group_bin][lag].append(float(msd_r_val))
                msd_theta_by_group[group_bin][lag].append(float(msd_theta_val))
                msd_theta_raw_by_group[group_bin][lag].append(float(msd_theta_raw_val))
                msd_total_by_group[group_bin][lag].append(float(msd_total_val))

            total_pairs += len(j_indices)

    if print_summary:
        print(f"\nTotal pairs calculated: {total_pairs}")
        print(f"Calculating mean MSD for each {group_label} bin and time lag...")

    # Calculate mean MSD for each group bin and time lag
    msd_results = []
    for group_bin in sorted(msd_r_by_group.keys()):
        for time_lag in sorted(msd_r_by_group[group_bin].keys()):
            # Radial MSD
            r_values = msd_r_by_group[group_bin][time_lag]
            mean_msd_r = np.mean(r_values)
            std_msd_r = np.std(r_values)

            # Angular MSD
            theta_values = msd_theta_by_group[group_bin][time_lag]
            mean_msd_theta = np.mean(theta_values)
            std_msd_theta = np.std(theta_values)

            # Raw angular MSD
            theta_raw_values = msd_theta_raw_by_group[group_bin][time_lag]
            mean_msd_theta_raw = np.mean(theta_raw_values)
            std_msd_theta_raw = np.std(theta_raw_values)

            # Total MSD
            total_values = msd_total_by_group[group_bin][time_lag]
            mean_msd_total = np.mean(total_values)
            std_msd_total = np.std(total_values)

            n_samples = len(r_values)
            bin_min, bin_max = bin_center_to_edges[group_bin]

            if prefix == 'birth_time':
                msd_results.append({
                    'birth_time_bin': float(group_bin),
                    'birth_time_min': float(bin_min),
                    'birth_time_max': float(bin_max),
                    'time_lag': float(time_lag),
                    'msd_r': float(mean_msd_r),
                    'msd_theta': float(mean_msd_theta),
                    'msd_theta_raw': float(mean_msd_theta_raw),
                    'msd_total': float(mean_msd_total),
                    'std_r': float(std_msd_r),
                    'std_theta': float(std_msd_theta),
                    'std_theta_raw': float(std_msd_theta_raw),
                    'std_total': float(std_msd_total),
                    'n_samples': int(n_samples)
                })
            else:
                msd_results.append({
                    f'{prefix}_radius_bin': float(group_bin),
                    f'{prefix}_radius_min': float(bin_min),
                    f'{prefix}_radius_max': float(bin_max),
                    'time_lag': float(time_lag),
                    'msd_r': float(mean_msd_r),
                    'msd_theta': float(mean_msd_theta),
                    'msd_theta_raw': float(mean_msd_theta_raw),
                    'msd_total': float(mean_msd_total),
                    'std_r': float(std_msd_r),
                    'std_theta': float(std_msd_theta),
                    'std_theta_raw': float(std_msd_theta_raw),
                    'std_total': float(std_msd_total),
                    'n_samples': int(n_samples)
                })

    # Create DataFrame with results
    msd_df = pd.DataFrame(msd_results)

    # Save to CSV
    msd_df.to_csv(output_csv, index=False)

    # Print summary
    if print_summary:
        print(f"\nPolar MSD calculation (binned by {group_label}) complete!")
        print(f"Number of cells: {len(grouped)}")
        print(f"Number of {group_label} bins: {len(msd_r_by_group)}")
        print(f"Number of rows: {len(msd_df)}")
        print(f"\nFirst 20 rows:")
        print(msd_df.head(20).to_string(index=False))
        print(f"\nResults saved to '{output_csv}'")
    return msd_df


def plot_msd_polar(df, plot_name, n_fit=40):
    """
    Plot radial, detrended radial, scaled angular (tangential), and raw angular MSD in a 2×2 grid
    with log-log scales and linear fits.

    Parameters:
        df (pd.DataFrame): DataFrame with columns 'time_lag', 'msd_r', 'msd_theta',
            'msd_theta_raw', 'std_r', 'std_theta', 'std_theta_raw', and ideally
            'msd_r_det', 'std_r_det' (from calculate_msd_polar).
        plot_name (str): Name for saving the plot (without extension)
        n_fit (int): Number of points to use for linear fit. Default: 20
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    ax_r, ax_rd = axes[0, 0], axes[0, 1]
    ax_th, ax_th_raw = axes[1, 0], axes[1, 1]

    def _loglog_fit(ax, x, y, y_std, label, ylabel, title, color, fit_label_prefix):
        ax.plot(x, y, 'o-', linewidth=2, markersize=4, label=label, color=color)
        ax.errorbar(x, y, yerr=y_std, fmt='none', alpha=0.3, capsize=2,
                    color=color, label='±1 std')
        x_fit = x[:n_fit]
        y_fit = y[:n_fit]
        mask = (x_fit > 0) & (y_fit > 0)
        if np.sum(mask) > 1:
            slope, intercept, _, _, _ = linregress(np.log10(x_fit[mask]), np.log10(y_fit[mask]))
            fit_x = x[x > 0]
            fit_y = 10 ** (slope * np.log10(fit_x) + intercept)
            ax.plot(fit_x, fit_y, '--', color='green',
                    label=f'Fit (slope={slope:.2f})')
            print(f"{fit_label_prefix} log-log fit slope (first {n_fit} lags): {slope:.2f}")
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlabel('Time lag τ (minutes) [log scale]', fontsize=12)
        ax.set_ylabel(ylabel, fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)

    tl = _frame_to_min(df['time_lag'])
    area_scale = PIXEL_TO_MICRONS ** 2

    # Row 1: radial and detrended radial
    _loglog_fit(ax_r, tl, df['msd_r'] * area_scale, df['std_r'] * area_scale, 'Radial MSD',
                'Radial MSD [µm², log scale]', 'Radial MSD', 'blue', 'Radial MSD')

    if 'msd_r_det' in df.columns and 'std_r_det' in df.columns:
        _loglog_fit(ax_rd, tl, df['msd_r_det'] * area_scale, df['std_r_det'] * area_scale,
                    'Detrended radial MSD', 'Detrended radial MSD [µm², log scale]',
                    'Detrended radial MSD (Var Δr)', 'teal', 'Detrended radial MSD')
    else:
        ax_rd.text(0.5, 0.5, 'msd_r_det / std_r_det not in DataFrame',
                   ha='center', va='center', transform=ax_rd.transAxes, fontsize=12)
        ax_rd.set_axis_off()

    # Row 2: scaled and raw angular
    _loglog_fit(ax_th, tl, df['msd_theta'] * area_scale, df['std_theta'] * area_scale, 'Tangential MSD',
                'Tangential MSD [µm², log scale]',
                'Tangential MSD (raw angle × r_avg)', 'red', 'Tangential MSD')
    _loglog_fit(ax_th_raw, tl, df['msd_theta_raw'], df['std_theta_raw'], 'Angular MSD',
                'Angular MSD [rad², log scale]', 'Angular MSD', 'purple', 'Angular MSD')

    plt.tight_layout()

    # Save the plot
    plt.savefig(f'{plot_name}.pdf', dpi=300, bbox_inches='tight')
    
    # Show the plot
    plt.show()


def _wrap_to_pi(dtheta):
    """Wrap angle differences to (-pi, pi]."""
    return np.arctan2(np.sin(dtheta), np.cos(dtheta))

def tangential_coordinate_per_track(cell_df, t_col='t', r_col='r', theta_col='theta',
                                    min_r=0.0, detrend='mean_increment'):
    """
    Build per-track tangential coordinate s_theta(t) from per-step arc-length increments:
        ds[n] = r_mid[n] * wrap(theta[n+1]-theta[n])
        s[0]=0, s[k]=sum_{n<k} ds[n]
    detrend:
      - 'none': no detrend
      - 'mean_increment': subtract mean(ds) before cum-sum (removes constant tangential drift)
      - 'linear_s': fit/remove linear trend from s vs index after cum-sum
    Returns:
      t (len M), s (len M), dt_median
    """
    cell = cell_df.sort_values(t_col).reset_index(drop=True)
    t = cell[t_col].to_numpy(float)
    r = cell[r_col].to_numpy(float)
    th = cell[theta_col].to_numpy(float)

    if len(t) < 2:
        return None

    dt = np.diff(t)
    ok = dt > 0
    if not np.any(ok):
        return None

    # keep only strictly increasing consecutive points
    # (filter by keeping points i where the previous dt was >0)
    keep = np.concatenate(([True], ok))
    t = t[keep]
    r = r[keep]
    th = th[keep]

    if len(t) < 2:
        return None

    # consecutive increments
    dth = _wrap_to_pi(np.diff(th))
    r0, r1 = r[:-1], r[1:]
    r_mid = 0.5 * (r0 + r1)

    # optional radius filter on the *start* of the increment
    ok2 = np.isfinite(dth) & np.isfinite(r_mid) & (r0 >= min_r)
    if np.sum(ok2) < 2:
        return None

    # We need to keep a consistent time series; simplest is to mask increments and rebuild s on the masked steps.
    # This means s has length = (#valid increments + 1)
    t_steps = t[:-1][ok2]
    t_out = np.concatenate(([t_steps[0]], t_steps + np.median(np.diff(t_steps)) if len(t_steps) > 1 else [t_steps[0]+1.0]))

    ds = r_mid[ok2] * dth[ok2]
    if detrend == 'mean_increment':
        ds = ds - np.mean(ds)
    s = np.zeros(ds.size + 1, dtype=float)
    s[1:] = np.cumsum(ds)

    if detrend == 'linear_s' and len(s) >= 3:
        idx = np.arange(len(s), dtype=float)
        slope, intercept = np.polyfit(idx, s, 1)
        s = s - (slope * idx + intercept)

    dt_median = np.median(np.diff(t)) if len(t) >= 3 else np.nan
    return t_out, s, dt_median


def tamsd_1d(signal, max_lag=None):
    """
    Time-averaged MSD for a 1D discrete signal x[0..N-1]:
      TAMSD(lag) = mean_{i=0..N-lag-1} (x[i+lag]-x[i])^2
    Returns: lags (1..L), tamsd (len L), n_pairs (len L)
    """
    x = np.asarray(signal, dtype=float)
    N = x.size
    if N < 3:
        return None
    L = (N - 1) if max_lag is None else min(max_lag, N - 1)
    lags = np.arange(1, L + 1, dtype=int)
    out = np.empty(L, dtype=float)
    n_pairs = np.empty(L, dtype=int)
    for k in lags:
        dx = x[k:] - x[:-k]
        out[k - 1] = np.mean(dx * dx)
        n_pairs[k - 1] = dx.size
    return lags, out, n_pairs


def fit_loglog_slope(lags, y, lag_min=5, lag_max=40, method='theilsen'):
    """
    Fit log(y) = c + alpha * log(lag) over lag range.
    method: 'theilsen' (robust) or 'ols'
    Returns: alpha, intercept_c, n_fit
    """
    lags = np.asarray(lags)
    y = np.asarray(y)
    m = (lags >= lag_min) & (lags <= lag_max) & np.isfinite(y) & (y > 0)
    if np.sum(m) < 5:
        return np.nan, np.nan, int(np.sum(m))

    X = np.log(lags[m].astype(float))
    Y = np.log(y[m].astype(float))

    if method == 'theilsen':
        slope, intercept, _, _ = theilslopes(Y, X)
    else:
        slope, intercept, _, _, _ = linregress(X, Y)

    return float(slope), float(intercept), int(np.sum(m))


def per_track_tangential_tamsd_slopes(
    input_csv='no_mouth_neurons_full.csv',
    track_col='track_id',
    t_col='t',
    x_col='x', y_col='y',
    r_col='r', theta_col='theta',
    x_origin=2228.9666272264203,
    y_origin=2114.1771551266697,
    min_r=0.0,
    detrend='mean_increment',
    max_lag=80,
    lag_min_fit=5,
    lag_max_fit=40,
    fit_method='theilsen',
    min_points=30,
    return_tamsd_curves=False
):
    """
    Computes per-track tangential coordinate s_theta, per-track TAMSD, and per-track log-log slope.
    Returns:
      slopes_df (one row per track)
      optionally curves_df (long table of per-track TAMSD vs lag)
    """
    df = pd.read_csv(input_csv)

    has_polar = (r_col in df.columns) and (theta_col in df.columns)
    if not has_polar:
        if not ({x_col, y_col} <= set(df.columns)):
            raise ValueError("Need either (r,theta) or (x,y) columns.")
        df = convert_dataframe_to_polar(df, x_col=x_col, y_col=y_col,
                                        x_origin=x_origin, y_origin=y_origin, inplace=False)
        r_col, theta_col = 'r', 'theta'

    slopes_rows = []
    curves_rows = []

    for tid, cell in df.groupby(track_col, sort=False):
        if len(cell) < min_points:
            continue

        out = tangential_coordinate_per_track(
            cell, t_col=t_col, r_col=r_col, theta_col=theta_col,
            min_r=min_r, detrend=detrend
        )
        if out is None:
            continue
        t_track, s_theta, dt_med = out

        tamsd_out = tamsd_1d(s_theta, max_lag=max_lag)
        if tamsd_out is None:
            continue
        lags, tamsd_vals, n_pairs = tamsd_out

        alpha, intercept, n_fit = fit_loglog_slope(
            lags, tamsd_vals, lag_min=lag_min_fit, lag_max=lag_max_fit, method=fit_method
        )

        slopes_rows.append({
            'track_id': tid,
            'n_points_s': int(len(s_theta)),
            'duration_frames': int(len(s_theta) - 1),
            'dt_median': float(dt_med) if np.isfinite(dt_med) else np.nan,
            'alpha_tamsd_tangential': float(alpha),
            'log_intercept': float(intercept),
            'n_fit_points': int(n_fit),
            'tamsd_lag_min_fit': int(lag_min_fit),
            'tamsd_lag_max_fit': int(lag_max_fit),
        })

        if return_tamsd_curves:
            for k, v, npair in zip(lags, tamsd_vals, n_pairs):
                curves_rows.append({
                    'track_id': tid,
                    'lag': int(k),
                    'tamsd_tangential': float(v),
                    'n_pairs': int(npair),
                })

    slopes_df = pd.DataFrame(slopes_rows)
    if not return_tamsd_curves:
        return slopes_df

    curves_df = pd.DataFrame(curves_rows)
    return slopes_df, curves_df


def eb_parameter(slopes_or_curves_df, lag=10, curves=True):
    """
    Ergodicity breaking parameter at a fixed lag:
      EB = (E[X^2] - (E[X])^2) / (E[X])^2
    If curves=True expects a long table with columns ['track_id','lag','tamsd_tangential'].
    """
    if curves:
        sub = slopes_or_curves_df[slopes_or_curves_df['lag'] == lag].copy()
        x = sub['tamsd_tangential'].to_numpy(float)
    else:
        raise ValueError("Provide curves_df for EB (curves=True).")

    x = x[np.isfinite(x) & (x > 0)]
    if x.size < 5:
        return np.nan
    m1 = np.mean(x)
    m2 = np.mean(x * x)
    return float((m2 - m1 * m1) / (m1 * m1))


def fit_scaled_angular_msd_with_noise(
    msd_df,
    time_col='time_lag',
    msd_col='msd_theta',
    std_col='std_theta',
    exclude_first_n_lags=5,
    use_std_weights=True,
    min_points=6,
    print_summary=True,
):
    """
    Fit scaled tangential MSD with localization-noise offset:

        MSD(τ) = 2 * sigma_loc^2 + A * τ^alpha

    Uses the existing MSD DataFrame produced by `calculate_msd_polar(...)`
    (typically `msd_polar_df`), then refits after excluding the smallest few
    lag points to estimate alpha robustly against short-lag bias.

    Parameters:
        msd_df (pd.DataFrame): DataFrame containing at least `time_col` and `msd_col`.
        time_col (str): Lag-time column name (default: 'time_lag').
        msd_col (str): Scaled angular MSD column (default: 'msd_theta').
        std_col (str): Per-lag spread column for weighting (default: 'std_theta').
        exclude_first_n_lags (int): Number of smallest positive-lag rows to remove
            in the refit stage (e.g., 5 excludes lags 1..5 by row order).
        use_std_weights (bool): If True and std_col exists, use 1/std^2 weighting.
        min_points (int): Minimum number of points required for any fit.
        print_summary (bool): Print fitted parameters for both stages.

    Returns:
        dict with:
            - model: formula string
            - full_fit: dict(sigma_loc, A, alpha, offset, n_points, success, objective)
            - refit_excluding_initial: same fields, after excluding early lags
            - exclude_first_n_lags: int
            - fit_table: pd.DataFrame copy of fitted points and model predictions
              with columns [time_col, msd_col, std_col?, pred_full, pred_refit]
    """
    if not isinstance(msd_df, pd.DataFrame):
        raise TypeError("msd_df must be a pandas DataFrame.")
    for col in (time_col, msd_col):
        if col not in msd_df.columns:
            raise ValueError(f"msd_df missing required column: '{col}'")
    if exclude_first_n_lags < 0:
        raise ValueError("exclude_first_n_lags must be >= 0")

    df = msd_df.copy()
    df = df[[c for c in [time_col, msd_col, std_col] if c in df.columns]]
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=[time_col, msd_col])
    df = df.sort_values(time_col).reset_index(drop=True)
    df = df[(df[time_col] > 0) & (df[msd_col] > 0)].reset_index(drop=True)
    if len(df) < min_points:
        raise ValueError(
            f"Not enough positive-lag points for fitting: {len(df)} < {min_points}."
        )

    tau_all = df[time_col].to_numpy(dtype=float)
    y_all = df[msd_col].to_numpy(dtype=float)
    if use_std_weights and (std_col in df.columns):
        s_all = df[std_col].to_numpy(dtype=float)
        s_all = np.where(np.isfinite(s_all) & (s_all > 0), s_all, np.nan)
    else:
        s_all = np.full_like(y_all, np.nan, dtype=float)

    def _model(tau, log_sigma2, log_A, alpha):
        sigma2 = np.exp(log_sigma2)
        A = np.exp(log_A)
        return 2.0 * sigma2 + A * (tau ** alpha)

    def _fit_one(tau, y, s):
        # initial guesses from a log-log slope plus small offset
        alpha0 = 1.0
        if len(tau) >= 3:
            mask = (tau > 0) & (y > 0)
            if np.sum(mask) >= 2:
                alpha0, _ = np.polyfit(np.log(tau[mask]), np.log(y[mask]), 1)
                alpha0 = float(np.clip(alpha0, -1.0, 3.0))
        sigma20 = max(float(np.min(y)) / 4.0, 1e-12)
        A0 = max(float(np.median(y / np.maximum(tau, 1e-12) ** max(alpha0, 1e-6))), 1e-12)
        x0 = np.array([np.log(sigma20), np.log(A0), alpha0], dtype=float)

        if np.any(np.isfinite(s)):
            w = np.where(np.isfinite(s) & (s > 0), 1.0 / (s ** 2), 0.0)
        else:
            w = np.ones_like(y, dtype=float)
        w = np.where(np.isfinite(w) & (w > 0), w, 0.0)
        if np.sum(w) <= 0:
            w = np.ones_like(y, dtype=float)

        def _obj(p):
            pred = _model(tau, p[0], p[1], p[2])
            res = y - pred
            return float(np.sum(w * (res ** 2)))

        # Keep alpha in a broad but finite range to stabilize fit.
        bounds = [(-50.0, 50.0), (-50.0, 50.0), (-2.0, 4.0)]
        res = minimize(_obj, x0=x0, method='L-BFGS-B', bounds=bounds)

        log_sigma2_hat, log_A_hat, alpha_hat = res.x
        sigma2_hat = float(np.exp(log_sigma2_hat))
        A_hat = float(np.exp(log_A_hat))
        return {
            'sigma_loc': float(np.sqrt(sigma2_hat)),
            'A': A_hat,
            'alpha': float(alpha_hat),
            'offset': float(2.0 * sigma2_hat),
            'n_points': int(len(tau)),
            'success': bool(res.success),
            'objective': float(res.fun),
            'params_raw': np.array([log_sigma2_hat, log_A_hat, alpha_hat], dtype=float),
        }

    full_fit = _fit_one(tau_all, y_all, s_all)

    start_idx = int(exclude_first_n_lags)
    if (len(df) - start_idx) < min_points:
        raise ValueError(
            f"Refit has too few points after excluding first {exclude_first_n_lags} lags: "
            f"{len(df) - start_idx} < {min_points}."
        )
    tau_ref = tau_all[start_idx:]
    y_ref = y_all[start_idx:]
    s_ref = s_all[start_idx:]
    refit = _fit_one(tau_ref, y_ref, s_ref)

    pred_full = _model(
        tau_all, full_fit['params_raw'][0], full_fit['params_raw'][1], full_fit['params_raw'][2]
    )
    pred_ref = _model(
        tau_all, refit['params_raw'][0], refit['params_raw'][1], refit['params_raw'][2]
    )

    fit_table = df.copy()
    fit_table['pred_full'] = pred_full
    fit_table['pred_refit'] = pred_ref

    # Remove internal raw parameter vectors from public output.
    full_fit.pop('params_raw')
    refit.pop('params_raw')

    result = {
        'model': 'MSD(tau) = 2*sigma_loc^2 + A*tau^alpha',
        'full_fit': full_fit,
        'refit_excluding_initial': refit,
        'exclude_first_n_lags': int(exclude_first_n_lags),
        'fit_table': fit_table,
    }

    if print_summary:
        print("Scaled angular MSD fit with localization-noise offset")
        print("  Model: MSD(τ) = 2σ_loc² + A τ^α")
        print(
            f"  Full fit:   sigma_loc={full_fit['sigma_loc']:.6g}, "
            f"A={full_fit['A']:.6g}, alpha={full_fit['alpha']:.6g}, "
            f"offset={full_fit['offset']:.6g}, n={full_fit['n_points']}"
        )
        print(
            f"  Refit (drop first {exclude_first_n_lags} lags): "
            f"sigma_loc={refit['sigma_loc']:.6g}, A={refit['A']:.6g}, "
            f"alpha={refit['alpha']:.6g}, offset={refit['offset']:.6g}, "
            f"n={refit['n_points']}"
        )

    return result


def angular_autocorrelation(
    input_csv='no_mouth_neurons_full.csv',
    track_col='track_id',
    time_col='t',
    x_col='x',
    y_col='y',
    r_col='r',
    theta_col='theta',
    x_origin=2228.9666272264203,
    y_origin=2114.1771551266697,
    min_r=0.0,
    detrend='mean',
    max_lag=None,
    min_increments=3,
    weighting='n_pairs',
    output_csv=None,
    return_per_track=False,
    print_summary=True,
):
    """
    Angular autocorrelation from per-track arc-length increments.

    For each track i and increment index n:
        Δs_{θ,i,n} = r_{i,n} * Δθ_{i,n}
    where Δθ is wrapped to (-π, π].

    Per-track preprocessing:
      1) Build Δs_θ sequence on valid consecutive pairs (dt > 0, r >= min_r).
      2) Remove per-track mean (detrend='mean') OR per-track linear trend
         (detrend='linear'). Use detrend='none' to skip.
      3) Compute normalized ACF per track: ACF_i[k] = cov_k / cov_0.

    Aggregate across tracks at each lag k using selected weighting:
      - 'equal': weight = 1 per contributing track
      - 'n_increments': weight = N_i (track increment count)
      - 'n_pairs': weight = N_i - k   (default)

    Parameters:
        input_csv (str): CSV containing track and position (or polar) columns.
        track_col, time_col (str): Track and time column names.
        x_col, y_col (str): Cartesian columns used if r/theta absent.
        r_col, theta_col (str): Polar columns if already present.
        x_origin, y_origin (float): Origin used when converting x,y -> r,theta.
        min_r (float): Keep increments with start radius r_n >= min_r.
        detrend (str): One of {'mean', 'linear', 'none'}.
        max_lag (int or None): Maximum lag index k. None uses max possible per track.
        min_increments (int): Minimum valid Δs_θ samples required per track.
        weighting (str): One of {'equal', 'n_increments', 'n_pairs'}.
        output_csv (str or None): If set, save averaged ACF table.
        return_per_track (bool): If True, also return per-track ACF records.
        print_summary (bool): Print usage summary and first rows.

    Returns:
        pd.DataFrame if return_per_track=False, otherwise (avg_df, per_track_df).
        avg_df columns:
          lag, acf_angular, n_tracks, weight_sum
    """
    valid_detrend = {'mean', 'linear', 'none'}
    if detrend not in valid_detrend:
        raise ValueError(f"detrend must be one of {sorted(valid_detrend)}")
    valid_weighting = {'equal', 'n_increments', 'n_pairs'}
    if weighting not in valid_weighting:
        raise ValueError(f"weighting must be one of {sorted(valid_weighting)}")
    if max_lag is not None and max_lag < 0:
        raise ValueError("max_lag must be >= 0 or None")

    if print_summary:
        print("Loading data for angular autocorrelation...")
    df = pd.read_csv(input_csv)
    required_base = {track_col, time_col}
    if not required_base.issubset(df.columns):
        missing = sorted(required_base - set(df.columns))
        raise ValueError(f"input_csv missing required columns: {missing}")

    has_polar = (r_col in df.columns) and (theta_col in df.columns)
    has_xy = (x_col in df.columns) and (y_col in df.columns)
    if not has_polar:
        if not has_xy:
            raise ValueError(
                f"Need either ({r_col}, {theta_col}) or ({x_col}, {y_col}) columns.")
        df = convert_dataframe_to_polar(
            df,
            x_col=x_col,
            y_col=y_col,
            x_origin=x_origin,
            y_origin=y_origin,
            inplace=False,
        )
        r_col = 'r'
        theta_col = 'theta'

    def _normalize_track_signal(sig, detrend_mode):
        sig = np.asarray(sig, dtype=float)
        if detrend_mode == 'none':
            return sig.copy()
        if detrend_mode == 'mean':
            return sig - np.mean(sig)
        # detrend_mode == 'linear'
        idx = np.arange(sig.size, dtype=float)
        if sig.size < 2:
            return sig - np.mean(sig)
        slope, intercept = np.polyfit(idx, sig, 1)
        return sig - (slope * idx + intercept)

    def _acf_unit_norm(sig):
        ac = np.correlate(sig, sig, mode='full')[sig.size - 1:]
        if np.isclose(ac[0], 0.0):
            return None
        return ac / ac[0]

    weighted_sum = defaultdict(float)
    weight_sum = defaultdict(float)
    n_tracks_by_lag = defaultdict(int)
    per_track_rows = []

    n_tracks_total = 0
    n_tracks_used = 0

    for track_id, cell in df.groupby(track_col, sort=False):
        n_tracks_total += 1
        cell = cell.sort_values(time_col).reset_index(drop=True)
        if len(cell) < 2:
            continue

        t = cell[time_col].to_numpy(dtype=float)
        r = cell[r_col].to_numpy(dtype=float)
        theta = cell[theta_col].to_numpy(dtype=float)

        dt = np.diff(t)
        dtheta = np.diff(theta)
        dtheta = np.arctan2(np.sin(dtheta), np.cos(dtheta))
        r0 = r[:-1]

        ok = (dt > 0) & (r0 >= min_r)
        ok &= np.isfinite(r0) & np.isfinite(dtheta)
        if not np.any(ok):
            continue

        ds_theta = r0[ok] * dtheta[ok]
        ds_theta = ds_theta[np.isfinite(ds_theta)]
        n_inc = ds_theta.size
        if n_inc < min_increments:
            continue

        x = _normalize_track_signal(ds_theta, detrend_mode=detrend)
        acf_i = _acf_unit_norm(x)
        if acf_i is None:
            continue

        n_tracks_used += 1
        local_max_lag = n_inc - 1 if max_lag is None else min(max_lag, n_inc - 1)
        for k in range(local_max_lag + 1):
            if weighting == 'equal':
                w = 1.0
            elif weighting == 'n_increments':
                w = float(n_inc)
            else:  # weighting == 'n_pairs'
                w = float(n_inc - k)
            if w <= 0:
                continue
            weighted_sum[k] += w * float(acf_i[k])
            weight_sum[k] += w
            n_tracks_by_lag[k] += 1
            if return_per_track:
                per_track_rows.append({
                    'track_id': track_id,
                    'n_increments': int(n_inc),
                    'lag': int(k),
                    'acf_angular': float(acf_i[k]),
                })

    if n_tracks_used == 0:
        raise ValueError(
            "No tracks produced valid angular increment sequences; check min_r/min_increments/data.")

    lags = sorted(weight_sum.keys())
    rows = []
    for k in lags:
        if weight_sum[k] <= 0:
            continue
        rows.append({
            'lag': int(k),
            'acf_angular': float(weighted_sum[k] / weight_sum[k]),
            'n_tracks': int(n_tracks_by_lag[k]),
            'weight_sum': float(weight_sum[k]),
        })

    avg_df = pd.DataFrame(rows).sort_values('lag').reset_index(drop=True)
    if avg_df.empty:
        raise ValueError("No lag entries after aggregation; check max_lag/min_increments.")

    if output_csv is not None:
        avg_df.to_csv(output_csv, index=False)
        if print_summary:
            print(f"Averaged angular ACF saved to '{output_csv}'")

    if print_summary:
        print(
            f"Tracks total/used: {n_tracks_total}/{n_tracks_used} | "
            f"detrend={detrend}, weighting={weighting}, max_lag={max_lag}"
        )
        print(avg_df.head(20).to_string(index=False))

    if return_per_track:
        per_track_df = pd.DataFrame(per_track_rows)
        return avg_df, per_track_df
    return avg_df


def plot_angular_autocorrelation(
    input_csv='no_mouth_neurons_full.csv',
    plot_name='angular_autocorrelation',
    output_csv=None,
    track_col='track_id',
    time_col='t',
    x_col='x',
    y_col='y',
    r_col='r',
    theta_col='theta',
    x_origin=2228.9666272264203,
    y_origin=2114.1771551266697,
    min_r=0.0,
    detrend='mean',
    max_lag=None,
    min_increments=3,
    weighting='n_pairs',
    print_summary=True,
):
    """
    Compute and plot angular ACF from per-track arc-length increments.

    This is a plotting wrapper around `angular_autocorrelation(...)`.
    It saves a PDF plot and optionally a CSV of the averaged ACF.

    Returns:
        pd.DataFrame: averaged angular ACF table with columns
            lag, acf_angular, n_tracks, weight_sum
    """
    acf_df = angular_autocorrelation(
        input_csv=input_csv,
        track_col=track_col,
        time_col=time_col,
        x_col=x_col,
        y_col=y_col,
        r_col=r_col,
        theta_col=theta_col,
        x_origin=x_origin,
        y_origin=y_origin,
        min_r=min_r,
        detrend=detrend,
        max_lag=max_lag,
        min_increments=min_increments,
        weighting=weighting,
        output_csv=output_csv,
        return_per_track=False,
        print_summary=print_summary,
    )

    fig, ax = plt.subplots(figsize=(8, 5))
    x = _frame_to_min(acf_df['lag'].to_numpy(dtype=float))
    y = acf_df['acf_angular'].to_numpy(dtype=float)
    ax.axhline(0.0, color='gray', linewidth=0.8, linestyle='--', alpha=0.7)
    ax.plot(x, y, 'o-', color='purple', linewidth=2, markersize=4, label='Angular ACF')
    ax.set_xlabel('Lag (minutes)', fontsize=12)
    ax.set_ylabel(r'$\langle \Delta s_\theta(n)\Delta s_\theta(n+k)\rangle / \langle \Delta s_\theta^2\rangle$', fontsize=12)
    ax.set_title('Angular autocorrelation', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(f'{plot_name}.pdf', dpi=300, bbox_inches='tight')
    plt.show()

    return acf_df


def velocity_autocorrelation(input_csv='no_mouth_neurons_full.csv',
                             plot_name='velocity_autocorrelation',
                             output_csv=None,
                             max_lag=None,
                             min_samples=5,
                             min_r=1e-6,
                             x_origin=2228.9666272264203,
                             y_origin=2114.1771551266697,
                             print_summary=True):
    """
    Compute and plot radial and tangential (angular) velocity autocorrelations.

    Cartesian velocity on each segment is v = (Δx/Δt, Δy/Δt), tagged by start time t_i.
    Frame differences are converted to minutes before velocities are computed.
    Using the polar frame at the segment start (same origin as polar MSD), define
    v_r = (x v_x + y v_y)/r = ṙ and v_θ = -v_x sin θ + v_y cos θ = r θ̇ (signed tangential
    speed). For pairs of segments (i, j) with i <= j on the same track, τ = t_j - t_i and
    samples are v_r(i)v_r(j) and v_θ(i)v_θ(j). Each curve is normalized by its own mean
    square so C_r(0) = C_θ(0) = 1. Segments with r < min_r at the start point are skipped.

    Parameters:
        input_csv (str): CSV with columns 'track_id', 't', 'x', 'y'.
        plot_name (str): Base filename for the saved PDF (no extension).
        output_csv (str or None): If set, write results to this CSV path.
        max_lag (float or None): If set, drop lags with τ > max_lag.
        min_samples (int): Minimum number of pair samples required to keep a lag.
        min_r (float): Ignore segments whose start radius from the origin is below this.
        x_origin, y_origin (float): Origin for polar decomposition (defaults match polar MSD).
        print_summary (bool): Print progress and a short table of the first lags.

    Returns:
        pd.DataFrame with columns:
            time_lag (float): τ
            vacf_radial (float): ⟨v_r(t)v_r(t+τ)⟩ / ⟨v_r²⟩
            stderr_vacf_radial (float): stderr of v_r products / ⟨v_r²⟩
            vacf_angular (float): ⟨v_θ(t)v_θ(t+τ)⟩ / ⟨v_θ²⟩  (r θ̇ components)
            stderr_vacf_angular (float): stderr of v_θ products / ⟨v_θ²⟩
            n_samples (int): number of segment pairs at that lag
    """
    if print_summary:
        print("Loading data for velocity autocorrelation...")
    df = pd.read_csv(input_csv)
    required = {'track_id', 't', 'x', 'y'}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"input_csv missing columns: {sorted(missing)}")

    vr_dot_by_lag = defaultdict(list)
    vth_dot_by_lag = defaultdict(list)
    all_vr_sq = []
    all_vth_sq = []

    grouped = df.groupby('track_id')
    n_cells = 0
    for track_id, cell in grouped:
        cell = cell.sort_values('t').reset_index(drop=True)
        t = cell['t'].values.astype(float)
        x = cell['x'].values.astype(float)
        y = cell['y'].values.astype(float)
        n = len(t)
        if n < 2:
            continue
        dt_frames = np.diff(t)
        if np.any(dt_frames <= 0):
            continue
        dt = _frame_delta_to_min(dt_frames)
        vx = np.diff(x) / dt
        vy = np.diff(y) / dt
        t_start = t[:-1]
        m = len(vx)

        x_rel = x - x_origin
        y_rel = y - y_origin
        r = np.sqrt(x_rel ** 2 + y_rel ** 2)
        theta = np.arctan2(y_rel, x_rel)

        v_r = np.empty(m)
        v_th = np.empty(m)
        valid = np.zeros(m, dtype=bool)
        for i in range(m):
            ri = r[i]
            if ri < min_r:
                continue
            th = theta[i]
            v_r[i] = (x_rel[i] * vx[i] + y_rel[i] * vy[i]) / ri
            v_th[i] = -vx[i] * np.sin(th) + vy[i] * np.cos(th)
            valid[i] = True
            all_vr_sq.append(v_r[i] ** 2)
            all_vth_sq.append(v_th[i] ** 2)

        if not np.any(valid):
            continue

        n_cells += 1

        for i in range(m):
            if not valid[i]:
                continue
            for j in range(i, m):
                if not valid[j]:
                    continue
                lag = float(t_start[j] - t_start[i])
                if max_lag is not None and lag > max_lag:
                    continue
                vr_dot_by_lag[lag].append(float(v_r[i] * v_r[j]))
                vth_dot_by_lag[lag].append(float(v_th[i] * v_th[j]))

    if not all_vr_sq or not all_vth_sq:
        raise ValueError(
            "No valid velocity samples with r >= min_r (need ≥2 points per track with increasing t).")

    mean_vr_sq = float(np.mean(all_vr_sq))
    mean_vth_sq = float(np.mean(all_vth_sq))
    if mean_vr_sq <= 0 or mean_vth_sq <= 0:
        raise ValueError("Degenerate ⟨v_r²⟩ or ⟨v_θ²⟩; check data and min_r.")

    all_lags = sorted(set(vr_dot_by_lag.keys()) & set(vth_dot_by_lag.keys()))
    rows = []
    for lag in all_lags:
        vr_dots = np.array(vr_dot_by_lag[lag])
        vth_dots = np.array(vth_dot_by_lag[lag])
        n_s = len(vr_dots)
        if n_s != len(vth_dots):
            continue
        if n_s < min_samples:
            continue
        mean_vr = float(np.mean(vr_dots))
        std_vr = float(np.std(vr_dots, ddof=0))
        mean_vth = float(np.mean(vth_dots))
        std_vth = float(np.std(vth_dots, ddof=0))
        rows.append({
            'time_lag': lag,
            'vacf_radial': mean_vr / mean_vr_sq,
            'stderr_vacf_radial': (std_vr / np.sqrt(n_s)) / mean_vr_sq,
            'vacf_angular': mean_vth / mean_vth_sq,
            'stderr_vacf_angular': (std_vth / np.sqrt(n_s)) / mean_vth_sq,
            'n_samples': int(n_s),
        })

    vacf_df = pd.DataFrame(rows)
    if vacf_df.empty:
        raise ValueError("No lags met min_samples; try lowering min_samples or checking data.")

    if print_summary:
        print(f"Tracks used: {n_cells}, ⟨v_r²⟩, ⟨v_θ²⟩ (normalizations): {mean_vr_sq:.6g}, {mean_vth_sq:.6g}")
        print(f"Number of lags: {len(vacf_df)}")
        print(vacf_df.head(20).to_string(index=False))

    if output_csv is not None:
        vacf_df.to_csv(output_csv, index=False)
        if print_summary:
            print(f"Results saved to '{output_csv}'")

    def _panel(ax, x, y, yerr, color, title, ylabel):
        ax.axhline(0.0, color='gray', linewidth=0.8, linestyle='--', alpha=0.7)
        ax.plot(x, y, 'o-', color=color, linewidth=2, markersize=4, label='VACF')
        ax.errorbar(x, y, yerr=yerr, fmt='none', alpha=0.35, capsize=2, color=color,
                    label='±1 stderr')
        ax.set_xlabel('Time lag τ (minutes)', fontsize=12)
        ax.set_ylabel(ylabel, fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    lag_minutes = _frame_to_min(vacf_df['time_lag'])
    _panel(ax1, lag_minutes, vacf_df['vacf_radial'], vacf_df['stderr_vacf_radial'],
           'steelblue', 'Radial (ṙ)', r'$\langle v_r(t)\,v_r(t+\tau)\rangle \,/\, \langle v_r^2\rangle$')
    _panel(ax2, lag_minutes, vacf_df['vacf_angular'], vacf_df['stderr_vacf_angular'],
           'darkorange', r'Angular ($r\dot{\theta}$)',
           r'$\langle v_\theta(t)\,v_\theta(t+\tau)\rangle \,/\, \langle v_\theta^2\rangle$')
    plt.tight_layout()
    plt.savefig(f'{plot_name}.pdf', dpi=300, bbox_inches='tight')
    plt.show()

    return vacf_df


def radial_velocity_vs_radius(input_csv='no_mouth_neurons_full.csv',
                              plot_name='radial_velocity_vs_r',
                              output_csv=None,
                              summary_csv=None,
                              n_bins=40,
                              min_r=1e-6,
                              x_origin=2228.9666272264203,
                              y_origin=2114.1771551266697,
                              min_samples_per_bin=5,
                              scatter_max_points=0,
                              print_summary=True):
    """
    Compute radial velocity v_r = ṙ on each track segment and plot its dependence on r.

    For each segment from (x_i, y_i, t_i) to (x_{i+1}, y_{i+1}, t_{i+1}), use the velocity
    (Δx/Δt, Δy/Δt) and polar radius r at the segment start (relative to x_origin, y_origin),
    with v_r = (x v_x + y v_y) / r (same convention as velocity_autocorrelation).
    Frame differences are converted to minutes before velocities are computed.

    Parameters:
        input_csv (str): CSV with columns 'track_id', 't', 'x', 'y'.
        plot_name (str): Base filename for the saved PDF (no extension).
        output_csv (str or None): If set, write one row per segment (r, v_r, track_id, t, dt).
            The dt column is in minutes, and v_r is in pixels/min.
        summary_csv (str or None): If set, write binned mean v_r vs r (r_bin_center, ...).
        n_bins (int): Number of equal-width bins in r for the summary curve.
        min_r (float): Drop segments with start radius below this.
        x_origin, y_origin (float): Origin for r and v_r (defaults match polar MSD).
        min_samples_per_bin (int): Bins with fewer segments are omitted from the curve.
        scatter_max_points (int): If > 0, overlay a random subsample of raw (r, v_r) points.
        print_summary (bool): Print basic counts and head of the binned table.

    Returns:
        tuple: (samples_df, summary_df) where samples_df has columns r, v_r, track_id, t, dt,
            and summary_df has r_bin_center, mean_v_r, stderr_v_r, std_v_r, n_samples.
    """
    if print_summary:
        print("Loading data for radial velocity vs r...")
    df = pd.read_csv(input_csv)
    required = {'track_id', 't', 'x', 'y'}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"input_csv missing columns: {sorted(missing)}")

    rows = []
    grouped = df.groupby('track_id')
    n_tracks = 0
    for track_id, cell in grouped:
        cell = cell.sort_values('t').reset_index(drop=True)
        t = cell['t'].values.astype(float)
        x = cell['x'].values.astype(float)
        y = cell['y'].values.astype(float)
        n = len(t)
        if n < 2:
            continue
        dt_frames = np.diff(t)
        if np.any(dt_frames <= 0):
            continue
        dt = _frame_delta_to_min(dt_frames)
        vx = np.diff(x) / dt
        vy = np.diff(y) / dt
        x_rel = x[:-1] - x_origin
        y_rel = y[:-1] - y_origin
        r = np.sqrt(x_rel ** 2 + y_rel ** 2)
        mask = r >= min_r
        if not np.any(mask):
            continue
        n_tracks += 1
        vr = (x_rel * vx + y_rel * vy) / np.maximum(r, 1e-300)
        t0 = t[:-1]
        for i in np.flatnonzero(mask):
            rows.append({
                'track_id': track_id,
                't': float(t0[i]),
                'dt': float(dt[i]),
                'r': float(r[i]),
                'v_r': float(vr[i]),
            })

    if not rows:
        raise ValueError("No valid segments (need increasing t and r >= min_r).")

    samples_df = pd.DataFrame(rows)
    r_all = samples_df['r'].values
    vr_all = samples_df['v_r'].values
    r_min, r_max = float(np.min(r_all)), float(np.max(r_all))
    if r_max <= r_min:
        raise ValueError("Degenerate r range; cannot bin.")

    edges = np.linspace(r_min, r_max, n_bins + 1)
    bin_idx = np.digitize(r_all, edges) - 1
    bin_idx = np.clip(bin_idx, 0, n_bins - 1)

    summary_rows = []
    for b in range(n_bins):
        sel = bin_idx == b
        n_s = int(np.sum(sel))
        if n_s < min_samples_per_bin:
            continue
        vr_b = vr_all[sel]
        mean_v = float(np.mean(vr_b))
        std_v = float(np.std(vr_b, ddof=0))
        stderr = std_v / np.sqrt(n_s)
        r_lo, r_hi = edges[b], edges[b + 1]
        summary_rows.append({
            'r_bin_center': 0.5 * (r_lo + r_hi),
            'r_bin_min': r_lo,
            'r_bin_max': r_hi,
            'mean_v_r': mean_v,
            'stderr_v_r': stderr,
            'std_v_r': std_v,
            'n_samples': n_s,
        })

    summary_df = pd.DataFrame(summary_rows)
    if summary_df.empty:
        raise ValueError("No bins met min_samples_per_bin; lower min_samples_per_bin or n_bins.")

    if print_summary:
        print(f"Tracks with ≥1 segment: {n_tracks}, segment samples: {len(samples_df)}")
        print(summary_df.head(15).to_string(index=False))

    if output_csv is not None:
        samples_df.to_csv(output_csv, index=False)
        if print_summary:
            print(f"Per-segment data saved to '{output_csv}'")
    if summary_csv is not None:
        summary_df.to_csv(summary_csv, index=False)
        if print_summary:
            print(f"Binned summary saved to '{summary_csv}'")

    fig, ax = plt.subplots(figsize=(8, 5))
    r_to_um = PIXEL_TO_MICRONS
    vr_to_um_per_min = PIXEL_TO_MICRONS

    if scatter_max_points > 0 and len(samples_df) > 0:
        n_sc = min(scatter_max_points, len(samples_df))
        sub = samples_df.sample(n=n_sc, random_state=0) if len(samples_df) > n_sc else samples_df
        ax.scatter(sub['r'] * r_to_um, sub['v_r'] * vr_to_um_per_min, s=6, alpha=0.15, c='gray', edgecolors='none',
                   label=f'Sample (n={len(sub)})', rasterized=True)

    ax.axhline(0.0, color='gray', linewidth=0.8, linestyle='--', alpha=0.7)
    ax.errorbar(summary_df['r_bin_center'] * r_to_um, summary_df['mean_v_r'] * vr_to_um_per_min,
                yerr=summary_df['stderr_v_r'] * vr_to_um_per_min, fmt='o-', color='steelblue',
                linewidth=2, markersize=5, capsize=3, label='Binned mean ± stderr')
    ax.set_xlabel(r'Radius $r$ (µm)', fontsize=12)
    ax.set_ylabel(r'Radial velocity $v_r = \dot{r}$ (µm/min)', fontsize=12)
    ax.set_title('Radial velocity vs radius', fontsize=14, fontweight='bold')
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{plot_name}.pdf', dpi=300, bbox_inches='tight')
    plt.show()

    return samples_df, summary_df


def plot_msd_polar_by_radius(df, plot_name, n_fit=20, max_groups=None, fit_per_group=True, cmap='viridis', group_by=None):
    """
    Plot radial, scaled angular, and angular MSD grouped by bins in three panels.
    No error bars are shown.
    Also plots the log-log fit slopes vs birth radius in a fourth panel.

    Parameters:
        df (pd.DataFrame): DataFrame with columns '<group>_radius_bin' or 'birth_time_bin',
                           'time_lag', 'msd_r', 'msd_theta', 'msd_theta_raw'
        plot_name (str): Name for saving the plot (without extension)
        n_fit (int): Number of points to use for linear fit (if fit_per_group=True)
        max_groups (int or None): Max number of birth-radius groups to plot
        fit_per_group (bool): Whether to draw log-log fit lines per group
        cmap (str): Matplotlib colormap name for group colors
        group_by (str or None): 'birth', 'end', or 'birth_time' to choose bin column
    """
    # Prepare groups
    if group_by is None:
        if 'birth_time_bin' in df.columns:
            group_col = 'birth_time_bin'
        elif 'birth_radius_bin' in df.columns:
            group_col = 'birth_radius_bin'
        elif 'end_radius_bin' in df.columns:
            group_col = 'end_radius_bin'
        else:
            group_col = 'birth_radius' if 'birth_radius' in df.columns else 'radius_bin'
    else:
        if group_by == 'birth_time':
            group_col = 'birth_time_bin'
        else:
            group_col = f'{group_by}_radius_bin'
        if group_col not in df.columns:
            raise ValueError(f"Column '{group_col}' not found in DataFrame")
    birth_radii = sorted(df[group_col].unique())
    if max_groups is not None and len(birth_radii) > max_groups:
        indices = np.linspace(0, len(birth_radii) - 1, max_groups).astype(int)
        birth_radii = [birth_radii[i] for i in indices]

    grouped = df[df[group_col].isin(birth_radii)].groupby(group_col)
    colors = plt.cm.get_cmap(cmap, len(birth_radii))
    show_legend = len(birth_radii) <= 12

    if group_col == 'birth_time_bin':
        group_label = 'Birth Time'
        legend_prefix = 'T'
    elif group_col.startswith('birth_'):
        group_label = 'Birth Radius'
        legend_prefix = 'R'
    elif group_col.startswith('end_'):
        group_label = 'End Radius'
        legend_prefix = 'R'
    else:
        group_label = 'Radius'
        legend_prefix = 'R'

    # Create figure with three subplots
    fig, (ax1, ax2, ax3, ax4) = plt.subplots(1, 4, figsize=(26, 6))

    slope_r_by_birth = {}
    slope_theta_by_birth = {}
    slope_theta_raw_by_birth = {}

    area_scale = PIXEL_TO_MICRONS ** 2
    time_scale = FRAME_TO_MINUTES

    for idx, (birth_radius, group) in enumerate(grouped):
        color = colors(idx)
        group = group.sort_values('time_lag')
        time_lag_min = group['time_lag'] * time_scale

        # Radial MSD
        label_value = float(birth_radius)
        if group_col == 'birth_time_bin':
            legend_label = f'{legend_prefix}={label_value * time_scale:.2f} min'
        else:
            legend_label = f'{legend_prefix}={label_value * PIXEL_TO_MICRONS:.2f} µm'
        ax1.plot(time_lag_min, group['msd_r'] * area_scale, '-', linewidth=2, color=color, label=legend_label)

        # Scaled Angular MSD
        ax2.plot(time_lag_min, group['msd_theta'] * area_scale, '-', linewidth=2, color=color, label=legend_label)

        # Angular MSD
        ax3.plot(time_lag_min, group['msd_theta_raw'], '-', linewidth=2, color=color, label=legend_label)

        # Compute log-log fits for slopes
        x_fit_r = (group['time_lag'] * time_scale).iloc[:n_fit]
        y_fit_r = (group['msd_r'] * area_scale).iloc[:n_fit]
        mask_r = (x_fit_r > 0) & (y_fit_r > 0)
        if np.sum(mask_r) > 1:
            slope_r, intercept_r, _, _, _ = linregress(np.log10(x_fit_r[mask_r]), np.log10(y_fit_r[mask_r]))
            slope_r_by_birth[birth_radius] = slope_r
            if fit_per_group:
                fit_x_r = (group['time_lag'] * time_scale)[group['time_lag'] > 0]
                fit_y_r = 10 ** (slope_r * np.log10(fit_x_r) + intercept_r)
                ax1.plot(fit_x_r, fit_y_r, '--', color=color, alpha=0.6)

        x_fit_theta = (group['time_lag'] * time_scale).iloc[:n_fit]
        y_fit_theta = (group['msd_theta'] * area_scale).iloc[:n_fit]
        mask_theta = (x_fit_theta > 0) & (y_fit_theta > 0)
        if np.sum(mask_theta) > 1:
            slope_theta, intercept_theta, _, _, _ = linregress(np.log10(x_fit_theta[mask_theta]), np.log10(y_fit_theta[mask_theta]))
            slope_theta_by_birth[birth_radius] = slope_theta
            if fit_per_group:
                fit_x_theta = (group['time_lag'] * time_scale)[group['time_lag'] > 0]
                fit_y_theta = 10 ** (slope_theta * np.log10(fit_x_theta) + intercept_theta)
                ax2.plot(fit_x_theta, fit_y_theta, '--', color=color, alpha=0.6)

        x_fit_theta_raw = (group['time_lag'] * time_scale).iloc[:n_fit]
        y_fit_theta_raw = group['msd_theta_raw'].iloc[:n_fit]
        mask_theta_raw = (x_fit_theta_raw > 0) & (y_fit_theta_raw > 0)
        if np.sum(mask_theta_raw) > 1:
            slope_theta_raw, intercept_theta_raw, _, _, _ = linregress(np.log10(x_fit_theta_raw[mask_theta_raw]), np.log10(y_fit_theta_raw[mask_theta_raw]))
            slope_theta_raw_by_birth[birth_radius] = slope_theta_raw
            if fit_per_group:
                fit_x_theta_raw = (group['time_lag'] * time_scale)[group['time_lag'] > 0]
                fit_y_theta_raw = 10 ** (slope_theta_raw * np.log10(fit_x_theta_raw) + intercept_theta_raw)
                ax3.plot(fit_x_theta_raw, fit_y_theta_raw, '--', color=color, alpha=0.6)

    ax1.set_xscale('log')
    ax1.set_yscale('log')
    ax1.set_xlabel('Time lag τ (minutes) [log scale]', fontsize=12)
    ax1.set_ylabel('Radial MSD [µm², log scale]', fontsize=12)
    ax1.set_title(f'Radial MSD by {group_label}', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)

    ax2.set_xscale('log')
    ax2.set_yscale('log')
    ax2.set_xlabel('Time lag τ (minutes) [log scale]', fontsize=12)
    ax2.set_ylabel('Scaled Angular MSD [µm², log scale]', fontsize=12)
    ax2.set_title('Scaled Angular MSD (raw angle * r_avg)', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)

    ax3.set_xscale('log')
    ax3.set_yscale('log')
    ax3.set_xlabel('Time lag τ (minutes) [log scale]', fontsize=12)
    ax3.set_ylabel('Angular MSD [rad², log scale]', fontsize=12)
    ax3.set_title(f'Angular MSD by {group_label}', fontsize=14, fontweight='bold')
    ax3.grid(True, alpha=0.3)

    # ===== Slopes vs Radius =====
    if slope_r_by_birth:
        radii = np.array(sorted(slope_r_by_birth.keys()))
        slopes_r = np.array([slope_r_by_birth[r] for r in radii])
        x_vals = radii * (FRAME_TO_MINUTES if group_col == 'birth_time_bin' else PIXEL_TO_MICRONS)
        ax4.plot(x_vals, slopes_r, 'o-', color='blue', label='Radial MSD slope')
    if slope_theta_by_birth:
        radii = np.array(sorted(slope_theta_by_birth.keys()))
        slopes_theta = np.array([slope_theta_by_birth[r] for r in radii])
        x_vals = radii * (FRAME_TO_MINUTES if group_col == 'birth_time_bin' else PIXEL_TO_MICRONS)
        ax4.plot(x_vals, slopes_theta, 'o-', color='red', label='Scaled Angular MSD slope')
    if slope_theta_raw_by_birth:
        radii = np.array(sorted(slope_theta_raw_by_birth.keys()))
        slopes_theta_raw = np.array([slope_theta_raw_by_birth[r] for r in radii])
        x_vals = radii * (FRAME_TO_MINUTES if group_col == 'birth_time_bin' else PIXEL_TO_MICRONS)
        ax4.plot(x_vals, slopes_theta_raw, 'o-', color='purple', label='Angular MSD slope')

    if group_col == 'birth_time_bin':
        ax4.set_xlabel(f'{group_label} (minutes)', fontsize=12)
    else:
        ax4.set_xlabel(f'{group_label} (µm)', fontsize=12)
    ax4.set_ylabel('Log-Log Fit Slope', fontsize=12)
    ax4.set_title(f'Fit Slope vs {group_label}', fontsize=14, fontweight='bold')
    ax4.grid(True, alpha=0.3)

    if show_legend:
        ax1.legend()
        ax2.legend()
        ax3.legend()
        ax4.legend()

    plt.tight_layout()

    # Save the plot
    plt.savefig(f'{plot_name}.pdf', dpi=300, bbox_inches='tight')

    # Show the plot
    plt.show()


def simulate_neuron_births(n_neurons=100, disk_radius=2111.0, n_candidates=1000,
                                        x_origin=0.0, y_origin=0.0, random_seed=None,
                                        use_neighbor_distance=False, min_separation=0,
                                        weight_neighbor=1.0, weight_origin=1.0,
                                        max_attempts=10, max_neighbor_radial_distance=None,
                                        maximize_origin_distance=False,
                                        r0=220.252994495122,
                                        pre_existing_df=None):
    """
    Simulate neurons being born inside a circular 2D disk by placing each new neuron
    to maximize its distance to existing neurons (optional). You can optionally add
    a preference to place births farther from the origin. The exact origin is excluded
    and overlapping positions are disallowed.

    Parameters:
        n_neurons (int): Number of newly simulated neurons to place (in addition to
            any pre-existing tracks).
        disk_radius (float): Radius of the circular disk.
        n_candidates (int): Number of random candidate positions per birth.
        x_origin (float): x-coordinate of the disk center. Default: 0.0
        y_origin (float): y-coordinate of the disk center. Default: 0.0
        random_seed (int or None): Random seed for reproducibility.
        use_neighbor_distance (bool): If True, maximize distance to neighbors.
        min_separation (float or None): Minimum allowed distance between neurons.
            If None or 0, a tiny epsilon is enforced to prevent exact overlaps.
        weight_neighbor (float): Weight for neighbor-distance criterion.
        weight_origin (float): Weight for distance-from-origin criterion.
        max_attempts (int): Max resampling attempts to satisfy min_separation.
        max_neighbor_radial_distance (float or None): If set, require candidate
            radius to be within this distance of its nearest neighbor's radius.
            Set to None to disable this criterion.
        maximize_origin_distance (bool): If True, include a preference to maximize
            candidate distance from origin (controlled by weight_origin). If False,
            ignore the origin-distance term (weight_origin has no effect).
        r0 (float): Exclusion radius around (x_origin, y_origin). Candidates with
            radial distance r <= r0 are disallowed.
        pre_existing_df (pd.DataFrame or None): Optional tracking-style table with
            columns track_id, t, x, y. Earliest row per track_id defines that
            neuron's fixed (x, y) for neighbor placement; all rows are returned
            unchanged in the output. New simulated neurons use track_id values
            above max(track_id) and birth times starting at max(t) + 1.

    Returns:
        pd.DataFrame: Tracking-style DataFrame with columns:
            - track_id: integer neuron index
            - t: frame index (integer; new tracks start at 0 without pre_existing,
              or at max(t)+1 in pre_existing_df when that argument is used)
            - x: x-coordinate (held fixed after birth)
            - y: y-coordinate (held fixed after birth)
    """
    if n_neurons < 1:
        raise ValueError("n_neurons must be >= 1")
    if disk_radius <= 0:
        raise ValueError("disk_radius must be > 0")
    if n_candidates < 1:
        raise ValueError("n_candidates must be >= 1")
    if max_attempts < 1:
        raise ValueError("max_attempts must be >= 1")
    if min_separation is not None and min_separation < 0:
        raise ValueError("min_separation must be >= 0")
    if weight_neighbor < 0 or weight_origin < 0:
        raise ValueError("weight_neighbor and weight_origin must be >= 0")
    if max_neighbor_radial_distance is not None and max_neighbor_radial_distance < 0:
        raise ValueError("max_neighbor_radial_distance must be >= 0 or None")
    if r0 < 0:
        raise ValueError("r0 must be >= 0")
    if r0 >= disk_radius:
        raise ValueError("r0 must be < disk_radius")

    required_pre = ('track_id', 't', 'x', 'y')
    if pre_existing_df is not None and len(pre_existing_df) > 0:
        missing = [c for c in required_pre if c not in pre_existing_df.columns]
        if missing:
            raise ValueError(
                f"pre_existing_df missing columns {missing}; expected {list(required_pre)}"
            )

    rng = np.random.default_rng(random_seed)

    positions = []
    t_start = 0
    next_new_track_id = 0
    pre_existing_out = None
    if pre_existing_df is not None and len(pre_existing_df) > 0:
        df_pre = pre_existing_df
        birth_idx = df_pre.groupby('track_id', sort=True)['t'].idxmin()
        birth_rows = df_pre.loc[birth_idx].sort_values('track_id')
        positions = [
            (float(r['x']), float(r['y']))
            for _, r in birth_rows.iterrows()
        ]
        t_start = int(df_pre['t'].max()) + 1
        next_new_track_id = int(df_pre['track_id'].max()) + 1
        pre_existing_out = df_pre

    min_origin_distance = max(float(r0), 1e-9)
    if min_separation is None or min_separation == 0:
        effective_min_separation = 1e-9
    else:
        effective_min_separation = min_separation

    n_pre = len(positions)
    for _ in range(n_neurons):
        existing = np.array(positions)
        if existing.size:
            existing_r = np.sqrt((existing[:, 0] - x_origin) ** 2 + (existing[:, 1] - y_origin) ** 2)
        chosen = None
        for _attempt in range(max_attempts):
            # Sample candidate points uniformly in the disk
            u = rng.random(n_candidates)
            v = rng.random(n_candidates)
            r = disk_radius * np.sqrt(u)
            theta = 2 * np.pi * v
            x = x_origin + r * np.cos(theta)
            y = y_origin + r * np.sin(theta)
            candidates = np.column_stack([x, y])

            if existing.size:
                diff = candidates[:, None, :] - existing[None, :, :]
                dist2 = np.sum(diff**2, axis=2)
                min_dist2 = np.min(dist2, axis=1)
                if use_neighbor_distance:
                    dist = np.sqrt(dist2)
                    inv_dist = 1.0 / np.maximum(dist, 1e-12)
                    # dist = dist2**3
                    # inv_dist = (10.0 / dist**2) - (10.0 / dist)
                    potential = np.sum(inv_dist, axis=1)
                else:
                    potential = np.zeros(len(candidates))

                min_sep2 = effective_min_separation ** 2
                valid_mask = min_dist2 >= min_sep2
                if not np.any(valid_mask):
                    continue
                candidates = candidates[valid_mask]
                r = r[valid_mask]
                dist2 = dist2[valid_mask]
                min_dist2 = min_dist2[valid_mask]
                potential = potential[valid_mask]

                if max_neighbor_radial_distance is not None:
                    nearest_idx = np.argmin(dist2, axis=1)
                    radial_delta = np.abs(r - existing_r[nearest_idx])
                    valid_mask = radial_delta <= max_neighbor_radial_distance
                    if not np.any(valid_mask):
                        continue
                    candidates = candidates[valid_mask]
                    r = r[valid_mask]
                    min_dist2 = min_dist2[valid_mask]
                    potential = potential[valid_mask]
            else:
                potential = np.zeros(len(candidates))

            valid_mask = r > min_origin_distance
            if not np.any(valid_mask):
                continue
            candidates = candidates[valid_mask]
            r = r[valid_mask]
            potential = potential[valid_mask]

            if maximize_origin_distance:
                scores = weight_origin * r - weight_neighbor * potential
            else:
                scores = -weight_neighbor * potential
            chosen = candidates[int(np.argmax(scores))]
            break

        if chosen is None:
            raise ValueError("Could not place neuron with given min_separation; "
                             "try reducing min_separation or increasing n_candidates/max_attempts.")

        positions.append(tuple(chosen))

    # Build tracking-style DataFrame where each new neuron persists at a fixed
    # coordinate from its birth time onward (triangular birth schedule).
    records = []
    for rel_t in range(n_neurons):
        t_frame = t_start + rel_t
        for j in range(rel_t + 1):
            x, y = positions[n_pre + j]
            records.append({
                'track_id': next_new_track_id + j,
                't': t_frame,
                'x': float(x),
                'y': float(y)
            })

    new_df = pd.DataFrame(records)
    if pre_existing_out is None:
        return new_df
    return pd.concat([pre_existing_out, new_df], ignore_index=True)


def plot_nearest_neighbor_kde(df,
                              df_compare=None,
                              x_col='x',
                              y_col='y',
                              id_col='track_id',
                              t_col='t',
                              plot_name='NN_real_vs_sim',
                              n_points=200,
                              show_hist=True,
                              hist_bins=30,
                              label_df='real',
                              label_compare='simulated'):
    """
    Compute nearest-neighbor distances at each neuron's birth time, where the
    nearest neighbor set at birth time t0 consists only of neurons born earlier
    (t < t0) and uses their positions at time t0. Plots a 1D KDE of those
    distances, optionally overlaying two distributions for comparison.

    Parameters:
        df (pd.DataFrame): Tracking DataFrame containing neuron coordinates over time.
            For each birth event (id_col, t0), distances are computed using the
            newborn's position at time t0 and earlier-born neurons' positions at t0.
        df_compare (pd.DataFrame or None): Optional second DataFrame with the same
            column structure as df. If provided, its birth-time nearest-neighbor
            distances are computed in the same way and overlaid for comparison.
        x_col (str): Name of the x-coordinate column in df.
        y_col (str): Name of the y-coordinate column in df.
        id_col (str): Column identifying unique neurons. Default: 'track_id'.
        t_col (str): Time column used to determine birth time (minimum per neuron).
            Default: 't'.
        plot_name (str): Base name for saving the plot (without extension).
        n_points (int): Number of evaluation points for the KDE curve.
        show_hist (bool): If True, overlay normalized histograms of distances.
        hist_bins (int or sequence): Number of bins (or bin edges) for histogram.
        label_df (str): Legend label for df.
        label_compare (str): Legend label for df_compare.

    Returns:
        dict: Mapping with keys 'primary' and optionally 'compare', each containing
            a dict with:
                - 'nn_distances' (np.ndarray)
                - 'x_grid' (np.ndarray)
                - 'kde_values' (np.ndarray)
    """

    def _compute_birth_nn_distances(df_in):
        required_cols = {x_col, y_col, id_col, t_col}
        missing = required_cols.difference(df_in.columns)
        if missing:
            missing_str = ", ".join([f"'{c}'" for c in sorted(missing)])
            raise ValueError(f"DataFrame is missing required columns: {missing_str}")

        birth_df = df_in.sort_values(t_col).groupby(id_col).first().reset_index()
        birth_df = birth_df[[id_col, t_col]]

        df_pos = df_in[[id_col, t_col, x_col, y_col]].copy()
        df_pos[t_col] = pd.to_numeric(df_pos[t_col], errors='coerce')
        df_pos = df_pos.dropna(subset=[t_col, x_col, y_col])
        df_pos[t_col] = df_pos[t_col].astype(int)

        birth_df[t_col] = pd.to_numeric(birth_df[t_col], errors='coerce')
        birth_df = birth_df.dropna(subset=[t_col])
        birth_df[t_col] = birth_df[t_col].astype(int)
        birth_df = birth_df.sort_values(t_col)

        nn_list = []
        unique_birth_times = np.sort(birth_df[t_col].unique())
        for t0 in unique_birth_times:
            born_now = birth_df.loc[birth_df[t_col] == t0, id_col].to_numpy()
            if born_now.size == 0:
                continue

            earlier_ids = birth_df.loc[birth_df[t_col] < t0, id_col].to_numpy()
            if earlier_ids.size == 0:
                continue

            earlier_at_t0 = df_pos[(df_pos[t_col] == t0) & (df_pos[id_col].isin(earlier_ids))]
            if earlier_at_t0.shape[0] < 1:
                continue

            now_at_t0 = df_pos[(df_pos[t_col] == t0) & (df_pos[id_col].isin(born_now))]
            if now_at_t0.shape[0] < 1:
                continue

            earlier_coords = earlier_at_t0[[x_col, y_col]].to_numpy(dtype=float)
            now_coords = now_at_t0[[x_col, y_col]].to_numpy(dtype=float)

            tree = cKDTree(earlier_coords)
            distances, _ = tree.query(now_coords, k=1)
            distances = distances[np.isfinite(distances)]
            if distances.size == 0:
                continue

            nn_list.append(distances)

        if not nn_list:
            raise ValueError(
                "No valid birth-time nearest-neighbor distances computed. "
                "Check that df contains positions at each birth time t0 for earlier-born neurons."
            )

        nn_distances_local = np.concatenate(nn_list, axis=0)
        nn_distances_local = nn_distances_local[np.isfinite(nn_distances_local)]
        if nn_distances_local.size == 0:
            raise ValueError("No valid nearest-neighbor distances computed")

        kde_local = gaussian_kde(nn_distances_local)
        x_min_local = 0.0
        x_max_local = nn_distances_local.max() * 1.1
        x_grid_local = np.linspace(x_min_local, x_max_local, n_points)
        kde_values_local = kde_local(x_grid_local)

        return nn_distances_local, x_grid_local, kde_values_local

    # Compute primary dataset distances
    nn_distances, x_grid, kde_values = _compute_birth_nn_distances(df)

    # Optionally compute comparison dataset distances
    nn_distances_cmp = x_grid_cmp = kde_values_cmp = None
    if df_compare is not None:
        nn_distances_cmp, x_grid_cmp, kde_values_cmp = _compute_birth_nn_distances(df_compare)

    fig, ax = plt.subplots(1, 1, figsize=(8, 6))

    if show_hist:
        ax.hist(
            _px_to_um(nn_distances),
            bins=hist_bins,
            density=True,
            alpha=0.4,
            color='tab:blue',
            label=f'{label_df} (hist)'
        )
        if df_compare is not None:
            ax.hist(
                _px_to_um(nn_distances_cmp),
                bins=hist_bins,
                density=True,
                alpha=0.4,
                color='tab:orange',
                label=f'{label_compare} (hist)'
            )

    ax.plot(
        _px_to_um(x_grid),
        kde_values / PIXEL_TO_MICRONS,
        color='tab:blue',
        linewidth=2,
        label=f'{label_df} (KDE)',
    )
    if df_compare is not None:
        ax.plot(
            _px_to_um(x_grid_cmp),
            kde_values_cmp / PIXEL_TO_MICRONS,
            color='tab:orange',
            linewidth=2,
            label=f'{label_compare} (KDE)',
        )

    ax.set_xlabel('Nearest-neighbor distance (µm)', fontsize=12)
    ax.set_ylabel('Probability density (µm$^{-1}$)', fontsize=12)
    title = 'Nearest-neighbor distance KDE'

    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend()

    plt.tight_layout()
    plt.savefig(f'{plot_name}.pdf', dpi=300, bbox_inches='tight')
    plt.show()

    result = {
        'primary': {
            'nn_distances': nn_distances,
            'x_grid': x_grid,
            'kde_values': kde_values,
        }
    }
    if df_compare is not None:
        result['compare'] = {
            'nn_distances': nn_distances_cmp,
            'x_grid': x_grid_cmp,
            'kde_values': kde_values_cmp,
        }
    return result


def _extract_birth_event_table(
        df,
        x_origin=2228.9666272264203,
        y_origin=2114.1771551266697,
        id_col='track_id',
        t_col='t',
        x_col='x',
        y_col='y',
        exclude_initial_births=False,
        initial_birth_tolerance=1e-9):
    """First observation per track with birth time/radius in physical units."""
    required = {id_col, t_col}
    if 'r' not in df.columns:
        required.update({x_col, y_col})
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"DataFrame missing required columns: {sorted(missing)}")

    cols = [id_col, t_col]
    if 'r' in df.columns:
        cols.append('r')
    else:
        cols.extend([x_col, y_col])

    birth_df = df[cols].copy()
    for col in cols:
        if col != id_col:
            birth_df[col] = pd.to_numeric(birth_df[col], errors='coerce')
    birth_df = birth_df.dropna(subset=[c for c in cols if c != id_col])
    birth_df = (
        birth_df.sort_values([id_col, t_col])
        .groupby(id_col, sort=False)
        .first()
        .reset_index()
        .sort_values(t_col)
        .reset_index(drop=True)
    )

    n_initial_excluded = 0
    if exclude_initial_births and not birth_df.empty:
        t0 = float(birth_df[t_col].min())
        keep = birth_df[t_col].to_numpy(dtype=float) > (
            t0 + float(initial_birth_tolerance)
        )
        n_initial_excluded = int(np.sum(~keep))
        birth_df = birth_df.loc[keep].reset_index(drop=True)

    if birth_df.empty:
        raise ValueError("No birth events found after filtering.")

    if 'r' in birth_df.columns:
        r = birth_df['r'].to_numpy(dtype=float)
    else:
        r, _ = convert_to_polar(
            birth_df[x_col].to_numpy(dtype=float),
            birth_df[y_col].to_numpy(dtype=float),
            x_origin=x_origin,
            y_origin=y_origin,
        )

    birth_df['birth_time_frame'] = birth_df[t_col].to_numpy(dtype=float)
    birth_df['birth_time_min'] = _frame_to_min(birth_df['birth_time_frame'])
    birth_df['birth_radius_um'] = _px_to_um(r)
    birth_df.attrs['n_initial_excluded'] = n_initial_excluded
    return birth_df


def plot_birth_radial_distribution(df, plot_name='birth_radial_distribution',
                                       x_origin=2228.9666272264203, y_origin=2114.1771551266697,
                                       id_col='track_id', sample_size=None, alpha=0.55, marker_size=16,
                                       show_spearman=False, animal_label=None,
                                       exclude_initial_births=False,
                                       initial_birth_tolerance=1e-9,
                                       n_time_bins=60, n_radius_bins=None,
                                       show=True, return_birth_df=False):
    """
    Plot birth radius as a function of birth time in physical units.

    The first observed row for each track is treated as that neuron's birth
    location. The PDF contains a scatter plot and a 2D count heatmap over birth
    time and birth radius, matching the per-animal birth-output plots.

    Parameters:
        df (pd.DataFrame): Tracking data with id_col, 't', and either 'r' or 'x'/'y'.
        plot_name (str): Name for saving the PDF, without extension.
        x_origin, y_origin (float): Origin used to compute radius from x/y.
        id_col (str): Column used to identify unique neurons.
        sample_size (int or None): If provided, randomly sample this many birth events.
        alpha (float): Scatter marker transparency.
        marker_size (float): Scatter marker size.
        show_spearman (bool): Whether to annotate Spearman correlation.
        animal_label (str or None): Optional label used in the plot title.
        exclude_initial_births (bool): Drop events at the earliest birth frame.
        initial_birth_tolerance (float): Tolerance for earliest-frame exclusion.
        n_time_bins (int): Maximum number of time bins for the heatmap.
        n_radius_bins (int or None): Number of radius bins for the heatmap.
        show (bool): Whether to display the figure.
        return_birth_df (bool): If True, return the birth-event table.
    """
    birth_df = _extract_birth_event_table(
        df,
        x_origin=x_origin,
        y_origin=y_origin,
        id_col=id_col,
        exclude_initial_births=exclude_initial_births,
        initial_birth_tolerance=initial_birth_tolerance,
    )
    n_initial_excluded = int(birth_df.attrs.get('n_initial_excluded', 0))

    if sample_size is not None and sample_size < len(birth_df):
        birth_df = birth_df.sample(n=sample_size).sort_values('birth_time_frame')

    t_frame = birth_df['birth_time_frame'].to_numpy(dtype=float)
    r_um = birth_df['birth_radius_um'].to_numpy(dtype=float)

    fig, (ax_scatter, ax_heatmap) = plt.subplots(
        2, 1,
        figsize=(10.0, 12.0),
        gridspec_kw={'height_ratios': [1.0, 1.0]},
    )
    panel_box_aspect = 1.5 / 2.5

    ax_scatter.scatter(
        t_frame, r_um, s=marker_size, alpha=alpha,
        color='tab:blue', edgecolors='none'
    )
    ax_scatter.set_box_aspect(panel_box_aspect)
    ax_scatter.set_ylabel('Birth radius from mouth (µm)', fontsize=12)
    ax_scatter.set_xlabel('Birth time (frames)', fontsize=12)
    title_prefix = f'{animal_label}: ' if animal_label else ''
    ax_scatter.set_title(f'{title_prefix}birth radius over time',
                         fontsize=14, fontweight='bold')
    ax_scatter.grid(alpha=0.25)

    summary = f'n births = {len(birth_df):,}'
    if n_initial_excluded:
        summary += f' ({n_initial_excluded:,} initial-frame cells excluded)'
    if show_spearman and len(t_frame) > 1:
        rho, p_value = spearmanr(t_frame, r_um)
        summary += f'\nSpearman ρ={rho:.3f}, p={p_value:.3g}'
    ax_scatter.text(
        0.02, 0.96, summary,
        transform=ax_scatter.transAxes,
        ha='left', va='top', fontsize=10,
        bbox=dict(facecolor='white', alpha=0.75, edgecolor='none')
    )

    unique_t = np.unique(t_frame)
    n_time_bins = min(int(n_time_bins), max(8, len(unique_t)))
    if n_radius_bins is None:
        n_radius_bins = min(45, max(8, int(np.sqrt(len(r_um)) * 2)))
    if np.nanmin(t_frame) == np.nanmax(t_frame):
        time_edges = np.array([
            np.nanmin(t_frame) - 0.5,
            np.nanmax(t_frame) + 0.5,
        ])
    else:
        time_edges = np.linspace(np.nanmin(t_frame), np.nanmax(t_frame), n_time_bins + 1)
    if np.nanmin(r_um) == np.nanmax(r_um):
        radius_edges = np.array([np.nanmin(r_um) - 0.5, np.nanmax(r_um) + 0.5])
    else:
        radius_edges = np.linspace(np.nanmin(r_um), np.nanmax(r_um), int(n_radius_bins) + 1)

    counts, xedges, yedges = np.histogram2d(t_frame, r_um, bins=[time_edges, radius_edges])
    mesh = ax_heatmap.pcolormesh(xedges, yedges, counts.T, cmap='viridis', shading='auto')
    cbar = fig.colorbar(mesh, ax=ax_heatmap)
    cbar.set_label('Birth count (cells)')
    ax_heatmap.set_box_aspect(panel_box_aspect)
    ax_heatmap.set_xlabel('Birth time (frames)', fontsize=12)
    ax_heatmap.set_ylabel('Birth radius from mouth (µm)', fontsize=12)
    ax_heatmap.set_title('Birth-radius distribution by time',
                         fontsize=14, fontweight='bold')

    plt.tight_layout()
    Path(f'{plot_name}.pdf').parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(f'{plot_name}.pdf', dpi=300, bbox_inches='tight')
    if show:
        plt.show()
    else:
        plt.close(fig)

    if return_birth_df:
        return birth_df


def plot_overall_birth_radial_distribution(
        df,
        plot_name='birth_radius_distribution',
        x_origin=2228.9666272264203,
        y_origin=2114.1771551266697,
        id_col='track_id',
        bins=None,
        show_kde=True,
        animal_label=None,
        exclude_initial_births=False,
        initial_birth_tolerance=1e-9,
        show=True,
        return_birth_df=False):
    """
    Plot the aggregate distribution of birth radii over all birth times.

    Radius is reported in microns. As in the time-dependent plot, the first
    observed row for each track defines the birth location.
    """
    birth_df = _extract_birth_event_table(
        df,
        x_origin=x_origin,
        y_origin=y_origin,
        id_col=id_col,
        exclude_initial_births=exclude_initial_births,
        initial_birth_tolerance=initial_birth_tolerance,
    )
    n_initial_excluded = int(birth_df.attrs.get('n_initial_excluded', 0))
    r_um = birth_df['birth_radius_um'].to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(8, 5.5))
    if bins is None:
        bins = min(35, max(10, int(np.sqrt(len(r_um)))))
    ax.hist(
        r_um,
        bins=bins,
        density=True,
        alpha=0.45,
        color='tab:blue',
        edgecolor='white',
        linewidth=0.8,
        label='Birth radii',
    )

    if show_kde and len(r_um) > 1 and np.nanstd(r_um) > 0:
        x_grid = np.linspace(np.nanmin(r_um), np.nanmax(r_um), 300)
        kde = gaussian_kde(r_um)
        ax.plot(x_grid, kde(x_grid), color='tab:blue', lw=2.0, label='KDE')

    median = float(np.nanmedian(r_um))
    ax.axvline(
        median, color='tab:red', lw=1.6, ls='--',
        label=f'median = {median:.1f} µm'
    )

    summary = f'n births = {len(r_um):,}'
    if n_initial_excluded:
        summary += f'\ninitial-frame cells excluded = {n_initial_excluded:,}'
    summary += (
        f'\nmean = {np.nanmean(r_um):.1f} µm'
        f'\nIQR = {np.nanpercentile(r_um, 25):.1f}-'
        f'{np.nanpercentile(r_um, 75):.1f} µm'
    )
    ax.text(
        0.98, 0.96, summary,
        transform=ax.transAxes,
        ha='right', va='top', fontsize=10,
        bbox=dict(facecolor='white', edgecolor='none', alpha=0.78),
    )

    title_prefix = f'{animal_label}: ' if animal_label else ''
    ax.set_xlabel('Birth radius from mouth (µm)', fontsize=12)
    ax.set_ylabel('Probability density (µm$^{-1}$)', fontsize=12)
    ax.set_title(f'{title_prefix}birth-radius distribution (all birth times)',
                 fontsize=14, fontweight='bold')
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, loc='upper left')

    plt.tight_layout()
    Path(f'{plot_name}.pdf').parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(f'{plot_name}.pdf', dpi=300, bbox_inches='tight')
    if show:
        plt.show()
    else:
        plt.close(fig)

    if return_birth_df:
        return birth_df


def extract_birth_times(df, id_col='track_id', t_col='t'):
    """
    First observation time per track (neuron birth time in frame units).

    Returns:
        np.ndarray: sorted birth times (one value per neuron; duplicates allowed
        when several neurons appear in the same frame).
    """
    if id_col not in df.columns:
        raise ValueError(f"DataFrame must contain '{id_col}' column")
    if t_col not in df.columns:
        raise ValueError(f"DataFrame must contain '{t_col}' column")
    birth_df = df.sort_values(t_col).groupby(id_col, sort=False).first().reset_index()
    t = pd.to_numeric(birth_df[t_col], errors='coerce').to_numpy(dtype=float)
    t = t[np.isfinite(t)]
    return np.sort(t)


def fit_birth_intensity_inhomogeneous_poisson(
        df=None,
        input_csv=None,
        id_col='track_id',
        t_col='t',
        method='histogram',
        n_time_bins=80,
        bandwidth=None,
        poly_degree=2,
        spline_degree=3,
        spline_n_basis=6,
        spline_penalty=0.1,
        x_origin=2228.9666272264203,
        y_origin=2114.1771551266697,
        exclude_initial_births=False,
        initial_birth_tolerance=1e-9,
        n_eval=512,
        t_min=None,
        t_max=None,
        print_summary=True):
    """
    Treat neuron births as a 1D inhomogeneous Poisson process on the time axis
    (continuous time in the same units as ``t``). Each neuron's birth is one
    event at its first ``t``. Several neurons born in the same frame contribute
    multiple events at that time (superposition).

    **Histogram (piecewise constant)** — maximum likelihood on equal-width bins:
    in bin k of width Δt, intensity λ̂_k = N_k / Δt (births per unit time).

    **Kernel** — smoothed intensity λ̂(t) = Σ_i (1/h) φ((t - t_i)/h) with φ the
    standard normal pdf; integrates approximately to the total event count when
    the window is wide relative to h.

    **Parametric (spline)** — radial/time model
    λ(r,θ,t) = λ0(t) * exp(-(r-r*(t))^2/(2σ^2)) * h(θ,t), with h(θ,t)=1.
    λ0(t) and r*(t) are represented with spline bases in time; σ is a constant.

    **Parametric (RBF)** — same radial/time model, but λ0(t) and r*(t) are
    represented using Gaussian RBF bases in normalized time.

    **Parametric (poly)** — same radial/time model, but λ0(t) and r*(t) are
    represented using global polynomial functions in normalized time.

    Parameters:
        df (pd.DataFrame or None): Tracking data with id_col and t_col.
        input_csv (str or None): If set and df is None, load this CSV.
        id_col (str): Neuron id column.
        t_col (str): Time / frame column.
        method (str): 'histogram', 'kernel', 'parametric', 'parametric_rbf',
            or 'parametric_poly'.
        n_time_bins (int): Number of equal-width bins for ``histogram``.
        bandwidth (float or None): Gaussian bandwidth for ``kernel``; if None,
            uses a simple Gaussian reference rule 1.06 σ n^(-1/5) on birth times.
        poly_degree (int): Degree used for method='parametric_poly'.
        spline_degree (int): Spline degree for λ0(t) and r*(t).
        spline_n_basis (int): Number of spline basis functions for time splines.
        spline_penalty (float): Ridge penalty on second differences of spline coeffs.
        x_origin, y_origin (float): Origin used to compute birth radius when only
            x/y are available.
        exclude_initial_births (bool): If True, drop births at the earliest
            observed birth time (preexisting-at-start cells).
        initial_birth_tolerance (float): Tolerance for earliest-time exclusion.
        n_eval (int): Number of grid points for ``kernel`` output.
        t_min, t_max (float or None): Observation window; default is data range.
        print_summary (bool): Print n, T, and integrated intensity check.

    Returns:
        dict with:
            - 'birth_times': sorted event times (np.ndarray)
            - 'n_events': number of neurons / events
            - 't_min', 't_max': window used
            - 'method': str
            For method 'histogram':
            - 't_center': bin centers
            - 'intensity': λ̂ per bin (births per unit time)
            - 'intensity_se': asymptotic SE sqrt(N_k / Δt²) per bin
            - 'bin_edges': histogram edges
            - 'counts': event counts per bin
            For method 'kernel':
            - 't_eval': evaluation grid
            - 'intensity': λ̂(t) on the grid
            - 'bandwidth': h used
            For method 'parametric', 'parametric_rbf', or 'parametric_poly':
            - 't_eval': evaluation grid
            - 'intensity': fitted λ̂0(t) (time-marginal scale used for simulation)
            - 'lambda0': same as intensity
            - 'r_star': fitted r*(t)
            - 'sigma': fitted constant σ
            - basis metadata:
              - spline: 'spline_degree', 'spline_n_basis', 'spline_penalty'
              - rbf: 'rbf_n_centers', 'rbf_centers_u', 'rbf_width_u'
              - poly: 'poly_degree', 'spline_penalty'
            - 'success': optimizer success flag
            - 'message': optimizer status string
    """
    if (df is None) == (input_csv is None):
        raise ValueError("Provide exactly one of df or input_csv")
    if df is None:
        df = pd.read_csv(input_csv)

    birth_times = extract_birth_times(df, id_col=id_col, t_col=t_col)
    preexisting_t0 = float(np.min(birth_times))
    n_excluded_initial = 0
    if exclude_initial_births:
        keep = birth_times > (preexisting_t0 + float(initial_birth_tolerance))
        n_excluded_initial = int(np.sum(~keep))
        birth_times = birth_times[keep]

    n_events = int(birth_times.size)
    if n_events < 1:
        raise ValueError("No birth times found after filtering")

    t_lo = float(np.min(birth_times)) if t_min is None else float(t_min)
    t_hi = float(np.max(birth_times)) if t_max is None else float(t_max)
    if t_hi < t_lo:
        raise ValueError("t_max must be >= t_min")
    span = t_hi - t_lo
    if span <= 0:
        span = 1.0
        t_hi = t_lo + span

    method = method.lower().strip()
    out = {
        'birth_times': birth_times,
        'n_events': n_events,
        'n_excluded_initial': int(n_excluded_initial),
        'exclude_initial_births': bool(exclude_initial_births),
        't_min': t_lo,
        't_max': t_hi,
        'method': method,
    }

    if method == 'histogram':
        if n_time_bins < 1:
            raise ValueError("n_time_bins must be >= 1")
        edges = np.linspace(t_lo, t_hi, n_time_bins + 1)
        counts, _ = np.histogram(birth_times, bins=edges)
        dt = np.diff(edges)
        intensity = counts.astype(float) / dt
        intensity_se = np.sqrt(np.clip(counts.astype(float), 0, np.inf)) / dt
        t_center = (edges[:-1] + edges[1:]) / 2
        out.update({
            't_center': t_center,
            'intensity': intensity,
            'intensity_se': intensity_se,
            'bin_edges': edges,
            'counts': counts,
        })
        integral = float(np.sum(intensity * dt))
    elif method == 'kernel':
        if bandwidth is None:
            sigma = float(np.std(birth_times))
            if sigma <= 0 or not np.isfinite(sigma):
                sigma = span / 10.0
            h = 1.06 * sigma * (n_events ** (-0.2))
            h = max(h, span / n_events * 0.5) if n_events > 1 else max(h, span * 0.05)
        else:
            h = float(bandwidth)
            if h <= 0:
                raise ValueError("bandwidth must be > 0")

        t_eval = np.linspace(t_lo, t_hi, int(n_eval))
        z = (t_eval[:, None] - birth_times[None, :]) / h
        lam = (1.0 / (h * np.sqrt(2.0 * np.pi))) * np.exp(-0.5 * z ** 2)
        intensity = lam.sum(axis=1)
        out.update({
            't_eval': t_eval,
            'intensity': intensity,
            'bandwidth': h,
        })
        integral = _trapz_compat(intensity, t_eval)
    elif method in {'parametric', 'parametric_rbf', 'parametric_poly'}:
        if n_time_bins < 2:
            raise ValueError("n_time_bins must be >= 2 for parametric fitting")
        if spline_penalty < 0:
            raise ValueError("spline_penalty must be >= 0")

        birth_rows = df.sort_values(t_col).groupby(id_col, sort=False).first().reset_index()
        t_birth = pd.to_numeric(birth_rows[t_col], errors='coerce').to_numpy(dtype=float)
        if 'r' in birth_rows.columns:
            r_birth = pd.to_numeric(birth_rows['r'], errors='coerce').to_numpy(dtype=float)
        elif {'x', 'y'}.issubset(birth_rows.columns):
            r_birth, _ = convert_to_polar(
                birth_rows['x'].to_numpy(dtype=float),
                birth_rows['y'].to_numpy(dtype=float),
                x_origin=x_origin,
                y_origin=y_origin,
            )
        else:
            raise ValueError("Parametric model requires birth radius data ('r' or 'x'/'y').")

        finite = np.isfinite(t_birth) & np.isfinite(r_birth)
        t_birth = t_birth[finite]
        r_birth = r_birth[finite]
        if exclude_initial_births:
            keep_evt = t_birth > (preexisting_t0 + float(initial_birth_tolerance))
            t_birth = t_birth[keep_evt]
            r_birth = r_birth[keep_evt]
        if len(t_birth) < 2:
            raise ValueError("Need at least 2 finite birth events for parametric fitting")

        in_window = (t_birth >= t_lo) & (t_birth <= t_hi)
        t_birth = t_birth[in_window]
        r_birth = r_birth[in_window]
        if len(t_birth) < 2:
            raise ValueError("No birth events fall inside [t_min, t_max]")

        def _spline_knots(n_b, degree):
            n_internal = n_b - degree - 1
            if n_internal > 0:
                internal = np.linspace(0.0, 1.0, n_internal + 2)[1:-1]
                return np.concatenate([
                    np.zeros(degree + 1),
                    internal,
                    np.ones(degree + 1),
                ])
            return np.concatenate([np.zeros(degree + 1), np.ones(degree + 1)])

        def _build_bspline_design(u_vals, n_b, degree, knots):
            u_vals = np.clip(np.asarray(u_vals, dtype=float), 0.0, 1.0)
            basis = np.zeros((len(u_vals), n_b), dtype=float)
            for j in range(n_b):
                c = np.zeros(n_b, dtype=float)
                c[j] = 1.0
                spl = BSpline(knots, c, degree, extrapolate=False)
                col = spl(u_vals)
                basis[:, j] = np.nan_to_num(col, nan=0.0, posinf=0.0, neginf=0.0)
            return basis

        def _build_poly_design(u_vals, degree):
            u_vals = np.clip(np.asarray(u_vals, dtype=float), 0.0, 1.0)
            return np.column_stack([u_vals ** k for k in range(degree + 1)])

        def _build_rbf_design(u_vals, centers_u, width_u):
            u_vals = np.clip(np.asarray(u_vals, dtype=float), 0.0, 1.0)
            cols = [np.ones_like(u_vals, dtype=float)]
            for c in centers_u:
                cols.append(np.exp(-0.5 * ((u_vals - c) / width_u) ** 2))
            return np.column_stack(cols)

        t_grid = np.linspace(t_lo, t_hi, max(int(n_eval), 256))
        u_evt = (t_birth - t_lo) / span
        u_grid = (t_grid - t_lo) / span

        basis_meta = {}
        D2 = np.zeros((0, 0), dtype=float)

        if method == 'parametric':
            deg = int(spline_degree)
            n_basis = int(spline_n_basis)
            if deg < 1:
                raise ValueError("spline_degree must be >= 1")
            if n_basis <= deg:
                raise ValueError("spline_n_basis must be > spline_degree")
            spline_knots = _spline_knots(n_basis, deg)
            B_evt = _build_bspline_design(u_evt, n_basis, deg, spline_knots)
            B_grid = _build_bspline_design(u_grid, n_basis, deg, spline_knots)
            basis_meta.update({
                'spline_knots': spline_knots,
                'spline_degree': deg,
                'spline_n_basis': n_basis,
                'spline_penalty': float(spline_penalty),
            })
            D2 = np.diff(np.eye(n_basis), n=2, axis=0) if n_basis > 2 else np.zeros((0, n_basis))
        elif method == 'parametric_poly':
            deg = int(poly_degree)
            if deg < 1:
                raise ValueError("poly_degree must be >= 1 for method='parametric_poly'")
            B_evt = _build_poly_design(u_evt, deg)
            B_grid = _build_poly_design(u_grid, deg)
            n_basis = B_evt.shape[1]
            basis_meta.update({
                'poly_degree': deg,
                'spline_penalty': float(spline_penalty),
            })
            D2 = np.diff(np.eye(n_basis), n=2, axis=0) if n_basis > 2 else np.zeros((0, n_basis))
        else:  # method == 'parametric_rbf'
            n_centers = max(int(spline_n_basis), 3)
            centers_u = np.linspace(0.0, 1.0, n_centers)
            width_u = 1.25 / max(n_centers - 1, 1)
            B_evt = _build_rbf_design(u_evt, centers_u, width_u)
            B_grid = _build_rbf_design(u_grid, centers_u, width_u)
            n_basis = B_evt.shape[1]
            basis_meta.update({
                'rbf_n_centers': n_centers,
                'rbf_centers_u': centers_u,
                'rbf_width_u': float(width_u),
                'spline_penalty': float(spline_penalty),
            })
            D2 = np.diff(np.eye(n_basis), n=2, axis=0) if n_basis > 2 else np.zeros((0, n_basis))

        edges = np.linspace(t_lo, t_hi, int(n_time_bins) + 1)
        counts, _ = np.histogram(t_birth, bins=edges)
        dt = np.diff(edges)
        centers = 0.5 * (edges[:-1] + edges[1:])
        u_centers = (centers - t_lo) / span
        if method == 'parametric':
            B_bin = _build_bspline_design(
                u_centers, n_basis, basis_meta['spline_degree'], basis_meta['spline_knots']
            )
        elif method == 'parametric_poly':
            B_bin = _build_poly_design(u_centers, basis_meta['poly_degree'])
        else:
            B_bin = _build_rbf_design(
                u_centers, basis_meta['rbf_centers_u'], basis_meta['rbf_width_u']
            )

        penalty_weight = float(spline_penalty)
        grid_w = np.zeros(len(t_grid), dtype=float)
        grid_w[0] = 0.5 * (t_grid[1] - t_grid[0])
        grid_w[-1] = 0.5 * (t_grid[-1] - t_grid[-2])
        if len(t_grid) > 2:
            grid_w[1:-1] = 0.5 * (t_grid[2:] - t_grid[:-2])

        mean_rate = max(len(t_birth) / span, 1e-9)
        a0 = np.zeros(n_basis, dtype=float)
        a0[0] = np.log(mean_rate)
        b0 = np.zeros(n_basis, dtype=float)
        b0[0] = float(np.mean(r_birth))
        sigma0 = float(np.std(r_birth))
        sigma0 = max(sigma0, 1e-3)
        p0 = np.concatenate([a0, b0, np.array([np.log(sigma0)], dtype=float)])

        def _nll_and_grad(params):
            a = params[:n_basis]
            b = params[n_basis:2 * n_basis]
            log_sigma = params[-1]
            sigma = np.exp(np.clip(log_sigma, -20.0, 20.0))
            sigma2 = sigma ** 2

            log_lambda_evt = B_evt @ a
            lambda_grid = np.exp(np.clip(B_grid @ a, -60.0, 60.0))
            integral_lambda = _trapz_compat(lambda_grid, t_grid)
            grad_a_integral = B_grid.T @ (lambda_grid * grid_w)

            r_star_evt = B_evt @ b
            resid = r_birth - r_star_evt
            radial_term = 0.5 * (resid / sigma) ** 2 + np.log(sigma)

            # Time-count term improves stability for lambda0(t) shape.
            log_lambda_bin = B_bin @ a
            mu_bin = np.exp(np.clip(log_lambda_bin, -60.0, 60.0)) * dt
            count_term = np.sum(mu_bin - counts * np.log(np.maximum(mu_bin, 1e-300)))
            grad_a_count = B_bin.T @ (mu_bin - counts)

            penalty = 0.0
            grad_a_pen = np.zeros_like(a)
            grad_b_pen = np.zeros_like(b)
            if D2.shape[0] > 0 and penalty_weight > 0:
                penalty = penalty_weight * (
                    np.sum((D2 @ a) ** 2) + np.sum((D2 @ b) ** 2)
                )
                grad_a_pen = 2.0 * penalty_weight * (D2.T @ (D2 @ a))
                grad_b_pen = 2.0 * penalty_weight * (D2.T @ (D2 @ b))

            nll = float(
                integral_lambda - np.sum(log_lambda_evt) + np.sum(radial_term)
                + count_term + penalty
            )
            grad_a = grad_a_integral - np.sum(B_evt, axis=0) + grad_a_count + grad_a_pen
            grad_b = B_evt.T @ ((r_star_evt - r_birth) / sigma2) + grad_b_pen
            grad_log_sigma = float(np.sum(1.0 - (resid ** 2) / sigma2))
            grad = np.concatenate([grad_a, grad_b, np.array([grad_log_sigma], dtype=float)])
            return nll, grad

        def _nll(params):
            return _nll_and_grad(params)[0]

        def _grad(params):
            return _nll_and_grad(params)[1]

        res = minimize(
            _nll,
            p0,
            method='L-BFGS-B',
            jac=_grad,
            options={'maxiter': 5000, 'maxfun': 8000, 'gtol': 1e-4}
        )
        p_hat = res.x
        a_hat = p_hat[:n_basis]
        b_hat = p_hat[n_basis:2 * n_basis]
        sigma_hat = float(np.exp(np.clip(p_hat[-1], -20.0, 20.0)))

        lambda0_eval = np.exp(np.clip(B_grid @ a_hat, -60.0, 60.0))
        r_star_eval = B_grid @ b_hat

        out.update({
            't_eval': t_grid,
            'intensity': lambda0_eval,
            'lambda0': lambda0_eval,
            'r_star': r_star_eval,
            'sigma': sigma_hat,
            'lambda0_coef': a_hat,
            'r_star_coef': b_hat,
            'u_t_min': 0.0,
            'u_t_max': 1.0,
            't_norm_min': t_lo,
            't_norm_max': t_hi,
            'success': bool(res.success),
            'message': str(res.message),
            'fit_bin_edges': edges,
            'fit_counts': counts,
            **basis_meta,
        })
        integral = _trapz_compat(lambda0_eval, t_grid)
    else:
        raise ValueError(
            "method must be 'histogram', 'kernel', 'parametric', "
            "'parametric_rbf', or 'parametric_poly'"
        )

    out['integrated_intensity'] = integral
    if print_summary:
        print(f"NHPP fit: n_events={n_events}, window=[{t_lo:g}, {t_hi:g}], "
              f"span={span:g}, method={method}")
        print(f"  ∫λ̂ dt ≈ {integral:.3f} (expect ~{n_events} for consistent estimator)")
        if method in {'parametric', 'parametric_rbf', 'parametric_poly'}:
            print(f"  sigma ≈ {out['sigma']:.3f}, success={out['success']}")

    return out


def plot_birth_intensity_fit(fit_result, plot_name='birth_intensity_nhpp',
                             show_events=False, figsize=(9, 5)):
    """
    Plot intensity from fit_birth_intensity_inhomogeneous_poisson.

    Parameters:
        fit_result (dict): Return value from fit_birth_intensity_inhomogeneous_poisson.
        plot_name (str): Output PDF basename.
        show_events (bool): If True, rug plot of birth times on the x-axis.
        figsize (tuple): Figure size.
    """
    method = fit_result['method']
    fig, ax = plt.subplots(1, 1, figsize=figsize)
    rate_scale = 1.0 / FRAME_TO_MINUTES

    if method == 'histogram':
        t = _frame_to_min(fit_result['t_center'])
        y = np.asarray(fit_result['intensity'], dtype=float) * rate_scale
        se = np.asarray(fit_result['intensity_se'], dtype=float) * rate_scale
        width = np.diff(_frame_to_min(fit_result['bin_edges'])).mean()
        ax.bar(t, y, width=width,
               align='center', alpha=0.75, color='tab:blue', edgecolor='none',
               label='piecewise λ̂ (MLE bins)')
        ax.errorbar(t, y, yerr=se, fmt='none', ecolor='k', capsize=2, alpha=0.4)
    elif method == 'kernel':
        ax.plot(_frame_to_min(fit_result['t_eval']), np.asarray(fit_result['intensity'], dtype=float) * rate_scale, color='tab:blue',
                lw=2, label=f"kernel λ̂ (h={fit_result['bandwidth']:.4g})")
    elif method in {'parametric', 'parametric_rbf', 'parametric_poly'}:
        if method == 'parametric':
            if 'spline_degree' in fit_result and 'spline_n_basis' in fit_result:
                label = ("parametric λ̂0(t) spline "
                         f"(deg={fit_result['spline_degree']}, n={fit_result['spline_n_basis']})")
            else:
                label = "parametric λ̂0(t) spline"
        elif method == 'parametric_rbf':
            if 'rbf_n_centers' in fit_result:
                label = f"parametric λ̂0(t) rbf (n={fit_result['rbf_n_centers']})"
            else:
                label = "parametric λ̂0(t) rbf"
        else:
            if 'poly_degree' in fit_result:
                label = f"parametric λ̂0(t) poly (deg={fit_result['poly_degree']})"
            else:
                label = "parametric λ̂0(t) poly"
        if 'success' in fit_result and not fit_result['success']:
            label += " [optimizer warning]"
        ax.plot(_frame_to_min(fit_result['t_eval']), np.asarray(fit_result['intensity'], dtype=float) * rate_scale, color='tab:blue',
                lw=2, label=label)
    else:
        raise ValueError(f"Unknown method {method!r}")

    if show_events:
        y0 = 0.0
        if method == 'histogram':
            y0 = 0.0
        elif method == 'kernel':
            y0 = np.min(np.asarray(fit_result['intensity'], dtype=float) * rate_scale) * 0.02
        ax.plot(_frame_to_min(fit_result['birth_times']), np.full_like(fit_result['birth_times'], y0),
                '|', color='gray', alpha=0.35, markersize=8, label='births')

    ax.set_xlabel('Time (minutes)', fontsize=12)
    ax.set_ylabel('Intensity λ(t) (births / minute)', fontsize=12)
    ax.set_title('Inhomogeneous Poisson birth intensity', fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=9)
    ax.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(f'{plot_name}.pdf', dpi=300, bbox_inches='tight')
    plt.show()


def export_parametric_birth_fit_plots(
        fit_result,
        observed_df,
        out_dir,
        method_tag=None,
        exclude_initial_births=False,
        random_seed=0,
        disk_radius=2111.0,
        x_origin=2228.9666272264203,
        y_origin=2114.1771551266697,
        r0=220.252994495122,
        nn_hist_bins=30):
    """
    Export standard plot/CSV outputs for fitted parametric birth models.

    This helper centralizes the notebook plotting workflow for parametric birth
    fits (spline/poly/rbf):
    1) λ0(t) plot
    2) r*(t) ± σ band plot
    3) λ(r,t) heatmap
    4) qualitative data-vs-simulation comparison PDFs
    5) simulated births CSV

    Returns:
        dict with:
            - 'cmp_out': return value from plot_parametric_fit_qualitative_comparison
            - 'paths': dict of generated output paths
            - 'method_tag': method label used in filenames
    """
    if fit_result is None:
        raise ValueError("fit_result is required")
    if observed_df is None:
        raise ValueError("observed_df is required")

    method_tag = str(method_tag or fit_result.get('method', 'parametric'))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    lambda0_plot = out_dir / f'birth_lambda0_{method_tag}'
    rstar_plot = out_dir / f'birth_rstar_sigma_band_{method_tag}'
    heatmap_plot = out_dir / f'birth_lambda_rt_heatmap_{method_tag}'
    qual_base = out_dir / f'{method_tag}_vs_data'
    sim_csv = out_dir / f'{method_tag}_simulated_births.csv'

    # 1) lambda0(t)
    plot_birth_intensity_fit(
        fit_result,
        plot_name=str(lambda0_plot),
        show_events=True,
    )

    # 2) r*(t) with +/-sigma
    t = _frame_to_min(np.asarray(fit_result['t_eval'], dtype=float))
    r_star = _px_to_um(np.asarray(fit_result['r_star'], dtype=float))
    sigma = float(_px_to_um(float(fit_result['sigma'])))
    plt.figure(figsize=(9, 5))
    plt.plot(t, r_star, lw=2, label='r*(t)')
    plt.fill_between(t, r_star - sigma, r_star + sigma, alpha=0.25, label='r*(t) ± σ')
    plt.xlabel('Time (minutes)')
    plt.ylabel('Radius (µm)')
    title = f'Fitted radial center and spread ({method_tag})'
    if bool(exclude_initial_births):
        title += ' (initial births excluded)'
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f'{rstar_plot}.pdf', dpi=300, bbox_inches='tight')
    plt.close()

    # 3) lambda(r,t) heatmap
    r_grid = np.linspace(0, float(np.max(r_star + 3 * sigma)), 200)
    lam_rt = (np.asarray(fit_result['lambda0'], dtype=float) / FRAME_TO_MINUTES)[None, :] * np.exp(
        -0.5 * ((r_grid[:, None] - r_star[None, :]) / sigma) ** 2
    )
    plt.figure(figsize=(9, 5))
    plt.imshow(
        lam_rt,
        aspect='auto',
        origin='lower',
        extent=[t.min(), t.max(), r_grid.min(), r_grid.max()],
    )
    plt.colorbar(label='lambda(r,t) (births/minute)')
    plt.xlabel('Time (minutes)')
    plt.ylabel('Radius (µm)')
    plt.title(f'Fitted spatiotemporal intensity ({method_tag})')
    plt.tight_layout()
    plt.savefig(f'{heatmap_plot}.pdf', dpi=300, bbox_inches='tight')
    plt.close()

    # 4) qualitative comparison (birth radial + NN KDE)
    cmp_out = plot_parametric_fit_qualitative_comparison(
        observed_df=observed_df,
        fit_result=fit_result,
        n_neurons=int(fit_result['n_events']),
        random_seed=int(random_seed),
        disk_radius=float(disk_radius),
        x_origin=float(x_origin),
        y_origin=float(y_origin),
        r0=float(r0),
        base_plot_name=str(qual_base),
        nn_hist_bins=int(nn_hist_bins),
        exclude_initial_births=bool(exclude_initial_births),
    )

    # 5) simulated births CSV
    cmp_out['sim_df'].to_csv(sim_csv, index=False)

    return {
        'cmp_out': cmp_out,
        'paths': {
            'lambda0_plot_pdf': f'{lambda0_plot}.pdf',
            'rstar_sigma_plot_pdf': f'{rstar_plot}.pdf',
            'lambda_rt_heatmap_pdf': f'{heatmap_plot}.pdf',
            'qualitative_birth_radial_data_pdf': f'{qual_base}_birth_radial_data.pdf',
            'qualitative_birth_radial_sim_pdf': f'{qual_base}_birth_radial_sim.pdf',
            'qualitative_nn_kde_pdf': f'{qual_base}_nn_kde.pdf',
            'simulated_births_csv': str(sim_csv),
        },
        'method_tag': method_tag,
    }


def sample_birth_times_from_intensity_fit(fit_result, n_events=None, random_seed=None,
                                          discrete_time=True):
    """
    Sample NHPP birth times from a fitted intensity curve on ``fit_result['t_eval']``.

    Sampling is conditional on event count when ``n_events`` is provided. If not,
    count is drawn as Poisson(∫ λ(t) dt).
    """
    if 't_eval' not in fit_result or 'intensity' not in fit_result:
        raise ValueError("fit_result must contain 't_eval' and 'intensity'")

    t_eval = np.asarray(fit_result['t_eval'], dtype=float)
    intensity = np.asarray(fit_result['intensity'], dtype=float)
    if t_eval.ndim != 1 or intensity.ndim != 1 or len(t_eval) != len(intensity):
        raise ValueError("t_eval and intensity must be 1D arrays of equal length")
    if len(t_eval) < 2:
        raise ValueError("t_eval must contain at least 2 points")
    if np.any(intensity < 0):
        raise ValueError("intensity must be non-negative")

    rng = np.random.default_rng(random_seed)
    total_intensity = _trapz_compat(intensity, t_eval)
    if n_events is None:
        n = int(rng.poisson(max(total_intensity, 0.0)))
    else:
        n = int(n_events)
        if n < 0:
            raise ValueError("n_events must be >= 0")
    if n == 0:
        return np.array([], dtype=int if discrete_time else float)

    # Piecewise-linear CDF from intensity samples.
    dt = np.diff(t_eval)
    avg_lam = 0.5 * (intensity[:-1] + intensity[1:])
    mass = avg_lam * dt
    cdf = np.cumsum(mass)
    cdf_total = float(cdf[-1])
    if cdf_total <= 0:
        # Fallback: uniform over time window if fit is numerically flat zero.
        samples = rng.uniform(t_eval[0], t_eval[-1], size=n)
    else:
        u = np.sort(rng.random(n) * cdf_total)
        idx = np.searchsorted(cdf, u, side='right')
        idx = np.clip(idx, 0, len(dt) - 1)
        left_cum = np.zeros_like(u)
        valid = idx > 0
        left_cum[valid] = cdf[idx[valid] - 1]
        frac = (u - left_cum) / np.maximum(mass[idx], 1e-300)
        samples = t_eval[idx] + frac * dt[idx]

    samples = np.sort(samples)
    if discrete_time:
        return np.rint(samples).astype(int)
    return samples


def simulate_neuron_births_from_intensity_fit(
        fit_result,
        n_neurons=None,
        disk_radius=2111.0,
        n_candidates=1000,
        x_origin=0.0,
        y_origin=0.0,
        random_seed=None,
        use_neighbor_distance=False,
        min_separation=0,
        weight_neighbor=1.0,
        weight_origin=1.0,
        max_attempts=10,
        max_neighbor_radial_distance=None,
        maximize_origin_distance=False,
        r0=220.252994495122,
        pre_existing_df=None,
        discrete_time=True):
    """
    Simulate neuron positions with ``simulate_neuron_births`` and replace its default
    triangular birth schedule with birth times sampled from a fitted NHPP intensity.
    """
    # 1) Sample birth times from the fitted intensity.
    sampled_birth_times = sample_birth_times_from_intensity_fit(
        fit_result=fit_result,
        n_events=n_neurons,
        random_seed=random_seed,
        discrete_time=discrete_time,
    )
    n_new = int(len(sampled_birth_times))
    if n_new == 0:
        if pre_existing_df is None:
            return pd.DataFrame(columns=['track_id', 't', 'x', 'y'])
        return pre_existing_df.copy()

    # 2) Reuse existing spatial placement logic.
    sim_df = simulate_neuron_births(
        n_neurons=n_new,
        disk_radius=disk_radius,
        n_candidates=n_candidates,
        x_origin=x_origin,
        y_origin=y_origin,
        random_seed=random_seed,
        use_neighbor_distance=use_neighbor_distance,
        min_separation=min_separation,
        weight_neighbor=weight_neighbor,
        weight_origin=weight_origin,
        max_attempts=max_attempts,
        max_neighbor_radial_distance=max_neighbor_radial_distance,
        maximize_origin_distance=maximize_origin_distance,
        r0=r0,
        pre_existing_df=pre_existing_df,
    )

    pre_ids = set()
    if pre_existing_df is not None and len(pre_existing_df) > 0:
        pre_ids = set(pre_existing_df['track_id'].astype(int).unique())

    new_birth_rows = (
        sim_df.loc[~sim_df['track_id'].astype(int).isin(pre_ids)]
        .sort_values(['track_id', 't'])
        .groupby('track_id', as_index=False)
        .first()[['track_id', 'x', 'y']]
        .sort_values('track_id')
        .reset_index(drop=True)
    )

    if len(new_birth_rows) != n_new:
        raise RuntimeError("Unexpected mismatch in number of newly simulated tracks")

    # 3) Build new tracking table with sampled birth schedule.
    birth_times_sorted = np.sort(sampled_birth_times)
    t_end = int(np.max(birth_times_sorted))
    if pre_existing_df is not None and len(pre_existing_df) > 0:
        t_end = max(t_end, int(np.max(pre_existing_df['t'].values)))

    new_records = []
    for i, row in new_birth_rows.iterrows():
        tid = int(row['track_id'])
        x = float(row['x'])
        y = float(row['y'])
        t_birth = int(birth_times_sorted[i])
        for t in range(t_birth, t_end + 1):
            new_records.append({'track_id': tid, 't': t, 'x': x, 'y': y})
    new_df = pd.DataFrame(new_records)

    if pre_existing_df is None or len(pre_existing_df) == 0:
        return new_df.sort_values(['t', 'track_id']).reset_index(drop=True)
    return pd.concat([pre_existing_df.copy(), new_df], ignore_index=True) \
        .sort_values(['t', 'track_id']).reset_index(drop=True)


def _extract_birth_time_radius(df, id_col='track_id',
                               x_origin=2228.9666272264203, y_origin=2114.1771551266697):
    if id_col not in df.columns:
        raise ValueError(f"DataFrame must contain '{id_col}' column")
    if 't' not in df.columns:
        raise ValueError("DataFrame must contain 't' column")
    birth_df = df.sort_values('t').groupby(id_col).first().reset_index()
    if 'r' in birth_df.columns:
        r = pd.to_numeric(birth_df['r'], errors='coerce').to_numpy(dtype=float)
    elif {'x', 'y'}.issubset(birth_df.columns):
        r, _ = convert_to_polar(
            birth_df['x'].to_numpy(dtype=float),
            birth_df['y'].to_numpy(dtype=float),
            x_origin=x_origin,
            y_origin=y_origin,
        )
    else:
        raise ValueError("DataFrame must contain 'r' or 'x'/'y' columns")
    t = pd.to_numeric(birth_df['t'], errors='coerce').to_numpy(dtype=float)
    valid = np.isfinite(t) & np.isfinite(r)
    return t[valid], r[valid]


def simulate_neuron_births_direct_parametric_fit(
        fit_result,
        n_neurons=None,
        disk_radius=2111.0,
        x_origin=2228.9666272264203,
        y_origin=2114.1771551266697,
        r0=220.252994495122,
        random_seed=None,
        pre_existing_df=None,
        discrete_time=True):
    """
    Simulate births directly from the fitted parametric model:
    λ(r,t)=λ0(t)*exp(-(r-r*(t))^2/(2σ^2)), with uniform angle.
    """
    required = {'t_eval', 'lambda0', 'r_star', 'sigma'}
    missing = [k for k in required if k not in fit_result]
    if missing:
        raise ValueError(f"fit_result missing keys for direct parametric simulation: {missing}")
    if disk_radius <= 0:
        raise ValueError("disk_radius must be > 0")
    if r0 < 0 or r0 >= disk_radius:
        raise ValueError("r0 must satisfy 0 <= r0 < disk_radius")

    rng = np.random.default_rng(random_seed)
    birth_times = sample_birth_times_from_intensity_fit(
        fit_result=fit_result,
        n_events=n_neurons,
        random_seed=random_seed,
        discrete_time=discrete_time,
    )
    n_new = len(birth_times)
    if n_new == 0:
        if pre_existing_df is None:
            return pd.DataFrame(columns=['track_id', 't', 'x', 'y'])
        return pre_existing_df.copy()

    t_eval = np.asarray(fit_result['t_eval'], dtype=float)
    r_star_eval = np.asarray(fit_result['r_star'], dtype=float)
    sigma = float(fit_result['sigma'])
    sigma = max(sigma, 1e-6)

    t_birth = birth_times.astype(float)
    r_star_at_t = np.interp(t_birth, t_eval, r_star_eval)

    # Truncated normal by rejection; fallback clips if needed.
    r_samples = np.empty(n_new, dtype=float)
    for i in range(n_new):
        accepted = False
        for _ in range(200):
            rv = rng.normal(loc=r_star_at_t[i], scale=sigma)
            if r0 < rv < disk_radius:
                r_samples[i] = rv
                accepted = True
                break
        if not accepted:
            r_samples[i] = np.clip(r_star_at_t[i], r0 + 1e-6, disk_radius - 1e-6)

    theta = rng.uniform(0.0, 2.0 * np.pi, size=n_new)
    x_birth = x_origin + r_samples * np.cos(theta)
    y_birth = y_origin + r_samples * np.sin(theta)

    next_track_id = 0
    t_end = int(np.max(birth_times))
    pre_df = None
    if pre_existing_df is not None and len(pre_existing_df) > 0:
        pre_df = pre_existing_df.copy()
        next_track_id = int(pre_df['track_id'].max()) + 1
        t_end = max(t_end, int(pre_df['t'].max()))

    order = np.argsort(birth_times)
    birth_times = birth_times[order]
    x_birth = x_birth[order]
    y_birth = y_birth[order]

    records = []
    for i in range(n_new):
        tid = next_track_id + i
        t0 = int(birth_times[i])
        for t in range(t0, t_end + 1):
            records.append({'track_id': tid, 't': t, 'x': float(x_birth[i]), 'y': float(y_birth[i])})
    sim_new = pd.DataFrame(records)

    if pre_df is None:
        return sim_new.sort_values(['t', 'track_id']).reset_index(drop=True)
    return pd.concat([pre_df, sim_new], ignore_index=True).sort_values(['t', 'track_id']).reset_index(drop=True)


def monte_carlo_birth_radius_null_from_parametric_fit(
        observed_df,
        fit_result,
        n_sims=500,
        n_neurons=None,
        disk_radius=2111.0,
        x_origin=2228.9666272264203,
        y_origin=2114.1771551266697,
        r0=220.252994495122,
        random_seed=None,
        plot_name='birth_radius_null_parametric',
        show_plot=True):
    """
    Build a null distribution for Spearman rho between birth time and birth radius
    using repeated direct simulations from the fitted parametric model.
    """
    if n_sims < 1:
        raise ValueError("n_sims must be >= 1")

    t_obs, r_obs = _extract_birth_time_radius(
        observed_df, id_col='track_id', x_origin=x_origin, y_origin=y_origin
    )
    rho_obs, _ = spearmanr(t_obs, r_obs)
    rho_obs = float(rho_obs)

    if n_neurons is None:
        n_neurons = int(len(np.unique(observed_df['track_id'])))
    n_neurons = int(n_neurons)

    rng = np.random.default_rng(random_seed)
    rho_sim = np.zeros(int(n_sims), dtype=float)
    for i in range(int(n_sims)):
        sim_seed = int(rng.integers(0, 2**32 - 1))
        sim_df = simulate_neuron_births_direct_parametric_fit(
            fit_result=fit_result,
            n_neurons=n_neurons,
            disk_radius=disk_radius,
            x_origin=x_origin,
            y_origin=y_origin,
            r0=r0,
            random_seed=sim_seed,
            pre_existing_df=None,
            discrete_time=True,
        )
        t_sim, r_sim = _extract_birth_time_radius(
            sim_df, id_col='track_id', x_origin=x_origin, y_origin=y_origin
        )
        rho_i, _ = spearmanr(t_sim, r_sim)
        rho_sim[i] = float(rho_i)

    p_two_sided = (np.sum(np.abs(rho_sim) >= abs(rho_obs)) + 1.0) / (len(rho_sim) + 1.0)
    q_lo, q_hi = np.quantile(rho_sim, [0.025, 0.975])

    if show_plot:
        fig, ax = plt.subplots(1, 1, figsize=(8, 5))
        ax.hist(rho_sim, bins=30, density=False, alpha=0.75, color='tab:blue')
        ax.axvline(rho_obs, color='red', linewidth=2, label=f'observed ρ={rho_obs:.3f}')
        ax.axvline(q_lo, color='black', linestyle='--', linewidth=1, label='2.5% / 97.5%')
        ax.axvline(q_hi, color='black', linestyle='--', linewidth=1)
        ax.set_xlabel('Spearman ρ (birth time [min] vs birth radius [µm])', fontsize=11)
        ax.set_ylabel('Simulation count', fontsize=11)
        ax.set_title('Null distribution from fitted parametric model', fontsize=13, fontweight='bold')
        ax.legend(loc='best', fontsize=9)
        ax.grid(True, alpha=0.25)
        ax.text(
            0.02, 0.98,
            f"n_sims={n_sims}\np_two_sided={p_two_sided:.4f}",
            transform=ax.transAxes,
            ha='left',
            va='top',
            fontsize=10,
            bbox=dict(facecolor='white', alpha=0.75, edgecolor='none')
        )
        plt.tight_layout()
        plt.savefig(f'{plot_name}.pdf', dpi=300, bbox_inches='tight')
        plt.show()

    return {
        'rho_observed': rho_obs,
        'rho_sim': rho_sim,
        'p_value_two_sided': float(p_two_sided),
        'rho_ci_95': (float(q_lo), float(q_hi)),
        'n_sims': int(n_sims),
        'n_neurons': int(n_neurons),
    }


def plot_parametric_fit_qualitative_comparison(
        observed_df=None,
        observed_csv=None,
        fit_result=None,
        n_neurons=None,
        random_seed=0,
        disk_radius=2111.0,
        x_origin=2228.9666272264203,
        y_origin=2114.1771551266697,
        r0=220.252994495122,
        base_plot_name='parametric_fit_qualitative',
        nn_hist_bins=30,
        exclude_initial_births=False,
        initial_birth_tolerance=1e-9):
    """
    Qualitative comparison helper:
    1) Simulate births directly from fitted parametric model.
    2) Plot birth radius vs birth time for data and simulation.
    3) Plot nearest-neighbor KDE overlay (data vs simulation).
    Optionally exclude preexisting-at-start cells from observed data.

    Returns:
        dict with:
            - 'observed_df'
            - 'sim_df'
            - 'nn_kde' (output of plot_nearest_neighbor_kde)
    """
    if fit_result is None:
        raise ValueError("fit_result is required")
    if (observed_df is None) == (observed_csv is None):
        raise ValueError("Provide exactly one of observed_df or observed_csv")
    if observed_df is None:
        observed_df = pd.read_csv(observed_csv)

    if exclude_initial_births:
        if 'track_id' not in observed_df.columns or 't' not in observed_df.columns:
            raise ValueError(
                "exclude_initial_births=True requires observed_df columns 'track_id' and 't'"
            )
        birth_rows = (
            observed_df.sort_values('t')
            .groupby('track_id', sort=False)
            .first()
            .reset_index()
        )
        t0 = float(np.min(pd.to_numeric(birth_rows['t'], errors='coerce').to_numpy(dtype=float)))
        keep_ids = set(
            birth_rows.loc[
                pd.to_numeric(birth_rows['t'], errors='coerce').to_numpy(dtype=float)
                > (t0 + float(initial_birth_tolerance)),
                'track_id',
            ].tolist()
        )
        observed_df = observed_df[observed_df['track_id'].isin(keep_ids)].copy()
        if observed_df.empty:
            raise ValueError("All observed tracks were excluded as initial births.")

    if n_neurons is None:
        if 'track_id' not in observed_df.columns:
            raise ValueError("observed_df must contain 'track_id' when n_neurons is None")
        n_neurons = int(observed_df['track_id'].nunique())

    sim_df = simulate_neuron_births_direct_parametric_fit(
        fit_result=fit_result,
        n_neurons=int(n_neurons),
        disk_radius=disk_radius,
        x_origin=x_origin,
        y_origin=y_origin,
        r0=r0,
        random_seed=random_seed,
        pre_existing_df=None,
        discrete_time=True,
    )

    plot_birth_radial_distribution(
        observed_df,
        plot_name=f'{base_plot_name}_birth_radial_data',
        x_origin=x_origin,
        y_origin=y_origin,
    )
    plot_birth_radial_distribution(
        sim_df,
        plot_name=f'{base_plot_name}_birth_radial_sim',
        x_origin=x_origin,
        y_origin=y_origin,
    )

    nn_out = plot_nearest_neighbor_kde(
        observed_df,
        df_compare=sim_df,
        x_col='x',
        y_col='y',
        id_col='track_id',
        t_col='t',
        plot_name=f'{base_plot_name}_nn_kde',
        hist_bins=nn_hist_bins,
        label_df='data',
        label_compare='sim_parametric',
    )

    return {
        'observed_df': observed_df,
        'sim_df': sim_df,
        'nn_kde': nn_out,
    }


def calculate_birth_rate_by_local_density(input_csv='no_mouth_neurons_full.csv',
                                          density_radius=100.0, n_bins=10,
                                          time_bin_size=None, id_col='track_id',
                                          return_events=False, print_summary=False):
    """
    Estimate birth rate as a function of local density at birth time.
    Local density is computed from positions (at time t) of neurons born
    strictly earlier than each neuron.

    Parameters:
        input_csv (str): Input CSV file path with columns 't', 'x', 'y', and id_col.
        density_radius (float): Radius used to count neighbors for local density.
        n_bins (int): Number of density bins.
        time_bin_size (float or None): If set, split births into phases of this
            duration and compute a density curve per phase.
        id_col (str): Column used to identify unique neurons. Default: 'track_id'
        return_events (bool): If True, return per-birth local densities instead
            of binned summaries.
        print_summary (bool): Whether to print progress and summary output.

    Returns:
        pd.DataFrame: DataFrame with columns:
            - phase_index (optional): phase index when time_bin_size is set
            - phase_start (optional): phase start time
            - phase_end (optional): phase end time
            - density_bin: bin center of local density
            - density_min: lower edge of bin
            - density_max: upper edge of bin
            - births_in_bin: number of births in the bin
            - birth_rate: births per unit time over the phase span
            - mean_density: mean local density of births in the bin
        If return_events=True, returns per-birth rows with:
            - t, x, y, local_density, births_at_time, and optional phase columns
    """
    if density_radius <= 0:
        raise ValueError("density_radius must be > 0")
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")

    df = pd.read_csv(input_csv)
    if id_col not in df.columns:
        raise ValueError(f"DataFrame must contain '{id_col}' column")
    if 't' not in df.columns:
        raise ValueError("DataFrame must contain 't' column")
    if not {'x', 'y'}.issubset(df.columns):
        raise ValueError("DataFrame must contain 'x' and 'y' columns")

    birth_df = df.sort_values('t').groupby(id_col).first().reset_index()
    birth_df = birth_df.sort_values('t').reset_index(drop=True)

    times = birth_df['t'].values.astype(float)
    x = birth_df['x'].values.astype(float)
    y = birth_df['y'].values.astype(float)

    df_by_time = {
        float(t): group.set_index(id_col)
        for t, group in df.groupby('t')
    }

    local_density = np.zeros(len(birth_df), dtype=float)
    neighbor_counts = np.zeros(len(birth_df), dtype=int)
    earlier_ids = set()
    area = np.pi * density_radius ** 2
    for idx in range(len(birth_df)):
        t = float(times[idx])
        if not earlier_ids:
            local_density[idx] = 0.0
            neighbor_counts[idx] = 0
        else:
            frame = df_by_time.get(t)
            if frame is None:
                local_density[idx] = 0.0
                neighbor_counts[idx] = 0
            else:
                present_ids = frame.index.intersection(earlier_ids)
                if len(present_ids) == 0:
                    local_density[idx] = 0.0
                    neighbor_counts[idx] = 0
                else:
                    x_prev = frame.loc[present_ids, 'x'].values.astype(float)
                    y_prev = frame.loc[present_ids, 'y'].values.astype(float)
                    dx = x_prev - x[idx]
                    dy = y_prev - y[idx]
                    dist2 = dx**2 + dy**2
                    count = int(np.sum(dist2 <= density_radius ** 2))
                    neighbor_counts[idx] = count
                    local_density[idx] = count / area

        earlier_ids.add(birth_df[id_col].iloc[idx])

    t_min = float(np.min(times))
    t_max = float(np.max(times))
    total_time = float(t_max - t_min)
    if total_time <= 0:
        total_time = 1.0
    if time_bin_size is not None and time_bin_size <= 0:
        raise ValueError("time_bin_size must be > 0 or None")

    if time_bin_size is None:
        phase_indices = np.zeros(len(times), dtype=int)
        phase_starts = np.full(len(times), t_min)
        phase_ends = np.full(len(times), t_max)
        phase_durations = np.full(len(times), total_time)
    else:
        phase_indices = np.floor((times - t_min) / time_bin_size).astype(int)
        phase_starts = t_min + phase_indices * time_bin_size
        phase_ends = np.minimum(phase_starts + time_bin_size, t_max)
        phase_durations = np.maximum(phase_ends - phase_starts, 1e-9)

    births_at_time = birth_df.groupby('t').size()
    births_at_time = births_at_time.reindex(birth_df['t']).values.astype(int)

    if return_events:
        event_df = birth_df[['t', 'x', 'y', id_col]].copy()
        event_df['local_density'] = local_density
        event_df['neighbor_count'] = neighbor_counts
        event_df['density_radius'] = float(density_radius)
        event_df['births_at_time'] = births_at_time
        if time_bin_size is not None:
            event_df['phase_index'] = phase_indices.astype(int)
            event_df['phase_start'] = phase_starts
            event_df['phase_end'] = phase_ends
        if print_summary:
            print("Birth events with local density")
            print(event_df.head(20).to_string(index=False))
        return event_df

    min_density = float(np.min(local_density))
    max_density = float(np.max(local_density))
    if min_density == max_density:
        bin_edges = np.array([min_density - 0.5, max_density + 0.5])
    else:
        bin_edges = np.linspace(min_density, max_density, n_bins + 1)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

    bin_ids = pd.cut(local_density, bins=bin_edges, include_lowest=True, labels=bin_centers)

    results = []
    unique_phases = np.unique(phase_indices)
    for phase in unique_phases:
        phase_mask = phase_indices == phase
        phase_start = float(phase_starts[phase_mask][0])
        phase_end = float(phase_ends[phase_mask][0])
        phase_duration = float(phase_durations[phase_mask][0])
        for idx, center in enumerate(bin_centers):
            mask = phase_mask & (bin_ids == center)
            births_in_bin = int(np.sum(mask))
            if births_in_bin == 0:
                mean_density = float(center)
            else:
                mean_density = float(np.mean(local_density[mask]))
            row = {
                'density_bin': float(center),
                'density_min': float(bin_edges[idx]),
                'density_max': float(bin_edges[idx + 1]),
                'births_in_bin': births_in_bin,
                'birth_rate': births_in_bin / phase_duration,
                'mean_density': mean_density
            }
            if time_bin_size is not None:
                row.update({
                    'phase_index': int(phase),
                    'phase_start': phase_start,
                    'phase_end': phase_end
                })
            results.append(row)

    result_df = pd.DataFrame(results)

    if print_summary:
        if time_bin_size is None:
            print("Birth rate by local density")
            print(result_df.to_string(index=False))
        else:
            print("Birth rate by local density per phase")
            print(result_df.to_string(index=False))

    return result_df


def plot_birth_rate_by_local_density(df, plot_name='birth_rate_by_local_density',
                                     show_counts=False, cmap='viridis', alpha=0.7):
    """
    Plot birth rate as a function of local density.

    Parameters:
        df (pd.DataFrame): DataFrame from calculate_birth_rate_by_local_density.
        plot_name (str): Name for saving the plot (without extension).
        show_counts (bool): If True, annotate each point with births_in_bin.
    """
    has_event_cols = {'neighbor_count', 'births_at_time'}.issubset(df.columns)
    has_binned_cols = {'birth_rate', 'mean_density'}.issubset(df.columns)
    if not has_event_cols and not has_binned_cols:
        raise ValueError("DataFrame must contain either event columns "
                         "('neighbor_count', 'births_at_time') or binned columns "
                         "('mean_density', 'birth_rate').")

    if has_event_cols:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        radius_label = "density_radius"
        if 'density_radius' in df.columns and len(df['density_radius'].unique()) == 1:
            radius_label = f"r={float(df['density_radius'].iloc[0]) * PIXEL_TO_MICRONS:g} µm"

        max_count = int(df['neighbor_count'].max())
        full_index = np.arange(0, max_count + 1)
        total_births_overall = (
            df.groupby('neighbor_count')
            .size()
            .reindex(full_index, fill_value=0)
        )

        if 'phase_index' in df.columns:
            phases = sorted(df['phase_index'].unique())
            colors = plt.cm.get_cmap(cmap, len(phases))
            for idx, phase in enumerate(phases):
                phase_df = df[df['phase_index'] == phase]
                label = f"phase {int(phase)}"
                if {'phase_start', 'phase_end'}.issubset(phase_df.columns):
                    start = float(phase_df['phase_start'].iloc[0]) * FRAME_TO_MINUTES
                    end = float(phase_df['phase_end'].iloc[0]) * FRAME_TO_MINUTES
                    label = f"{start:g}-{end:g} min"
                total_births = (
                    phase_df.groupby('neighbor_count')
                    .size()
                    .reindex(full_index, fill_value=0)
                )
                ax1.plot(full_index, total_births.values, 'o-', alpha=alpha,
                         color=colors(idx), label=label)
            ax1.legend(title='Phase')
        else:
            ax1.plot(full_index, total_births_overall.values, 'o-', alpha=alpha, color='tab:blue')

        ax1.set_xlabel(f'Neighbor Count (within {radius_label})', fontsize=12)
        ax1.set_ylabel('Total Births', fontsize=12)
        ax1.set_title('Total Births vs Neighbor Count (by Phase)', fontsize=14, fontweight='bold')
        ax1.grid(True, alpha=0.3)

        ax2.plot(full_index, total_births_overall.values, 'o-', alpha=alpha, color='tab:blue')
        ax2.set_xlabel(f'Neighbor Count (within {radius_label})', fontsize=12)
        ax2.set_ylabel('Total Births', fontsize=12)
        ax2.set_title('Total Births vs Neighbor Count (overall)', fontsize=14, fontweight='bold')
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(f'{plot_name}_{radius_label}.pdf', dpi=300, bbox_inches='tight')
        plt.show()
        return


def build_death_event_table(
    input_csv,
    id_col='track_id',
    time_col='t',
    x_col='x',
    y_col='y',
    missing_frames_for_death=5,
    density_radius=100.0,
    x_origin=2228.9666272264203,
    y_origin=2114.1771551266697,
    output_csv=None,
    print_summary=False,
):
    """
    Build per-cell death/censor records from track trajectories.

    Death rule:
      - A cell is marked as a death event if, after its last observed frame t_last,
        at least `missing_frames_for_death` frames remain in the movie.
      - Death time is assigned as first missing frame: t_death = t_last + 1.
      - Otherwise the cell is right-censored at t_last.
    """
    if missing_frames_for_death < 1:
        raise ValueError("missing_frames_for_death must be >= 1")
    if density_radius <= 0:
        raise ValueError("density_radius must be > 0")

    df = pd.read_csv(input_csv)
    required = {id_col, time_col, x_col, y_col}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"input_csv missing columns: {sorted(missing)}")

    work = (
        df[[id_col, time_col, x_col, y_col]]
        .dropna(subset=[id_col, time_col, x_col, y_col])
        .copy()
    )
    work = work.sort_values([id_col, time_col]).reset_index(drop=True)

    t_max = float(work[time_col].max())
    area = float(np.pi * density_radius ** 2)

    frame_positions = {}
    for t_val, grp in work.groupby(time_col, sort=False):
        frame_positions[float(t_val)] = {
            "ids": grp[id_col].to_numpy(),
            "x": grp[x_col].to_numpy(dtype=float),
            "y": grp[y_col].to_numpy(dtype=float),
        }

    records = []
    for cell_id, grp in work.groupby(id_col, sort=False):
        g = grp.sort_values(time_col)
        first_row = g.iloc[0]
        last_row = g.iloc[-1]

        birth_t = float(first_row[time_col])
        last_t = float(last_row[time_col])
        x_last = float(last_row[x_col])
        y_last = float(last_row[y_col])
        r_last, theta_last = convert_to_polar(
            np.asarray([x_last]),
            np.asarray([y_last]),
            x_origin=x_origin,
            y_origin=y_origin,
        )

        death_event = (t_max - last_t) >= float(missing_frames_for_death)
        death_time = float(last_t + 1.0) if death_event else np.nan
        censor_flag = int(not death_event)

        frame = frame_positions.get(last_t)
        neighbor_count = 0
        if frame is not None:
            ids = frame["ids"]
            x_frame = frame["x"]
            y_frame = frame["y"]
            not_self = ids != cell_id
            if np.any(not_self):
                dx = x_frame[not_self] - x_last
                dy = y_frame[not_self] - y_last
                dist2 = dx ** 2 + dy ** 2
                neighbor_count = int(np.sum(dist2 <= density_radius ** 2))

        local_density = float(neighbor_count) / area
        cell_age_frames = max(0.0, last_t - birth_t)
        cell_age_minutes = float(_frame_to_min(cell_age_frames))

        records.append(
            {
                "cell_id": cell_id,
                "birth_time": birth_t,
                "last_observed_time": last_t,
                "death_time": death_time,
                "death_event": int(death_event),
                "censor_flag": censor_flag,
                "cell_age_frames": cell_age_frames,
                "cell_age_minutes": cell_age_minutes,
                "death_x": x_last,
                "death_y": y_last,
                "death_radius": float(r_last[0]),
                "death_theta": float(theta_last[0]),
                "neighbor_count": neighbor_count,
                "local_density": local_density,
                "density_radius": float(density_radius),
                "missing_frames_for_death": int(missing_frames_for_death),
            }
        )

    death_df = pd.DataFrame(records).sort_values("cell_id").reset_index(drop=True)

    if output_csv is not None:
        Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
        death_df.to_csv(output_csv, index=False)

    if print_summary:
        n_total = int(len(death_df))
        n_deaths = int(death_df["death_event"].sum())
        n_censored = int(death_df["censor_flag"].sum())
        print(
            f"Death event table: n_cells={n_total}, deaths={n_deaths}, censored={n_censored}, "
            f"missing_frames_for_death={missing_frames_for_death}"
        )
        print(death_df.head(20).to_string(index=False))

    return death_df


def summarize_death_diagnostics(death_df, hazard_bin_size=20.0):
    """
    Build first-pass death diagnostics:
      - death-time histogram table (event counts by frame)
      - death time/radius scatter table
      - Kaplan-Meier survival table
      - binned hazard table
    """
    required = {"birth_time", "last_observed_time", "death_event", "death_time", "death_radius"}
    missing = required - set(death_df.columns)
    if missing:
        raise ValueError(f"death_df missing required columns: {sorted(missing)}")
    if hazard_bin_size <= 0:
        raise ValueError("hazard_bin_size must be > 0")

    df = death_df.copy()
    df["birth_time"] = df["birth_time"].astype(float)
    df["last_observed_time"] = df["last_observed_time"].astype(float)
    df["death_event"] = df["death_event"].astype(int)
    df["duration"] = np.maximum(0.0, df["last_observed_time"] - df["birth_time"])

    events = df[df["death_event"] == 1].copy()

    death_hist = (
        events.groupby("death_time")
        .size()
        .reset_index(name="death_count")
        .sort_values("death_time")
        .reset_index(drop=True)
    )

    death_scatter = events[["death_time", "death_radius", "local_density"]].copy()
    death_scatter = death_scatter.sort_values("death_time").reset_index(drop=True)

    event_times = np.sort(events["duration"].unique())
    km_rows = [{"time": 0.0, "n_risk": int(len(df)), "n_events": 0, "survival": 1.0}]
    survival = 1.0
    for t_val in event_times:
        n_risk = int(np.sum(df["duration"].values >= t_val))
        n_events = int(np.sum((df["death_event"].values == 1) & (df["duration"].values == t_val)))
        if n_risk > 0:
            survival *= (1.0 - (n_events / n_risk))
        km_rows.append(
            {"time": float(t_val), "n_risk": n_risk, "n_events": n_events, "survival": float(survival)}
        )
    survival_df = pd.DataFrame(km_rows)

    duration_max = float(df["duration"].max()) if len(df) else 0.0
    edges = np.arange(0.0, duration_max + hazard_bin_size, hazard_bin_size)
    if edges.size < 2:
        edges = np.array([0.0, max(hazard_bin_size, 1.0)])
    if edges[-1] < duration_max:
        edges = np.append(edges, duration_max)

    hazard_rows = []
    durations = df["duration"].to_numpy(dtype=float)
    event_durations = df.loc[df["death_event"] == 1, "duration"].to_numpy(dtype=float)
    for i in range(edges.size - 1):
        start = float(edges[i])
        end = float(edges[i + 1])
        if i == edges.size - 2:
            in_bin = (event_durations >= start) & (event_durations <= end)
        else:
            in_bin = (event_durations >= start) & (event_durations < end)
        n_events = int(np.sum(in_bin))
        exposure = np.sum(np.clip(np.minimum(durations, end) - start, 0.0, end - start))
        hazard = float(n_events / exposure) if exposure > 0 else np.nan
        hazard_rows.append(
            {
                "bin_start": start,
                "bin_end": end,
                "bin_center": 0.5 * (start + end),
                "n_events": n_events,
                "exposure": float(exposure),
                "hazard": hazard,
            }
        )
    hazard_df = pd.DataFrame(hazard_rows)

    return {
        "death_histogram": death_hist,
        "death_scatter": death_scatter,
        "survival_curve": survival_df,
        "hazard_binned": hazard_df,
    }


def plot_death_diagnostics(death_df, plot_name="death_diagnostics", hazard_bin_size=20.0):
    """
    Plot first-pass death diagnostics:
      1) death-time histogram
      2) death radius vs death time
      3) Kaplan-Meier survival curve
      4) binned hazard vs age
    """
    diag = summarize_death_diagnostics(death_df, hazard_bin_size=hazard_bin_size)
    death_hist = diag["death_histogram"]
    death_scatter = diag["death_scatter"]
    survival_df = diag["survival_curve"]
    hazard_df = diag["hazard_binned"]

    fig, axs = plt.subplots(2, 2, figsize=(14, 10))

    ax = axs[0, 0]
    if len(death_hist) > 0:
        ax.bar(
            _frame_to_min(death_hist["death_time"]),
            death_hist["death_count"],
            width=FRAME_TO_MINUTES,
            alpha=0.8,
        )
    ax.set_xlabel("Death time (min)")
    ax.set_ylabel("Count")
    ax.set_title("Death-Time Histogram")
    ax.grid(True, alpha=0.3)

    ax = axs[0, 1]
    if len(death_scatter) > 0:
        ax.scatter(
            _frame_to_min(death_scatter["death_time"]),
            _px_to_um(death_scatter["death_radius"]),
            c=death_scatter["local_density"] / (PIXEL_TO_MICRONS ** 2),
            cmap="viridis",
            alpha=0.75,
            s=18,
        )
        cbar = plt.colorbar(ax.collections[-1], ax=ax)
        cbar.set_label("Local density (cells / µm$^2$)")
    ax.set_xlabel("Death time (min)")
    ax.set_ylabel("Death radius (µm)")
    ax.set_title("Death Radius vs Time")
    ax.grid(True, alpha=0.3)

    ax = axs[1, 0]
    if len(survival_df) > 0:
        ax.step(_frame_to_min(survival_df["time"]), survival_df["survival"], where="post", linewidth=2.0)
    ax.set_xlabel("Cell age (min)")
    ax.set_ylabel("Survival probability")
    ax.set_ylim(0.0, 1.05)
    ax.set_title("Kaplan-Meier Survival")
    ax.grid(True, alpha=0.3)

    ax = axs[1, 1]
    valid_hazard = hazard_df.dropna(subset=["hazard"])
    if len(valid_hazard) > 0:
        ax.plot(
            _frame_to_min(valid_hazard["bin_center"]),
            valid_hazard["hazard"] / FRAME_TO_MINUTES,
            "o-",
        )
    ax.set_xlabel("Cell age bin center (min)")
    ax.set_ylabel("Hazard (min$^{-1}$)")
    ax.set_title("Binned Hazard")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"{plot_name}.pdf", dpi=300, bbox_inches="tight")
    plt.show()

    return diag


def plot_death_nearest_neighbor_kde(
    input_csv,
    death_df,
    id_col='track_id',
    time_col='t',
    x_col='x',
    y_col='y',
    plot_name='death_nearest_neighbor_kde',
    n_points=200,
    hist_bins=30,
):
    """
    Plot nearest-neighbor KDE at death events.

    For each death event, uses the last observed position/time of the dying cell and
    computes nearest-neighbor distance to any *other* cell present at that same frame.
    """
    required_death = {"cell_id", "last_observed_time", "death_x", "death_y", "death_event"}
    missing_death = required_death - set(death_df.columns)
    if missing_death:
        raise ValueError(f"death_df missing required columns: {sorted(missing_death)}")

    df = pd.read_csv(input_csv)
    required_tracks = {id_col, time_col, x_col, y_col}
    missing_tracks = required_tracks - set(df.columns)
    if missing_tracks:
        raise ValueError(f"input_csv missing columns: {sorted(missing_tracks)}")

    df_pos = (
        df[[id_col, time_col, x_col, y_col]]
        .dropna(subset=[id_col, time_col, x_col, y_col])
        .copy()
    )
    df_pos[time_col] = pd.to_numeric(df_pos[time_col], errors='coerce')
    df_pos = df_pos.dropna(subset=[time_col])
    df_pos[time_col] = df_pos[time_col].astype(float)

    frame_groups = {float(t): grp for t, grp in df_pos.groupby(time_col, sort=False)}

    events = death_df.loc[death_df["death_event"].astype(int) == 1].copy()
    nn_rows = []
    for _, row in events.iterrows():
        cell_id = row["cell_id"]
        t_last = float(row["last_observed_time"])
        x0 = float(row["death_x"])
        y0 = float(row["death_y"])

        frame = frame_groups.get(t_last)
        if frame is None or len(frame) < 2:
            continue

        others = frame.loc[frame[id_col] != cell_id, [x_col, y_col]]
        if len(others) == 0:
            continue

        coords = others.to_numpy(dtype=float)
        tree = cKDTree(coords)
        nn_dist, _ = tree.query(np.array([[x0, y0]], dtype=float), k=1)
        if not np.isfinite(nn_dist[0]):
            continue

        nn_rows.append(
            {
                "cell_id": cell_id,
                "last_observed_time": t_last,
                "nn_distance_px": float(nn_dist[0]),
                "nn_distance_um": float(_px_to_um(nn_dist[0])),
            }
        )

    nn_df = pd.DataFrame(nn_rows)
    if len(nn_df) == 0:
        raise ValueError("No valid nearest-neighbor distances computed for death events.")

    nn_dist = nn_df["nn_distance_px"].to_numpy(dtype=float)
    x_max = float(np.max(nn_dist)) * 1.1 if len(nn_dist) else 1.0
    x_grid = np.linspace(0.0, max(x_max, 1e-6), int(max(10, n_points)))
    kde_values = None
    if len(nn_dist) >= 2 and float(np.std(nn_dist)) > 0:
        try:
            kde = gaussian_kde(nn_dist)
            kde_values = kde(x_grid)
        except Exception:
            kde_values = None

    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    ax.hist(
        _px_to_um(nn_dist),
        bins=hist_bins,
        density=True,
        alpha=0.4,
        color='tab:purple',
        label='death events (hist)',
    )
    if kde_values is not None:
        ax.plot(
            _px_to_um(x_grid),
            kde_values / PIXEL_TO_MICRONS,
            color='tab:purple',
            linewidth=2,
            label='death events (KDE)',
        )

    ax.set_xlabel('Nearest-neighbor distance at death (µm)', fontsize=12)
    ax.set_ylabel('Probability density (µm$^{-1}$)', fontsize=12)
    ax.set_title('Nearest-neighbor distance KDE at death', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(f'{plot_name}.pdf', dpi=300, bbox_inches='tight')
    plt.show()

    return {
        "nn_event_table": nn_df,
        "nn_distances_px": nn_dist,
        "x_grid_px": x_grid,
        "kde_values": kde_values,
    }


def run_death_analysis_pipeline(
    input_csv,
    output_dir,
    id_col='track_id',
    time_col='t',
    x_col='x',
    y_col='y',
    missing_frames_for_death=5,
    density_radius=100.0,
    hazard_bin_size=20.0,
    x_origin=2228.9666272264203,
    y_origin=2114.1771551266697,
    print_summary=False,
):
    """
    End-to-end death-event extraction + first-pass diagnostics export.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    death_csv = out_dir / "death_event_table.csv"
    assumptions_txt = out_dir / "death_event_assumptions.txt"
    hist_csv = out_dir / "death_time_histogram.csv"
    scatter_csv = out_dir / "death_radius_vs_time.csv"
    survival_csv = out_dir / "death_survival_km.csv"
    hazard_csv = out_dir / "death_hazard_binned.csv"
    plot_base = out_dir / "death_diagnostics"
    death_nn_csv = out_dir / "death_nn_distances.csv"
    death_nn_plot_base = out_dir / "death_nearest_neighbor_kde"

    death_df = build_death_event_table(
        input_csv=input_csv,
        id_col=id_col,
        time_col=time_col,
        x_col=x_col,
        y_col=y_col,
        missing_frames_for_death=missing_frames_for_death,
        density_radius=density_radius,
        x_origin=x_origin,
        y_origin=y_origin,
        output_csv=str(death_csv),
        print_summary=print_summary,
    )

    diag = plot_death_diagnostics(
        death_df=death_df,
        plot_name=str(plot_base),
        hazard_bin_size=hazard_bin_size,
    )

    diag["death_histogram"].to_csv(hist_csv, index=False)
    diag["death_scatter"].to_csv(scatter_csv, index=False)
    diag["survival_curve"].to_csv(survival_csv, index=False)
    diag["hazard_binned"].to_csv(hazard_csv, index=False)

    death_nn = plot_death_nearest_neighbor_kde(
        input_csv=input_csv,
        death_df=death_df,
        id_col=id_col,
        time_col=time_col,
        x_col=x_col,
        y_col=y_col,
        plot_name=str(death_nn_plot_base),
    )
    death_nn["nn_event_table"].to_csv(death_nn_csv, index=False)

    assumptions_txt.write_text(
        "\n".join(
            [
                "Death-event assumptions:",
                f"- Input file: {input_csv}",
                f"- Death criterion: at least {int(missing_frames_for_death)} frames remain after last observation (death_time = last_observed_time + 1).",
                "- Censoring criterion: if fewer than threshold frames remain at end-of-movie, cell is right-censored at last_observed_time.",
                f"- Local density: neighbor count within radius={float(density_radius)} px at last_observed_time, excluding self.",
                f"- Units: time in frames in CSV outputs (convert using FRAME_TO_MINUTES={FRAME_TO_MINUTES}), radius in pixels in CSV outputs (convert using PIXEL_TO_MICRONS={PIXEL_TO_MICRONS}).",
                f"- Hazard bin size: {float(hazard_bin_size)} frames.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    return {
        "death_event_table": death_df,
        "death_event_table_csv": str(death_csv),
        "death_time_histogram_csv": str(hist_csv),
        "death_radius_vs_time_csv": str(scatter_csv),
        "death_survival_km_csv": str(survival_csv),
        "death_hazard_binned_csv": str(hazard_csv),
        "death_nn_distances_csv": str(death_nn_csv),
        "death_diagnostics_pdf": f"{plot_base}.pdf",
        "death_nearest_neighbor_kde_pdf": f"{death_nn_plot_base}.pdf",
        "assumptions_txt": str(assumptions_txt),
    }


def fit_death_hazard_models(
    death_df,
    predictors=("death_radius", "birth_time", "local_density"),
):
    """
    Fit and compare baseline death models:
      1) constant hazard model
      2) covariate-dependent exponential hazard model

    Model form:
      event_i ~ Poisson(rate_i * exposure_i),
      rate_i = exp(eta_i),
      eta_i = beta0 + beta^T z_i
    """
    required = {"birth_time", "last_observed_time", "death_event"}
    required = required.union(set(predictors))
    missing = required - set(death_df.columns)
    if missing:
        raise ValueError(f"death_df missing required columns: {sorted(missing)}")

    work = death_df.copy()
    work["birth_time"] = pd.to_numeric(work["birth_time"], errors="coerce")
    work["last_observed_time"] = pd.to_numeric(work["last_observed_time"], errors="coerce")
    work["death_event"] = pd.to_numeric(work["death_event"], errors="coerce").fillna(0).astype(int)

    # Time-to-event exposure in frames:
    # - deaths occur at t_last + 1
    # - censoring occurs at t_last
    exposure = (work["last_observed_time"] - work["birth_time"]) + work["death_event"]
    work["exposure_frames"] = pd.to_numeric(exposure, errors="coerce")

    cols_needed = ["death_event", "exposure_frames"] + list(predictors)
    for c in cols_needed:
        work[c] = pd.to_numeric(work[c], errors="coerce")
    work = work.dropna(subset=cols_needed).copy()
    work = work[work["exposure_frames"] > 0].copy()
    if len(work) == 0:
        raise ValueError("No valid rows available for death hazard model fitting.")

    y = work["death_event"].to_numpy(dtype=float)
    tte = work["exposure_frames"].to_numpy(dtype=float)

    # Constant hazard (MLE)
    n_events = float(np.sum(y))
    total_exposure = float(np.sum(tte))
    hazard_const = max(n_events / max(total_exposure, 1e-12), 1e-12)
    ll_const = float(np.sum(y * np.log(hazard_const) - hazard_const * tte))
    k_const = 1

    # Covariate-dependent hazard with standardized predictors
    X_raw = work.loc[:, list(predictors)].to_numpy(dtype=float)
    x_mean = X_raw.mean(axis=0)
    x_std = X_raw.std(axis=0)
    x_std_safe = np.where(x_std > 0, x_std, 1.0)
    X = (X_raw - x_mean) / x_std_safe

    def _neg_loglik(beta):
        eta = beta[0] + X @ beta[1:]
        eta = np.clip(eta, -50.0, 50.0)
        lam = np.exp(eta)
        ll = np.sum(y * eta - lam * tte)
        return float(-ll)

    beta0 = np.zeros(X.shape[1] + 1, dtype=float)
    beta0[0] = np.log(hazard_const)
    res = minimize(_neg_loglik, x0=beta0, method="L-BFGS-B")

    if res.success:
        beta_hat = res.x
        ll_cov = float(-res.fun)
    else:
        beta_hat = beta0.copy()
        ll_cov = float(-_neg_loglik(beta_hat))

    eta_hat = np.clip(beta_hat[0] + X @ beta_hat[1:], -50.0, 50.0)
    hazard_cov = np.exp(eta_hat)

    n = len(work)
    k_cov = len(beta_hat)
    aic_const = 2 * k_const - 2 * ll_const
    bic_const = k_const * np.log(max(n, 1)) - 2 * ll_const
    aic_cov = 2 * k_cov - 2 * ll_cov
    bic_cov = k_cov * np.log(max(n, 1)) - 2 * ll_cov

    summary_df = pd.DataFrame(
        [
            {
                "model": "constant_hazard",
                "n_rows": int(n),
                "n_events": int(n_events),
                "total_exposure_frames": total_exposure,
                "log_likelihood": ll_const,
                "n_params": int(k_const),
                "aic": float(aic_const),
                "bic": float(bic_const),
                "hazard_per_frame": float(hazard_const),
                "hazard_per_minute": float(hazard_const / FRAME_TO_MINUTES),
                "optimizer_success": True,
            },
            {
                "model": "covariate_exponential_hazard",
                "n_rows": int(n),
                "n_events": int(n_events),
                "total_exposure_frames": total_exposure,
                "log_likelihood": ll_cov,
                "n_params": int(k_cov),
                "aic": float(aic_cov),
                "bic": float(bic_cov),
                "hazard_per_frame": float(np.mean(hazard_cov)),
                "hazard_per_minute": float(np.mean(hazard_cov) / FRAME_TO_MINUTES),
                "optimizer_success": bool(res.success),
            },
        ]
    )

    # Coefficients in standardized and raw scales
    coef_rows = [
        {
            "term": "intercept",
            "beta_standardized": float(beta_hat[0]),
            "beta_raw_scale": float(beta_hat[0] - np.sum((beta_hat[1:] * x_mean) / x_std_safe)),
            "hazard_ratio_per_unit": np.nan,
            "predictor_mean": np.nan,
            "predictor_std": np.nan,
        }
    ]
    for j, name in enumerate(predictors):
        beta_std = float(beta_hat[j + 1])
        beta_raw = float(beta_std / x_std_safe[j])
        coef_rows.append(
            {
                "term": str(name),
                "beta_standardized": beta_std,
                "beta_raw_scale": beta_raw,
                "hazard_ratio_per_unit": float(np.exp(np.clip(beta_raw, -50.0, 50.0))),
                "predictor_mean": float(x_mean[j]),
                "predictor_std": float(x_std[j]),
            }
        )
    coef_df = pd.DataFrame(coef_rows)

    pred_df = work.copy()
    pred_df["hazard_constant_per_frame"] = hazard_const
    pred_df["hazard_covariate_per_frame"] = hazard_cov
    pred_df["hazard_covariate_per_minute"] = hazard_cov / FRAME_TO_MINUTES
    pred_df["predicted_event_prob_constant"] = 1.0 - np.exp(-hazard_const * pred_df["exposure_frames"].to_numpy(dtype=float))
    pred_df["predicted_event_prob_covariate"] = 1.0 - np.exp(-hazard_cov * pred_df["exposure_frames"].to_numpy(dtype=float))

    return {
        "summary_df": summary_df,
        "coef_df": coef_df,
        "pred_df": pred_df,
        "optimizer_result": res,
    }


def run_death_model_comparison_pipeline(
    death_event_table_csv,
    output_dir,
    predictors=("death_radius", "birth_time", "local_density"),
):
    """
    Run baseline death-model comparison and write CSV outputs.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    death_df = pd.read_csv(death_event_table_csv)
    fit_out = fit_death_hazard_models(death_df=death_df, predictors=predictors)

    summary_csv = out_dir / "death_model_comparison_summary.csv"
    coef_csv = out_dir / "death_model_covariate_coefficients.csv"
    pred_csv = out_dir / "death_model_per_cell_predictions.csv"

    fit_out["summary_df"].to_csv(summary_csv, index=False)
    fit_out["coef_df"].to_csv(coef_csv, index=False)
    fit_out["pred_df"].to_csv(pred_csv, index=False)

    return {
        "summary_csv": str(summary_csv),
        "coefficients_csv": str(coef_csv),
        "predictions_csv": str(pred_csv),
        "summary_df": fit_out["summary_df"],
        "coef_df": fit_out["coef_df"],
        "pred_df": fit_out["pred_df"],
    }


def _kaplan_meier_from_duration(duration, event):
    """Kaplan-Meier table from durations (frames) and event indicators."""
    duration = np.asarray(duration, dtype=float)
    event = np.asarray(event, dtype=int)
    event_times = np.sort(np.unique(duration[event == 1]))
    km_rows = [{"time": 0.0, "n_risk": int(len(duration)), "n_events": 0, "survival": 1.0}]
    survival = 1.0
    for t_val in event_times:
        n_risk = int(np.sum(duration >= t_val))
        n_events = int(np.sum((event == 1) & (duration == t_val)))
        if n_risk > 0:
            survival *= (1.0 - (n_events / n_risk))
        km_rows.append(
            {"time": float(t_val), "n_risk": n_risk, "n_events": n_events, "survival": float(survival)}
        )
    return pd.DataFrame(km_rows)


def plot_death_model_validation(
    pred_df,
    coef_df,
    output_base="death_model_validation",
    predictors=("death_radius", "birth_time", "local_density"),
    n_calibration_bins=10,
    hazard_bin_size=20.0,
):
    """
    Visualize covariate death model vs data:
      1) Calibration (observed vs predicted by risk quantile)
      2) KM survival by predicted-risk tertile with model overlays
      3) Binned hazard by age: observed vs predicted
      4) Covariate effect curves (hazard/min)
    """
    required = {
        "death_event",
        "exposure_frames",
        "predicted_event_prob_covariate",
        "hazard_covariate_per_frame",
    }
    missing = required - set(pred_df.columns)
    if missing:
        raise ValueError(f"pred_df missing required columns: {sorted(missing)}")
    if hazard_bin_size <= 0:
        raise ValueError("hazard_bin_size must be > 0")
    if n_calibration_bins < 2:
        raise ValueError("n_calibration_bins must be >= 2")

    df = pred_df.copy()
    df = df.dropna(subset=["death_event", "exposure_frames", "predicted_event_prob_covariate", "hazard_covariate_per_frame"])
    if len(df) == 0:
        raise ValueError("No valid rows available for model-validation plotting.")

    df["death_event"] = df["death_event"].astype(int)
    df["exposure_frames"] = df["exposure_frames"].astype(float)
    df["predicted_event_prob_covariate"] = df["predicted_event_prob_covariate"].astype(float)
    df["hazard_covariate_per_frame"] = df["hazard_covariate_per_frame"].astype(float)

    # 1) Calibration by predicted risk quantiles
    n_bins_eff = int(min(n_calibration_bins, max(2, len(df))))
    cal_bin = pd.qcut(
        df["predicted_event_prob_covariate"],
        q=n_bins_eff,
        labels=False,
        duplicates="drop",
    )
    df["risk_bin"] = cal_bin
    calibration_df = (
        df.groupby("risk_bin", dropna=True)
        .agg(
            n=("death_event", "size"),
            observed_death_rate=("death_event", "mean"),
            predicted_death_rate=("predicted_event_prob_covariate", "mean"),
        )
        .reset_index()
        .sort_values("predicted_death_rate")
    )

    # 2) KM by risk tertiles + model implied curve
    risk_group = pd.qcut(df["hazard_covariate_per_frame"], q=3, labels=["low", "mid", "high"], duplicates="drop")
    df["risk_group"] = risk_group

    km_group_rows = []
    km_model_rows = []
    t_global_max = float(np.max(df["exposure_frames"].to_numpy(dtype=float)))
    t_grid = np.linspace(0.0, max(t_global_max, 1.0), 200)
    for label in ["low", "mid", "high"]:
        gdf = df[df["risk_group"] == label].copy()
        if len(gdf) == 0:
            continue
        km_df = _kaplan_meier_from_duration(
            duration=gdf["exposure_frames"].to_numpy(dtype=float),
            event=gdf["death_event"].to_numpy(dtype=int),
        )
        km_df["risk_group"] = label
        km_group_rows.append(km_df)

        lam_mean = float(np.mean(gdf["hazard_covariate_per_frame"].to_numpy(dtype=float)))
        s_model = np.exp(-lam_mean * t_grid)
        km_model_rows.append(
            pd.DataFrame({"time": t_grid, "survival_model": s_model, "risk_group": label})
        )

    km_empirical_df = pd.concat(km_group_rows, ignore_index=True) if km_group_rows else pd.DataFrame()
    km_model_df = pd.concat(km_model_rows, ignore_index=True) if km_model_rows else pd.DataFrame()

    # 3) Binned hazard by age: observed vs predicted
    duration_max = float(np.max(df["exposure_frames"].to_numpy(dtype=float)))
    edges = np.arange(0.0, duration_max + hazard_bin_size, hazard_bin_size)
    if edges.size < 2:
        edges = np.array([0.0, max(hazard_bin_size, 1.0)])
    if edges[-1] < duration_max:
        edges = np.append(edges, duration_max)

    dur = df["exposure_frames"].to_numpy(dtype=float)
    evt = df["death_event"].to_numpy(dtype=int)
    haz = df["hazard_covariate_per_frame"].to_numpy(dtype=float)

    hazard_cmp_rows = []
    for i in range(edges.size - 1):
        start = float(edges[i])
        end = float(edges[i + 1])
        bin_width = end - start
        exposure_i = np.sum(np.clip(np.minimum(dur, end) - start, 0.0, bin_width))
        if i == edges.size - 2:
            in_bin_evt = (evt == 1) & (dur >= start) & (dur <= end)
        else:
            in_bin_evt = (evt == 1) & (dur >= start) & (dur < end)
        n_events = int(np.sum(in_bin_evt))
        obs_hazard = float(n_events / exposure_i) if exposure_i > 0 else np.nan

        exposure_per_cell = np.clip(np.minimum(dur, end) - start, 0.0, bin_width)
        pred_events = float(np.sum(haz * exposure_per_cell))
        pred_hazard = float(pred_events / exposure_i) if exposure_i > 0 else np.nan

        hazard_cmp_rows.append(
            {
                "bin_start": start,
                "bin_end": end,
                "bin_center": 0.5 * (start + end),
                "n_events": n_events,
                "exposure": float(exposure_i),
                "observed_hazard": obs_hazard,
                "predicted_hazard": pred_hazard,
            }
        )
    hazard_compare_df = pd.DataFrame(hazard_cmp_rows)

    # 4) Covariate effect curves from raw-scale coefficients
    coef_map = {str(r["term"]): float(r["beta_raw_scale"]) for _, r in coef_df.iterrows()}
    intercept_raw = float(coef_map.get("intercept", np.nan))
    predictor_use = [p for p in predictors if p in df.columns and p in coef_map]
    medians = {p: float(np.nanmedian(pd.to_numeric(df[p], errors="coerce"))) for p in predictor_use}

    effect_rows = []
    for p in predictor_use:
        x_vals = pd.to_numeric(df[p], errors="coerce").to_numpy(dtype=float)
        x_vals = x_vals[np.isfinite(x_vals)]
        if x_vals.size == 0:
            continue
        q_lo, q_hi = np.quantile(x_vals, [0.05, 0.95])
        if q_hi <= q_lo:
            q_hi = q_lo + 1e-9
        grid = np.linspace(q_lo, q_hi, 120)
        for x_val in grid:
            eta = intercept_raw
            for q in predictor_use:
                x_q = x_val if q == p else medians[q]
                eta += float(coef_map[q]) * float(x_q)
            eta = float(np.clip(eta, -50.0, 50.0))
            hazard_frame = float(np.exp(eta))
            effect_rows.append(
                {
                    "predictor": p,
                    "x": float(x_val),
                    "hazard_per_frame": hazard_frame,
                    "hazard_per_minute": hazard_frame / FRAME_TO_MINUTES,
                }
            )
    effect_df = pd.DataFrame(effect_rows)

    # Plot panel
    fig, axs = plt.subplots(2, 2, figsize=(14, 10))

    # Calibration
    ax = axs[0, 0]
    ax.plot(
        calibration_df["predicted_death_rate"].to_numpy(dtype=float),
        calibration_df["observed_death_rate"].to_numpy(dtype=float),
        "o-",
        label="decile bins",
    )
    line_max = float(
        max(
            calibration_df["predicted_death_rate"].max() if len(calibration_df) else 1.0,
            calibration_df["observed_death_rate"].max() if len(calibration_df) else 1.0,
        )
    )
    line_max = max(line_max, 1e-6)
    ax.plot([0.0, line_max], [0.0, line_max], "--", color="gray", label="ideal")
    ax.set_xlabel("Predicted death probability")
    ax.set_ylabel("Observed death fraction")
    ax.set_title("Calibration by Predicted Risk")
    ax.grid(True, alpha=0.3)
    ax.legend()

    # KM by risk group
    ax = axs[0, 1]
    color_map = {"low": "tab:green", "mid": "tab:orange", "high": "tab:red"}
    for label in ["low", "mid", "high"]:
        emp = km_empirical_df[km_empirical_df["risk_group"] == label]
        mod = km_model_df[km_model_df["risk_group"] == label]
        if len(emp) > 0:
            ax.step(
                _frame_to_min(emp["time"].to_numpy(dtype=float)),
                emp["survival"].to_numpy(dtype=float),
                where="post",
                color=color_map.get(label, None),
                label=f"{label} risk (KM)",
            )
        if len(mod) > 0:
            ax.plot(
                _frame_to_min(mod["time"].to_numpy(dtype=float)),
                mod["survival_model"].to_numpy(dtype=float),
                "--",
                color=color_map.get(label, None),
                alpha=0.8,
                label=f"{label} risk (model)",
            )
    ax.set_xlabel("Cell age (min)")
    ax.set_ylabel("Survival probability")
    ax.set_ylim(0.0, 1.05)
    ax.set_title("KM by Predicted Risk Group")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9)

    # Hazard data vs model
    ax = axs[1, 0]
    valid = hazard_compare_df.dropna(subset=["observed_hazard", "predicted_hazard"])
    if len(valid) > 0:
        x_min = _frame_to_min(valid["bin_center"].to_numpy(dtype=float))
        ax.plot(
            x_min,
            valid["observed_hazard"].to_numpy(dtype=float) / FRAME_TO_MINUTES,
            "o-",
            label="observed",
        )
        ax.plot(
            x_min,
            valid["predicted_hazard"].to_numpy(dtype=float) / FRAME_TO_MINUTES,
            "s--",
            label="model",
        )
    ax.set_xlabel("Cell age bin center (min)")
    ax.set_ylabel("Hazard (min$^{-1}$)")
    ax.set_title("Binned Hazard: Data vs Model")
    ax.grid(True, alpha=0.3)
    ax.legend()

    # Covariate effects (up to first 3 predictors)
    ax = axs[1, 1]
    for p in predictor_use[:3]:
        sdf = effect_df[effect_df["predictor"] == p]
        if len(sdf) == 0:
            continue
        ax.plot(
            sdf["x"].to_numpy(dtype=float),
            sdf["hazard_per_minute"].to_numpy(dtype=float),
            linewidth=2,
            label=p,
        )
    ax.set_xlabel("Predictor value")
    ax.set_ylabel("Predicted hazard (min$^{-1}$)")
    ax.set_title("Covariate Partial Effects")
    ax.grid(True, alpha=0.3)
    ax.legend()

    plt.tight_layout()
    plt.savefig(f"{output_base}.pdf", dpi=300, bbox_inches="tight")
    plt.show()

    return {
        "calibration_df": calibration_df,
        "km_empirical_df": km_empirical_df,
        "km_model_df": km_model_df,
        "hazard_compare_df": hazard_compare_df,
        "effect_df": effect_df,
        "validation_pdf": f"{output_base}.pdf",
    }


def run_death_model_validation_pipeline(
    predictions_csv,
    coefficients_csv,
    output_dir,
    predictors=("death_radius", "birth_time", "local_density"),
    n_calibration_bins=10,
    hazard_bin_size=20.0,
):
    """Run model-validation plots/tables for covariate death model."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pred_df = pd.read_csv(predictions_csv)
    coef_df = pd.read_csv(coefficients_csv)
    out = plot_death_model_validation(
        pred_df=pred_df,
        coef_df=coef_df,
        output_base=str(out_dir / "death_model_validation"),
        predictors=predictors,
        n_calibration_bins=n_calibration_bins,
        hazard_bin_size=hazard_bin_size,
    )

    calibration_csv = out_dir / "death_model_calibration_bins.csv"
    km_emp_csv = out_dir / "death_model_km_empirical_by_risk.csv"
    km_mod_csv = out_dir / "death_model_km_model_by_risk.csv"
    hazard_cmp_csv = out_dir / "death_model_hazard_data_vs_model.csv"
    effect_csv = out_dir / "death_model_covariate_effect_curves.csv"

    out["calibration_df"].to_csv(calibration_csv, index=False)
    out["km_empirical_df"].to_csv(km_emp_csv, index=False)
    out["km_model_df"].to_csv(km_mod_csv, index=False)
    out["hazard_compare_df"].to_csv(hazard_cmp_csv, index=False)
    out["effect_df"].to_csv(effect_csv, index=False)

    return {
        "validation_pdf": out["validation_pdf"],
        "calibration_csv": str(calibration_csv),
        "km_empirical_csv": str(km_emp_csv),
        "km_model_csv": str(km_mod_csv),
        "hazard_compare_csv": str(hazard_cmp_csv),
        "effect_curves_csv": str(effect_csv),
        "calibration_df": out["calibration_df"],
        "hazard_compare_df": out["hazard_compare_df"],
    }

