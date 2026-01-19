import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from collections import defaultdict
from scipy.stats import linregress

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


def calculate_msd_polar(input_csv='Video1_full.csv', output_csv='msd_polar_results.csv', 
                        x_origin=2228.9666272264203, y_origin=2114.1771551266697,
                        print_summary=True):
    """
    Calculates mean squared displacement (MSD) in polar coordinates from a CSV file 
    containing columns: 'track_id', 't', 'x', 'y'.
    
    This function calculates:
    1. Radial MSD: MSD_r = <(r(t+τ) - r(t))²>
    2. Angular MSD: MSD_θ = <(r_avg * (θ(t+τ) - θ(t)))²> where r_avg is the average radius
    3. Raw Angular MSD: MSD_θ_raw = <(θ(t+τ) - θ(t))²> (no normalization, no r_avg)
    4. Total polar MSD: MSD_total = MSD_r + MSD_θ
    
    Results are saved to a CSV file by default.
    
    Parameters:
        input_csv (str): Input CSV file path.
        output_csv (str): Output CSV file path for MSD results.
        x_origin (float): x-coordinate of the origin point for polar conversion.
        y_origin (float): y-coordinate of the origin point for polar conversion.
        print_summary (bool): Whether to print progress and summary output.
        
    Returns:
        pd.DataFrame: DataFrame containing MSD results with columns:
            - time_lag: Time lag τ
            - msd_r: Radial MSD
            - msd_theta: Angular MSD (normalized, with r_avg)
            - msd_theta_raw: Raw angular MSD (no normalization, no r_avg)
            - msd_total: Total polar MSD (radial + angular)
            - std_r: Standard deviation of radial MSD
            - std_theta: Standard deviation of angular MSD
            - std_theta_raw: Standard deviation of raw angular MSD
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

    # Group by track_id to get trajectories for each cell
    grouped = df_polar.groupby('track_id')

    # Dictionary to store MSD values for each time lag
    msd_r_by_lag = defaultdict(list)
    msd_theta_by_lag = defaultdict(list)
    msd_theta_raw_by_lag = defaultdict(list)  # Raw angular MSD (no normalization, no r_avg)
    msd_total_by_lag = defaultdict(list)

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
                msd_r_by_lag[lag].append(float(msd_r_val))
                msd_theta_by_lag[lag].append(float(msd_theta_val))
                msd_theta_raw_by_lag[lag].append(float(msd_theta_raw_val))
                msd_total_by_lag[lag].append(float(msd_total_val))

            total_pairs += len(j_indices)

    if print_summary:
        print(f"\nTotal pairs calculated: {total_pairs}")
        print("Calculating mean MSD for each time lag...")

    # Calculate mean MSD for each time lag
    msd_results = []
    for time_lag in sorted(msd_r_by_lag.keys()):
        # Radial MSD
        r_values = msd_r_by_lag[time_lag]
        mean_msd_r = np.mean(r_values)
        std_msd_r = np.std(r_values)
        
        # Angular MSD
        theta_values = msd_theta_by_lag[time_lag]
        mean_msd_theta = np.mean(theta_values)
        std_msd_theta = np.std(theta_values)
        
        # Raw angular MSD
        theta_raw_values = msd_theta_raw_by_lag[time_lag]
        mean_msd_theta_raw = np.mean(theta_raw_values)
        std_msd_theta_raw = np.std(theta_raw_values)
        
        # Total MSD
        total_values = msd_total_by_lag[time_lag]
        mean_msd_total = np.mean(total_values)
        std_msd_total = np.std(total_values)
        
        n_samples = len(r_values)
        
        msd_results.append({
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
        print(f"\nPolar MSD calculation complete!")
        print(f"Number of cells: {len(grouped)}")
        print(f"Number of time lags: {len(msd_df)}")
        print(f"\nFirst 20 time lags:")
        print(msd_df.head(20).to_string(index=False))
        print(f"\nResults saved to '{output_csv}'")
    return msd_df


def plot_msd_polar(df, plot_name, n_fit=20):
    """
    Plot radial, angular, and raw angular MSD in three panels with log-log scales and linear fits.
    
    Parameters:
        df (pd.DataFrame): DataFrame with columns 'time_lag', 'msd_r', 'msd_theta', 
                           'msd_theta_raw', 'std_r', 'std_theta', 'std_theta_raw'
        plot_name (str): Name for saving the plot (without extension)
        n_fit (int): Number of points to use for linear fit. Default: 20
    """
    # Create figure with three subplots
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(20, 6))
    
    # ===== Radial MSD Plot =====
    ax1.plot(df['time_lag'], df['msd_r'], 'o-', linewidth=2, markersize=4, 
             label='Radial MSD', color='blue')
    ax1.errorbar(df['time_lag'], df['msd_r'], yerr=df['std_r'], 
                fmt='none', alpha=0.3, capsize=2, color='blue', label='±1 std')
    
    # Linear fit for radial MSD
    x_fit_r = df['time_lag'][:n_fit]
    y_fit_r = df['msd_r'][:n_fit]
    mask_r = (x_fit_r > 0) & (y_fit_r > 0)
    if np.sum(mask_r) > 1:
        x_log_r = np.log10(x_fit_r[mask_r])
        y_log_r = np.log10(y_fit_r[mask_r])
        slope_r, intercept_r, _, _, _ = linregress(x_log_r, y_log_r)
        
        # Plot fit line
        fit_x_r = df['time_lag'][df['time_lag'] > 0]
        fit_x_log_r = np.log10(fit_x_r)
        fit_y_log_r = slope_r * fit_x_log_r + intercept_r
        fit_y_r = 10**fit_y_log_r
        ax1.plot(fit_x_r, fit_y_r, '--', color='green', 
                label=f'Fit (slope={slope_r:.2f})')
        print(f"Radial MSD log-log fit slope (first {n_fit} lags): {slope_r:.2f}")
    
    ax1.set_xscale('log')
    ax1.set_yscale('log')
    ax1.set_xlabel('Time Lag (τ) [log scale]', fontsize=12)
    ax1.set_ylabel('Radial MSD [log scale]', fontsize=12)
    ax1.set_title('Radial MSD', fontsize=14, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # ===== Angular MSD Plot =====
    ax2.plot(df['time_lag'], df['msd_theta'], 'o-', linewidth=2, markersize=4, 
             label='Angular MSD', color='red')
    ax2.errorbar(df['time_lag'], df['msd_theta'], yerr=df['std_theta'], 
                fmt='none', alpha=0.3, capsize=2, color='red', label='±1 std')
    
    # Linear fit for angular MSD
    x_fit_theta = df['time_lag'][:n_fit]
    y_fit_theta = df['msd_theta'][:n_fit]
    mask_theta = (x_fit_theta > 0) & (y_fit_theta > 0)
    if np.sum(mask_theta) > 1:
        x_log_theta = np.log10(x_fit_theta[mask_theta])
        y_log_theta = np.log10(y_fit_theta[mask_theta])
        slope_theta, intercept_theta, _, _, _ = linregress(x_log_theta, y_log_theta)
        
        # Plot fit line
        fit_x_theta = df['time_lag'][df['time_lag'] > 0]
        fit_x_log_theta = np.log10(fit_x_theta)
        fit_y_log_theta = slope_theta * fit_x_log_theta + intercept_theta
        fit_y_theta = 10**fit_y_log_theta
        ax2.plot(fit_x_theta, fit_y_theta, '--', color='green', 
                label=f'Fit (slope={slope_theta:.2f})')
        print(f"Angular MSD log-log fit slope (first {n_fit} lags): {slope_theta:.2f}")
    
    ax2.set_xscale('log')
    ax2.set_yscale('log')
    ax2.set_xlabel('Time Lag (τ) [log scale]', fontsize=12)
    ax2.set_ylabel('Angular MSD [log scale]', fontsize=12)
    ax2.set_title('Angular MSD (raw angle * r_avg)', fontsize=14, fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # ===== Raw Angular MSD Plot =====
    ax3.plot(df['time_lag'], df['msd_theta_raw'], 'o-', linewidth=2, markersize=4, 
             label='Raw Angular MSD', color='purple')
    ax3.errorbar(df['time_lag'], df['msd_theta_raw'], yerr=df['std_theta_raw'], 
                fmt='none', alpha=0.3, capsize=2, color='purple', label='±1 std')
    
    # Linear fit for raw angular MSD
    x_fit_theta_raw = df['time_lag'][:n_fit]
    y_fit_theta_raw = df['msd_theta_raw'][:n_fit]
    mask_theta_raw = (x_fit_theta_raw > 0) & (y_fit_theta_raw > 0)
    if np.sum(mask_theta_raw) > 1:
        x_log_theta_raw = np.log10(x_fit_theta_raw[mask_theta_raw])
        y_log_theta_raw = np.log10(y_fit_theta_raw[mask_theta_raw])
        slope_theta_raw, intercept_theta_raw, _, _, _ = linregress(x_log_theta_raw, y_log_theta_raw)
        
        # Plot fit line
        fit_x_theta_raw = df['time_lag'][df['time_lag'] > 0]
        fit_x_log_theta_raw = np.log10(fit_x_theta_raw)
        fit_y_log_theta_raw = slope_theta_raw * fit_x_log_theta_raw + intercept_theta_raw
        fit_y_theta_raw = 10**fit_y_log_theta_raw
        ax3.plot(fit_x_theta_raw, fit_y_theta_raw, '--', color='green', 
                label=f'Fit (slope={slope_theta_raw:.2f})')
        print(f"Raw Angular MSD log-log fit slope (first {n_fit} lags): {slope_theta_raw:.2f}")
    
    ax3.set_xscale('log')
    ax3.set_yscale('log')
    ax3.set_xlabel('Time Lag (τ) [log scale]', fontsize=12)
    ax3.set_ylabel('Raw Angular MSD [log scale]', fontsize=12)
    ax3.set_title('Raw Angular MSD', fontsize=14, fontweight='bold')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save the plot
    plt.savefig(f'{plot_name}.pdf', dpi=300, bbox_inches='tight')
    
    # Show the plot
    plt.show()


