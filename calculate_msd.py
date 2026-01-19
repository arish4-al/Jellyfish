import pandas as pd
import numpy as np
from collections import defaultdict

def calculate_msd(input_csv='Video1_full.csv', output_csv='msd_results.csv', print_summary=True):
    """
    Calculates mean squared displacement (MSD) from a CSV file containing 
    columns: 'track_id', 't', 'x', 'y'.
    Results are saved to 'msd_results.csv' by default.
    
    Parameters:
        input_csv (str): Input CSV file path.
        output_csv (str): Output CSV file path for MSD results.
        print_summary (bool): Whether to print progress and summary output.
        
    Returns:
        pd.DataFrame: DataFrame containing MSD results.
    """
    # Read the CSV file
    if print_summary:
        print("Loading data...")
    df = pd.read_csv(input_csv)

    # Group by track_id to get trajectories for each cell
    grouped = df.groupby('track_id')

    # Dictionary to store MSD values for each time lag
    msd_by_lag = defaultdict(list)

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

        # Get positions as numpy array (x, y)
        positions = cell_data[['x', 'y']].values
        times = cell_data['t'].values

        n_points = len(positions)

        if n_points < 2:
            continue

        # Use vectorized operations for efficiency
        for i in range(n_points - 1):
            j_indices = np.arange(i + 1, n_points)
            displacements = positions[j_indices] - positions[i]
            squared_displacements = np.sum(displacements**2, axis=1)
            time_lags = times[j_indices] - times[i]

            for lag, sq_disp in zip(time_lags, squared_displacements):
                msd_by_lag[lag].append(float(sq_disp))

            total_pairs += len(j_indices)

    if print_summary:
        print(f"\nTotal pairs calculated: {total_pairs}")
        print("Calculating mean MSD for each time lag...")

    # Calculate mean MSD for each time lag
    msd_results = []
    for time_lag in sorted(msd_by_lag.keys()):
        values = msd_by_lag[time_lag]
        mean_msd = np.mean(values)
        std_msd = np.std(values)
        n_samples = len(values)
        msd_results.append({
            'time_lag': float(time_lag),
            'msd': float(mean_msd),
            'std': float(std_msd),
            'n_samples': int(n_samples)
        })

    # Create DataFrame with results
    msd_df = pd.DataFrame(msd_results)

    # Save to CSV
    msd_df.to_csv(output_csv, index=False)

    # Print summary
    if print_summary:
        print(f"\nMSD calculation complete!")
        print(f"Number of cells: {len(grouped)}")
        print(f"Number of time lags: {len(msd_df)}")
        print(f"\nFirst 20 time lags:")
        print(msd_df.head(20).to_string(index=False))
        print(f"\nResults saved to '{output_csv}'")
    return msd_df
