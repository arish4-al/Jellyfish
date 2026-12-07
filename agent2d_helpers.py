"""2D agent-based progenitor/neuron simulation on an annulus (mouth edge to rim).

Copied from lienkaemper/JellySims `src/agent_based_helpers.py` (commit 79e5f6a, 2026-12-04).
Changes here (see journals/2026-12-04_agent2d.md):
- `birth_time` is reset when a progenitor differentiates, so a neuron's age is its time
  since differentiation (the original kept the progenitor's birth time).
- `simulate(..., return_events=True)` also returns every differentiation event (time,
  position, cell id) at the step it happens, instead of inferring births from snapshots.
Units are whatever the caller uses; agent2d_sim.py uses µm and hours, as the 1D fits do.
- `simulate(..., ablation_time=, wipe_h=)`: ablation removes all neurons; neurons that mature
  within `wipe_h` hours after ablation are removed (fixed post-ablation gap rule, 2026-12-04).
- `initial_neurons`: neurons present at t = 0 (neuron feedback, 2026-12-06).
Step order: [ablate] -> move/reflect -> differentiate -> death (and gap wipe) -> inject at bulbs.
The numba twin agent2d_fast.simulate_births_2d_fast keeps the same order.
"""
import numpy as np
import pandas as pd
from tqdm.auto import tqdm

def _grow_state_arrays(
    positions, cell_types, birth_times, cell_ids, n_active, required_capacity
):
    """Grow the cell-state buffers geometrically, only when they fill."""
    old_capacity = len(cell_types)
    if required_capacity <= old_capacity:
        return positions, cell_types, birth_times, cell_ids

    new_capacity = max(required_capacity, max(1, 2 * old_capacity))
    new_positions = np.empty(
        (new_capacity, positions.shape[1]), dtype=positions.dtype
    )
    new_cell_types = np.empty(new_capacity, dtype=cell_types.dtype)
    new_birth_times = np.empty(new_capacity, dtype=birth_times.dtype)
    new_cell_ids = np.empty(new_capacity, dtype=cell_ids.dtype)

    new_positions[:n_active] = positions[:n_active]
    new_cell_types[:n_active] = cell_types[:n_active]
    new_birth_times[:n_active] = birth_times[:n_active]
    new_cell_ids[:n_active] = cell_ids[:n_active]

    return new_positions, new_cell_types, new_birth_times, new_cell_ids


def _remove_dead_cells(
    positions, cell_types, birth_times, cell_ids, n_active, survives
):
    """Compact living cells to the front of the buffers, without reallocating."""
    if np.all(survives):
        return n_active

    survivor_indices = np.flatnonzero(survives)
    n_survivors = len(survivor_indices)

    positions[:n_survivors] = positions[survivor_indices]
    cell_types[:n_survivors] = cell_types[survivor_indices]
    birth_times[:n_survivors] = birth_times[survivor_indices]
    cell_ids[:n_survivors] = cell_ids[survivor_indices]

    return n_survivors


def _record_snapshot(
    records, time, positions, cell_types, birth_times, cell_ids, n_active
):
    """Save copied arrays for later DataFrame construction."""
    records["times"].append(time)
    records["counts"].append(n_active)
    records["positions"].append(positions[:n_active].copy())
    records["cell_types"].append(cell_types[:n_active].copy())
    records["birth_times"].append(birth_times[:n_active].copy())
    records["cell_ids"].append(cell_ids[:n_active].copy())


def _records_to_dataframe(records):
    """Concatenate all saved snapshots and build the DataFrame once."""
    positions = np.concatenate(records["positions"], axis=0)
    cell_types = np.concatenate(records["cell_types"])
    birth_times = np.concatenate(records["birth_times"])
    cell_ids = np.concatenate(records["cell_ids"])
    times = np.repeat(records["times"], records["counts"])

    return pd.DataFrame({
        "cell_id": cell_ids,
        "time": times,
        "x": positions[:, 0],
        "y": positions[:, 1],
        "cell_type": cell_types,
        "birth_time": birth_times,
    })


def _reflect_step(positions, displacement, radius, r_mouth):
    """Apply specular reflection to a proposed straight-line movement step."""
    segment_starts = positions.copy()
    remaining = displacement.copy()
    endpoints = positions + displacement
    distances = np.linalg.norm(endpoints, axis=1)
    invalid = (distances > radius) | (distances < r_mouth)

    while np.any(invalid):
        indices = np.flatnonzero(invalid)
        starts = segment_starts[indices]
        steps = remaining[indices]
        inner = np.linalg.norm(endpoints[indices], axis=1) < r_mouth
        boundary_radii = np.where(inner, r_mouth, radius)

        a = np.sum(steps * steps, axis=1)
        b = 2 * np.sum(starts * steps, axis=1)
        c = np.sum(starts * starts, axis=1) - boundary_radii**2
        discriminant = np.maximum(b**2 - 4 * a * c, 0)
        sqrt_discriminant = np.sqrt(discriminant)
        hit_fraction = np.clip(
            (-b + np.where(inner, -sqrt_discriminant, sqrt_discriminant))
            / (2 * a),
            0,
            1,
        )

        hits = starts + hit_fraction[:, None] * steps
        normals = hits / boundary_radii[:, None]
        residual = (1 - hit_fraction)[:, None] * steps
        normal_motion = np.sum(residual * normals, axis=1)
        residual_length = np.linalg.norm(residual, axis=1)

        grazing = (
            (hit_fraction <= 1e-12)
            & (np.abs(normal_motion) <= 1e-12 * residual_length)
        )
        if np.any(grazing):
            tangents = np.column_stack((-normals[:, 1], normals[:, 0]))
            tangent_distance = np.sum(residual * tangents, axis=1)
            angles = np.arctan2(hits[:, 1], hits[:, 0])
            angles[grazing] += (
                tangent_distance[grazing] / boundary_radii[grazing]
            )
            grazing_radii = np.where(
                inner[grazing],
                np.nextafter(boundary_radii[grazing], np.inf),
                np.nextafter(boundary_radii[grazing], 0.0),
            )
            endpoints[indices[grazing]] = (
                grazing_radii[:, None]
                * np.column_stack(
                    (np.cos(angles[grazing]), np.sin(angles[grazing]))
                )
            )

        reflected = residual - 2 * normal_motion[:, None] * normals
        segment_starts[indices[~grazing]] = hits[~grazing]
        remaining[indices[~grazing]] = reflected[~grazing]
        endpoints[indices[~grazing]] = (
            hits[~grazing] + reflected[~grazing]
        )
        distances = np.linalg.norm(endpoints, axis=1)
        invalid = (distances > radius) | (distances < r_mouth)

    # Remove tiny floating-point overshoots at either boundary.
    roundoff_outside = distances > radius
    endpoints[roundoff_outside] *= (
        np.nextafter(radius, 0.0) / distances[roundoff_outside]
    )[:, None]
    roundoff_inside = distances < r_mouth
    endpoints[roundoff_inside] *= (
        np.nextafter(r_mouth, np.inf) / distances[roundoff_inside]
    )[:, None]
    return endpoints


def simulate(
    *,
    N_initial,
    n_bulbs,
    radius,
    r_mouth,
    progenitor_type,
    neuron_type,
    T_max,  # Maximum simulated time
    dt,
    diffusion_fn,
    diffusion_parameters,
    drift_fn,
    birth_rate_fn,
    birth_rate_parameters,
    differentiation_rate_fn,
    differentiation_rate_parameters,
    death_rate_fn,
    death_rate_parameters,
    drift_parameters,
    save_every=1,
    seed=0,
    show_progress=False,
    return_events=False,
    ablation_time=None,
    wipe_h=0.0,
    initial_neurons=None,
    neuron_start=None,
):
    """Run the agent simulation.

    ``ablation_time`` (optional): at the first step with ``time > ablation_time`` every neuron is
    removed. Progenitors are kept (f_surv = 1). Rate functions see ``time`` and switch their own
    parameters at ablation. ``wipe_h``: progenitors that differentiate in
    ``(ablation_time, ablation_time + wipe_h]`` are removed instead of becoming neurons (the fixed
    post-ablation gap rule, journals/2026-12-04_agent2d.md); they are still logged, with ``wiped``.
    ``initial_neurons`` (optional, (n, 2) array): neurons present at t = 0, age 0.
    ``neuron_start`` (optional): progenitors that differentiate at ``time <= neuron_start`` are removed
    instead of becoming neurons (frozen first-frame neurons during the burn); they are still logged.
    """
    rng = np.random.default_rng(seed)
    events = {"time": [], "x": [], "y": [], "cell_id": [], "wiped": []}
    ablated = ablation_time is None

    bulb_angles = np.linspace(0, 2 * np.pi, n_bulbs, endpoint=False)
    bulb_positions = radius * np.column_stack(
        (np.cos(bulb_angles), np.sin(bulb_angles))
    )

    initial_bulb_indices = rng.integers(0, n_bulbs, size=N_initial)
    initial_positions = bulb_positions[initial_bulb_indices]

    capacity = max(N_initial, 1)
    positions = np.empty((capacity, 2), dtype=float)
    positions[:N_initial] = initial_positions

    cell_types = np.empty(capacity, dtype=np.int8)
    cell_types[:N_initial] = progenitor_type

    birth_times = np.empty(capacity, dtype=float)
    birth_times[:N_initial] = 0.0

    cell_ids = np.empty(capacity, dtype=np.int64)
    cell_ids[:N_initial] = np.arange(N_initial)

    n_active = N_initial
    next_cell_id = N_initial
    if initial_neurons is not None and len(initial_neurons):
        n0 = len(initial_neurons)
        positions, cell_types, birth_times, cell_ids = _grow_state_arrays(
            positions, cell_types, birth_times, cell_ids, n_active, n_active + n0
        )
        positions[n_active:n_active + n0] = initial_neurons
        cell_types[n_active:n_active + n0] = neuron_type
        birth_times[n_active:n_active + n0] = 0.0
        cell_ids[n_active:n_active + n0] = np.arange(next_cell_id, next_cell_id + n0)
        n_active += n0
        next_cell_id += n0

    records = {
        "times": [],
        "counts": [],
        "positions": [],
        "cell_types": [],
        "birth_times": [],
        "cell_ids": [],
    }
    _record_snapshot(
        records, 0.0, positions, cell_types, birth_times, cell_ids, n_active
    )

    n_steps = round(T_max / dt)

    steps = range(1, n_steps + 1)
    if show_progress:
        steps = tqdm(
            steps,
            desc="Simulation steps",
            position=1,
            leave=False,
        )

    for step in steps:
        time = step * dt

        if not ablated and time > ablation_time:
            # Ablation: remove every neuron; progenitors survive.
            n_active = _remove_dead_cells(
                positions, cell_types, birth_times, cell_ids, n_active,
                cell_types[:n_active] != neuron_type,
            )
            ablated = True
        in_wipe_window = (
            ablation_time is not None and ablation_time < time <= ablation_time + wipe_h
        )

        active_positions = positions[:n_active]
        active_types = cell_types[:n_active]
        active_birth_times = birth_times[:n_active]

        # Move cells.
        drift = drift_fn(
            active_positions,
            active_types,
            time,
            progenitor_type=progenitor_type,
            neuron_type=neuron_type,
            **drift_parameters,
        )
        diffusion_coefficients = diffusion_fn(
            active_positions,
            active_types,
            time,
            progenitor_type=progenitor_type,
            neuron_type=neuron_type,
            **diffusion_parameters,
        )
        displacement = drift * dt + rng.normal(
            size=active_positions.shape
        ) * np.sqrt(2 * diffusion_coefficients[:, None] * dt)
        active_positions[:] = _reflect_step(
            active_positions, displacement, radius, r_mouth
        )

        # Differentiate progenitors into neurons.
        progenitor_indices = np.flatnonzero(
            active_types == progenitor_type
        )
        progenitor_positions = active_positions[progenitor_indices]
        progenitor_ages = time - active_birth_times[progenitor_indices]
        neuron_positions = active_positions[active_types == neuron_type]

        differentiation_rates = differentiation_rate_fn(
            progenitor_positions,
            progenitor_ages,
            neuron_positions,
            time,
            progenitor_type=progenitor_type,
            neuron_type=neuron_type,
            **differentiation_rate_parameters,
        )
        differentiation_probabilities = -np.expm1(
            -differentiation_rates * dt
        )
        differentiating = (
            rng.random(len(progenitor_indices))
            < differentiation_probabilities
        )
        new_neurons = progenitor_indices[differentiating]
        active_types[new_neurons] = neuron_type
        active_birth_times[new_neurons] = time  # neuron age counts from differentiation
        if return_events and len(new_neurons):
            events["time"].append(np.full(len(new_neurons), time))
            events["x"].append(active_positions[new_neurons, 0].copy())
            events["y"].append(active_positions[new_neurons, 1].copy())
            events["cell_id"].append(cell_ids[:n_active][new_neurons].copy())
            events["wiped"].append(np.full(len(new_neurons), in_wipe_window))

        # Remove dead cells.
        ages = time - active_birth_times
        death_rates = death_rate_fn(
            active_positions,
            ages,
            active_types,
            time,
            progenitor_type=progenitor_type,
            neuron_type=neuron_type,
            **death_rate_parameters,
        )
        death_probabilities = -np.expm1(-death_rates * dt)
        survives = rng.random(n_active) >= death_probabilities
        if in_wipe_window or (neuron_start is not None and time <= neuron_start):
            survives[new_neurons] = False  # post-ablation gap wipe, or burn (neurons frozen)

        n_active = _remove_dead_cells(
            positions,
            cell_types,
            birth_times,
            cell_ids,
            n_active,
            survives,
        )

        # Draw independent birth counts at all bulbs.
        # The rate function returns one rate per bulb.
        birth_rates = birth_rate_fn(
            bulb_positions,
            positions[:n_active],
            cell_types[:n_active],
            time,
            progenitor_type=progenitor_type,
            neuron_type=neuron_type,
            **birth_rate_parameters,
        )
        birth_counts = rng.poisson(birth_rates * dt)
        n_new = int(np.sum(birth_counts))

        if n_new:
            start = n_active
            end = start + n_new

            positions, cell_types, birth_times, cell_ids = _grow_state_arrays(
                positions,
                cell_types,
                birth_times,
                cell_ids,
                n_active,
                end,
            )

            positions[start:end] = np.repeat(
                bulb_positions, birth_counts, axis=0
            )
            cell_types[start:end] = progenitor_type
            birth_times[start:end] = time
            cell_ids[start:end] = np.arange(next_cell_id, next_cell_id + n_new)

            next_cell_id += n_new
            n_active = end

        if step % save_every == 0 or step == n_steps:
            _record_snapshot(
                records,
                time,
                positions,
                cell_types,
                birth_times,
                cell_ids,
                n_active,
            )

    df = _records_to_dataframe(records)
    if not return_events:
        return df
    ev = {
        k: (np.concatenate(v) if v else np.array([], dtype=float))
        for k, v in events.items()
    }
    return df, pd.DataFrame(ev)


