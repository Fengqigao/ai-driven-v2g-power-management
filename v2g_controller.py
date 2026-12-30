from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DT = 0.25
CHARGER_KVA = 0.24 * 48
SOC_MAX = 0.83
SOC_MIN = 0.20
CAPACITY = np.repeat([123.0, 95.0, 57.5, 96.0], [7, 2, 2, 13])
GROUPS = (slice(0, 7), slice(7, 9), slice(9, 11), slice(11, 24))


@dataclass(frozen=True)
class Scenario:
    workbook: str
    p_target: float
    daytime: tuple
    nighttime: tuple
    return_losses: tuple


SCENARIOS = {
    'active_power': Scenario('PEV_9_21.xlsx', 800, (5, 2, 1, 11), (6, 2, 2, 13),
                             ((0.004255,), (), (0.3415,), (0.02638, 0.06383))),
    'reactive_power': Scenario('PEV_7_19.xlsx', 800, (6, 2, 2, 12), (6, 2, 2, 12),
                               ((), (), (), ())),
    'power_factor': Scenario('PEV_12_25.xlsx', 800, (7, 2, 2, 12), (7, 2, 2, 13),
                             ((), (), (), (0.3144,))),
    'limited_ev': Scenario('PEV_4_8.xlsx', 735, (3, 2, 2, 2), (6, 2, 2, 10),
                           ((0.04256, 0.15106, 0.21702), (), (), (0.1477, 0.1705, 0.1894, 0.2652, 0.2727, 0.2871, 0.3617, 0.3769))),
}


def availability(counts):
    mask = np.zeros(len(CAPACITY), dtype=bool)
    for group, count in zip(GROUPS, counts):
        mask[group.start:group.start + count] = True
    return mask


def distributed_power(request, limits):
    # Equal-rate allocation, capped by per-vehicle energy and charger headroom.
    request = min(max(0.0, request), limits.sum())
    result = np.zeros_like(limits)
    eligible = np.argsort(limits)
    eligible = eligible[limits[eligible] > 0]
    for position, i in enumerate(eligible):
        assigned = min(limits[i], request / (len(eligible) - position))
        result[i] = assigned
        request -= assigned
        if request <= 1e-12:
            break
    return result


def simulate(scenario, loads, predicted=None):
    if loads.shape != (96, 2) or not np.isfinite(loads).all():
        raise ValueError('Expected 96 finite quarter-hour P/Q records.')
    if predicted is not None and (predicted.shape != loads.shape or not np.isfinite(predicted).all()):
        raise ValueError('Forecast must contain 96 finite aligned P/Q records.')
    day_mask = availability(scenario.daytime)
    night_mask = availability(scenario.nighttime)
    energy = np.where(day_mask, CAPACITY * SOC_MAX, 0.0)
    records = []
    pending = loads[0]
    for t, (p, q) in enumerate(loads):
        if t == 48:
            for group, day, night, losses in zip(GROUPS, scenario.daytime, scenario.nighttime, scenario.return_losses):
                if len(losses) != night - day:
                    raise ValueError('Missing return-trip energy values.')
                indices = np.arange(group.start + day, group.start + night)
                energy[indices] = CAPACITY[indices] * (SOC_MAX - np.array(losses))
        active = day_mask if t < 48 else night_mask
        before = energy.copy()
        # A command based on the last measurement (or earlier forecast) is applied here.
        ref_p, ref_q = pending
        remaining = 96 - t - 1
        min_energy = np.maximum(CAPACITY * SOC_MIN, CAPACITY * SOC_MAX - remaining * CHARGER_KVA * DT)
        discharge_limit = np.where(active, np.clip((energy - min_energy) / DT, 0, CHARGER_KVA), 0)
        charge_limit = np.where(active, np.clip((CAPACITY * SOC_MAX - energy) / DT, 0, CHARGER_KVA), 0)
        if ref_p > scenario.p_target:
            discharge = distributed_power(ref_p - scenario.p_target, discharge_limit)
            charge = np.zeros_like(discharge)
        else:
            discharge = np.zeros_like(charge_limit)
            charge = distributed_power(0.8 * (scenario.p_target - ref_p), charge_limit)
        energy += DT * (charge - discharge)
        active_power = charge - discharge
        q_target = min(150.0, max(0.0, ref_p + active_power.sum()) * np.tan(np.arccos(0.965)))
        q_limit = np.where(active, np.sqrt(np.maximum(0, CHARGER_KVA**2 - active_power**2)), 0)
        compensation = distributed_power(ref_q - q_target, q_limit)
        p_after = p + active_power.sum()
        q_after = q - compensation.sum()
        apparent = np.hypot(p_after, q_after)
        assert np.all(energy[active] >= CAPACITY[active] * SOC_MIN - 1e-8)
        assert np.all(energy[active] <= CAPACITY[active] * SOC_MAX + 1e-8)
        assert np.allclose(energy - before, DT * active_power)
        assert np.all(np.hypot(active_power, compensation) <= CHARGER_KVA + 1e-8)
        records.append({'step': t, 'hour': t * DT, 'load_p_kw': p, 'load_q_kvar': q,
                        'grid_p_kw': p_after, 'grid_q_kvar': q_after,
                        'charge_kw': charge.sum(), 'discharge_kw': discharge.sum(),
                        'reactive_support_kvar': compensation.sum(), 'fleet_energy_kwh': energy.sum(),
                        'available_vehicles': int(active.sum()), 'power_factor_before': p / np.hypot(p, q) if np.hypot(p, q) else 1,
                        'power_factor_after': p_after / apparent if apparent else 1})
        if t + 1 < len(loads):
            pending = predicted[t + 1] if predicted is not None else loads[t]
    return pd.DataFrame(records)
