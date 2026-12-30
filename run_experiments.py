from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from v2g_controller import ROOT, SCENARIOS, simulate


def run_case(name, output, forecast_path=None):
    scenario = SCENARIOS[name]
    data = pd.read_excel(ROOT / 'data' / scenario.workbook)
    loads = data[['Real', 'Reactive']].to_numpy(float)
    forecast = None
    if forecast_path is not None:
        table = pd.read_csv(forecast_path)
        steps = table['step'].to_numpy(int)
        if len(steps) == 0 or len(np.unique(steps)) != len(steps) or np.any((steps < 0) | (steps >= 96)):
            raise ValueError('Provide unique forecast steps within the selected day (0 through 95).')
        if not np.allclose(table[['actual_p_kw', 'actual_q_kvar']].to_numpy(float), loads[steps]):
            raise ValueError('Forecast measurements do not match the selected operating day.')
        # Keep the previous-measurement baseline for warm-up and training rows.
        forecast = np.vstack((loads[:1], loads[:-1]))
        evaluation = table['evaluation'].astype(bool).to_numpy()
        forecast[steps[evaluation]] = table.loc[evaluation, ['filtered_p_kw', 'filtered_q_kvar']].to_numpy(float)
    results = simulate(scenario, loads, forecast)
    case_dir = output / name
    case_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(case_dir / 'timeseries.csv', index=False)
    fig, axes = plt.subplots(4, 1, figsize=(10, 9), sharex=True, constrained_layout=True)
    for ax, columns, label in zip(axes, [('load_p_kw', 'grid_p_kw'), ('load_q_kvar', 'grid_q_kvar'),
                                         ('power_factor_before', 'power_factor_after'), ('fleet_energy_kwh',)],
                                  ['Active power (kW)', 'Reactive power (kVAr)', 'Power factor', 'Fleet energy (kWh)']):
        for column in columns:
            ax.plot(results.hour, results[column], label=column.replace('_', ' '))
        ax.set_ylabel(label)
        ax.legend()
        ax.grid(alpha=0.2)
    axes[-1].set_xlabel('Hour')
    fig.savefig(case_dir / 'operation.png', dpi=150)
    plt.close(fig)
    return {'scenario': name, 'steps': len(results), 'peak_before_kw': results.load_p_kw.max(),
            'peak_after_kw': results.grid_p_kw.max(), 'mean_pf_before': results.power_factor_before.mean(),
            'mean_pf_after': results.power_factor_after.mean(), 'min_pf_after': results.power_factor_after.min()}


def main():
    parser = argparse.ArgumentParser(description='Run V2G power compensation scenarios.')
    parser.add_argument('--scenario', choices=['all', *SCENARIOS], default='all')
    parser.add_argument('--out-dir', type=Path, default=ROOT / 'results' / 'v2g')
    parser.add_argument('--forecast', type=Path, help='Optional 96-step forecast CSV, aligned to the selected day.')
    args = parser.parse_args()
    if args.forecast and args.scenario == 'all':
        parser.error('Select one scenario when passing a forecast.')
    cases = SCENARIOS if args.scenario == 'all' else [args.scenario]
    results = pd.DataFrame([run_case(name, args.out_dir, args.forecast) for name in cases])
    results.to_csv(args.out_dir / 'summary.csv', index=False)
    print(results.to_string(index=False))


if __name__ == '__main__':
    main()
