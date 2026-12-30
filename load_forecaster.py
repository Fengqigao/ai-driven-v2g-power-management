from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import MinMaxScaler

ROOT = Path(__file__).resolve().parent


def read_load(path, return_dates=False):
    data = pd.read_excel(path)
    if {'Real', 'Reactive'}.issubset(data.columns):
        values = data[['Real', 'Reactive']]
        base = pd.Timestamp(data.columns[0]).normalize()
        dates = pd.DatetimeIndex(base + pd.to_timedelta(data.iloc[:, 0].astype(str)))
    elif {'Timestamp', 'active_power_kw', 'reactive_power_kvar'}.issubset(data.columns):
        values = data[['active_power_kw', 'reactive_power_kvar']]
        dates = pd.DatetimeIndex(pd.to_datetime(data['Timestamp'], format='mixed'))
    else:
        columns = list(data.columns)
        real = next(c for c in columns if 'Union.Electrical Demand Real Power' in str(c))
        reactive = next(c for c in columns if 'Union.Electrical Demand Reactive Power' in str(c))
        values = data[[real, reactive]]
        dates = pd.DatetimeIndex(pd.to_datetime(data.iloc[:, 0], format="mixed"))
    values = values.apply(pd.to_numeric, errors='coerce').to_numpy(float)
    if len(values) < 16 or not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError('Expected at least 16 valid, nonnegative active/reactive load records.')
    return (values, dates) if return_dates else values


def kalman_filter(observed, predicted, process_noise=5.0, measurement_noise=2.0):
    # Original four-state identity dynamics/measurement model; return forecast states.
    estimates = np.empty((len(predicted), 2))
    state = np.array([observed[0, 0], predicted[0, 0], observed[0, 1], predicted[0, 1]])
    covariance = np.ones(4)
    for t, (actual, forecast) in enumerate(zip(observed, predicted)):
        covariance += process_noise
        gain = covariance / (covariance + measurement_noise)
        measurement = np.array([actual[0], forecast[0], actual[1], forecast[1]])
        state += gain * (measurement - state)
        covariance *= 1 - gain
        estimates[t] = state[[1, 3]]
    return estimates


def forecast_load(values, model='narx', iterations=300, seed=2026, dates=None):
    # Chronological split prevents target leakage into the evaluation set.
    split = int(len(values) * 0.8)
    if split < 8:
        raise ValueError('Insufficient observations for chronological training.')
    if dates is None:
        dates = pd.date_range('2021-08-01', periods=len(values), freq='15min')
    slot = dates.hour.to_numpy() * 4 + dates.minute.to_numpy() // 15
    weekday = (dates.day_of_week < 5).astype(float)
    in_term = ((dates >= '2021-08-18') & (dates < '2021-12-13')) | ((dates >= '2022-01-19') & (dates < '2022-05-10'))
    school = weekday * in_term
    daily = np.empty((96, 2))
    average = values[:split].mean(axis=0)
    for j in range(96):
        past = values[:split][slot[:split] == j]
        daily[j] = past.mean(axis=0) if len(past) else average
    features = np.column_stack((values, daily[slot], school, slot + 1))
    if model == 'narx':
        # Two delayed measured input vectors and delayed target feedback.
        x = np.column_stack((features[1:-1], features[:-2], values[1:-1], values[:-2]))
        hidden = (10, 5)
        process, noise = 5.0, 2.0
    else:
        x = features[1:-1]
        hidden = (20,)
        process, noise = 10.0, 5.0
    y = values[2:]
    train = split - 2
    x_scaler = MinMaxScaler(feature_range=(-1, 1)).fit(x[:train])
    y_scaler = MinMaxScaler(feature_range=(-1, 1)).fit(y[:train])
    # sklearn L-BFGS is an explicit substitute for MATLAB trainlm/trainbr.
    network = MLPRegressor(hidden_layer_sizes=hidden, activation='tanh', solver='lbfgs',
                           alpha=0.01 if model == 'ffnn' else 0.0001,
                           max_iter=iterations, random_state=seed)
    network.fit(x_scaler.transform(x[:train]), y_scaler.transform(y[:train]))
    predictions = y_scaler.inverse_transform(network.predict(x_scaler.transform(x)))
    filtered = kalman_filter(values[1:-1], predictions, process, noise)
    results = pd.DataFrame({'step': np.arange(2, len(values)), 'actual_p_kw': y[:, 0],
                            'actual_q_kvar': y[:, 1], 'predicted_p_kw': predictions[:, 0],
                            'predicted_q_kvar': predictions[:, 1], 'filtered_p_kw': filtered[:, 0],
                            'filtered_q_kvar': filtered[:, 1], 'evaluation': np.arange(2, len(values)) >= split})
    return results


def plot_forecasts(result, out_dir):
    """Save forecast comparison plots; emphasize the chronological holdout."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    evaluation = result.loc[result['evaluation'].astype(bool)]
    if evaluation.empty:
        raise ValueError('Forecast plots require at least one evaluation observation.')
    window = evaluation.iloc[:min(96 * 7, len(evaluation))]
    time_scale = 96 if len(result) >= 96 * 7 else 4
    time_unit = 'days' if time_scale == 96 else 'hours'
    colors = {'actual': '#172b4d', 'predicted': '#2679be', 'filtered': '#df7623'}
    for component, unit, title, label in (
            ('p', 'kw', 'Active power', 'Power (kW)'),
            ('q', 'kvar', 'Reactive power', 'Power (kVAr)')):
        fig, axes = plt.subplots(3, 1, figsize=(12, 8), constrained_layout=True)
        fig.suptitle(f'{title} forecasting | chronological holdout', fontsize=15, fontweight='bold')
        for axis, frame in zip(axes[:2], (result, window)):
            for method, name in [('actual', 'Measured'), ('predicted', 'Neural forecast'), ('filtered', 'Kalman estimate')]:
                axis.plot(frame.step / time_scale, frame[f'{method}_{component}_{unit}'],
                          color=colors[method], linewidth=0.9, alpha=0.85, label=name)
            axis.set_ylabel(label)
            axis.grid(alpha=0.2)
        axes[0].axvspan(evaluation.step.iloc[0] / time_scale, evaluation.step.iloc[-1] / time_scale,
                        color='#95c8df', alpha=0.18, label='Held-out evaluation')
        axes[0].set_title('Full input period', loc='left')
        axes[0].legend(ncol=4, fontsize=9)
        axes[1].set_title('First held-out evaluation window', loc='left')
        axes[1].legend(ncol=3, fontsize=9)
        actual = window[f'actual_{component}_{unit}'].to_numpy()
        for method, name in [('predicted', 'Neural forecast'), ('filtered', 'Kalman estimate')]:
            error = window[f'{method}_{component}_{unit}'].to_numpy() - actual
            axes[2].plot(window.step / time_scale, error, linewidth=0.9, color=colors[method], label=name)
        axes[2].axhline(0, color='#506070', linewidth=0.8)
        axes[2].set_title('Signed forecast error in the held-out window', loc='left')
        axes[2].set_ylabel(label)
        axes[2].legend(ncol=2, fontsize=9)
        axes[2].grid(alpha=0.2)
        for axis in axes:
            axis.set_xlabel(f'Elapsed time ({time_unit})')
        fig.savefig(out_dir / f'{"active" if component == "p" else "reactive"}_power_forecast.png', dpi=180)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description='Train and evaluate one-step P/Q forecasting.')
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--model', choices=['narx', 'ffnn'], default='narx')
    parser.add_argument('--iterations', type=int, default=300)
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--out-dir', type=Path, default=ROOT / 'results' / 'forecast')
    args = parser.parse_args()
    values, dates = read_load(args.input, return_dates=True)
    result = forecast_load(values, args.model, args.iterations, args.seed, dates)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.out_dir / 'forecast.csv', index=False)
    test = result[result.evaluation]
    metrics = []
    for component, unit in [('p', 'kw'), ('q', 'kvar')]:
        actual = test[f'actual_{component}_{unit}'].to_numpy()
        for method in ('predicted', 'filtered'):
            error = test[f'{method}_{component}_{unit}'].to_numpy() - actual
            metrics.append({'component': component, 'method': method,
                            'rmse': np.sqrt(np.mean(error**2)), 'mae': np.mean(abs(error)),
                            'mape_percent': 100 * np.mean(abs(error[actual != 0] / actual[actual != 0])) if np.any(actual != 0) else np.nan})
    pd.DataFrame(metrics).to_csv(args.out_dir / 'forecast_metrics.csv', index=False)
    plot_forecasts(result, args.out_dir)
    print(pd.DataFrame(metrics).to_string(index=False))


if __name__ == '__main__':
    main()
