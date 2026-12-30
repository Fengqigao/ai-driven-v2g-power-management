"""Compare four neural power forecasting models with optional Kalman filtering."""
from pathlib import Path
import argparse
import json
import time
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from load_forecaster import ROOT, read_load, kalman_filter, plot_forecasts

MODELS = {
    'ffnn_lm': ((20,), False),
    'ffnn_br': ((20,), True),
    'lag_ffnn_br': ((20,), True),
    'narx': ((10, 5), False),
}


def design_matrices(values, dates):
    if len(values) <= 5 * 672:
        raise ValueError('Use several weeks or the original annual data for a common weekly-lag evaluation.')
    slot = dates.hour.to_numpy() * 4 + dates.minute.to_numpy() // 15
    school = ((dates.day_of_week < 5) & (((dates >= '2021-08-18') & (dates < '2021-12-13')) |
              ((dates >= '2022-01-19') & (dates < '2022-05-10')))).astype(float)
    train_end = int(len(values) * 0.70)
    daily = np.array([values[:train_end][slot[:train_end] == i].mean(axis=0) for i in range(96)])
    features = np.column_stack([values, daily[slot], school, slot + 1])
    steps = np.arange(673, len(values))
    current = features[steps - 1]
    lagged = np.column_stack([current, values[steps - 2], values[steps - 1 - 96], values[steps - 1 - 672]])
    # Open-loop NARX uses the two observed input/output histories available at prediction time.
    narx = np.column_stack([current, features[steps - 2], values[steps - 1], values[steps - 2]])
    return steps, {'ffnn_lm': current, 'ffnn_br': current, 'lag_ffnn_br': lagged, 'narx': narx}


class DenseNetwork:
    def __init__(self, widths, seed):
        rng = np.random.default_rng(seed)
        self.shapes = list(zip(widths[:-1], widths[1:]))
        self.slices = []
        chunks = []
        offset = 0
        for fan_in, fan_out in self.shapes:
            weights = rng.uniform(-np.sqrt(6 / (fan_in + fan_out)), np.sqrt(6 / (fan_in + fan_out)), (fan_in, fan_out))
            chunks.extend([weights.ravel(), np.zeros(fan_out)])
            self.slices.append((slice(offset, offset + fan_in * fan_out), slice(offset + fan_in * fan_out, offset + fan_in * fan_out + fan_out)))
            offset += fan_in * fan_out + fan_out
        self.theta = np.concatenate(chunks)

    def forward(self, x, theta, jacobian=False):
        activations = [x]
        matrices = []
        for i, ((fan_in, fan_out), (ws, bs)) in enumerate(zip(self.shapes, self.slices)):
            w = theta[ws].reshape(fan_in, fan_out)
            matrices.append(w)
            z = activations[-1] @ w + theta[bs]
            activations.append(np.tanh(z) if i < len(self.shapes) - 1 else z)
        prediction = activations[-1]
        if not jacobian:
            return prediction
        n, outputs = prediction.shape
        jac = np.empty((n, outputs, len(theta)))
        delta = np.broadcast_to(np.eye(outputs), (n, outputs, outputs))
        for i in range(len(matrices) - 1, -1, -1):
            ws, bs = self.slices[i]
            grad = np.einsum('ni,nok->noik', activations[i], delta, optimize=True)
            jac[:, :, ws] = grad.reshape(n, outputs, -1)
            jac[:, :, bs] = delta
            if i:
                delta = (delta @ matrices[i].T) * (1 - activations[i][:, None, :] ** 2)
        return prediction, jac.reshape(n * outputs, -1)

    def fit(self, x, y, xv, yv, iterations, bayesian):
        theta = self.theta.copy()
        damping = 1e-3
        alpha, beta = (0.01, 1.0) if bayesian else (0.0, 1.0)
        best, best_val = theta.copy(), np.mean((self.forward(xv, theta) - yv)**2)
        stale = 0
        records = []
        eye = np.eye(len(theta))
        for epoch in range(1, iterations + 1):
            hessian = np.zeros_like(eye)
            gradient = np.zeros_like(theta)
            sse = 0.0
            for start in range(0, len(x), 4096):
                xb, yb = x[start:start+4096], y[start:start+4096]
                prediction, jac = self.forward(xb, theta, jacobian=True)
                residual = (prediction - yb).ravel()
                hessian += jac.T @ jac
                gradient += jac.T @ residual
                sse += residual @ residual
            if bayesian and (epoch == 1 or epoch % 5 == 0):
                eig = np.maximum(np.linalg.eigvalsh(hessian), 0)
                gamma = np.sum(beta * eig / (alpha + beta * eig))
                alpha = float(np.clip(gamma / max(theta @ theta, 1e-12), 1e-9, 1e9))
                beta = float(np.clip((y.size - gamma) / max(sse, 1e-12), 1e-9, 1e9))
            ridge = alpha / beta
            objective = sse + ridge * (theta @ theta)
            system = (hessian + ridge * eye) / y.size
            grad = (gradient + ridge * theta) / y.size
            accepted = False
            for _ in range(12):
                move = np.linalg.solve(system + damping * eye, -grad)
                trial = theta + move
                error = self.forward(x, trial) - y
                cost = np.sum(error**2) + ridge * (trial @ trial)
                if np.isfinite(cost) and cost < objective:
                    theta = trial
                    damping = max(1e-12, damping / 3)
                    accepted = True
                    break
                damping = min(1e12, damping * 5)
            val = np.mean((self.forward(xv, theta) - yv)**2)
            if val < best_val - 1e-10:
                best, best_val, stale = theta.copy(), val, 0
            else:
                stale += 1
            records.append({'epoch': epoch, 'train_mse': float(np.mean((self.forward(x, theta) - y)**2)),
                            'validation_mse': float(val), 'damping': damping, 'alpha': alpha, 'beta': beta,
                            'accepted': accepted})
            if epoch == 1 or epoch % 10 == 0:
                print(f'  epoch {epoch:3d}: validation MSE {val:.6f}', flush=True)
            if stale >= 15 or not accepted or np.linalg.norm(grad, np.inf) < 1e-7:
                break
        self.theta = best
        return pd.DataFrame(records)


def compute_metrics(y, p):
    error = p - y
    nonzero = y != 0
    denominator = abs(y) + abs(p)
    rmse = np.sqrt(np.mean(error**2))
    return {'correlation': np.corrcoef(y, p)[0, 1], 'r2': 1 - np.sum(error**2) / np.sum((y-y.mean())**2),
            'normalized_rmse': rmse / np.mean(abs(y)), 'rmse': rmse, 'mae': np.mean(abs(error)),
            'mape_percent': 100*np.mean(abs(error[nonzero]/y[nonzero])),
            'smape_percent': 200*np.mean(np.divide(abs(error), denominator, out=np.zeros_like(error), where=denominator>0)),
            'max_abs_error': np.max(abs(error)), 'min_abs_error': np.min(abs(error))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--iterations', type=int, default=120)
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--out-dir', type=Path, default=ROOT / 'results' / 'forecast_comparison')
    args = parser.parse_args()
    values, dates = read_load(args.input, return_dates=True)
    steps, matrices = design_matrices(values, dates)
    train = steps < int(len(values)*0.70)
    validation = (steps >= int(len(values)*0.70)) & (steps < int(len(values)*0.80))
    test = steps >= int(len(values)*0.80)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    y = values[steps]
    y_scaler = MinMaxScaler(feature_range=(-1, 1)).fit(y[train])
    normalized_y = y_scaler.transform(y)
    metrics, training = [], []
    for name, (hidden, bayesian) in MODELS.items():
        print(f'Training {name}, {len(steps)} aligned records', flush=True)
        case = args.out_dir / name
        case.mkdir(exist_ok=True)
        features = matrices[name]
        x_scaler = MinMaxScaler(feature_range=(-1,1)).fit(features[train])
        x = x_scaler.transform(features)
        network = DenseNetwork((x.shape[1], *hidden, 2), args.seed)
        start = time.perf_counter()
        history = network.fit(x[train], normalized_y[train], x[validation], normalized_y[validation], args.iterations, bayesian)
        training.append({'model': name, 'epochs': len(history), 'seconds': time.perf_counter()-start,
                         'best_validation_mse': history.validation_mse.min()})
        history.to_csv(case/'training_history.csv', index=False)
        predicted = y_scaler.inverse_transform(network.forward(x, network.theta))
        # Same KF parameters across architectures isolate model differences.
        filtered = kalman_filter(values[steps-1], predicted, 5.0, 2.0)
        frame = pd.DataFrame({'step': steps, 'timestamp': dates[steps], 'actual_p_kw': y[:,0], 'actual_q_kvar': y[:,1],
                             'predicted_p_kw': predicted[:,0], 'predicted_q_kvar': predicted[:,1],
                             'filtered_p_kw': filtered[:,0], 'filtered_q_kvar': filtered[:,1], 'evaluation': test})
        frame.to_csv(case/'forecast.csv',index=False)
        plot_forecasts(frame, case)
        for j, component in enumerate(('active_power','reactive_power')):
            for version, estimate in [('raw', predicted), ('kalman', filtered)]:
                metrics.append({'model': name, 'component': component, 'version': version,
                                **compute_metrics(y[test,j],estimate[test,j])})
        pd.DataFrame(metrics).to_csv(args.out_dir/'forecast_comparison.csv',index=False)
        pd.DataFrame(training).to_csv(args.out_dir/'training_comparison.csv',index=False)
    manifest = {'records': len(values), 'aligned_records': len(steps), 'train': int(train.sum()),
                'validation': int(validation.sum()), 'test': int(test.sum()), 'max_iterations':args.iterations,
                'seed':args.seed, 'daily_lag':96, 'weekly_lag':672, 'kalman_process_noise':5, 'kalman_measurement_noise':2}
    (args.out_dir/'run_manifest.json').write_text(json.dumps(manifest, indent=2))
    import matplotlib.pyplot as plt
    data = pd.DataFrame(metrics)
    fig, axes = plt.subplots(1,2,figsize=(11,4.5),constrained_layout=True)
    for ax, component, units in zip(axes,['active_power','reactive_power'],['kW','kVAr']):
        pivot=data[data.component==component].pivot(index='model',columns='version',values='rmse').reindex(list(MODELS))
        pivot[['raw','kalman']].plot.bar(ax=ax,color=['#527a9e','#da8b45'],rot=15)
        ax.set_title(component.replace('_',' ').title()); ax.set_ylabel(f'RMSE ({units})'); ax.set_xlabel(''); ax.grid(axis='y',alpha=.2)
    fig.savefig(args.out_dir/'model_rmse_comparison.png',dpi=180); plt.close(fig)
    print(data[['model','component','version','rmse','mae','mape_percent']].to_string(index=False))


if __name__ == '__main__':
    main()
