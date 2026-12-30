# Example inputs

The four single-day load profiles provide 96 quarter-hour samples of active power, reactive power, power factor and apparent power. They contain processed building-level load measurements. Confirm redistribution permission before public upload.

The `synthetic_training.xlsx` workbook contains 4,032 generated samples spanning 42 days, with the columns `Timestamp`, `active_power_kw` and `reactive_power_kvar`. It was generated with a fixed random seed (2026), a weekday-scaled daily sinusoidal activity profile, a slower 14-day variation, and additive Gaussian noise. It provides an independent multi-week dataset for running all four forecasting architectures.

The selected annual model-comparison results were obtained using a separate annual measurement workbook with 35,040 quarter-hour records. The annual source workbook is maintained externally. To use your own annual data, provide the timestamp and two power columns in the same schema as the synthetic example and pass its path to `compare_forecasters.py --input`.
