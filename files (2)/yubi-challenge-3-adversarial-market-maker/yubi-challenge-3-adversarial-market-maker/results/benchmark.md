Environment: python 3.12.3, x86_64, 30 eval seeds (1000+), 3000 steps/run, wall 69.4s

### Scenario: mixed

| strategy | PnL (ticks·lots) | Sharpe | max DD | max abs inv | mean markout | toxic-lot frac | p50 µs | p99 µs |
|---|---|---|---|---|---|---|---|---|
| fixed_spread | 3,690.5 ± 164.6 | 5.24 | 349.2 | 20.0 | 1.88 | 0.16 | 5.6 | 16.9 |
| avellaneda_naive | 3,420.2 ± 67.2 | 18.80 | 69.3 | 11.7 | 0.72 | 0.27 | 10.1 | 31.0 |
| avellaneda_defended | 3,439.4 ± 71.6 | 18.84 | 69.8 | 11.8 | 0.75 | 0.27 | 11.3 | 33.4 |

### Scenario: calm

| strategy | PnL (ticks·lots) | Sharpe | max DD | max abs inv | mean markout | toxic-lot frac | p50 µs | p99 µs |
|---|---|---|---|---|---|---|---|---|
| fixed_spread | 3,248.5 ± 76.3 | 6.13 | 69.5 | 20.0 | 2.11 | 0.01 | 5.9 | 20.0 |
| avellaneda_naive | 3,956.8 ± 35.5 | 27.91 | 18.9 | 13.2 | 0.94 | 0.10 | 10.4 | 31.8 |
| avellaneda_defended | 3,956.8 ± 35.4 | 27.91 | 18.9 | 13.2 | 0.94 | 0.10 | 11.3 | 33.9 |

### Scenario: toxic

| strategy | PnL (ticks·lots) | Sharpe | max DD | max abs inv | mean markout | toxic-lot frac | p50 µs | p99 µs |
|---|---|---|---|---|---|---|---|---|
| fixed_spread | 2,778.8 ± 381.8 | 3.41 | 599.4 | 20.0 | 1.47 | 0.24 | 6.1 | 21.1 |
| avellaneda_naive | 2,578.5 ± 98.9 | 10.85 | 119.7 | 11.5 | 0.49 | 0.33 | 10.7 | 35.3 |
| avellaneda_defended | 2,629.3 ± 90.5 | 11.08 | 124.4 | 11.4 | 0.54 | 0.33 | 11.7 | 37.3 |

### Scenario: volatile

| strategy | PnL (ticks·lots) | Sharpe | max DD | max abs inv | mean markout | toxic-lot frac | p50 µs | p99 µs |
|---|---|---|---|---|---|---|---|---|
| fixed_spread | 2,861.8 ± 590.0 | 2.50 | 897.8 | 20.0 | 1.10 | 0.37 | 5.9 | 18.9 |
| avellaneda_naive | 1,062.3 ± 123.2 | 3.79 | 190.2 | 10.1 | 0.16 | 0.45 | 10.6 | 33.7 |
| avellaneda_defended | 1,342.3 ± 109.9 | 4.86 | 182.7 | 9.8 | 0.28 | 0.44 | 11.5 | 34.9 |

### Head-to-head tournament (all three strategies in one market, scenario=mixed)

| strategy | mean PnL ± 95% CI | wins |
|---|---|---|
| fixed_spread | 271.3 ± 197.9 | 0 |
| avellaneda_naive | 1,849.2 ± 50.8 | 26 |
| avellaneda_defended | 1,621.5 ± 77.3 | 4 |
