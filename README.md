# delivery-eta

**Better delivery-date promises for e-commerce orders, with honest out-of-time evaluation.**

Using about 96,000 delivered orders from the Olist Brazilian e-commerce marketplace, this project predicts how many days an order will take from purchase to delivery, and turns those predictions into customer-facing promise dates. The models are compared with the marketplace's own estimated delivery date on orders from a later period than the training data.

## Headline result

At the platform's reliability (about 9% of orders late), a negative binomial model's 90th-percentile promise is **0.8 days shorter, 7% more accurate (MAE) and 9% more accurate (RMSE)** than the platform's promise, and when it is late, it is late by less.

Test set: 46,426 orders purchased January 1 through July 31, 2018; models trained on orders purchased through December 31, 2017. All figures in days.

| Promise | Mean promise | Late share | MAE | RMSE | Days late, when late |
|---|---|---|---|---|---|
| Platform's estimated date | 23.84 | 9.2% | 12.90 | 15.19 | 9.74 |
| Same promise for every order (23.84) | 23.84 | 10.6% | 13.28 | 14.79 | 10.24 |
| **Negative binomial, 90th percentile** | **23.05** | **9.1%** | **11.95** | **13.81** | **8.98** |

The platform's promise is padded by about 11 days on average, yet a promise late only ~9% of the time has to sit near 23 days, because delivery times vary widely. The gain comes mostly from *targeting* the promise better, order by order, rather than from shortening it. The platform's estimate has a larger error spread than a single constant (10.4 vs 9.8 days), so its order-by-order variation adds more noise than information.

## Approach

**Data.** Nine Olist tables loaded into PostgreSQL, joined in a SQL view (`features.order_delivery`) to one row per delivered order: actual delivery days (target), the platform's estimated days, customer and seller state and region, in-state vs interstate, item count, number of sellers, price, freight, weight, package volume, and purchase weekday and month.

**Time-based split**, by purchase date:

| Set | Orders purchased | Orders |
|---|---|---|
| Training | From the start of the data (September 2016) through December 31, 2017 | 43,693 |
| Test | January 1 through July 31, 2018 | 46,426 |
| Excluded | August 1, 2018 onward | — |

Every test order was placed after all training orders, so the model never learns from the future, as a random split would let it. Orders from August 2018 onward are excluded because of right-censoring: an order appears as delivered only if purchase time plus delivery time falls before the data snapshot, so the most recent orders are biased toward fast deliveries.

**Models** (all scored with the same functions in `evaluate.py`):

- **Gamma GLM** with log link (scikit-learn `GammaRegressor`), L2 penalty chosen by time-ordered cross-validation (α = 0.1).
- **Negative binomial GLM** (NB2, statsmodels), delivery days as a count: Var(y) = μ + αμ², with α̂ = 0.31 from the Cameron–Trivedi auxiliary regression. São Paulo (the largest state) is the reference level.
- **XGBoost** with the same Gamma deviance and log link (600 trees, untuned settings), so differences from the GLM come from nonlinearity and interactions.
- **Promise dates** from quantiles: the NB model's fitted distribution, and XGBoost quantile regression (pinball loss).

## Results

**Mean predictions** (test set):

| Model | MAE | Bias | RMSE | Late share |
|---|---|---|---|---|
| Platform's estimate | 12.90 | +11.10 | 15.19 | 9.2% |
| Training-period average | 6.97 | +0.33 | 9.78 | 36.4% |
| Gamma GLM | 5.81 | −0.24 | 8.72 | 37.5% |
| **Negative binomial GLM** | 5.68 | **−0.19** | **8.58** | 37.7% |
| XGBoost | **5.60** | −0.99 | 8.76 | 41.7% |

- Both GLMs cut the training average's error by 17–18% and the platform's by more than half.
- XGBoost's lower MAE comes from predicting about a day short, toward the median, which MAE rewards. Its errors spread more than the NB's, and its RMSE is the worst of the three models. About a third of its bias is in-sample shrinkage; the rest is over-reaction to the 2018 feature mix (it predicted 2018 as about 1 day faster than 2017; the actual change was 0.33 days).
- Mean predictions are late on 37–42% of orders, which is why promises use quantiles instead.

**Calibration of promise quantiles.** A τ-quantile promise should be late on 1 − τ of orders:

| τ | Target late share | NB late share | XGBoost late share |
|---|---|---|---|
| 0.80 | 20% | 16.9% | 26.0% |
| 0.90 | 10% | 9.1% | 15.9% |
| 0.95 | 5% | 5.4% | 9.1% |

The NB's quantiles come from its fitted distribution, so every order's tail borrows strength from all the training data, and they stayed calibrated out of time. XGBoost estimates each tail quantile from the few orders in each leaf, and its upper quantiles came out too low in 2018: it needed τ = 0.95 to reach the NB's late share at τ = 0.90.

The two approaches also differ in cost. One NB fit gives every quantile, since $q_\tau(x) = F^{-1}_{\text{NB}}(\tau;\, \hat\mu(x), \hat\alpha)$ can be evaluated for any τ after fitting. XGBoost minimizes a separate pinball loss for each τ, so the quantiles must be chosen before training (several can be fitted together in one run), and any new τ, such as moving the promise from the 90th to the 92nd percentile, means retraining the model.

**Bias by destination state** (order-weighted mean absolute bias): NB 0.79 days, Gamma GLM 1.19, XGBoost 1.27. The Gamma's single L2 penalty shrank small remote northern states toward the national average and under-predicted them by 8–9 days. All models under-predicted Rio de Janeiro by 2–4 days, a 2018 slowdown that no 2017 feature could capture.

In the NB model, state effects are contrasts against São Paulo, the largest state: the reference's own sampling variance enters every contrast, $\text{Var}(\hat\beta_k) \approx \text{Var}(\log\hat\mu_k) + \text{Var}(\log\hat\mu_{\text{ref}})$, so the largest level keeps it smallest (an early version with Acre, a tiny state, as the reference inflated every standard error). The reference changes neither the predictions nor the joint test of whether state matters; for comparisons with similar states, contrasts against each state's region (below) are more relevant, and individual contrasts should be adjusted for multiple comparisons (26 tests at 5% give about 1.3 false positives by chance).

**State vs region.** Testing each state against its region's order-weighted average and pooling the 18 non-significant states (of 45) into their region left accuracy unchanged (MAE 5.69, weighted state bias 0.78 days): a simpler model at no cost. Remote Amazon states (AM, AP, RR) differed significantly from the rest of the North, up to 42% slower.

**What drives delivery time** (permutation importance, both models agree): in-state vs interstate delivery, freight (a distance proxy), and customer state and region. Seller location matters little, since most sellers are in the Southeast.

## Limitations and next steps

- **Distance is missing.** The features explain only about 23% of the variation in delivery time. True seller-to-customer distance from the geolocation table, or freight per kilogram, is the most promising next feature.
- **Region shrinkage.** Empirical-Bayes shrinkage of each state toward its region, using the NB's own standard errors, would replace the all-or-nothing pooling above.
- **Feature-dependent dispersion.** Letting the NB's dispersion depend on features would allow wider promise intervals for remote destinations.
- **Drift.** Bias should be monitored by destination state in production, with recency-weighted retraining (see Rio de Janeiro).
- **XGBoost is untuned.** Its number of trees and depth were fixed; early stopping on a time-based validation set is the natural refinement.

## How to run

Requirements: PostgreSQL, Python 3.11+. Commands below are for Windows PowerShell (on macOS/Linux use `python3` and `source .venv/bin/activate`).

1. **Database.** Install PostgreSQL, then run `sql/00_setup.sql` as the `postgres` admin user in psql. It creates the `olist` user and database.
2. **Python environment.**
   ```powershell
   py -m venv .venv
   .venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
3. **Data.** `py get_data.py` downloads the Olist dataset from Kaggle into `data/raw/` (no Kaggle account needed). `py load_olist.py` loads the nine CSVs into the `raw` schema.
4. **Feature view.** In psql, connected to the `olist` database as `olist`, run `\i sql/01_order_features.sql`.
5. **Models.**
   ```powershell
   py evaluate.py   # baselines on all delivered orders
   py train.py      # time-based split, GLMs and XGBoost
   py analysis.py   # promise quantiles, state-level bias, importance, state-vs-region test
   ```

The database connection defaults to `postgresql+psycopg://olist:olist@localhost:5432/olist`; set the `DATABASE_URL` environment variable to override it.

## Repository structure

```
delivery-eta/
├── sql/
│   ├── 00_setup.sql            # creates the olist user and database
│   └── 01_order_features.sql   # one-row-per-order feature view, with regions
├── get_data.py                 # downloads the Olist CSVs from Kaggle
├── load_olist.py               # loads the CSVs into Postgres (schema: raw)
├── evaluate.py                 # data loading and scoring (MAE, bias, error sd, late share)
├── train.py                    # time-based split; Gamma GLM, negative binomial GLM, XGBoost
├── analysis.py                 # promise quantiles, state bias, importance, state-vs-region test
└── requirements.txt
```

## Data

[Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) on Kaggle: about 100,000 orders from 2016–2018. The raw data is not included in this repository; see the Kaggle page for its license.
