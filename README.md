# Does Machine Learning Beat HAR(X) in Cross-Asset Realized Volatility?

Live site: https://isaaclustre.github.io/predicting-realized-volatility/
[![Project site preview](assets/preview.png)]

A leakage-safe empirical study comparing Heterogeneous Autoregressive (HAR/HARX) baselines against ridge, lasso, random forests and gradient boosting for forecasting realized volatility across 24 ETFs, evaluated month by month over 165 out-of-sample rounds (January 2013 to September 2026).

**Live project site:** https://github.com/isaaclustre/predicting-realized-volatility

## Summary

- **Question.** Do machine-learning models forecast 5-day and 22-day realized volatility better than the standard HAR/HARX regressions, and does it matter whether one model is fit to all tickers (pooled) or one model per ticker?
- **Data.** Daily prices for 24 ETFs plus the VIX, giving a panel of 130,037 rows (January 2005 to September 2026), with four features (past 1-, 5- and 22-day log realized volatility, and log VIX) and two targets (log realized volatility over the next 5 and 22 days).
- **Models.** VIX-only, HAR, HARX, ridge, lasso, random forest and gradient boosting (LightGBM), each fit pooled and per ticker, giving 14 models at each of two horizons.
- **Evaluation.** Expanding-window walk-forward forecasts, hyperparameters tuned with purged and embargoed k-fold cross-validation, scored with RMSE and QLIKE, and compared with Diebold–Mariano tests using HAC standard errors.

## Key findings

1. **Fitting per ticker is the biggest lever.** Replacing one pooled model with 24 per-ticker models lowers RMSE by roughly 1% to 8% for every family except the VIX-only model, which gains even more. For random forests and gradient boosting the improvement is significant at p < 10⁻⁶ at both horizons.
2. **Per-ticker HARX, ridge and lasso are statistically tied at the top.** They differ by less than 0.0004 RMSE, and their order flips between horizons.
3. **Per-ticker trees trail the linear models.** Random forests and gradient boosting have 1–2% higher RMSE than per-ticker HARX, and the difference is significant (Diebold–Mariano p between 1.4×10⁻⁷ and 1.7×10⁻³).
4. **Pooled, ML is only slightly better than HARX.** Pooled random forests and boosting have about 1% lower RMSE than pooled HARX. This gap was not formally tested.
5. **Implied volatility pays off per asset.** Adding log VIX to HAR cuts per-ticker 5-day RMSE by 4.8% but pooled RMSE by only 1.0%.

## Results

Out-of-sample error on log realized volatility, pooled across tickers and months (lower is better).

| Model | Setup | 5-day RMSE | 5-day QLIKE | 22-day RMSE | 22-day QLIKE |
|---|---|---|---|---|---|
| HARX | per ticker | **0.4332** | **0.3730** | 0.3225 | 0.3142 |
| Ridge | per ticker | 0.4336 | 0.3736 | **0.3222** | **0.3140** |
| Lasso | per ticker | 0.4335 | 0.3737 | 0.3224 | **0.3140** |
| Gradient boosting | per ticker | 0.4374 | 0.3778 | 0.3275 | 0.3211 |
| Random forests | per ticker | 0.4388 | 0.3805 | 0.3283 | 0.3258 |
| Gradient boosting | pooled | 0.4519 | 0.4088 | 0.3477 | 0.3425 |
| Random forests | pooled | 0.4525 | 0.4091 | 0.3474 | 0.3416 |
| HARX | pooled | 0.4555 | 0.4154 | 0.3517 | 0.3453 |

The full 14-model tables and test results are on the project site and in `data/processed/final_results/`.

## Methodology

- **Features and targets.** Realized volatility is computed from daily log returns of adjusted closes. Features use information through day *t*, and targets cover days *t*+1 to *t*+5 (or *t*+22), so they are strictly in the future. The 5-day and 22-day datasets share exactly the same rows.
- **Walk-forward evaluation.** Each month from January 2013 is predicted by models trained on all earlier data, leaving a gap of *h* trading days (5 or 22) so that no training target overlaps the test month.
- **Purged k-fold cross-validation.** Hyperparameters are tuned on five contiguous folds. Rows within *h* days before a fold are purged, and 22 days after it are embargoed, because overlapping targets and rolling features would otherwise leak. Ridge and lasso are retuned every round, and the tree models once a year.
- **Metrics.** RMSE on log volatility, and QLIKE on the variance scale. QLIKE uses a lagged running correction factor to convert log-volatility forecasts into variance forecasts, so it is scored from January 2014.
- **Significance tests.** Diebold–Mariano tests on squared error, with daily loss differences averaged across tickers and Newey–West (HAC) standard errors using *h* lags. Twelve pre-chosen comparisons were run with no multiple-testing adjustment.

## Repository structure

```
README.md
python/     notebooks that cleaned and processed the data, fit the learning models, and conducted the hypothesis tests
docs/       the website (served by GitHub Pages)
data/       the raw and processed data
requirements.txt
```

## Reproducing the results

The notebooks use relative paths (for example `data/processed/df_5.csv`), so run them from the repository root.

```bash
git clone https://github.com/isaaclustre/predicting-realized-volatility
cd predicting-realized-volatility
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```

1. Run `volatility_data_prep.ipynb` to download prices from Yahoo Finance and build `df_5.csv` and `df_22.csv`. Re-downloading may give slightly different numbers if Yahoo has revised its data.
2. Run `volatility_learning.ipynb`. The model-fitting cells are slow. On my machine the full run took roughly eight hours, dominated by the per-ticker gradient boosting runs (about 2.5 hours per horizon) and per-ticker random forests (under an hour per horizon). Ridge, lasso and the linear baselines take minutes. To skip refitting, load the saved predictions from `data/processed/ml_results/` instead.

All random seeds are fixed at 1234.

## Limitations

- Realized volatility is built from daily returns, a noisier proxy than intraday-based measures.
- Only four features are used, and the hyperparameter grids are small.
- The Diebold–Mariano tests use squared error only, so QLIKE rankings are untested. Ridge and lasso are nested with HARX, so their p-values are approximate.
- The study measures statistical accuracy and does not test economic value, for example in a volatility-targeting strategy.

## Possible extensions

Partial pooling by asset group, intraday realized variance, richer cross-asset and macro features, an economic evaluation, and a Model Confidence Set.

## Tech stack

Python, pandas, NumPy, scikit-learn, LightGBM, statsmodels, SciPy, yfinance, joblib. The project site is plain HTML and CSS.

## Author

**Isaac Lustre**, Applied Mathematics, University of Southern California.
https://www.linkedin.com/in/isaac-lustre-548a71318/

