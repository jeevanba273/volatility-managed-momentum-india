# Volatility-managed momentum in India

Code for the paper *Can Volatility Management Tame Momentum Crashes in India? Real-Time Evidence from a Tradable Futures Book* (Jeevan B A).

The study scales the Indian momentum factor by its forecast volatility, estimates every parameter in real time, charges Indian trading costs and compares tradability tiers: the IIMA long-short factor, big winners minus big losers, long-only big winners with and without a Nifty 50 hedge, and momentum portfolios rebuilt from NSE files among the stocks with single-stock futures (long-short in futures, long-only in cash, and hedged). It also compares eleven variance forecasts by their economic value, dissects momentum crashes and applies the rule to the Nifty200 Momentum 30 index.

## Data

The data are public but are not redistributed here. `scripts/run_all.sh` downloads them.

| Data | Source | Used for |
|---|---|---|
| Momentum factor (WML), market premium, risk-free rate and the four size-momentum portfolios, daily, October 1993 to December 2025 | IIM Ahmedabad Indian Fama-French and momentum data library (Agarwalla, Jacob and Varma, IIMA Working Paper 2013-09-05), <https://faculty.iima.ac.in/~iffm/Indian-Fama-French-Momentum/>, releases 2025-12 (main) and 2025-09 (revision check) | Everything |
| Nifty 50 and Nifty200 Momentum 30 total-return indices | NSE Indices, <https://www.niftyindices.com> | Hedge of the long-only tier; investable-index check |
| India VIX | Yahoo Finance (`^INDIAVIX`) | India VIX extension |
| Current Nifty 500 constituents and their monthly prices | NSE Indices list and Yahoo Finance | Turnover estimate |
| Daily bhavcopies for the cash market and equity derivatives, and the derivatives ban lists, November 2001 to December 2025 | NSE archive, <https://nsearchives.nseindia.com> | Stock-level tiers |
| Symbol changes and corporate actions (splits, bonuses, demergers, rights issues, dividends) | NSE archive and NSE corporate filings | Stock-level tiers; dividends for the cash tiers in a robustness check |
| Daily closes of the stocks held in the futures tier | Yahoo Finance | Independent check of the adjusted stock returns |

`data/manifest.json` records the SHA-256 checksum of each IIMA release archive. Stage 01 stops if a downloaded archive does not match, because the library revises its history at each release and the results would then differ from the paper. The statutory trading charges (securities transaction tax, stamp duty, exchange and regulator fees) are in `configs/cost_schedule.csv`, with sources in `docs/cost_schedule_notes.md`.

The NSE files are stored as downloaded under `data/raw/nse`; `data/raw/nse/fetch_log.jsonl` records each file's SHA-256 checksum and `data/raw/nse/ref/manifest.json` the date and checksum of each reference file. Every row of the stock panels carries the symbol the company trades under today, so renamed stocks keep one history. Prices are adjusted with, in order: the exchange's own futures adjustment (read from open interest and its reported change), a zero return on demerger and rights ex-dates, NSE's split and bonus records when the opening price confirms them, and, before 2006, opening gaps at standard split ratios. `results/nse/adjustment_check.json` reports how these sources agree.

## Requirements

Python 3.11 and the packages in `requirements.txt`:

```
python -m venv .venv
.venv/Scripts/activate        # Windows; on Linux or macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

The Chronos-2 forecaster, one of the eleven variance forecasts, runs on a CUDA GPU (8 GB was enough). Install the CUDA build of PyTorch that matches your system before the other packages. Everything else runs on a laptop CPU. A full run takes several hours: the NSE download (about 18,000 files) takes two to four hours, building the stock panels about 20 minutes and the study, with 10,000 bootstrap resamples for every test, a few hours.

## Reproducing the results

```
bash scripts/run_all.sh
```

| Stage | Script | Output |
|---|---|---|
| 00 | `00_novelty_search.py` | Literature search on OpenAlex (runs only if `OPENALEX_API_KEY` is set) |
| 01 | `01_fetch_iima.py` | IIMA releases in `data/raw/iima`, checked against `data/manifest.json` |
| 02 | `02_verify_iima.py` | `results/verify_iima.json`: coverage, WML rebuilt from its legs, market-premium check, revision drift |
| 03 | `03_fetch_market.py` | India VIX and total-return indices in `data/raw/market` |
| 04 | `04_turnover.py` | `results/turnover.json` |
| 05 | `05_fetch_nse.py` | NSE bhavcopies, ban lists, symbol changes and corporate actions in `data/raw/nse` |
| 06 | `06_build_nse_panel.py` | Stock panels, adjustment factors and the stock-level tiers in `data/derived`; checks in `results/nse` |
| 07 | `07_run_study.py` | Forecasts, weights, returns and evaluation for every tier in `results/` and `results/eval/` |
| 08 | `08_replication.py` | Original-form replication, `results/eval/replication.parquet` |
| 09 | `09_crash_vix.py` | Crash anatomy and India VIX, `results/crash/` and `results/vix/` |
| 09b | `09b_cash_intraday_spreads.py` | `results/nse/intraday_spreads.json`: Abdi-Ranaldo spreads of the held stocks from one-minute cash bars in the 15:00-15:30 settlement window, 2016-2025 (licensed Kite Connect bars in the folder named by `KITE_1M_DIR`; skipped without them) |
| 09c | `09c_futures_intraday_spreads.py` | `results/nse/futures_intraday_spreads.json`, `futures_intraday_monthly.parquet`: the same from one-minute bars of the expired near-month futures of a sample of the stocks in the book formed at each month-end, long or short (and of the expiring and next contracts on roll days), from 2011 (licensed ICICI Direct Breeze bars in `data/raw/breeze/bars`, downloaded with `11d_breeze_download.py`; skipped without them) |
| 10 | `10_robustness.py` | Robustness checks, `results/robust/`, including the futures tier with no roll for stocks in the ban period, the cash tiers with dividends and dearer borrowing, and the minimum capital for one contract per stock |
| 11 | `11_external_check.py` | `results/nse/external_check.json`: adjusted stock returns compared with Yahoo Finance closes, and the futures-tier result recomputed with them |
| 12 | `12_inference_extra.py` | `results/eval/inference_extra.json`, `size_study.json`, `mechanism.json`, `terciles.parquet`: Sharpe-ratio intervals, one-sided and basic bootstrap tests, the size of the tests under an imposed null with calibrated p-values, tests against the constant exposure, the gain over it split by leg, gain at optimal leverage, returns by forecast volatility |
| 12b | `12b_test_power.py` | `results/eval/test_power.json`: one-sided tests with other block lengths, power by Sharpe-ratio gap, and the size of the tests in samples simulated from a GJR-GARCH(1,1)-t model |
| 13 | `13_tables_figures.py` | LaTeX tables in `paper/tables/` and figures in `paper/figures/` |

Stage 11f records the order book of every near-month stock future and its cash stock from Kite Connect's quote endpoint during the 15:00-15:30 window of one trading day and compares the quoted spreads with the spreads estimated from the same day's one-minute bars (`results/nse/quote_check.json`); on days of the 2026 closing auction the cash market is compared over 15:00-15:15 only. When that file exists, stage 10 adds a cost stress with the one-minute futures spreads scaled to the quotes. Stages 11c and 11d download licensed one-minute bars through a Kite Connect or an ICICI Direct Breeze account (credentials in the environment; not part of `run_all.sh`); the bars are not redistributed.

Every number in the paper comes from these outputs. Stages depend on earlier ones: stage 10 and stage 11 read `results/nse/spreads_monthly.parquet` from stage 06, stage 11 caches the Yahoo Finance closes it downloads in `data/raw/yahoo_check/`, and stage 13 needs the output of the whole of stage 10 (not only of the steps chosen with `--only`). The configuration that fixes the sample, the headline specification and the cost scenarios is `configs/default.yaml`.

## Code

- `src/vmm/data`: loaders for the IIMA files and market data; NSE bhavcopies (`nse.py`), symbol changes (`symbols.py`), corporate actions (`corpactions.py`), adjusted stock panels (`panel.py`) and the comparison with an independent price source (`external.py`).
- `src/vmm/futures_tier.py`: the stock-level momentum tiers (universe, signal, legs, near-month futures with a roll before expiry, cash winners, hedge).
- `src/vmm/spreads.py`: high-low spread estimates of the stocks the tiers trade, from daily and from one-minute bars.
- `src/vmm/benchmarks.py`: the market-state rule of Singh et al. (2022) on the same data.
- `src/vmm/forecasters`: the variance forecasts (realised variance, EWMA, GJR-GARCH, HAR, semivariance HAR, LightGBM, Chronos-2).
- `src/vmm/recipes.py`: the volatility-management rules (Barroso and Santa-Clara, Moreira and Muir, Wang and Yan, semi-volatility, Daniel and Moskowitz, Cederburg et al.), in real-time and original form.
- `src/vmm/portfolio.py`, `costs.py`, `tiers.py`: returns, trading costs and tradability tiers.
- `src/vmm/evaluate`: performance measures, Sharpe-ratio tests, family-wise test, model confidence set, deflated Sharpe ratio and forecast-accuracy tests.
- `src/vmm/pipeline.py`: the end-to-end study.

Real time means that the exposure for month t uses only data up to the end of month t-1 and that models are refitted each January. The tests check this for every forecaster and rule by rerunning them on truncated data.

## Tests

```
python -m pytest -m "not gpu"
```

The test marked `gpu` runs Chronos-2 and needs a CUDA device.

## License

MIT, see `LICENSE`. The data belong to their providers; please cite the IIMA library as Agarwalla, S. K., Jacob, J. and Varma, J. R. (2013), Four factor model in Indian equities market, IIMA Working Paper 2013-09-05.
