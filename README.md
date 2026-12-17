# Betright

Predict full-time goals per team for English Premier League matches. A mean of 1.7 is an expected count. For the probability of k goals use exp(-mean) * mean**k / k! under the Poisson assumption.

## Run

With Docker Compose, run `docker compose up -d --build` then `docker compose logs -f worker`. The first refresh starts immediately and subsequent attempts run six hours after the last attempt finishes. Use one worker. Stop with `docker compose down`. Keep the host running.

- [Grafana dashboard](http://localhost:3000/d/football) initial login admin/admin. Change the password on first use.
- [Prometheus targets](http://localhost:9090/targets) should show football up.
- [MLflow](http://localhost:5000) tracks training parameters, metrics and drift reports.
- Open data/drift.html for the latest Evidently comparison. Live MAE is empty until a previously predicted game finishes.

For a standalone Python 3.11 run in PowerShell with uv installed:

```powershell
uv venv --python 3.11
uv pip install -r requirements.txt
.venv/Scripts/python.exe -m unittest
.venv/Scripts/python.exe pipeline.py
.venv/Scripts/mlflow.exe ui --backend-store-uri sqlite:///data/runs.db
```

Set `$env:INTERVAL_SECONDS = "21600"` before running the worker to repeat and serve metrics on port 8000. Keep this port private. Run MLflow in a separate terminal. Use separate data and mlruns folders for Windows and Docker because artifact paths depend on the host. Only load trusted joblib files.

## Inspect data/football.db with SQLite

```sql
SELECT day, home, away, round(home_mean,2), round(away_mean,2)
FROM upcoming ORDER BY day, home;
SELECT * FROM matches ORDER BY day DESC LIMIT 10;
```

BeautifulSoup discovers [season files](https://football-data.co.uk/englandm.php) and the [fixture feed](https://football-data.co.uk/matches.php). Respect publisher terms and update frequency. The worker seeds four seasons, skips older complete 380-game seasons, and upserts by date and teams. A corrected date can leave an obsolete row. Check source discrepancies before relying on scores. Only fixtures after today UTC are forecast to avoid uncertain kickoff times. Upcoming is the latest feed snapshot. Predictions retains the first pre-match forecast for each date and pairing.

Each game contributes two rows. Last 5 and 20 games are smoothed with three prior games for cold starts. Rest covers league games only. Validation uses the latest 20% by date with rolling histories updated as results arrive. Compare MAE against training-set home and away averages. Lower is better. Evidently compares the same chronological feature split. The model refits on all results whenever results or pipeline code change, even if validation worsens. Review MLflow before relying on an update. No automatic rollback or notifications.

Investigate worker down, last run failed = 1, or more than seven hours since success. Check worker logs and publisher links. A successful refresh can still contain old source data. Empty upcoming lists are possible between fixture releases.

## Phase 2 features and evaluation

The 29 inputs include both teams' Elo ratings (initial 1500, K 20, home bonus 60), goals scored and conceded in their last five games at the relevant venue, and xG and xGA over their last five league games across venues. Ratings carry across seasons. Every matchday is scored before updating histories.

The database migration adds nullable hxg and axg columns. Football-Data supplied both from 2026/27 in the initial four-season sample. Missing observations are omitted from the rolling mean, with three prior games at 1.4 applied to both xG and venue averages. No observations therefore gives 1.4, never an assumed zero.

MLflow records phase1_mae on the same last 20% of dates as the full model (split by row count, moved to the beginning of the day). The initial training period had no xG variation. To compare xG separately, recent_mae and recent_without_xg_mae use the last 4% with a later training cutoff, recent_start. Compare these two only against one another. This small sample cannot establish a lasting gain.

## Goal prediction monitoring

The first Grafana row shows MAE and RMSE in goals per team (lower is better) and R-squared (higher is better). RMSE gives larger misses more weight. R-squared can be negative and is undefined for constant actual goals. The charts compare validation and venue baseline on the same chronological holdout. Live scores pool both teams from all completed first forecasts across model versions. Check Completed live forecasts for sample size. Missing live data appears as a gap.

Prometheus exports football_mae, football_rmse and football_r2, with baseline_ and live_ inserted after football_ for the other series. MLflow stores validation and baseline scores in Premier League goals and cumulative live snapshots in Premier League live forecasts once results exist. Grafana history begins with the first Prometheus scrape.

## Phase 3 model selection

Each data or model code change triggers three expanding-window folds. The initial training period spans about 50% of the paired rows. Each successive validation block covers about 10%, up to the 80% cutoff. Boundaries move to the start of the matchday. Parameters stay fixed within each block while pre-match features incorporate earlier completed games. This evaluates rolling matchday forecasts. Forecasts made weeks in advance may perform differently.

Poisson regression and the three boosted tree models use the 29 pre-match inputs and Poisson objectives. Dixon-Coles fits team attack, defence, home advantage and a low-score correlation term from scorelines, with a 365-day half-life. Unseen clubs start at league strength. Its marginal means are evaluated on the same teams and dates.

The lowest pooled out-of-fold MAE wins. The worker scores that model on the final 20%, then refits it on all games and saves it for upcoming fixtures. The final window is excluded from selection within each run. Repeated use of historical dates means future live results are the strongest independent check. No minimum improvement or significance threshold is required. Prior Phase 1 and recent xG diagnostics still use Poisson for consistency.

- data/comparison.csv contains the latest ranking. MLflow records it with the parent run and stores per-fold and pooled scores in five nested runs.
- Grafana shows validation on the first row and walk-forward scores below. Prometheus uses football_cv_mae, football_cv_rmse, football_cv_r2, football_cv_deviance and football_selected with the model label.
- Rebuild the worker image after upgrading. The Linux image includes libgomp for tree learners. On Windows, update the virtual environment with the requirements command above.

## Phase 4 changes to training and promotion

This replaces the unconditional winner rule above. The pipeline uses 33 inputs and seven candidates. On each retrain the previous model family is refitted on the updated data and compared with challengers. The MAE leader replaces that family only with at least 1% lower pooled MAE and no higher RMSE. This is a family selection guard, not rollback of data or feature changes. The final holdout is used for reporting only.

Historical expected goals for 2023/24 through 2025/26 come from Understat via [xGTables](https://www.xgtables.io/understat-data/). Cached season files in data/understat-YYYY.csv fill only missing pairs matching date, clubs and exact score. Current xG comes from Football-Data. Provider methodology can change, so compare seasons cautiously. Decayed scored and conceded goals use the last 20 fixtures with a 60-day half-life and the same prior as venue form.

Optuna tunes Poisson alpha over 20 seeded trials on 30-40% and 40-50% chronological blocks before the comparison period. The ensemble averages tuned Poisson and Dixon-Coles means equally. MLflow tracks trials.json. The existing Grafana comparison panels automatically include both new series.

The standard Poisson diagnostic uses exact linear interventional SHAP on log expected goals with the training mean as background. data/poisson_shap.csv contains validation contributions keyed by paired row index, even when another model wins. data/importance.csv ranks their mean absolute values. data/feature_drift.csv ranks train-to-holdout shifts by Wasserstein distance divided by training standard deviation. Team and opponent distributions mirror one another because every fixture contributes two rows. The Evidently drift fraction counts both columns. Drift measures distribution change, not prediction failure.

## Match lab

After a successful worker run, start the local read-only dashboard in another PowerShell terminal:

```powershell
.venv/Scripts/python.exe -m uvicorn app:app --host 127.0.0.1 --port 8080
```

Compose also provides the dashboard at http://127.0.0.1:8080 and API documentation at /docs. GET /api/overview shows fixtures, the leaderboard, validation metrics and live first forecasts. GET /api/predict takes home, away and day (YYYY-MM-DD UTC). The app reads the saved model and database and never stores manual requests. Reload to pick up a new overview after a refresh. Starting the dashboard alone does not schedule worker runs.

The score matrix uses independent Poisson counts from the fitted goal means, including when the model is an ensemble. The final row and column group six or more goals. These are uncalibrated estimates, with no joint low-score adjustment. Any pairing absent from the current forecast snapshot is marked hypothetical.

## Feature store

Open http://127.0.0.1:8080/#features to compare the home and away input vectors. GET /api/features returns the active snapshot, cutoff, schema, MLflow run and teams. GET /api/features/match?home=Hull&away=Tottenham&day=2026-12-14 returns two pre-match vectors. Later dates use the latest club state at the model cutoff and assume no intervening matches.

The embedded store lives in data/football.db. The worker writes an immutable feature_snapshots entry, match_features rows (two per game, labels separate from values_json), and team_features (Elo and bounded history for computing date-dependent fields). Snapshot IDs match the training version hash and MLflow feature_snapshot parameter. Unchanged runs reuse the snapshot. Changes to matches or processing code create a new full snapshot. Older snapshots remain on disk and require capacity planning over time. The online lookup uses the selected model version and updates rest and decay at request time. Historical features exclude all games on the same day. Backfilled data reflects current historical records, not when each external correction was originally published.

For a previous snapshot, call feature_store.training(db, version) to get the frame, goals and dates, or feature_store.historical(db, version, day, home, away) for a single match. Copy the SQLite database with its backup API to preserve the store during deployment. Do not rely on a free Render instance's local filesystem for persistence.
