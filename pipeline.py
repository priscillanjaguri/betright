import hashlib
import benchmark
from serving import regression_scores, live_scores
import enrichment
import feature_store as store
from feature_store import features
import io
import logging
import os
import re
import sqlite3
import time
from pathlib import Path
from urllib.parse import urljoin

import joblib
import mlflow
import pandas as pd
import requests
from bs4 import BeautifulSoup
from evidently import Report
from evidently.presets import DataDriftPreset
from prometheus_client import Gauge, start_http_server
from sklearn.linear_model import PoissonRegressor
from sklearn.metrics import mean_absolute_error, mean_poisson_deviance, r2_score, root_mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path("data").resolve()
comparison = {key: Gauge("football_cv_" + key, "Walk-forward " + key, ["model"])
              for key in ("mae", "rmse", "r2", "deviance")}
selected = Gauge("football_selected", "Selected for forecasting", ["model"])
BASE = "https://football-data.co.uk/"
metrics = {k: Gauge("football_" + k, k.replace("_", " ")) for k in
           ("last_success_timestamp_seconds failed duration_seconds matches forecasts "
            "mae rmse r2 deviance baseline_mae baseline_rmse baseline_r2 "
            "live_mae live_rmse live_r2 live_matches drift_share").split()}
for key in ("mae", "rmse", "r2"):
    for prefix in ("", "baseline_", "live_"):
        metrics[prefix + key].set(float("nan"))


def links(page, pattern):
    html = requests.get(BASE + page, timeout=30)
    html.raise_for_status()
    return list(dict.fromkeys(urljoin(BASE, a["href"]) for a in
                BeautifulSoup(html.content, "html.parser").select("a[href]")
                if re.fullmatch(pattern, a["href"])))


def fetch(url, fixtures=False):
    response = requests.get(url, timeout=45)
    response.raise_for_status()
    raw = response.content.removeprefix(b"\xef\xbb\xbf")
    df = pd.read_csv(io.BytesIO(raw), encoding="latin1")
    if "Div" not in df:
        raise ValueError((url, raw[:100]))
    df = df.loc[df.Div == "E0"].copy()
    df["Date"] = pd.to_datetime(df.Date, dayfirst=True).dt.strftime("%Y-%m-%d")
    cols = ["Date", "HomeTeam", "AwayTeam"]
    if not fixtures:
        cols += ["FTHG", "FTAG", "HST", "AST"]
        if df.empty or (df[cols[3:]] < 0).any().any():
            raise ValueError(url)
    if df[cols].isna().any().any() or df.duplicated(cols).any():
        raise ValueError("Incomplete or duplicate matches in " + url)
    if not fixtures:
        for name in ("HxG", "AxG"):
            if name not in df:
                df[name] = None
            else:
                values = pd.to_numeric(df[name])
                if (values < 0).any() or (values == float("inf")).any():
                    raise ValueError("Invalid xG in " + url)
                df[name] = values.astype(object).where(values.notna(), None)
            cols.append(name)
    return list(df[cols].itertuples(index=False, name=None))


def train(x, y, dates, version, matches, incumbent="Poisson"):
    cut = benchmark.boundaries(dates)[-1]
    model = make_pipeline(StandardScaler(), PoissonRegressor(alpha=.15))
    base = x.home[cut:].map(y[:cut].groupby(x.home[:cut]).mean())
    report = Report([DataDriftPreset()]).run(current_data=x[cut:], reference_data=x[:cut])
    report.save_html(str(ROOT / "drift.html"))
    mlflow.set_tracking_uri("sqlite:///" + (ROOT / "runs.db").as_posix())
    mlflow.set_experiment("Premier League goals")
    with mlflow.start_run() as run:
        winner, board, params = benchmark.compare(x, y, dates, matches, regression_scores, incumbent)
        mlflow.log_param("incumbent", incumbent)
        mlflow.log_param("feature_snapshot", version)
        mlflow.log_dict({"columns": store.COLUMNS}, "features.json")
        mlflow.log_param("selected_model", winner)
        validation = benchmark.fit(winner, x[:cut], y[:cut], matches[:cut//2], params)
        pred = benchmark.predict(validation, x[cut:], matches[cut//2:])
        scores = dict(**regression_scores(y[cut:], pred),
                      **regression_scores(y[cut:], base, "baseline_"),
                      deviance=mean_poisson_deviance(y[cut:], pred),
                      drift_share=report.dict()["metrics"][0]["value"]["share"])
        table = pd.DataFrame.from_dict(board, orient="index").rename_axis("model")
        table.sort_values("mae").to_csv(ROOT / "comparison.csv")
        mlflow.log_artifact(str(ROOT / "comparison.csv"))
        from sklearn.base import clone
        original = x.loc[:, ~x.columns.str.contains("elo|venue_|_xg|decay_")]
        explanatory = clone(model).fit(x[:cut],y[:cut])
        enrichment.diagnostics(x, cut, explanatory, ROOT)
        for file in ("poisson_shap.csv","importance.csv","feature_drift.csv"):
            mlflow.log_artifact(str(ROOT/file))
        def evaluate(frame, split):
            candidate = clone(model).fit(frame.iloc[:split], y.iloc[:split])
            return mean_absolute_error(y.iloc[split:], candidate.predict(frame.iloc[split:]))

        recent = dates.index(dates[int(len(x) * .96)])
        comparisons = dict(phase1_mae=evaluate(original, cut),
                           recent_mae=evaluate(x, recent),
                           recent_without_xg_mae=evaluate(x.loc[:, ~x.columns.str.contains("_xg")], recent))
        print(dates[recent], comparisons, flush=True)
        mlflow.log_param("recent_start", dates[recent])
        mlflow.log_metrics(comparisons)
        mlflow.log_params(dict(version=version, poisson_alpha=.15, validation_start=dates[cut], rows=len(x)))
        mlflow.log_metrics(scores)
        model = benchmark.fit(winner, x, y, matches, params)
        bundle = (version, model, scores, run.info.run_id, winner, board)
        tmp = ROOT / "model.tmp"
        joblib.dump(bundle, tmp)
        mlflow.log_artifact(str(ROOT / "drift.html"))
        tmp.replace(ROOT / "model.joblib")
    return bundle


def refresh(db, *, force_train=False):
    db.executescript("""
    CREATE TABLE IF NOT EXISTS matches(day TEXT, home TEXT, away TEXT, hg INTEGER, ag INTEGER,
      hst INTEGER, ast INTEGER, PRIMARY KEY(day,home,away));
    CREATE TABLE IF NOT EXISTS predictions(day TEXT, home TEXT, away TEXT, home_mean REAL,
      away_mean REAL, run TEXT, made TEXT, PRIMARY KEY(day,home,away));
    """)
    existing = {r[1] for r in db.execute("PRAGMA table_info(matches)")}
    for col in ("hxg", "axg"):
        if col not in existing:
            db.execute(f"ALTER TABLE matches ADD COLUMN {col} REAL")
    urls = links("englandm.php", r"mmz4281/\d{4}/E0\.csv")[:4]
    if len(urls) < 4:
        raise ValueError("Season links changed")
    for url in urls:
        season = int(url.split("/")[-2][:2]) + 2000
        if url != urls[0] and db.execute("SELECT count(*) FROM matches WHERE day BETWEEN ? AND ?",
                (f"{season}-07-01", f"{season+1}-06-30")).fetchone()[0] == 380:
            continue
        with db:
            db.executemany("INSERT OR REPLACE INTO matches VALUES(?,?,?,?,?,?,?,?,?)", fetch(url))
    enrichment.backfill(db, ROOT)
    matches = db.execute("SELECT * FROM matches ORDER BY day,home,away").fetchall()
    version = hashlib.sha256(repr(matches).encode() + Path(__file__).read_bytes()
                             + Path(benchmark.__file__).read_bytes()
                             + Path(enrichment.__file__).read_bytes()
                             + Path(store.__file__).read_bytes()).hexdigest()
    store.materialize(db, version, matches)
    x, y, dates = store.training(db, version)
    path = ROOT / "model.joblib"
    bundle = joblib.load(path) if path.exists() else None
    if force_train or not bundle or bundle[0] != version:
        bundle = train(x, y, dates, version, matches, bundle[4] if bundle else "Poisson")
    _, model, scores, run, winner, board = bundle
    for name, values in board.items():
        selected.labels(name).set(int(name == winner))
        for key, value in values.items():
            comparison[key].labels(name).set(value)
    for key, value in scores.items():
        metrics[key].set(value)
    metrics["matches"].set(len(matches))
    today = db.execute("SELECT date('now')").fetchone()[0]
    fixtures = [g for g in fetch(links("matches.php", r"fixtures\.csv")[0], True)
                if g[0] > max(today, dates[-1])]
    with db:
        db.execute("DROP TABLE IF EXISTS upcoming")
        db.execute("CREATE TABLE upcoming AS SELECT * FROM predictions WHERE 0")
        if fixtures:
            future = store.online(db, version, fixtures)
            for game, pred in zip(fixtures, benchmark.predict(model, future, fixtures).reshape(-1, 2)):
                args = (*game, *pred, run)
                db.execute("INSERT INTO upcoming VALUES(?,?,?,?,?,?,datetime('now'))", args)
                db.execute("INSERT OR IGNORE INTO predictions VALUES(?,?,?,?,?,?,datetime('now'))", args)
    live = live_scores(db)
    for key, value in live.items():
        metrics[key].set(value)
    if live["live_matches"]:
        mlflow.set_tracking_uri("sqlite:///" + (ROOT / "runs.db").as_posix())
        mlflow.set_experiment("Premier League live forecasts")
        with mlflow.start_run(run_name="Cumulative first forecasts"):
            mlflow.log_metrics(live)
    metrics["forecasts"].set(len(fixtures))
    print(len(matches), scores, len(fixtures), "upcoming", flush=True)


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    interval = int(os.getenv("INTERVAL_SECONDS", "0"))
    if interval:
        start_http_server(8000)
    conn = sqlite3.connect(ROOT / "football.db")
    while True:
        start = time.monotonic()
        try:
            refresh(conn)
            metrics["last_success_timestamp_seconds"].set(time.time())
            metrics["failed"].set(0)
        except Exception:
            metrics["failed"].set(1)
            if not interval:
                raise
            logging.exception("Refresh failed")
        metrics["duration_seconds"].set(time.monotonic() - start)
        if not interval:
            break
        time.sleep(interval)
