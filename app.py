from contextlib import closing
from datetime import date, datetime, timezone
from functools import lru_cache
from math import isfinite, exp
import os
import sqlite3

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from scipy.stats import poisson, skellam

import serving as p

app = FastAPI(title="BetRight", version="1.0")


def today():
    return datetime.now(timezone.utc).date()


def probabilities(h, a):
    """Independent Poisson approximation. Rows are home goals, columns away."""
    h, a = float(h), float(a)
    if not all(isfinite(v) and v > 0 for v in (h, a)):
        raise ValueError("Invalid expected goals")
    def buckets(mean):
        return [*poisson.pmf(range(6), mean), poisson.sf(5, mean)]
    return dict(home_mean=h, away_mean=a,
                home_win=skellam.sf(0,h,a), draw=skellam.pmf(0,h,a),
                away_win=skellam.cdf(-1,h,a),
                btts=(1-exp(-h))*(1-exp(-a)),
                over={str(k+.5):poisson.sf(k,h+a) for k in range(1,5)},
                matrix=[[float(i*j) for j in buckets(a)] for i in buckets(h)])


@lru_cache(maxsize=1)
def load_bundle(stamp):
    return p.joblib.load(p.ROOT / "model.joblib")


def snapshot():
    path = p.ROOT / "model.joblib"
    dbfile = p.ROOT / "football.db"
    if not path.exists() or not dbfile.exists():
        raise HTTPException(503, "Waiting for the first training run.")
    return load_bundle(path.stat().st_mtime_ns), sqlite3.connect(dbfile.as_uri()+"?mode=ro", uri=True)


def clubs(db):
    return [r[0] for r in db.execute("SELECT home FROM matches UNION SELECT away FROM matches ORDER BY 1")]


@app.get("/")
def dashboard():
    return FileResponse("dashboard.html")


@app.get("/drift")
def drift_report():
    if os.getenv("BETRIGHT_PUBLIC") == "1":
        raise HTTPException(404, "Reports are private")
    report = p.ROOT / "drift.html"
    if not report.is_file():
        raise HTTPException(503, "Waiting for the first Evidently report.")
    return FileResponse(report, headers={"Cache-Control": "no-store"})


@app.get("/api/overview")
def overview():
    (_, _, scores, run, name, board), conn = snapshot()
    with closing(conn) as db:
        db.row_factory = sqlite3.Row
        count, last = db.execute("SELECT count(*),max(day) FROM matches").fetchone()
        fixtures = [dict(r) for r in db.execute(
            "SELECT * FROM upcoming WHERE day > date('now') ORDER BY day,home")]
        history = [dict(r) for r in db.execute("""SELECT day,home,away,home_mean,away_mean,hg,ag
            FROM predictions JOIN matches USING(day,home,away) ORDER BY day DESC,home LIMIT 30""")]
        live = {k:v if isfinite(v) else None for k,v in p.live_scores(db).items()}
        return dict(model=name, run=run, scores=scores, leaderboard=board, clubs=clubs(db),
                    matches=count, last=last, today=today(), fixtures=fixtures, history=history, live=live)


@app.get("/api/features")
def catalog():
    bundle, conn = snapshot()
    with closing(conn) as db:
        info = p.store.metadata(db,bundle[0])
        info["run"] = bundle[3]
        info["teams"] = [r[0] for r in db.execute(
            "SELECT team FROM team_features WHERE version=? ORDER BY team",(bundle[0],))]
        return info


@app.get("/api/features/match")
def match_features(home: str, away: str, day: date):
    bundle, conn = snapshot()
    version = bundle[0]
    with closing(conn) as db:
        if home == away or any(t not in clubs(db) for t in (home,away)):
            raise HTTPException(422, "Choose two different clubs from the list.")
        game = (day.isoformat(),home,away)
        historical = game[0] <= p.store.metadata(db,version)["cutoff"]
        try:
            frame = (p.store.historical(db,version,*game) if historical
                     else p.store.online(db,version,[game]))
        except LookupError as exc:
            raise HTTPException(404,str(exc)) from exc
        return dict(version=version, day=day, home=home, away=away,
                    view="historical" if historical else "online",
                    vectors=frame.to_dict(orient="records"))


@app.get("/api/predict")
def predict(home: str, away: str, day: date):
    (version, model, _, run, name, _), conn = snapshot()
    with closing(conn) as db:
        teams = clubs(db)
        if home == away or home not in teams or away not in teams:
            raise HTTPException(422, "Choose two different clubs from the list.")
        if day < today() or day.isoformat() <= p.store.metadata(db,version)["cutoff"]:
            raise HTTPException(422, "Choose today or a future date after the latest result.")
        games = [(day.isoformat(), home, away)]
        fixture = db.execute("SELECT home_mean,away_mean FROM upcoming WHERE day=? AND home=? AND away=? AND run=?",
                             (*games[0],run)).fetchone()
        if fixture is None:
            frame = p.store.online(db,version,games)
            fixture_means = p.benchmark.predict(model,frame,games)
        else:
            fixture_means = fixture
        return dict(home=home, away=away, day=day, model=name, scheduled=fixture is not None,
                    **probabilities(*fixture_means))
