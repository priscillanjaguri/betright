"""Understat figures via https://www.xgtables.io/understat-data/."""
import logging
import math
import pandas as pd
import requests

ALIASES = {"Manchester City":"Man City", "Manchester United":"Man United",
           "Newcastle United":"Newcastle", "Nottingham Forest":"Nott'm Forest",
           "Wolverhampton Wanderers":"Wolves"}


def backfill(db, root):
    for year in (2023, 2024, 2025):
        date_range = (f"{year}-07-01", f"{year+1}-07-01")
        missing = db.execute("""SELECT count(*) FROM matches WHERE day>=? AND day<?
                             AND hxg IS NULL AND axg IS NULL""", date_range).fetchone()[0]
        if not missing:
            continue
        path = root / f"understat-{year}.csv"
        if not path.exists():
            try:
                r = requests.get(f"https://www.xgtables.io/history/epl/{year}/fixtures.csv", timeout=40)
                r.raise_for_status()
                path.write_bytes(r.content)
            except requests.RequestException:
                logging.exception("Optional archive unavailable for %s", year)
                continue
        frame = pd.read_csv(path)
        if frame.duplicated(["date","home","away"]).any():
            raise ValueError("Duplicate Understat fixture")
        with db:
            for m in frame.itertuples():
                if (m.provider != "Understat" or m.season != year or m.totals_unreliable
                        or not date_range[0] <= m.date < date_range[1]
                        or not all(math.isfinite(v) and v >= 0 for v in (m.home_xg,m.away_xg))):
                    continue
                db.execute("""UPDATE matches SET hxg=?, axg=? WHERE day=? AND home=? AND away=?
                           AND printf('%d-%d',hg,ag)=? AND hxg IS NULL AND axg IS NULL""",
                           (m.home_xg,m.away_xg,m.date,ALIASES.get(m.home,m.home),
                            ALIASES.get(m.away,m.away),m.score))


def diagnostics(x, cut, model, root):
    """Exact interventional linear SHAP values on Poisson log means."""
    from scipy.stats import wasserstein_distance
    import numpy as np
    ref, cur = x.iloc[:cut], x.iloc[cut:]
    scaler, reg = model.steps[0][1], model.steps[1][1]
    beta = reg.coef_ / scaler.scale_
    effects = (cur - ref.mean()) * beta
    base = np.log(model.predict(ref.mean().to_frame().T)[0])
    np.testing.assert_allclose(base + effects.sum(axis=1), np.log(model.predict(cur)), atol=1e-8)
    effects.insert(0, "base_log_goals", base)
    effects.to_csv(root / "poisson_shap.csv")
    effects.drop(columns="base_log_goals").abs().mean().sort_values(ascending=False).to_csv(
        root / "importance.csv", header=["mean_abs_log_effect"])
    drift = pd.DataFrame({"train_mean":ref.mean(), "validation_mean":cur.mean(),
                          "train_std":ref.std(), "validation_std":cur.std()})
    drift["wasserstein_std"] = [wasserstein_distance(ref[c],cur[c])/(ref[c].std() or 1)
                                for c in x]
    drift.sort_values("wasserstein_std",ascending=False).to_csv(root / "feature_drift.csv")
