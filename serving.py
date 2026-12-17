"""Shared prediction dependencies. Keep training-only libraries out of web workers."""
from pathlib import Path
import joblib
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
import benchmark
import feature_store as store

ROOT = Path("data").resolve()


def regression_scores(actual, predicted, prefix=""):
    return {
        prefix + "mae": mean_absolute_error(actual, predicted),
        prefix + "rmse": root_mean_squared_error(actual, predicted),
        prefix + "r2": r2_score(actual, predicted) if len(set(actual)) > 1 else float("nan"),
    }


def live_scores(db):
    games = db.execute("""SELECT hg, ag, home_mean, away_mean
        FROM predictions JOIN matches USING(day,home,away)
        ORDER BY day,home,away""").fetchall()
    if not games:
        return dict(live_matches=0, live_mae=float("nan"), live_rmse=float("nan"), live_r2=float("nan"))
    actual = [v for game in games for v in game[:2]]
    predicted = [v for game in games for v in game[2:]]
    return dict(live_matches=len(games), **regression_scores(actual, predicted, "live_"))


