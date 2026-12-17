"""Check the active store, dashboard and prediction without contacting a feed."""
from datetime import date, timedelta
import sys
import app

info = app.catalog()
assert info["rows"] > 0 and len(info["columns"]) == 33
day = max(app.today(), date.fromisoformat(info["cutoff"]) + timedelta(days=1))
args = (*info["teams"][:2],day)
assert len(app.match_features(*args)["vectors"]) == 2
p = app.predict(*args)
assert abs(p["home_win"] + p["draw"] + p["away_win"] - 1) < 1e-7
assert app.overview()["matches"] > 0
assert not {"mlflow","evidently"}.intersection(sys.modules)
print("Prediction verified", info["rows"], "feature rows")
