"""Exchange only the trusted private repo's serving files with the worker."""
import shutil
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

published = Path("published")
data = Path("data")


def restore():
    data.mkdir(exist_ok=True)
    for name in ("football.db", "model.joblib"):
        if (data/name).exists():
            raise FileExistsError(f"Refusing to overwrite {data/name}")
    for name in ("football.db", "model.joblib"):
        shutil.copyfile(published/name, data/name)


def export():
    import joblib
    published.mkdir(exist_ok=True)
    version, _, _, _, winner, _ = joblib.load(data/"model.joblib")
    with closing(sqlite3.connect("file:data/football.db?mode=ro", uri=True)) as src, \
         closing(sqlite3.connect(data/"export.tmp")) as dest:
        src.backup(dest)
        rows = dest.execute("SELECT row_count FROM feature_snapshots WHERE version=?", (version,)).fetchone()
        if not rows or dest.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise ValueError("Missing feature snapshot or invalid database")
        print("Active model:",winner,"feature rows:",rows[0])
    (data/"export.tmp").replace(published/"football.db")
    shutil.copyfile(data/"model.joblib",published/"model.joblib")
    packages = {"XGBoost":"xgboost-cpu==3.0.4", "LightGBM":"lightgbm==4.6.0",
                "CatBoost":"catboost==1.2.8"}
    (published/"model-requirements.txt").write_text(packages.get(winner,"")+"\n", encoding="ascii")


if __name__ == "__main__":
    {"restore":restore,"export":export}[sys.argv[1]]()
