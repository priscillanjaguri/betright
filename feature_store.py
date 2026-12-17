"""Versioned pre-match feature views stored alongside the football data."""
import json
import math
from itertools import groupby

import pandas as pd

names = ["rest"] + [f"{s}_{n}" for n in (5, 20) for s in
                        ("goals", "conceded", "on_target", "allowed")]
names += ["elo", "venue_goals_5", "venue_conceded_5", "xg_5", "xga_5"]
names += ["decay_goals", "decay_conceded"]
COLUMNS = ["home"] + [side + name for side in ("team_", "opponent_") for name in names]


def features(matches, fixtures, *, history=None, ratings=None):
    rows, targets, dates = [], [], []
    if history is None:
        history = {}
    if ratings is None:
        ratings = {}

    if matches and fixtures and min(f[0] for f in fixtures) <= max(m[0] for m in matches):
        raise ValueError("Fixtures must follow the history cutoff")

    def stats(team, day, home):
        past = history.get(team, [])
        rest = min(21, (pd.Timestamp(day) - pd.Timestamp(past[-1][0])).days) if past else 7
        values = [rest]
        for n in (5, 20):
            recent = past[-n:]
            for i, prior in enumerate((1.4, 1.4, 4.5, 4.5), 1):
                values.append((sum(m[i] for m in recent) + 3 * prior) / (len(recent) + 3))
        venue = [m for m in past if m[5] == home][-5:]
        values.append(ratings.get(team, 1500))
        for i in (1, 2):
            values.append((sum(m[i] for m in venue) + 4.2) / (len(venue) + 3))
        for i in (6, 7):
            observed = [m[i] for m in past[-5:] if m[i] is not None]
            values.append((sum(observed) + 4.2) / (len(observed) + 3))
        weights = [math.exp2(-(pd.Timestamp(day)-pd.Timestamp(m[0])).days/60) for m in past[-20:]]
        for i in (1, 2):
            values.append((4.2 + sum(w*m[i] for w,m in zip(weights,past[-20:]))) / (3+sum(weights)))
        return values

    def pair(day, home, away):
        h, a = stats(home, day, True), stats(away, day, False)
        return [[1] + h + a, [0] + a + h]

    for day, group in groupby(sorted(matches), key=lambda m: m[0]):
        games = list(group)
        for _, h, a, hg, ag, *_ in games:
            rows.extend(pair(day, h, a))
            targets.extend([hg, ag])
            dates.extend([day, day])
        for _, h, a, hg, ag, hs, away_s, *xg in games:
            hx, ax = xg or (None, None)
            history.setdefault(h, []).append((day, hg, ag, hs, away_s, True, hx, ax))
            history.setdefault(a, []).append((day, ag, hg, away_s, hs, False, ax, hx))
            rh, ra = ratings.get(h, 1500), ratings.get(a, 1500)
            expected = 1 / (1 + 10 ** ((ra - rh - 60) / 400))
            delta = 20 * ((1 if hg > ag else .5 if hg == ag else 0) - expected)
            ratings[h], ratings[a] = rh + delta, ra - delta

    future = [row for game in fixtures for row in pair(*game)]
    return pd.DataFrame(rows, columns=COLUMNS), pd.Series(targets), dates, pd.DataFrame(future, columns=COLUMNS)



def materialize(db, version, matches):
    """Publish an immutable pair of offline and online views in one transaction."""
    db.executescript("""
    CREATE TABLE IF NOT EXISTS feature_snapshots(
        version TEXT PRIMARY KEY, cutoff TEXT NOT NULL, created TEXT DEFAULT CURRENT_TIMESTAMP,
        columns_json TEXT NOT NULL, row_count INTEGER NOT NULL, clubs INTEGER NOT NULL);
    CREATE TABLE IF NOT EXISTS match_features(
        version TEXT, day TEXT, home TEXT, away TEXT, is_home INTEGER,
        values_json TEXT NOT NULL, goals INTEGER NOT NULL,
        PRIMARY KEY(version,day,home,away,is_home)) WITHOUT ROWID;
    CREATE TABLE IF NOT EXISTS team_features(
        version TEXT, team TEXT, elo REAL NOT NULL, history_json TEXT NOT NULL,
        PRIMARY KEY(version,team)) WITHOUT ROWID;
    """)
    if db.execute("SELECT 1 FROM feature_snapshots WHERE version=?", (version,)).fetchone():
        return
    if not matches or matches != sorted(matches):
        raise ValueError("Expected nonempty matches ordered by day, home, away")
    history, ratings = {}, {}
    x, y, _, _ = features(matches, [], history=history, ratings=ratings)
    if not all(math.isfinite(v) for row in x.itertuples(index=False) for v in row):
        raise ValueError("Non-finite feature")
    with db:
        db.executemany("INSERT INTO match_features VALUES(?,?,?,?,?,?,?)",
            (
             (version, *matches[i//2][:3], int(row[0]), json.dumps(row), int(y.iat[i]))
             for i,row in enumerate(x.itertuples(index=False,name=None))))
        for team, past in history.items():
            # Retain the last 20 plus any older games needed for either venue.
            indices = set(range(max(0,len(past)-20),len(past)))
            for venue in (True, False):
                indices.update([i for i,m in enumerate(past) if m[5] == venue][-5:])
            state = [past[i] for i in sorted(indices)]
            db.execute("INSERT INTO team_features VALUES(?,?,?,?)",
                       (version,team,ratings[team],json.dumps(state)))
        db.execute("""INSERT INTO feature_snapshots(version,cutoff,columns_json,row_count,clubs)
                      VALUES(?,?,?,?,?)""",
                   (version,matches[-1][0],json.dumps(COLUMNS),len(x),len(history)))


def metadata(db, version):
    row = db.execute("""SELECT cutoff,created,columns_json,row_count,clubs
                        FROM feature_snapshots WHERE version=?""",(version,)).fetchone()
    if row is None:
        raise LookupError("Feature snapshot unavailable")
    return dict(version=version, cutoff=row[0], created_utc=row[1], columns=json.loads(row[2]),
                rows=row[3], clubs=row[4])


def training(db, version):
    info = metadata(db,version)
    records = db.execute("""SELECT day,values_json,goals FROM match_features WHERE version=?
        ORDER BY day,home,away,is_home DESC""",(version,)).fetchall()
    if len(records) != info["rows"]:
        raise ValueError("Incomplete training snapshot")
    dates, vectors, goals = zip(*records)
    return pd.DataFrame(map(json.loads,vectors),columns=info["columns"]), pd.Series(goals), list(dates)


def online(db, version, fixtures):
    info = metadata(db,version)
    if info["columns"] != COLUMNS:
        raise ValueError("Model and feature schema differ")
    history, ratings = {}, {}
    for day, home, away in fixtures:
        if day <= info["cutoff"] or home == away:
            raise ValueError("Choose distinct teams and a date after the snapshot cutoff")
        for team in (home,away):
            if team in history:
                continue
            row = db.execute("SELECT elo,history_json FROM team_features WHERE version=? AND team=?",
                             (version,team)).fetchone()
            if row:
                ratings[team], history[team] = row[0], json.loads(row[1])
            else:
                history[team] = []
    return features([], fixtures, history=history, ratings=ratings)[-1]


def historical(db, version, day, home, away):
    records = db.execute("""SELECT values_json FROM match_features
        WHERE version=? AND day=? AND home=? AND away=? ORDER BY is_home DESC""",
        (version,day,home,away)).fetchall()
    if len(records) != 2:
        raise LookupError("No matching fixture in this snapshot")
    return pd.DataFrame([json.loads(r[0]) for r in records],columns=metadata(db,version)["columns"])
