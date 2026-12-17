"""Chronological model selection for paired home/away rows."""
import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_poisson_deviance
from threadpoolctl import threadpool_limits


class DixonColes:
    """Time-weighted joint score likelihood with regularized team strengths."""

    def fit(self, matches):
        teams = sorted({t for m in matches for t in m[1:3]})
        self.index = {t: i for i, t in enumerate(teams)}
        n = len(teams)
        h, a = np.array([[self.index[t] for t in m[1:3]] for m in matches]).T
        x, y = np.array([m[3:5] for m in matches]).T
        days = np.array([m[0] for m in matches], dtype="datetime64[D]")
        weight = np.exp2(-(days.max() - days).astype(float) / 365)
        zero = (x == 0) & (y == 0)
        one = (x == 1) & (y == 1)
        home = (x == 1) & (y == 0)
        away = (x == 0) & (y == 1)

        def objective(p):
            attack, defense = p[:n], p[n:2*n]
            intercept, advantage, rho = p[-3:]
            lh = intercept + advantage + attack[h] + defense[a]
            la = intercept + attack[a] + defense[h]
            u, v = np.exp(lh), np.exp(la)
            correction = -zero.astype(float)*u*v + away*u + home*v - one
            tau = 1 + rho * correction
            # Linear continuation of log below epsilon keeps trial steps finite.
            safe = np.maximum(tau, 1e-8)
            log_tau = np.log(safe) + (tau-safe)/safe
            loss = weight @ (u + v - x*lh - y*la - log_tau)
            gu = weight * (u-x-rho*u*(away-zero*v)/safe)
            gv = weight * (v-y-rho*v*(home-zero*u)/safe)
            grad = np.zeros_like(p)
            grad[:n] = np.bincount(h,gu,n) + np.bincount(a,gv,n)
            grad[n:2*n] = np.bincount(a,gu,n) + np.bincount(h,gv,n)
            grad[-3:] = (gu.sum()+gv.sum(), gu.sum(), -weight @ (correction/safe))
            grad[:-3] += 4*p[:-3]
            return loss + 2*(p[:-3] @ p[:-3]), grad

        result = minimize(objective, np.zeros(2*n+3), jac=True, method="L-BFGS-B",
                          bounds=[(-2,2)]*(2*n+2)+[(-.2,.2)])
        if not result.success:
            raise RuntimeError(result.message)
        self.p = result.x
        return self

    def predict(self, games):
        n = len(self.index)
        base, home, _ = self.p[-3:]
        def strength(team, offset):
            return self.p[self.index[team]+offset] if team in self.index else 0
        # The low-score correction preserves the marginal goal means.
        return np.exp([[base+home+strength(h,0)+strength(a,n),
                        base+strength(a,0)+strength(h,n)] for _,h,a,*_ in games]).ravel()


def candidate(name):
    from xgboost import XGBRegressor
    from lightgbm import LGBMRegressor
    from catboost import CatBoostRegressor
    params = dict(n_estimators=100, learning_rate=.04, max_depth=3, random_state=42, n_jobs=2)
    return {
        "Poisson": lambda: make_pipeline(StandardScaler(), PoissonRegressor(alpha=.15)),
        "XGBoost": lambda: XGBRegressor(objective="count:poisson", **params),
        "LightGBM": lambda: LGBMRegressor(objective="poisson", verbosity=-1, **params),
        "CatBoost": lambda: CatBoostRegressor(loss_function="Poisson", iterations=100,
            learning_rate=.04, depth=3, random_seed=42, thread_count=2,
            verbose=False, allow_writing_files=False),
        "Dixon-Coles": DixonColes,
    }[name]()


def fit(name, x, y, games, params=None):
    if name == "Ensemble":
        return (fit("Tuned Poisson", x, y, games, params), fit("Dixon-Coles", x, y, games))
    if name == "Tuned Poisson":
        return make_pipeline(StandardScaler(), PoissonRegressor(**params)).fit(x, y)
    model = candidate(name)
    return model.fit(games) if isinstance(model, DixonColes) else model.fit(x, y)


def predict(model, x, games):
    if isinstance(model, tuple):
        return np.mean([predict(member,x,games) for member in model], axis=0)
    if isinstance(model, DixonColes):
        return model.predict(games)
    if model.__class__.__name__ == "CatBoostRegressor":
        return model.predict(x, prediction_type="Exponent")
    return model.predict(x).astype(float)


def boundaries(dates):
    cuts = [dates.index(dates[len(dates)*i//10]) for i in range(5,9)]
    if not all(a < b for a,b in zip([0]+cuts, cuts+[len(dates)])):
        raise ValueError("Need more distinct match days for validation")
    return cuts


def tune(x, y, dates):
    import mlflow
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    cuts = [dates.index(dates[len(dates)*i//10]) for i in (3,4,5)]
    def objective(trial):
        params = {"alpha":trial.suggest_float("alpha", .01, 10, log=True)}
        errors = []
        for start, stop in zip(cuts, cuts[1:]):
            model = fit("Tuned Poisson", x.iloc[:start], y.iloc[:start], [], params)
            errors.extend(abs(y.iloc[start:stop] - model.predict(x.iloc[start:stop])))
        return float(np.mean(errors))
    study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=42))
    study.enqueue_trial({"alpha":.15})
    study.optimize(objective, n_trials=20)
    mlflow.log_param("tuned_alpha", study.best_params["alpha"])
    mlflow.log_metric("tuning_mae", study.best_value)
    mlflow.log_table(study.trials_dataframe()[["number","params_alpha","value"]], "trials.json")
    return study.best_params


def select(results, incumbent):
    best = min(results, key=lambda name: results[name]["mae"])
    if incumbent not in results:
        return best
    old, new = results[incumbent], results[best]
    if new["mae"] <= old["mae"]*.99 and new["rmse"] <= old["rmse"]:
        return best
    return incumbent


def compare(x, y, dates, games, score, incumbent="Poisson"):
    import mlflow
    cuts = boundaries(dates)
    results = {}
    with threadpool_limits(limits=2):
        params = tune(x, y, dates)
        for name in ("Poisson", "XGBoost", "LightGBM", "CatBoost", "Dixon-Coles",
                     "Tuned Poisson", "Ensemble"):
            with mlflow.start_run(run_name=name, nested=True):
                forecasts = []
                for step, (start, stop) in enumerate(zip(cuts, cuts[1:]), 1):
                    model = fit(name, x.iloc[:start], y.iloc[:start], games[:start//2], params)
                    pred = predict(model, x.iloc[start:stop], games[start//2:stop//2])
                    forecasts.extend(pred)
                    mlflow.log_param(f"fold_{step}_start", dates[start])
                    mlflow.log_metrics(score(y.iloc[start:stop], pred, "fold_"), step=step)
                actual = y.iloc[cuts[0]:cuts[-1]]
                results[name] = score(actual, forecasts)
                results[name]["deviance"] = mean_poisson_deviance(actual, forecasts)
                mlflow.log_metrics(results[name])
                print(name, results[name], flush=True)
    return select(results, incumbent), results, params
