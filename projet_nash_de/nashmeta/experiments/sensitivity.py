from __future__ import annotations
import pandas as pd
from ..problems import CournotGame
from .runner import DEParams, default_de_params, run_experiment
from .stats import summarize

GRIDS = {
    "F": [0.3, 0.45, 0.6, 0.9],
    "CR": [0.1, 0.35, 0.7, 0.9],
    "NP": [20, 50, 100, 200],
}


def sensitivity(n: int = 10, fe_max: int | None = None, n_runs: int = 30, algos=("DE-regret", "DE-NI"), seed: int = 0):
#Retourne un DataFrame 
    game = CournotGame(n)
    fe_max = fe_max or 4000 * n
    base = default_de_params(n)
    rows = []
    for param, values in GRIDS.items():
        for v in values:
            p = DEParams(NP=base.NP, F=base.F, CR=base.CR)
            setattr(p, param, int(v) if param == "NP" else float(v))
            df, _, _ = run_experiment(game, algo_names=list(algos), n_runs=n_runs, fe_max=fe_max,
                                      base_seed=seed, de_params=p, n_grid=10)
            s = summarize(df)
            for _, r in s.iterrows():
                rows.append({"param": param, "value": v, "algo": r["algo"], "success_rate": r["success_rate"],
                             "median_F": r["median_F"], "mean_fe_success": r["mean_fe_success"]})
    return pd.DataFrame(rows)
