from __future__ import annotations
import time
from dataclasses import dataclass, field
import numpy as np
import pandas as pd
from ..algorithms import brd_congestion, brd_cournot, differential_evolution, random_search_int
from ..problems import CongestionGame, CournotGame

EPS_DIST = 1e-2   # succès Cournot 
EPS_F = 1e-12     # succès congestion : regret nul 


@dataclass
class DEParams:
    NP: int = 50
    F: float = 0.45   
    CR: float = 0.35


def default_de_params(n: int) -> DEParams:
    return DEParams(NP=50 if n <= 20 else 100)


def default_fe_max(game) -> int:
    if isinstance(game, CournotGame):
        return 4000 * game.n if game.n <= 20 else 10000 * game.n
    return 20_000 if game.n <= 15 else 100_000


# registre des algorithmes 
def _cournot_algos(p: DEParams):
    return {
        "DE-regret": lambda g, rng, fe: differential_evolution(
            g, rng, fe, NP=p.NP, F=p.F, CR=p.CR, selection="fitness", reference=g.q_star),
        "DE-NI": lambda g, rng, fe: differential_evolution(
            g, rng, fe, NP=p.NP, F=p.F, CR=p.CR, selection="ni", reference=g.q_star),
        "BRD": lambda g, rng, fe: brd_cournot(g, rng, fe, reference=g.q_star),
        "DE-welfare": lambda g, rng, fe: differential_evolution(
            g, rng, fe, NP=p.NP, F=p.F, CR=p.CR, selection="fitness",
            objective=g.welfare_objective, reference=g.q_star),
    }


def _congestion_algos(p: DEParams):
    return {
        "DE-round": lambda g, rng, fe: differential_evolution(g, rng, fe, NP=p.NP, F=p.F, CR=p.CR,
                                                              selection="fitness", integer=True),
        "BRD": lambda g, rng, fe: brd_congestion(g, rng, fe),
        "Random": lambda g, rng, fe: random_search_int(g, rng, fe, batch=p.NP),
    }


def get_algos(game, de_params: DEParams | None = None):
    p = de_params or default_de_params(game.n)
    return _cournot_algos(p) if isinstance(game, CournotGame) else _congestion_algos(p)



def _first_hit(fe, values, thr):
    ok = np.where(values <= thr)[0]
    return float(fe[ok[0]]) if len(ok) else np.nan


def _on_grid(fe, f, grid):
    idx = np.searchsorted(fe, grid, side="right") - 1
    idx = np.clip(idx, 0, len(f) - 1)
    return f[idx]


def run_once(game, algo, rng, fe_max, grid):
    t0 = time.perf_counter()
    res = algo(game, rng, fe_max)
    dt = time.perf_counter() - t0
    fe, f, dist = res["fe"], res["f"], res["dist"]
    if isinstance(game, CournotGame):
        final_dist = float(game.dist_to_nash(res["best_x"])[0])
        success = final_dist <= EPS_DIST
        fe_succ = _first_hit(fe, dist, EPS_DIST)
    else:
        final_dist = np.nan
        success = res["best_f"] <= EPS_F
        fe_succ = _first_hit(fe, f, EPS_F)
    return {
        "final_f": float(res["best_f"]),
        "final_dist": final_dist,
        "success": bool(success),
        "fe_to_success": fe_succ if success else np.nan,
        "time_s": dt,
        "fe_used": float(fe[-1]),
    }, _on_grid(fe, f, grid), res


def run_experiment(game, algo_names=None, n_runs=30, fe_max=50_000, base_seed=0, de_params=None, n_grid=80):
    algos = get_algos(game, de_params)
    names = algo_names or list(algos)
    grid = np.unique(np.geomspace(10, fe_max, n_grid).astype(int))
    rows, curves = [], {}
    for name in names:
        mat = np.empty((n_runs, len(grid)))
        for r in range(n_runs):
            rng = np.random.default_rng([base_seed, r])  # même graine pour tous les algorithmes (runs appariés)
            row, curve, _ = run_once(game, algos[name], rng, fe_max, grid)
            row.update({"instance": game.name, "algo": name, "run": r})
            rows.append(row)
            mat[r] = curve
        curves[name] = mat
    return pd.DataFrame(rows), curves, grid
