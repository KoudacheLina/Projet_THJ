from __future__ import annotations
import numpy as np


def random_search_int(game, rng, max_fe, batch=50, reference=None):
    n, m = game.n, game.m
    fe, best_f, best_x = 0, np.inf, None
    fes, fs = [], []
    while fe + batch <= max_fe:
        X = rng.integers(0, m, size=(batch, n))
        f = game.fitness(X)
        fe += batch
        if f.min() < best_f:
            best_f, best_x = float(f.min()), X[f.argmin()].copy()
        fes.append(fe), fs.append(best_f)
        if best_f <= 0:
            break
    return {"best_x": best_x, "best_f": best_f, "fe": np.array(fes), "f": np.array(fs), "dist": np.full(len(fes), np.nan)}
