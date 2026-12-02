from __future__ import annotations
import numpy as np


def brd_cournot(game, rng, max_fe, reference=None):
    x = rng.uniform(game.lower, game.upper)
    S = x.sum()
    f0 = float(game.fitness(x)[0])
    fes, fs, ds = [1], [f0], [float(np.abs(x - reference).max()) if reference is not None else np.nan]
    best_x, best_f = x.copy(), f0
    for sweep in range(2, max_fe + 1): #each firm plays the closed form best response
        step = 0.0
        for i in range(game.n):
            br = max(0.0, (game.a - game.c - (S - x[i])) / 2.0)
            step = max(step, abs(br - x[i]))
            S += br - x[i]
            x[i] = br
        f = float(game.fitness(x)[0])
        if f < best_f:
            best_f, best_x = f, x.copy()
        fes.append(sweep), fs.append(best_f)
        ds.append(float(np.abs(best_x - reference).max()) if reference is not None else np.nan)
        if best_f <= 1e-26 or step < 1e-12:  # point fixe atteint 
            break
    return {"best_x": best_x, "best_f": best_f, "fe": np.array(fes), "f": np.array(fs), "dist": np.array(ds)}


#reports the results
def brd_congestion(game, rng, max_fe, reference=None):
    x0 = rng.integers(0, game.m, size=game.n)
    x, sweeps = game.best_response_dynamics(x0, max_sweeps=max_fe)
    f = float(game.fitness(x)[0])
    return {"best_x": x, "best_f": f, "fe": np.array([1, sweeps]), "f": np.array([float(game.fitness(x0)[0]), f]),
            "dist": np.array([np.nan, np.nan])}
