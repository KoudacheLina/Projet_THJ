from __future__ import annotations
import numpy as np


def _distinct_indices(rng: np.random.Generator, NP: int, k: int = 3) -> np.ndarray:
#Pour chaque individu i, k indices distincts et différents de i 
    R = rng.random((NP, NP))
    R[np.arange(NP), np.arange(NP)] = 2.0  # i est classé dernier, donc jamais choisi
    return np.argsort(R, axis=1)[:, :k]


def differential_evolution(
    game,
    rng: np.random.Generator,
    max_fe: int,
    NP: int = 50,
    F: float = 0.5, #mutation scale
    CR: float = 0.5, #crossover rate
    selection: str = "fitness",
    objective=None,
    integer: bool = False,
    reference: np.ndarray | None = None,
    record_trajectory: bool = False, #store best profil
):
   
    if NP < 4:
        raise ValueError("NP doit être >= 4")
    
    n = game.n
    lo = game.lower if hasattr(game, "lower") else np.zeros(n)
    hi = game.upper if hasattr(game, "upper") else np.full(n, float(getattr(game, "m", 1)) - 1.0)
    if integer:  # espace continu [-0.5, m-0.5], décodé par arrondi
        lo = lo - 0.5
        hi = hi + 0.5
    if objective is None:
        objective = game.fitness

    def decode(X):
        return np.rint(X).astype(int) if integer else X

    def monitor(X):
        return game.fitness(decode(X))

    X = rng.uniform(lo, hi, size=(NP, n))
    fe = 0 #function evaluation
    if selection == "fitness":
        fx = objective(decode(X))
        fe += NP
    else:
        fx = None

    # le meilleur individu est choisi selon le critere de l'algorithme
    # on enregistre toujours la fitness de regret F de cet individu pour comparer les methodes.
    mon = monitor(X)
    score = fx if selection == "fitness" else mon
    b = int(score.argmin())
    best_x, best_score = X[b].copy(), float(score[b])
    best_f = float(mon[b])
    fes, fs, ds, acc = [fe], [best_f], [], []
    ds.append(float(np.abs(decode(best_x) - reference).max()) if reference is not None else np.nan)
    traj = [decode(best_x).copy()] if record_trajectory else None

    cost = 1 if selection == "fitness" else 2
    while fe + cost * NP <= max_fe:
        idx = _distinct_indices(rng, NP, 3)
        r1, r2, r3 = X[idx[:, 0]], X[idx[:, 1]], X[idx[:, 2]]
        V = r1 + F * (r2 - r3)
        mask = rng.random((NP, n)) < CR #the trial diffrent from the parent
        mask[np.arange(NP), rng.integers(0, n, NP)] = True
        U = np.where(mask, V, X)
        # réparation des bornes : milieu entre le parent et la borne 
        U = np.where(U < lo, (X + lo) / 2.0, U)
        U = np.where(U > hi, (X + hi) / 2.0, U)

        if selection == "fitness":
            fu = objective(decode(U))
            better = fu <= fx
            X[better] = U[better]
            fx[better] = fu[better]
        elif selection == "ni":
            better = game.psi(U, X) < game.psi(X, U)
            X[better] = U[better]
        else:
            raise ValueError(f"selection inconnue : {selection}")
        fe += cost * NP
        acc.append(float(better.mean()))

        mon = monitor(X)
        score = fx if selection == "fitness" else mon
        b = int(score.argmin())
        if score[b] < best_score:
            best_score, best_x, best_f = float(score[b]), X[b].copy(), float(mon[b])
        fes.append(fe)
        fs.append(best_f)
        ds.append(float(np.abs(decode(best_x) - reference).max()) if reference is not None else np.nan)
        if record_trajectory:
            traj.append(decode(best_x).copy())

    out = {
        "best_x": decode(best_x),
        "best_f": best_f,
        "fe": np.array(fes),
        "f": np.array(fs),
        "dist": np.array(ds),
        "accept": np.array(acc),
    }
    if record_trajectory:
        out["trajectory"] = np.array(traj)
    return out
