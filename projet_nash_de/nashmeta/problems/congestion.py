from __future__ import annotations

import numpy as np
from ..game import Game


class CongestionGame(Game):
    def __init__(self, n_players: int, n_resources: int, seed: int = 0 ): #seed makes the random indtance prodicible
        rng = np.random.default_rng(seed)
        self.n = int(n_players)
        self.m = int(n_resources)
        # entiers : les comparaisons de coûts sont exactes (pas d'erreur d'arrondi)
        self.alpha = rng.integers(1, 5, size=self.m).astype(float)
        self.beta = rng.integers(0, 11, size=self.m).astype(float)
        self.u_scale = float((self.alpha * self.n + self.beta).max())  # coût maximal possible (the worst possible cost)
        self.name = f"congestion_N{self.n}_m{self.m}"

    #compter le nb de joueurs qui a choisie la ressource
    def loads(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(X)
        return np.stack([(X == r).sum(axis=1) for r in range(self.m)], axis=1)

    def costs(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(X).astype(int)
        load = self.loads(X)
        own_load = np.take_along_axis(load, X, axis=1)
        return self.alpha[X] * own_load + self.beta[X]

    def payoffs(self, X: np.ndarray) -> np.ndarray:
        return -self.costs(X)

    #meilleure diviation
    def best_payoffs(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(X).astype(int)
        load = self.loads(X)
        join_cost = self.alpha * (load + 1) + self.beta  # coût d'un nouvel arrivant
        best_join = join_cost.min(axis=1, keepdims=True)
        return -np.minimum(self.costs(X), best_join)

    #potentiel de Rosenthal 
    def potential(self, X: np.ndarray) -> np.ndarray:
        load = self.loads(X)
        phi = np.zeros(load.shape[0])
        for r in range(self.m):
            k = load[:, r]
            phi += self.alpha[r] * k * (k + 1) / 2.0 + self.beta[r] * k
        return phi

    #dynamique de meilleures réponses séquentielle
    def best_response_dynamics(self, x0: np.ndarray, max_sweeps: int = 10_000):
    #Chaque joueur a tour de role passe a sa meilleure ressource si elle est strictement meilleure.Converge toujours.
        x = x0.astype(int).copy()
        load = np.bincount(x, minlength=self.m).astype(float)
        for sweep in range(1, max_sweeps + 1):
            moved = False
            for i in range(self.n):
                cur = x[i]
                cur_cost = self.alpha[cur] * load[cur] + self.beta[cur]
                join = self.alpha * (load + 1) + self.beta
                join[cur] = cur_cost  # rester = coût actuel
                best = int(join.argmin())
                if join[best] < cur_cost:
                    load[cur] -= 1
                    load[best] += 1
                    x[i] = best
                    moved = True
            if not moved:
                return x, sweep
        return x, max_sweeps
