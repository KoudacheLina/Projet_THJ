from __future__ import annotations #to be able to write np.ndarray

import numpy as np


class Game:
    n: int            # nombre de joueurs
    u_scale: float    # normalisation des gains

    def payoffs(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError #gain de chaque joueurs

    def best_payoffs(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError #meilleure gain de chaque joueurs

    def regret(self, X: np.ndarray) -> np.ndarray:
        r = (self.best_payoffs(X) - self.payoffs(X)) / self.u_scale #to be able to compare games with different payoffs
        return np.maximum(r, 0.0)  #remove negative values

    def fitness(self, X: np.ndarray) -> np.ndarray:
        return self.regret(X).mean(axis=1) #the quantity DE minimizes

    def is_nash(self, X: np.ndarray, tol: float = 1e-12) -> np.ndarray:
        return self.fitness(X) <= tol #est equilibre de nash si fitness est <= 1e-12

    def psi(self, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        raise NotImplementedError #pour les jeux continu
