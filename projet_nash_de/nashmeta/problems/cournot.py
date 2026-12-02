from __future__ import annotations

import numpy as np
from ..game import Game


class CournotGame(Game):
    def __init__(self, n: int, a: float = 205.0, c: float = 3.0):
        if n < 2:
            raise ValueError("n doit être >= 2") #on doit avoir minimum 2 joueurs
        self.n = n
        self.a = float(a)
        self.c = float(c)
        self.u_scale = (self.a - self.c) ** 2 / 4.0  # gain maximal
        self.lower = np.zeros(n)
        self.upper = np.full(n, self.a) #plus de a le prix devient 0
        self.name = f"cournot_n{n}"

    #vecteur de valeur identique
    @property
    def q_star(self) -> np.ndarray:
        return np.full(self.n, (self.a - self.c) / (self.n + 1)) 

    #accepter un seule profil ou population
    def dist_to_nash(self, X: np.ndarray) -> np.ndarray:
        return np.abs(np.atleast_2d(X) - self.q_star).max(axis=1)

    #quantite maximal par profil
    def payoffs(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(X)
        price = np.maximum(self.a - X.sum(axis=1, keepdims=True), 0.0)
        return X * (price - self.c)

    #maximizing
    def best_response(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(X)
        s_minus = X.sum(axis=1, keepdims=True) - X
        return np.maximum(0.0, (self.a - self.c - s_minus) / 2.0)

    #A<=0 -> profit 0
    def best_payoffs(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(X)
        s_minus = X.sum(axis=1, keepdims=True) - X
        A = self.a - self.c - s_minus
        return np.where(A > 0.0, A * A / 4.0, 0.0)

    #Nikaido-Isoda
    def psi(self, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(X)
        Y = np.atleast_2d(Y)
        s_minus = X.sum(axis=1, keepdims=True) - X
        price = np.maximum(self.a - (s_minus + Y), 0.0) #new price
        u_dev = Y * (price - self.c) #sub the current payoffs then sum over players
        return (u_dev - self.payoffs(X)).sum(axis=1)

    #minimiser
    def welfare_objective(self, X: np.ndarray) -> np.ndarray:
        return -self.payoffs(X).sum(axis=1) / (self.n * self.u_scale)
