"""Tests unitaires : vérifient le composant « jeu » contre des valeurs connues.

Lancer :  python -m unittest discover -s tests -v
"""
import itertools
import unittest

import numpy as np

from nashmeta.algorithms import differential_evolution
from nashmeta.problems import CongestionGame, CournotGame


class TestCournot(unittest.TestCase):
    def test_nash_analytique(self):
        for n in (2, 5, 10, 50, 100):
            g = CournotGame(n)
            self.assertAlmostEqual(g.q_star[0], 202.0 / (n + 1))
            self.assertLess(float(g.fitness(g.q_star)[0]), 1e-14)

    def test_valeurs_du_cours(self):
        # valeurs de q* de la Partie B (a = 205, c = 3)
        attendu = {2: 67.3333, 5: 33.6667, 10: 18.3636, 50: 3.9608, 100: 2.0}
        for n, q in attendu.items():
            self.assertAlmostEqual(CournotGame(n).q_star[0], q, places=3)

    def test_aucune_deviation_profitable(self):
        g = CournotGame(5)
        q = g.q_star.copy()
        base = g.payoffs(q)[0]
        for i in range(5):
            for dq in np.linspace(-q[i], 60, 200):
                y = q.copy()
                y[i] = q[i] + dq
                self.assertLessEqual(g.payoffs(y)[0, i], base[i] + 1e-9)

    def test_regret_egale_carre_distance_meilleure_reponse(self):
        g = CournotGame(4)
        rng = np.random.default_rng(0)
        q = rng.uniform(5, 30, size=(20, 4))  # prix positif : formule exacte
        d = (q - g.best_response(q)) ** 2 / g.u_scale
        np.testing.assert_allclose(g.regret(q), d, atol=1e-12)

    def test_regret_positif_hors_equilibre(self):
        g = CournotGame(3)
        self.assertGreater(float(g.fitness(np.array([10.0, 10.0, 10.0]))[0]), 0.0)

    def test_nikaido_isoda(self):
        g = CournotGame(3)
        x = np.array([[10.0, 20.0, 30.0]])
        self.assertAlmostEqual(float(g.psi(x, x)[0]), 0.0, places=12)       # Psi(x, x) = 0
        # V(x) = max_y Psi(x, y) = n * u_max * F(x) : atteint en y = meilleure réponse
        y = g.best_response(x)
        self.assertAlmostEqual(float(g.psi(x, y)[0]), 3 * g.u_scale * float(g.fitness(x)[0]), places=6)

    def test_de_trouve_le_nash(self):
        g = CournotGame(5)
        res = differential_evolution(g, np.random.default_rng(1), max_fe=20000, NP=50, F=0.45, CR=0.35,
                                     reference=g.q_star)
        self.assertLess(float(g.dist_to_nash(res["best_x"])[0]), 1e-2)


class TestCongestion(unittest.TestCase):
    def test_nash_par_enumeration(self):
        """Sur une petite instance, les profils de regret nul = Nash purs trouvés par énumération directe."""
        g = CongestionGame(5, 3, seed=1)
        profils = np.array(list(itertools.product(range(3), repeat=5)))
        par_fitness = {tuple(p) for p in profils[g.is_nash(profils)]}
        par_enum = set()
        for p in profils:
            ok = True
            for i in range(5):
                c = g.costs(p)[0, i]
                for r in range(3):
                    if r == p[i]:
                        continue
                    y = p.copy()
                    y[i] = r
                    if g.costs(y)[0, i] < c:
                        ok = False
            if ok:
                par_enum.add(tuple(p))
        self.assertEqual(par_fitness, par_enum)
        self.assertGreater(len(par_enum), 0)  # un Nash pur existe toujours (jeu à potentiel)

    def test_brd_converge_vers_un_nash(self):
        g = CongestionGame(30, 6, seed=2)
        x, _ = g.best_response_dynamics(np.zeros(30, dtype=int))
        self.assertEqual(float(g.fitness(x)[0]), 0.0)

    def test_potentiel_decroit_en_deviation_profitable(self):
        """Propriété de Rosenthal : la variation du potentiel égale la variation de coût du joueur qui dévie."""
        g = CongestionGame(8, 3, seed=3)
        rng = np.random.default_rng(0)
        for _ in range(50):
            x = rng.integers(0, 3, 8)
            i, r = int(rng.integers(0, 8)), int(rng.integers(0, 3))
            y = x.copy()
            y[i] = r
            d_phi = g.potential(y)[0] - g.potential(x)[0]
            d_cost = g.costs(y)[0, i] - g.costs(x)[0, i]
            self.assertAlmostEqual(d_phi, d_cost, places=9)


class TestJeux2x2(unittest.TestCase):
    """Matrices classiques du cours (énumération) : sert de test de la définition du Nash pur."""

    @staticmethod
    def nash_purs(U1, U2):
        res = []
        for i, j in itertools.product(range(2), range(2)):
            if U1[i][j] >= max(U1[k][j] for k in range(2)) and U2[i][j] >= max(U2[i][k] for k in range(2)):
                res.append((i, j))
        return res

    def test_dilemme_du_prisonnier(self):
        U1 = [[3, 0], [5, 1]]; U2 = [[3, 5], [0, 1]]
        self.assertEqual(self.nash_purs(U1, U2), [(1, 1)])

    def test_coordination(self):
        U1 = [[2, 0], [0, 1]]; U2 = [[2, 0], [0, 1]]
        self.assertEqual(self.nash_purs(U1, U2), [(0, 0), (1, 1)])

    def test_matching_pennies_sans_nash_pur(self):
        U1 = [[1, -1], [-1, 1]]; U2 = [[-1, 1], [1, -1]]
        self.assertEqual(self.nash_purs(U1, U2), [])


if __name__ == "__main__":
    unittest.main()
