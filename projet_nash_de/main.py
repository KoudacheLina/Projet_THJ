"""Point d'entrée.

    python main.py test                 tests unitaires
    python main.py quick                expériences réduites (Cournot n=2,5,10,20 ; congestion 2 instances), 10 runs
    python main.py full                 expériences complètes (30 runs ; Cournot n=2,5,10,20,50 ; congestion 3 instances)
    python main.py sensitivity          étude de sensibilité de la DE (Cournot n=10, 30 runs)
    python main.py figures              trajectoires d'une exécution (quantités propres au jeu)

Les résultats (CSV, figures) sont écrits dans le dossier results/.
"""
from __future__ import annotations

import os
import sys
import unittest

import pandas as pd

from nashmeta.experiments import default_fe_max, run_experiment, summarize, wilcoxon_vs
from nashmeta.experiments.plots import (boxplot_figure, convergence_figure, game_quantities_figure,
                                        sensitivity_figure)
from nashmeta.problems import CongestionGame, CournotGame

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def instances(mode: str):
    if mode == "quick":
        return [CournotGame(n) for n in (2, 5, 10, 20)] + [CongestionGame(12, 4, seed=1), CongestionGame(30, 6, seed=1)]
    return ([CournotGame(n) for n in (2, 5, 10, 20, 50)]
            + [CongestionGame(12, 4, seed=1), CongestionGame(30, 6, seed=1), CongestionGame(60, 10, seed=1)])


def run_all(mode: str):
    os.makedirs(OUT, exist_ok=True)
    n_runs = 10 if mode == "quick" else 30
    all_df = []
    for g in instances(mode):
        fe = default_fe_max(g)
        print(f"[{g.name}] {n_runs} runs, FE_max = {fe}", flush=True)
        df, curves, grid = run_experiment(g, n_runs=n_runs, fe_max=fe)
        all_df.append(df)
        convergence_figure(curves, grid, f"{g.name} : convergence", os.path.join(OUT, f"conv_{g.name}.png"))
        boxplot_figure(df, f"{g.name} : F finale", os.path.join(OUT, f"box_{g.name}.png"))
    df = pd.concat(all_df, ignore_index=True)
    df.to_csv(os.path.join(OUT, f"runs_{mode}.csv"), index=False)
    summ = summarize(df)
    summ.to_csv(os.path.join(OUT, f"summary_{mode}.csv"), index=False)
    # Wilcoxon apparié : DE-regret contre ses références (Cournot) ; DE-round contre ses références (congestion)
    refs = []
    for ref in ("DE-regret", "DE-round"):
        inst = df[df.algo == ref].instance.unique()
        if len(inst):
            refs.append(wilcoxon_vs(df[df.instance.isin(inst)], ref))
    w = pd.concat(refs, ignore_index=True)
    w.to_csv(os.path.join(OUT, f"wilcoxon_{mode}.csv"), index=False)
    pd.set_option("display.width", 220), pd.set_option("display.float_format", lambda v: f"{v:.3g}")
    print(summ.to_string(index=False))
    print(w.to_string(index=False))


def run_sensitivity():
    from nashmeta.experiments.sensitivity import sensitivity
    os.makedirs(OUT, exist_ok=True)
    t = sensitivity(n=10)
    t.to_csv(os.path.join(OUT, "sensitivity_cournot_n10.csv"), index=False)
    for p, d in t.groupby("param", sort=False):
        d = d.rename(columns={"value": "value"})
        sensitivity_figure(d, p, os.path.join(OUT, f"sens_{p}.png"), f"Sensibilité à {p} (Cournot n=10)")
    pd.set_option("display.width", 200), pd.set_option("display.float_format", lambda v: f"{v:.3g}")
    print(t.to_string(index=False))


def run_figures():
    os.makedirs(OUT, exist_ok=True)
    game_quantities_figure(CournotGame(10), os.path.join(OUT, "jeu_cournot_n10.png"))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "quick"
    if cmd == "test":
        unittest.main(module=None, argv=["x", "discover", "-s", "tests", "-v"])
    elif cmd in ("quick", "full"):
        run_all(cmd)
    elif cmd == "sensitivity":
        run_sensitivity()
    elif cmd == "figures":
        run_figures()
    else:
        print(__doc__)
