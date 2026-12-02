from __future__ import annotations
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ..algorithms import differential_evolution

TINY = 1e-18  


def convergence_figure(curves: dict, grid: np.ndarray, title: str, path: str):
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for name, mat in curves.items():
        med = np.maximum(np.median(mat, axis=0), TINY)
        lo = np.maximum(np.percentile(mat, 25, axis=0), TINY)
        hi = np.maximum(np.percentile(mat, 75, axis=0), TINY)
        ax.plot(grid, med, label=name)
        ax.fill_between(grid, lo, hi, alpha=0.15)
    ax.set_xscale("log"), ax.set_yscale("log")
    ax.set_xlabel("évaluations (FE)"), ax.set_ylabel("fitness de regret F (médiane, IQR)")
    ax.set_title(title), ax.legend(fontsize=8), ax.grid(alpha=0.3, which="both")
    fig.tight_layout(), fig.savefig(path, dpi=150), plt.close(fig)


def boxplot_figure(df, title: str, path: str): #removes duplicate algo names
    algos = list(dict.fromkeys(df["algo"]))
    data = [np.maximum(df[df.algo == a]["final_f"].to_numpy(), TINY) for a in algos]
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    try:
        ax.boxplot(data, tick_labels=algos, showfliers=True)   # matplotlib >= 3.9
    except TypeError:
        ax.boxplot(data, labels=algos, showfliers=True)        # matplotlib < 3.9
    ax.set_yscale("log"), ax.set_ylabel("F finale (30 runs)"), ax.set_title(title)
    ax.grid(alpha=0.3, axis="y", which="both")
    fig.tight_layout(), fig.savefig(path, dpi=150), plt.close(fig)


def game_quantities_figure(game, path: str, seed: int = 0, fe_max: int = 40_000, NP: int = 50, F: float = 0.45, CR: float = 0.35):
    runs = {
        "DE-regret": dict(selection="fitness"),
        "DE-NI": dict(selection="ni"),
        "DE-welfare": dict(selection="fitness", objective=game.welfare_objective),
    }
    out = {}
    for name, kw in runs.items():
        out[name] = differential_evolution(game, np.random.default_rng(seed), fe_max, NP=NP, F=F, CR=CR,
                                           reference=game.q_star, record_trajectory=True, **kw)
    q_cartel = (game.a - game.c) / (2 * game.n)
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
    for name, r in out.items():
        axs[0].plot(r["fe"], r["trajectory"].mean(axis=1), label=name)
        axs[1].plot(r["fe"], np.maximum(r["f"], TINY), label=name)
        if len(r["accept"]):
            k = 5
            sm = np.convolve(r["accept"], np.ones(k) / k, mode="valid")
            axs[2].plot(r["fe"][k:], sm, label=name)
    axs[0].axhline(game.q_star[0], color="k", ls="--", lw=1, label="Nash q*")
    axs[0].axhline(q_cartel, color="gray", ls=":", lw=1, label="cartel")
    axs[0].set_title("quantité moyenne du meilleur profil"), axs[0].set_ylabel("q moyen")
    axs[1].set_yscale("log"), axs[1].set_title("regret F")
    axs[2].set_title("taux d'acceptation des enfants (lissé)")
    for ax in axs:
        ax.set_xlabel("évaluations (FE)"), ax.grid(alpha=0.3), ax.legend(fontsize=7)
    axs[0].set_ylim(0, max(2 * game.q_star[0], 1.2 * q_cartel * 2))
    fig.suptitle(f"{game.name} : trajectoires d'une exécution (graine {seed})")
    fig.tight_layout(), fig.savefig(path, dpi=150), plt.close(fig)


def sensitivity_figure(table, param: str, path: str, title: str):
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
    for algo, d in table.groupby("algo", sort=False):
        d = d.sort_values("value")
        axs[0].plot(d["value"].astype(str), d["success_rate"], marker="o", label=algo)
        axs[1].plot(d["value"].astype(str), np.maximum(d["median_F"], TINY), marker="o", label=algo)
    axs[0].set_ylabel("taux de succès"), axs[0].set_ylim(-0.05, 1.05)
    axs[1].set_ylabel("F finale médiane"), axs[1].set_yscale("log")
    for ax in axs:
        ax.set_xlabel(param), ax.grid(alpha=0.3), ax.legend(fontsize=8)
    fig.suptitle(title), fig.tight_layout(), fig.savefig(path, dpi=150), plt.close(fig)
