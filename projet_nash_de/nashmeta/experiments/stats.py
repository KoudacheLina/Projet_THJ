from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


def summarize(df: pd.DataFrame) -> pd.DataFrame:
#Meilleure valeur, moyenne, écart-type de F finale ; taux de succès ; FE moyennes jusqu'au succès ; temps
    g = df.groupby(["instance", "algo"], sort=False)
    out = g.agg(
        best_F=("final_f", "min"),
        mean_F=("final_f", "mean"),
        std_F=("final_f", "std"),
        median_F=("final_f", "median"),
        success_rate=("success", "mean"),
        mean_fe_success=("fe_to_success", "mean"),
        mean_time_s=("time_s", "mean"),
    ).reset_index()
    return out


def wilcoxon_vs(df: pd.DataFrame, ref_algo: str, alpha: float = 0.05) -> pd.DataFrame:
#Compare chaque algorithme à ref_algo sur la F finale (runs appariés par indice)
    rows = []
    for inst, d in df.groupby("instance", sort=False):
        ref = d[d.algo == ref_algo].sort_values("run")["final_f"].to_numpy()
        for algo, da in d.groupby("algo", sort=False):
            if algo == ref_algo:
                continue
            other = da.sort_values("run")["final_f"].to_numpy()
            diff = ref - other
            if np.all(diff == 0.0):  # égalité exacte seulement
                p, stat = 1.0, np.nan
            else:
                try:
                    stat, p = wilcoxon(ref, other, alternative="two-sided", zero_method="zsplit")
                except ValueError:
                    stat, p = np.nan, 1.0
            rows.append({"instance": inst, "ref": ref_algo, "vs": algo, "median_ref": np.median(ref),
                         "median_vs": np.median(other), "p_value": p,
                         "better": ref_algo if np.median(ref) < np.median(other) else
                         (algo if np.median(ref) > np.median(other) else "égalité"),
                         "significant": bool(p < alpha)})
    out = pd.DataFrame(rows)
    if len(out):
        out["p_holm"] = out.groupby("instance", sort=False)["p_value"].transform(lambda s: holm(s.to_numpy()))
        out["significant"] = out["p_holm"] < alpha
    return out


def holm(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    m = len(p)
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj
