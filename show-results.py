#!/usr/bin/env python3
"""Affiche le tableau des résultats de test (moyenne des graines) produit par run-experiments.py.

Usage :
    python show-results.py
    python show-results.py --modeles LSTM_initial B_prevision
    python show-results.py --resultats results/lstm/experiences.csv --pluie
"""

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent
LABELS = {
    "persistance": "Repeat last hour",
    "veille": "Same hour yesterday",
    "LSTM_initial": "LSTM (7 RNN features)",
    "B_prevision": "LSTM + calendar + forecast",
}
DEFAULT_MODELS = ["LSTM_initial", "B_prevision", "persistance"]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--resultats", type=Path, default=ROOT / "results" / "lstm" / "experiences.csv")
    parser.add_argument("--modeles", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--pluie", action="store_true", help="ajoute la MAE pendant la pluie")
    args = parser.parse_args()

    data = pd.read_csv(args.resultats).drop_duplicates(["experience", "graine"], keep="last")
    rows = []
    for name in args.modeles:
        runs = data[data.experience == name]
        if runs.empty:
            continue
        mean = runs.mean(numeric_only=True)
        seeds = int(runs["graine"].notna().sum())
        for target, column in (("arrivees_suivante", "arrivees"), ("departs_suivante", "departs")):
            row = {
                "Model": LABELS.get(name, name), "Target": target,
                "MAE (trips)": mean[f"mae_{column}"], "RMSE (trips)": mean[f"rmse_{column}"],
            }
            if f"exact_{column}_pct" in mean:
                row["Exact (%)"] = mean[f"exact_{column}_pct"]
                row["Within +/-1 (%)"] = mean[f"a1_{column}_pct"]
            if args.pluie:
                row["MAE rain"] = mean["mae_pluie"]
            row["Seeds"] = seeds or "-"
            rows.append(row)
    if not rows:
        raise SystemExit(f"Aucun des modèles demandés dans {args.resultats}.")

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    print(pd.DataFrame(rows).round(3).to_string())


if __name__ == "__main__":
    main()
