#!/usr/bin/env python3
"""Entraîne les deux LSTM retenus et évalue leurs erreurs de test.

- LSTM_initial : les 7 variables de la fenêtre du RNN de départ, sortie linéaire.
- B_prevision : arrivées et départs de la fenêtre, calendrier de l'heure prédite et
  météo de cette heure avec des erreurs simulées de prévision.

Le meilleur epoch est choisi sur la validation ; le test sert uniquement à l'évaluation finale.
Les résultats s'ajoutent à `<sortie>/experiences.csv` après chaque entraînement et chaque
modèle retenu est enregistré dans `<sortie>/modeles/`.

Usage :
    python run-experiments.py                                   # les deux modèles, graines 0 1 2
    python run-experiments.py --experiences B_prevision --graines 0 --epochs 3
"""

import argparse
import csv
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from rnn_baseline import BixiRNN, ContextEncoder, RNNConfig, select_features
from rnn_data import load_split

ROOT = Path(__file__).parent
SPLIT_DIR = ROOT / "datasets" / "bixi-sequences-fenetre-24h-split"
EXPERIMENTS = {
    # Les 7 variables d'origine de la fenêtre, sans variables de l'heure prédite.
    "LSTM_initial": ("historique", "meteo_decalee", "travaux_fenetre"),
    "B_prevision": ("historique", "calendrier", "meteo_cible"),
}
# Architecture propre à certaines expériences (les autres : LSTM avec couche cachée de sortie).
MODEL_OVERRIDES = {"LSTM_initial": {"cell": "lstm", "head_hidden": 0}}
# Expériences dont la météo de l'heure cible est bruitée pour imiter une prévision imparfaite.
FORECAST_NOISE = {"B_prevision"}
# Erreurs typiques d'une prévision à quelques heures (écarts-types, unités d'origine).
NOISE_STD = {"temp_cible": 1.5, "vent_cible": 5.0, "humidite_cible": 8.0, "nuages_cible": 1.5}
RAIN_MISS = 0.3          # probabilité de rater une heure de pluie
RAIN_FALSE_ALARM = 0.05  # probabilité d'annoncer de la pluie pendant une heure sèche
RAIN_FALSE_MM = 0.5      # quantité annoncée lors d'une fausse alerte
RAIN_AMOUNT_SIGMA = 0.5  # erreur multiplicative (log-normale) sur la quantité de pluie
DESCRIPTIONS = {
    "LSTM_initial": "LSTM avec les 7 variables du RNN de départ, sortie linéaire",
    "B_prevision": "LSTM + calendrier + météo de l'heure prédite bruitée (prévision simulée)",
}
COUNT_FEATURES = ("arrivees", "departs")
EVAL_BATCH = 8192


def forecast_context(data, seed):
    """Copie de C où la météo de l'heure cible ressemble à une prévision imparfaite.

    Une prévision est la même pour toutes les stations : le bruit est tiré une fois par
    heure (les lignes qui ont les mêmes valeurs météo partagent la même erreur).
    """
    c = np.array(data.C, dtype=np.float32)
    col = {name: i for i, name in enumerate(data.context_names)}
    weather = [col[name] for name in ("temp_cible", "pluie_mm_cible", "nuages_cible", "vent_cible", "humidite_cible")]
    valid = c[:, col["meteo_cible_manquante"]] == 0
    _, hour = np.unique(c[:, weather], axis=0, return_inverse=True)
    hour = hour.ravel()
    hours = hour.max() + 1
    rng = np.random.default_rng(seed)

    for name, std in NOISE_STD.items():
        c[:, col[name]] += rng.normal(0, std, hours)[hour]
    c[:, col["vent_cible"]] = np.clip(c[:, col["vent_cible"]], 0, None)
    c[:, col["humidite_cible"]] = np.clip(c[:, col["humidite_cible"]], 0, 100)
    c[:, col["nuages_cible"]] = np.clip(np.round(c[:, col["nuages_cible"]]), 0, 8)

    rain = c[:, col["pluie_mm_cible"]]
    miss = (rng.random(hours) < RAIN_MISS)[hour]
    alarm = (rng.random(hours) < RAIN_FALSE_ALARM)[hour]
    factor = rng.lognormal(0, RAIN_AMOUNT_SIGMA, hours)[hour]
    c[:, col["pluie_mm_cible"]] = np.where(
        rain > 0, np.where(miss, 0, rain * factor), np.where(alarm, RAIN_FALSE_MM, 0)
    )
    c[~valid] = np.asarray(data.C, dtype=np.float32)[~valid]  # les heures sans météo restent à 0
    return c


def prepare(data, sequence_index, context_index, encoder, context=None):
    """Sélectionne les colonnes, applique log1p aux comptes et encode le contexte."""
    names = [data.feature_names[i] for i in sequence_index]
    x = np.asarray(data.X[:, :, sequence_index], dtype=np.float32)
    for position, name in enumerate(names):
        if name in COUNT_FEATURES:
            x[:, :, position] = np.log1p(x[:, :, position])
    context = data.C if context is None else context
    c = encoder.transform(np.asarray(context[:, context_index], dtype=np.float32))
    return torch.from_numpy(x), torch.from_numpy(c)


@torch.no_grad()
def predict(model, x, c, device):
    model.eval()
    out = []
    for start in range(0, len(x), EVAL_BATCH):
        xb = x[start:start + EVAL_BATCH].to(device, non_blocking=True)
        cb = c[start:start + EVAL_BATCH].to(device, non_blocking=True)
        out.append(model(xb, cb if cb.shape[1] else None).float().cpu())
    return torch.cat(out)


def subsets(test):
    """Masques d'évaluation : pluie à l'heure cible, transitions, pannes de métro."""
    c = {name: np.asarray(test.C[:, i]) for i, name in enumerate(test.context_names)}
    lag_rain = np.asarray(test.X[:, -1, test.feature_names.index("pluie")]) == 1  # météo de h-2
    valid = c["meteo_cible_manquante"] == 0
    rain = valid & (c["pluie_mm_cible"] > 0)
    dry = valid & (c["pluie_mm_cible"] == 0)
    return {
        "sec": dry,
        "pluie": rain,
        "debut_pluie": rain & ~lag_rain,
        "fin_pluie": dry & lag_rain,
        "panne_metro": c["panne_metro_500m"] == 1,
    }


def metrics(actual, predicted, masks):
    error = predicted - actual
    exact = np.rint(predicted) == actual  # prédiction arrondie au trajet près
    within = np.abs(error) <= 1
    row = {
        "mae_arrivees": np.abs(error[:, 0]).mean(), "mae_departs": np.abs(error[:, 1]).mean(),
        "rmse_arrivees": np.sqrt((error[:, 0] ** 2).mean()), "rmse_departs": np.sqrt((error[:, 1] ** 2).mean()),
        "exact_arrivees_pct": exact[:, 0].mean() * 100, "exact_departs_pct": exact[:, 1].mean() * 100,
        "a1_arrivees_pct": within[:, 0].mean() * 100, "a1_departs_pct": within[:, 1].mean() * 100,
        "exact_les_deux_pct": exact.all(axis=1).mean() * 100,
    }
    for name, mask in masks.items():
        row[f"mae_{name}"] = np.abs(error[mask]).mean() if mask.any() else float("nan")
    return {key: round(float(value), 5) for key, value in row.items()}


def run(name, seed, splits, config, device, masks, model_dir=None):
    train, val, test = splits
    config = replace(config, **MODEL_OVERRIDES.get(name, {}))
    sequence_index, context_index = select_features(EXPERIMENTS[name], train.feature_names, train.context_names)
    # Météo bruitée sur les trois splits : en pratique, on entraînerait aussi sur des prévisions.
    contexts = ([forecast_context(split, 1000 * seed + i) for i, split in enumerate(splits)]
                if name in FORECAST_NOISE else [None, None, None])
    train_c = train.C if contexts[0] is None else contexts[0]
    encoder = ContextEncoder([train.context_names[i] for i in context_index]).fit(train_c[:, context_index])
    torch.manual_seed(seed)
    np.random.seed(seed)
    x_train, c_train = prepare(train, sequence_index, context_index, encoder, contexts[0])
    y_train = torch.log1p(torch.from_numpy(np.array(train.y)))
    try:  # Les données d'entraînement tiennent sur le GPU : pas de copie à chaque lot.
        x_train, c_train, y_train = x_train.to(device), c_train.to(device), y_train.to(device)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
    x_val, c_val = prepare(val, sequence_index, context_index, encoder, contexts[1])
    y_val = torch.log1p(torch.from_numpy(np.array(val.y)))

    model = BixiRNN(len(sequence_index), config, encoder.output_size).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    generator = torch.Generator(device=x_train.device).manual_seed(seed)
    history, best, best_state = [], float("inf"), None
    started = time.time()
    for epoch in range(1, config.epochs + 1):
        model.train()
        order = torch.randperm(len(x_train), device=x_train.device, generator=generator)
        total = 0.0
        for start in range(0, len(order), config.batch_size):
            idx = order[start:start + config.batch_size]
            xb, cb, yb = (t[idx].to(device, non_blocking=True) for t in (x_train, c_train, y_train))
            optimizer.zero_grad(set_to_none=True)
            loss = F.mse_loss(model(xb, cb if cb.shape[1] else None), yb)
            loss.backward()
            optimizer.step()
            total += loss.detach() * len(idx)
        train_loss = float(total) / len(order)
        val_loss = float(F.mse_loss(predict(model, x_val, c_val, device), y_val))
        history.append({"epoch": epoch, "train": round(train_loss, 5), "val": round(val_loss, 5)})
        if val_loss < best:
            best, best_epoch = val_loss, epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        print(f"  {name} graine {seed} epoch {epoch}: train={train_loss:.5f} val={val_loss:.5f}", flush=True)
    model.load_state_dict(best_state)
    if model_dir is not None:  # Modèle retenu, pour réévaluer sans réentraîner.
        model_dir.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": best_state, "config": vars(config), "groupes": EXPERIMENTS[name],
                    "encoder_mean": encoder.mean, "encoder_std": encoder.std},
                   model_dir / f"{name}_graine{seed}.pt")
    x_test, c_test = prepare(test, sequence_index, context_index, encoder, contexts[2])
    predicted = torch.expm1(predict(model, x_test, c_test, device)).clamp_min(0).numpy()
    row = {
        "experience": name, "description": DESCRIPTIONS[name], "graine": seed,
        "groupes": "+".join(EXPERIMENTS[name]), "meilleur_epoch": best_epoch, "val_log_mse": round(best, 5),
        **metrics(np.asarray(test.y), predicted, masks), "minutes": round((time.time() - started) / 60, 2),
    }
    del x_train, c_train, y_train
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return row, history


def append_row(path, row):
    new = not path.exists()
    with path.open("a", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(row))
        if new:
            writer.writeheader()
        writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--experiences", nargs="+", default=list(EXPERIMENTS), choices=list(EXPERIMENTS))
    parser.add_argument("--graines", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--splits", type=Path, default=SPLIT_DIR)
    parser.add_argument("--sortie", type=Path, default=ROOT / "results" / "lstm")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = RNNConfig(hidden_size=32, batch_size=256, learning_rate=1e-3, epochs=args.epochs, cell="lstm", head_hidden=32)
    print(f"Appareil : {device} ; {config}", flush=True)
    splits = tuple(load_split(args.splits, name) for name in ("train", "val", "test"))
    if not splits[0].context_names:
        raise SystemExit("Les splits n'ont pas de variables de l'heure cible : regénérez les séquences.")
    test = splits[2]
    masks = subsets(test)
    print("Échantillons de test par sous-ensemble :", {k: int(v.sum()) for k, v in masks.items()}, flush=True)

    args.sortie.mkdir(parents=True, exist_ok=True)
    results = args.sortie / "experiences.csv"
    histories_path = args.sortie / "historiques.json"
    histories = json.loads(histories_path.read_text(encoding="utf-8")) if histories_path.exists() else {}

    # Références sans apprentissage, sur les mêmes sous-ensembles.
    counts = [test.feature_names.index(name) for name in COUNT_FEATURES]
    for name, predicted in (("persistance", test.X[:, -1, counts]), ("veille", test.X[:, 0, counts])):
        append_row(results, {
            "experience": name, "description": {"persistance": "répéter l'heure d'avant",
                                                "veille": "même heure la veille"}[name],
            "graine": "", "groupes": "", "meilleur_epoch": "", "val_log_mse": "",
            **metrics(np.asarray(test.y), np.asarray(predicted, dtype=np.float32), masks), "minutes": 0,
        })

    for seed in args.graines:  # Graine à l'extérieur : un premier tableau complet arrive vite.
        for name in args.experiences:
            row, history = run(name, seed, splits, config, device, masks, args.sortie / "modeles")
            append_row(results, row)
            histories[f"{name}/{seed}"] = history
            histories_path.write_text(json.dumps(histories, indent=1), encoding="utf-8")
            print(f"{name} graine {seed} : MAE départs {row['mae_departs']:.4f}, "
                  f"pluie {row['mae_pluie']:.4f}, meilleur epoch {row['meilleur_epoch']}, {row['minutes']} min", flush=True)


if __name__ == "__main__":
    main()
