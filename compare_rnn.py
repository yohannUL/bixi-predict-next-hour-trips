#!/usr/bin/env python3
"""Run staged vanilla RNN comparisons on the chronological train/validation splits."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from rnn_baseline import RNNConfig
from rnn_data import load_split
from rnn_experiments import configure_experiment_logging, run_staged_search


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-dir", type=Path, default=ROOT / "datasets/bixi-sequences-fenetre-24h-split")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/rnn-optimise")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--window", type=int, nargs="+", default=(6, 12, 24))
    parser.add_argument("--hidden-size", type=int, nargs="+", default=(16, 32, 64))
    parser.add_argument("--layers", type=int, nargs="+", default=(1, 2))
    parser.add_argument("--learning-rate", type=float, nargs="+", default=(3e-4, 1e-3, 3e-3))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None, help="cpu, cuda, or mps; default selects automatically")
    parser.add_argument("--log-file", type=Path, default=None, help="Progress log path; default is <output-dir>/training.log")
    parser.add_argument("--quiet", action="store_true", help="Hide per-epoch progress")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive.")

    log_path = args.log_file or args.output_dir / "training.log"
    logger = configure_experiment_logging(log_path, console=not args.quiet)
    logger.info("Progress log: %s", log_path)
    logger.info("Loading train split from %s", args.split_dir)
    train_data = load_split(args.split_dir, "train")
    logger.info("Train split ready: %s samples; window=%sh", f"{len(train_data.X):,}", train_data.window)
    logger.info("Loading validation split from %s", args.split_dir)
    val_data = load_split(args.split_dir, "val")
    logger.info("Validation split ready: %s samples; window=%sh", f"{len(val_data.X):,}", val_data.window)
    config = RNNConfig(batch_size=args.batch_size, epochs=args.epochs)
    device = args.device or (
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    )
    logger.info("Device selected: %s", device)
    logger.info("Search settings: %s", config)
    logger.info(
        "Candidate windows=%s; layers=%s; hidden_sizes=%s; learning_rates=%s; seed=%s",
        tuple(args.window), tuple(args.layers), tuple(args.hidden_size), tuple(args.learning_rate), args.seed,
    )
    logger.info("Progress log: %s", log_path)

    _, results = run_staged_search(
        train_data,
        val_data,
        output_dir=args.output_dir,
        base_config=config,
        seed=args.seed,
        device=device,
        verbose=not args.quiet,
        windows=tuple(args.window),
        hidden_sizes=tuple(args.hidden_size),
        layer_counts=tuple(args.layers),
        learning_rates=tuple(args.learning_rate),
        logger=logger,
    )
    logger.info("Top RNN configurations by mean validation count MAE:")
    logger.info(
        f"{'Stage':<18} {'Win':>3} {'Layers':>6} {'Hidden':>6} {'LR':>9} "
        f"{'Epoch':>5} {'Val MAE':>9} {'Seconds':>9}"
    )
    for result in results:
        config = result["model_config"]
        logger.info(
            f"{result['search_stage']:<18} {result['window']:>3} "
            f"{config['num_layers']:>6} {config['hidden_size']:>6} "
            f"{config['learning_rate']:>9.4g} {result['best_epoch']:>5} "
            f"{result['best_validation_mae']:>9.4f} {result['training_seconds']:>9.1f}"
        )
    logger.info("Saved experiment JSON and checkpoints in %s", args.output_dir)
    logger.info("The test split was not loaded or evaluated.")
    logger.info("Full search results are available in %s", log_path)


if __name__ == "__main__":
    main()
