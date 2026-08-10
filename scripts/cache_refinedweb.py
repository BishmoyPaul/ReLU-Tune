#!/usr/bin/env python3
"""Build the RefinedWeb cache for a training configuration."""

import argparse
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description="Cache RefinedWeb training data")
    parser.add_argument(
        "--config",
        action="append",
        required=True,
        help="Config path. Pass multiple times to layer configs.",
    )
    args = parser.parse_args()

    from src.config import load_merged_config
    from src.data import load_tokenizer, prepare_refinedweb_train_validation

    config = load_merged_config(args.config)
    validation = config.get("validation", {})
    train_dataset, validation_dataset = prepare_refinedweb_train_validation(
        model_id=config["model_id"],
        tokenizer=load_tokenizer(config["model_id"]),
        train_docs=config["data"]["train_docs"],
        validation_docs=validation.get("docs", 0) if validation.get("enabled", False) else 0,
        validation_skip_docs=validation.get("skip_docs", 0),
        block_size=config["data"]["block_size"],
        revision=config["data"]["revision"],
        seed=config.get("seed", 42),
        cache_root=config["data"]["cache_root"],
    )
    print(
        f"Cache ready: {len(train_dataset):,} train sequences, "
        f"{len(validation_dataset) if validation_dataset is not None else 0:,} validation sequences"
    )


if __name__ == "__main__":
    main()
