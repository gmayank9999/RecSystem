# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""
STEP 1 — Semantic ID Preparation
=================================
This script handles everything up to and including the generation of Semantic IDs (SIDs).

What it does:
  1. Loads and processes the raw dataset (downloads Amazon Reviews if needed)
  2. Splits the dataset (leave-one-out / sliding window)
  3. Encodes item text metadata into sentence embeddings (via SentenceTransformer)
  4. Applies PCA compression to the embeddings
  5. Runs OPQ/PQ (or RQ-KMeans / random) quantization to produce Semantic IDs
  6. Saves the following artefacts to the dataset cache directory:
       - <model>_raw_d<dim>.sent_emb         (raw sentence embeddings)
       - <model>_pca<dim>.sent_emb           (PCA-compressed embeddings)
       - <model>_pca<dim>_<quant_tag>.sem_ids (item → SID JSON mapping)
       - item_id2tokens_<tag>.npy            (item_id → token array)
       - tokens2item_<tag>.pkl               (token tuple → item_id lookup)

After this script completes successfully, run step2_train.py to start training.
The training script will automatically detect and load the cached SIDs instead of
regenerating them.

Usage (same CLI flags as main.py):
  python step1_prepare_sids.py \\
    --model=DIFF_GRM \\
    --category=Sports_and_Outdoors \\
    --n_digit=4 \\
    --sent_emb_model="sentence-transformers/sentence-t5-base" \\
    --sent_emb_dim=768 \\
    --sent_emb_pca=256 \\
    --force_regenerate_opq=true
"""

import argparse
import os
import sys

from genrec.utils import (
    get_config,
    init_seed,
    init_logger,
    init_device,
    get_dataset,
    parse_command_line_args,
)
from accelerate import Accelerator
from logging import getLogger


def parse_args():
    parser = argparse.ArgumentParser(
        description="Step 1: Generate Semantic IDs for items."
    )
    parser.add_argument("--model", type=str, default="DIFF_GRM", help="Model name")
    parser.add_argument(
        "--dataset", type=str, default="AmazonReviews2014", help="Dataset name"
    )
    return parser.parse_known_args()


def main():
    args, unparsed_args = parse_args()
    command_line_configs = parse_command_line_args(unparsed_args)

    # ── Config ──────────────────────────────────────────────────────────────
    config = get_config(
        model_name=args.model,
        dataset_name=args.dataset,
        config_file=None,
        config_dict=command_line_configs,
    )
    config["device"], config["use_ddp"] = init_device()

    # Accelerator (needed by logger / dataset helpers)
    project_dir = os.path.join(
        config["tensorboard_log_dir"],
        config["dataset"],
        config["model"],
    )
    accelerator = Accelerator(log_with="tensorboard", project_dir=project_dir)
    config["accelerator"] = accelerator

    init_seed(config["rand_seed"], config["reproducibility"])
    init_logger(config)
    logger = getLogger()

    def log(msg):
        if accelerator.is_main_process:
            logger.info(msg)

    log("=" * 60)
    log("STEP 1 — Semantic ID Preparation")
    log("=" * 60)
    log(f"Model       : {args.model}")
    log(f"Dataset     : {args.dataset}")
    log(f"n_digit     : {config.get('n_digit', 4)}")
    log(f"Codebook    : {config.get('codebook_size', 256)}")
    log(f"Quantizer   : {config.get('sid_quantizer', 'opq_pq')}")
    log(f"Sent model  : {config.get('sent_emb_model', 'N/A')}")
    log(f"PCA dim     : {config.get('sent_emb_pca', 0)}")
    log(f"Force regen : {config.get('force_regenerate_opq', True)}")

    # ── Dataset ─────────────────────────────────────────────────────────────
    log("\n[1/3] Loading and processing dataset...")
    with accelerator.main_process_first():
        raw_dataset = get_dataset(args.dataset)(config)
    log(str(raw_dataset))

    log("\n[2/3] Splitting dataset...")
    split_datasets = raw_dataset.split()
    for split_name, ds in split_datasets.items():
        log(f"  {split_name}: {len(ds)} samples")

    # ── Tokenizer (SID generation only) ─────────────────────────────────────
    log("\n[3/3] Generating Semantic IDs (sentence embeddings → quantization)...")
    log("  This may take a while on first run (encoding + OPQ training)...")

    # Always force-regenerate in Step 1 so the artefacts are freshly written.
    # Users can pass --force_regenerate_opq=false to reuse existing embeddings
    # while still re-running the quantization, but the default here is True.
    config.setdefault("force_regenerate_opq", True)

    with accelerator.main_process_first():
        # Import the model-specific tokenizer
        import importlib
        tokenizer_cls = getattr(
            importlib.import_module(f"genrec.models.{args.model}.tokenizer"),
            f"{args.model}Tokenizer",
        )
        tokenizer = tokenizer_cls(config, raw_dataset)

    log("\n✅  Step 1 complete!")
    log(
        "   Semantic ID artefacts have been saved to the dataset cache directory."
    )
    log(
        "   You can now run step2_train.py with the same flags to start training."
    )
    log(
        "   TIP: pass --force_regenerate_opq=false in step2_train.py to skip "
        "re-quantization and load the cached SIDs directly."
    )

    # Print the cache location for convenience
    if hasattr(raw_dataset, "cache_dir"):
        cache_dir = os.path.join(raw_dataset.cache_dir, "processed")
        log(f"\n   Cache directory: {cache_dir}")
        if os.path.isdir(cache_dir):
            files = os.listdir(cache_dir)
            log(f"   Saved files ({len(files)}):")
            for f in sorted(files):
                fpath = os.path.join(cache_dir, f)
                size_mb = os.path.getsize(fpath) / (1024 * 1024)
                log(f"     {f}  ({size_mb:.2f} MB)")

    accelerator.end_training()


if __name__ == "__main__":
    main()
