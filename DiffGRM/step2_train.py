# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""
STEP 2 — Model Training & Evaluation
======================================
This script picks up where step1_prepare_sids.py left off.

Prerequisites:
  - Run step1_prepare_sids.py first so that all Semantic ID artefacts
    (.sem_ids, .npy, .pkl) are present in the dataset cache directory.

What it does:
  1. Loads the pre-built Semantic ID mappings from disk  (no re-quantization)
  2. Tokenizes the train / val / test splits
  3. Initialises the DIFF_GRM encoder-decoder model
  4. Trains the model with diffusion-style masked-token prediction
  5. Evaluates on the test set using beam-search decoding
  6. Reports Recall@K and NDCG@K

Usage (same CLI flags as main.py):
  python step2_train.py \\
    --model=DIFF_GRM \\
    --category=Sports_and_Outdoors \\
    --train_batch_size=1024 \\
    --n_digit=4 \\
    --masking_strategy=guided \\
    --guided_select=least \\
    --guided_conf_metric=msp \\
    --encoder_n_layer=1 \\
    --decoder_n_layer=4 \\
    --n_head=4 \\
    --n_embd=256 \\
    --n_inner=1024 \\
    --train_sliding=true \\
    --min_hist_len=2 \\
    --eval_start_epoch=20 \\
    --lr=0.003 \\
    --label_smoothing=0.1 \\
    --sent_emb_model="sentence-transformers/sentence-t5-base" \\
    --sent_emb_dim=768 \\
    --sent_emb_pca=256 \\
    --sent_emb_batch_size=256 \\
    --normalize_after_pca=true \\
    --force_regenerate_opq=false \\
    --share_decoder_output_embedding=true

NOTE: Pass --force_regenerate_opq=false (the default here) so the tokenizer
loads the cached SIDs produced by Step 1 instead of re-running quantization.
"""

import argparse

from genrec.pipeline import Pipeline
from genrec.utils import parse_command_line_args


def parse_args():
    parser = argparse.ArgumentParser(
        description="Step 2: Train and evaluate the DIFF_GRM model."
    )
    parser.add_argument("--model", type=str, default="DIFF_GRM", help="Model name")
    parser.add_argument(
        "--dataset", type=str, default="AmazonReviews2014", help="Dataset name"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Optional path to a model checkpoint to resume from",
    )
    return parser.parse_known_args()


def main():
    args, unparsed_args = parse_args()
    command_line_configs = parse_command_line_args(unparsed_args)

    # Ensure Step 2 does NOT re-run quantization by default.
    # The user can explicitly override with --force_regenerate_opq=true if needed.
    command_line_configs.setdefault("force_regenerate_opq", False)

    print("=" * 60)
    print("STEP 2 — Model Training & Evaluation")
    print("=" * 60)
    print(f"Model      : {args.model}")
    print(f"Dataset    : {args.dataset}")
    print(f"Checkpoint : {args.checkpoint or 'None (train from scratch)'}")
    print(
        "NOTE: Semantic IDs will be loaded from cache (step1 artefacts)."
    )
    print(
        "      If SIDs are missing, run step1_prepare_sids.py first."
    )
    print("=" * 60)

    pipeline = Pipeline(
        model_name=args.model,
        dataset_name=args.dataset,
        checkpoint_path=args.checkpoint,
        config_dict=command_line_configs,
    )

    results = pipeline.run()

    print("\n" + "=" * 60)
    print("STEP 2 COMPLETE — Final Results")
    print("=" * 60)
    print(f"Best epoch     : {results['best_epoch']}")
    print(f"Best val score : {results['best_val_score']:.4f}")
    print("Test metrics:")
    for metric, value in results["test_results"].items():
        print(f"  {metric:20s}: {value:.4f}")


if __name__ == "__main__":
    main()
