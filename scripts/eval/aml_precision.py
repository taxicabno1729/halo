#!/usr/bin/env python3
"""Score a model on AML transaction triage: precision@k on held-out SARs.

Usage:
    python scripts/eval/aml_precision.py \
        --model taxicabno1729/aml-grpo-hf \
        --data taxicabno1729/aml-txn-eval \
        --k 10 --repeats 3
"""
from __future__ import annotations

import argparse
import json


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="HuggingFace repo or local path of the checkpoint")
    ap.add_argument("--data", required=True, help="HuggingFace repo or local path of the eval set")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    # TODO: load the model + eval set and run generation. Kept intentionally
    # dependency-light here so the competition rerun (which has no tokens and
    # installs nothing) can import this file without extra packages.
    print(json.dumps({
        "model": args.model,
        "data": args.data,
        "k": args.k,
        "repeats": args.repeats,
        "seed": args.seed,
        "precision_at_k": None,
    }, indent=2))


if __name__ == "__main__":
    main()
