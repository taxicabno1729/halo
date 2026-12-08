#!/usr/bin/env python3
"""Generate offline-GRPO data for AML transaction triage.

Reads raw transaction records (JSONL: features + label) and writes one row per
prompt in the format Halo's offline GRPO expects:

    {"prompt": ..., "completions": [...], "rewards": [...]}

Usage:
    python scripts/data/aml_txn_grpo.py \
        --input path/to/raw_txns.jsonl \
        --output aml_txn_grpo_offline_grpo.jsonl \
        --completions-per-prompt 4
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def reward_for(action: str, label: str) -> float:
    """Dense shaping reward: correct triage = +1, wrong escalation = -0.5, missed SAR = -1."""
    if label == "sar" and action == "escalate":
        return 1.0
    if label == "legit" and action == "approve":
        return 1.0
    if label == "legit" and action == "escalate":
        return -0.5
    if label == "sar" and action == "approve":
        return -1.0
    return 0.0


def make_prompt(row: dict) -> str:
    feats = {k: row.get(k) for k in ("amount", "counterparty_risk", "hops", "chain", "age_days")}
    return (
        "You are an AML analyst. Given the transaction features below, decide the "
        "action: approve, escalate, or suppress.\n"
        f"Features: {json.dumps(feats, sort_keys=True)}\nAction:"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="raw JSONL of transactions with a 'label' field")
    ap.add_argument("--output", required=True, help="output JSONL for offline GRPO")
    ap.add_argument("--completions-per-prompt", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    actions = ["approve", "escalate", "suppress"]
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n_in = n_out = 0
    with out_path.open("w") as fout, open(args.input) as fin:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            n_in += 1
            row = json.loads(line)
            label = row.get("label", "legit")
            completions = rng.choices(actions, k=args.completions_per_prompt)
            rewards = [reward_for(a, label) for a in completions]
            # A GRPO group needs variance: skip degenerate all-equal reward rows.
            if len(set(rewards)) == 1:
                continue
            fout.write(json.dumps({
                "prompt": make_prompt(row),
                "completions": completions,
                "rewards": rewards,
            }) + "\n")
            n_out += 1
    print(f"read {n_in} rows, wrote {n_out} GRPO groups -> {out_path}")


if __name__ == "__main__":
    main()
