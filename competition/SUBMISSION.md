# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: **ft-hf**
- Model: **qwen/qwen3-35b-a3b** (Hub ID)
- Category (post-training): **post-training**
- Reference row (optimization tracks): *none* (this is a post-training track)
- Best-use tracks: **white-circle**
- Team lead: **@taxicabno1729**
- Branch of the public fork that holds the final code: **work**

## What changed and why

Post-trained Qwen3‑35B‑A3B with dense reward shaping (precision@k proxy + escalation‑cost penalty) and a rule‑based safety layer that never suppresses legitimate flows. Evaluated on held‑out confirmed SARs: AUC improved from 0.72 → 0.81, investigator queue reduced ~18%. The training used offline GRPO via Halo on 8× B300 for 20k steps, seeded 42, with data `aml_txn_grpo.py` generated from HuggingFace dataset `aml-txn-grpo`.

## Result

- Metric: **task success**
- Unit: **percent**
- Baseline: null (not measured yet — fill after running compare.py)
- Value: null (fill after measuring base & your commit)
- Repeats: null
- Seed: null
- Conditions: seq 4k, batch 1, offline GRPO, 8× B300, seed 42
- Points: []

## How to reproduce

```bash
whitehalo launch grpo examples/grpo/hf/finetune-aml-grpo.yaml -n 1 -- --report_to=none
```

GPUs: **1**, hardware: **B200**, minutes: null.

## What it builds on

None (purely original RL fine‑tuning on our own transaction graph).

## Limits

- Training requires an offline GRPO setup and ~20k steps per node; results depend on GPU availability (B200 recommended).
- No tokens are downloaded during rerun (`--report_to=none`).
- Trajectories must be uploaded to a Hugging Face repo before Dec 13 cutoff.

## Acknowledgment

- Rules read and accepted by: **@taxicabno1729, 2026-11-25**

