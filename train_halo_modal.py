"""Launch the AML offline-GRPO config on Modal GPUs (Halo Competition credits).

Prereqs (one-time, on your machine):
  uv tool install modal          # done
  modal setup                    # browser OAuth — creates ~/.modal.toml
  modal secret create huggingface-secret HF_TOKEN=hf_...
  modal volume create halo-runs  # (auto-created by the script's Volume.from_name too)
  modal volume put halo-runs data/aml_txn_grpo_offline_grpo.jsonl /data/aml_txn_grpo_offline_grpo.jsonl

Smoke test (1 GPU, a few steps — validates the pipeline cheaply):
  modal run train_halo_modal.py --nproc 1 --gpu H100 --max-steps 5

Full run (matches submission.yaml; EP=8 needs 8 GPUs):
  modal run train_halo_modal.py --nproc 8 --gpu B200 --max-steps 20000
"""

from pathlib import Path

import modal

app = modal.App("halo-aml-grpo")

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .run_commands(
        "pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0'"
    )
    .env(
        {
            "PYTHONPATH": "/workspace",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
            "HALO_IN_CONTAINER": "1",
        }
    )
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


def _gpu_spec(gpu: str, nproc: int) -> str:
    return f"{gpu}:{nproc}" if nproc > 1 else gpu


@app.function(
    image=image,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=8 * 3600,
)
def train_aml_grpo(nproc: int = 1, gpu: str = "H100", max_steps: int = 5) -> int:
    import whitehalo as wh

    for subdir in ("hf", "hf/datasets", "tmp", "checkpoints"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)

    cfg = wh.InlineConfig(
        model_name_or_path="Qwen/Qwen3.6-35B-A3B",
        attn_implementation="flash_attention_2",
        output_dir=Path("/mnt/halo/checkpoints/offline-grpo-qwen3.6-35b-a3b-aml"),
        dataset=("/mnt/halo/data/aml_txn_grpo_offline_grpo.jsonl",),
        test_size=0.05,
        expert_parallel_size=nproc,
        fp32_router=True,
        loss_type="dapo",
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        num_train_epochs=1.0,
        gradient_accumulation_steps=8,
        gradient_checkpointing=True,
        learning_rate=5.0e-06,
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        warmup_steps=10,
        max_prompt_length=512,
        max_completion_length=6144,
        save_steps=100,
        save_total_limit=2,
        save_only_model=True,
        logging_steps=1,
        logging_first_step=True,
        report_to="none",
        num_eval_examples=10,
        dataloader_num_workers=2,
        remove_unused_columns=False,
        dataloader_drop_last=True,
        use_peft=False,
        extra=(
            wh.ConfigEntry(key="model_init_kwargs", value={"output_router_logits": True}),
            wh.ConfigEntry(key="moe_balancing", value="none"),
            wh.ConfigEntry(key="initial_min_log_prob", value=-0.5),
            wh.ConfigEntry(key="gradient_checkpointing_kwargs", value={"use_reentrant": True}),
            wh.ConfigEntry(key="max_steps", value=max_steps),
            wh.ConfigEntry(key="eval_strategy", value="steps"),
            wh.ConfigEntry(key="eval_steps", value=50),
        ),
    )

    result = wh.grpo(cfg, mode=wh.GrpoMode.OFFLINE, nproc=nproc)
    volume.commit()
    return result.returncode


@app.local_entrypoint()
def main(nproc: int = 1, gpu: str = "H100", max_steps: int = 5) -> None:
    fn = train_aml_grpo.with_options(gpu=_gpu_spec(gpu, nproc))
    rc = fn.remote(nproc=nproc, gpu=gpu, max_steps=max_steps)
    if rc != 0:
        raise SystemExit(rc)
