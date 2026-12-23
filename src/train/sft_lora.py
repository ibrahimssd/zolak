"""Step 7b — LoRA fine-tune of the student (ALLaM-7B-Instruct by default, any chat model with --base) on the Zolak
SFT set, then merge.

Loss is computed on the assistant answer only (prompt-completion format). bf16, gradient checkpointing,
one GPU is enough for a 7B model with LoRA.

Usage (training venv):
    source scripts/env.sh
    CUDA_VISIBLE_DEVICES=$ZOLAK_GPU $ZOLAK_VENVS/train/bin/python -m src.train.sft_lora
    CUDA_VISIBLE_DEVICES=$ZOLAK_GPU $ZOLAK_VENVS/train/bin/python -m src.train.sft_lora --merge-only
    CUDA_VISIBLE_DEVICES=$ZOLAK_GPU $ZOLAK_VENVS/train/bin/python -m src.train.sft_lora --base QCRI/Fanar-1-9B-Instruct \
        --name fanar
Outputs: $ZOLAK_CHECKPOINTS/zolak-<name>-lora/ (adapter) and $ZOLAK_MODELS/zolak-<name>/ (merged, bf16), e.g. zolak-allam;
         with --run <tag>, zolak-<name>-lora-<tag>/ and zolak-<name>-<tag>/ (side-by-side experiments);
<name> is "allam" for the default base.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

BASE = "humain-ai/ALLaM-7B-Instruct-preview"
# Gemma-2 based models (Fanar, SILMA) train more reliably with eager attention (logit soft-capping)
EAGER_ARCH = ("Gemma2",)


def _attn(base: str) -> str:
    from transformers import AutoConfig
    arch = (AutoConfig.from_pretrained(base).architectures or [""])[0]
    return "eager" if arch.startswith(EAGER_ARCH) else "sdpa"


def _targets(base: str) -> list[str]:
    """LoRA on every projection, except down_proj in squared-ReLU MLPs (Jais 2): its inputs reach ~2e5 in bf16,
    and an adapter there overflows within ~40 steps (loss -> NaN)."""
    from transformers import AutoConfig
    mods = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    return mods[:-1] if getattr(AutoConfig.from_pretrained(base), "hidden_act", "") == "relu2" else mods


def load_rows(path: Path, no_thinking: bool = False) -> list[dict]:
    rows = []
    for line in path.open(encoding="utf-8"):
        r = json.loads(line)
        row = {"prompt": r["prompt"], "completion": r["completion"]}
        if no_thinking:   # Qwen3.5: answer directly, no <think> block (empty one in the template)
            row["chat_template_kwargs"] = {"enable_thinking": False}
        rows.append(row)
    return rows


def _warmup(cfg_cls, ratio: float) -> dict:
    """transformers 5 folded warmup_ratio into warmup_steps (a float < 1 is a ratio)."""
    import inspect
    return {"warmup_ratio": ratio} if "warmup_ratio" in inspect.signature(cfg_cls).parameters else {"warmup_steps": ratio}


def _suffix(args) -> str:
    return f"-{args.run}" if args.run else ""


def train(args) -> Path:
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    tok = AutoTokenizer.from_pretrained(args.base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=torch.bfloat16,
                                                 attn_implementation=_attn(args.base))

    proc = Path(args.proc)
    train_ds = Dataset.from_list(load_rows(proc / "sft_train.jsonl", args.no_thinking))
    val_ds = Dataset.from_list(load_rows(proc / "sft_val.jsonl", args.no_thinking))

    out = Path(os.environ["ZOLAK_CHECKPOINTS"]) / f"zolak-{args.name}-lora{_suffix(args)}"
    cfg = SFTConfig(
        output_dir=str(out),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch,
        per_device_eval_batch_size=args.batch,
        gradient_accumulation_steps=args.accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        **_warmup(SFTConfig, 0.03),
        weight_decay=0.0,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        max_length=args.max_len,
        completion_only_loss=True,       # learn the answer, not the prompt
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        report_to="none",
        seed=0,
        max_steps=args.max_steps,
    )
    lora = LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                      target_modules=_targets(args.base))
    trainer = SFTTrainer(model=model, args=cfg, train_dataset=train_ds, eval_dataset=val_ds,
                         processing_class=tok, peft_config=lora)
    trainer.model.print_trainable_parameters()
    trainer.train()
    final = out / "final"
    trainer.save_model(str(final))
    tok.save_pretrained(str(final))
    metrics = trainer.evaluate()
    (out / "eval_metrics.json").write_text(json.dumps(metrics, indent=1))
    print("eval:", metrics)
    return final


END_OF_TURN = ("<end_of_turn>", "<|im_end|>", "<|eot_id|>", "<|end|>", "<|endoftext|>")


def fix_stop_tokens(model_dir: Path) -> list[int]:
    """Make generation stop where the chat template ends an assistant turn. Some bases (Fanar) ship no
    generation_config.json, so the merged model would only stop on <eos> and run on after the answer."""
    from transformers import AutoTokenizer, GenerationConfig
    tok = AutoTokenizer.from_pretrained(str(model_dir))
    try:
        gen = GenerationConfig.from_pretrained(str(model_dir))
    except OSError:
        gen = GenerationConfig()
    rendered = tok.apply_chat_template([{"role": "user", "content": "U"}, {"role": "assistant", "content": "A"}],
                                       tokenize=False)
    after = rendered.split("A", 1)[-1] if "A" in rendered else ""
    ids = gen.eos_token_id if isinstance(gen.eos_token_id, list) else [gen.eos_token_id] if gen.eos_token_id is not None else []
    ids = [i for i in ids if i is not None]
    for t in [*END_OF_TURN, tok.eos_token]:
        if t and t in after or t == tok.eos_token:
            i = tok.convert_tokens_to_ids(t)
            if isinstance(i, int) and i != tok.unk_token_id and i not in ids:
                ids.append(i)
    gen.eos_token_id = ids
    gen.save_pretrained(str(model_dir))
    return ids


def merge(adapter: Path, args) -> Path:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base = AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=torch.bfloat16)
    merged = PeftModel.from_pretrained(base, str(adapter)).merge_and_unload()
    out = Path(os.environ["ZOLAK_MODELS"]) / f"zolak-{args.name}{_suffix(args)}"
    merged.save_pretrained(str(out), safe_serialization=True)
    AutoTokenizer.from_pretrained(args.base).save_pretrained(str(out))
    print("stop tokens:", fix_stop_tokens(out))
    print("merged model ->", out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--proc", default="data/processed")
    ap.add_argument("--run", default="", help="optional tag for side-by-side experiments (folders zolak-<name>-<run>)")
    ap.add_argument("--base", default=BASE, help="Hugging Face id of the chat model to fine-tune")
    ap.add_argument("--name", default="", help='short model name in the output folders (default "allam")')
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--merge-only", action="store_true")
    ap.add_argument("--max-steps", type=int, default=-1, help="smoke test: stop after N optimizer steps")
    ap.add_argument("--no-thinking", action="store_true", help="models with a thinking mode (Qwen3.5): switch it off")
    args = ap.parse_args()
    args.name = args.name or ("allam" if args.base == BASE else args.base.split("/")[-1].lower())

    adapter = Path(os.environ["ZOLAK_CHECKPOINTS"]) / f"zolak-{args.name}-lora{_suffix(args)}" / "final"
    if not args.merge_only:
        adapter = train(args)
    merge(adapter, args)


if __name__ == "__main__":
    main()
