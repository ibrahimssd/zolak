"""Deploy to Hugging Face (run on this server after `hf auth login` with a WRITE token).

Creates (if missing) and uploads:
  <user>/zolak-models     PRIVATE model repo   <- GGUF model file, merged model folders, fine-tuned embedder
  <user>/zolak-data       PRIVATE dataset      <- index/ (kb.faiss, kb.jsonl, config.json)
  <user>/zolak-feedback   PRIVATE dataset      <- written by the Space (👍/👎)
  <user>/zolak            PUBLIC Gradio Space  <- space/ (code only), with secret HF_TOKEN + variables

Usage:
  source scripts/env.sh
  python3 scripts/deploy_hf.py --step model   # upload GGUF (4-5 GB, once per model version)
  python3 scripts/deploy_hf.py --step weights --model-subdir zolak-allam-v4   # merged safetensors folder
  python3 scripts/deploy_hf.py --step embed   # fine-tuned embedder folder (config.json embed_repo points here)
  python3 scripts/deploy_hf.py --step data    # upload index/ (after every KB rebuild; leak-tested first)
  python3 scripts/deploy_hf.py --step space   # create/update the Space code + settings
  python3 scripts/deploy_hf.py --step all
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from huggingface_hub import HfApi, get_token

ROOT = Path(__file__).resolve().parents[1]
STORAGE = Path(os.environ.get("ZOLAK_STORAGE", f"/temp-data/{os.environ.get('USER', 'user')}/zolak"))
# Explicit schema for the feedback dataset: files written by older app versions lack some columns, and without it
# the Hub's dataset viewer fails ("column names don't match"). Missing columns load as null.
FEEDBACK_CARD = """---
configs:
- config_name: default
  data_files:
  - split: train
    path: data/*.jsonl
- config_name: experiences
  data_files:
  - split: train
    path: experiences/*.jsonl
- config_name: transcripts
  data_files:
  - split: train
    path: transcripts/*.jsonl
dataset_info:
- config_name: default
  features:
  - name: ts
    dtype: string
  - name: rating
    dtype: string
  - name: question
    dtype: string
  - name: answer
    dtype: string
  - name: entries
    sequence: string
  - name: model
    dtype: string
  - name: correction
    dtype: string
- config_name: experiences
  features:
  - name: ts
    dtype: string
  - name: id
    dtype: string
  - name: topic
    dtype: string
  - name: when
    dtype: string
  - name: text
    dtype: string
  - name: audio
    dtype: string
- config_name: transcripts
  features:
  - name: audio
    dtype: string
  - name: seconds
    dtype: float64
  - name: transcribed
    dtype: string
  - name: transcript
    dtype: string
---

# Zolak feedback (private)

From the Zolak chat page. Raw user content: transcribe and anonymize before any use.

- `data/`: ratings. `rating` is up/down; after a thumbs-down the page asks «أها الصح شنو؟» and the student's answer
  is stored in `correction`. A spoken answer ends with a line «🎤 voice/<file>». `entries` are the ids of the two
  knowledge-base entries the answer was written from, `model` the model that wrote it.
- `experiences/`: «شارك تجربتك», an experience or a correction shared without asking a question. `topic` is the
  student's choice (visa, blocked_account, residence, university, work, housing, passport, insurance, other) or
  empty, `when` the year or month it happened (`2025`, `2025-03`, `older`) or empty, `audio` the recording or empty.
- `voice/`: the recordings (webm or ogg with opus, or m4a from Safari), up to 3 minutes each, until they are
  transcribed: `src/ingest/contrib.py` then deletes each one together with its stored file. A voice identifies its
  speaker: it never leaves this private dataset.
- `transcripts/`: the anonymized transcripts of the deleted recordings (`audio` is the recording's old name).
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step", choices=["model", "weights", "embed", "data", "space", "gpu", "asr", "all"], required=True)
    ap.add_argument("--model-file", default=str(STORAGE / "models/gguf/zolak-allam-v2-Q4_K_M.gguf"))
    ap.add_argument("--index-dir", default=str(ROOT / "data/index"))
    ap.add_argument("--embed-dir", default=str(STORAGE / "models/zolak-embed-v1"),
                    help="fine-tuned embedder folder; uploaded as <model repo>/<folder name>/")
    ap.add_argument("--space-name", default="zolak")
    ap.add_argument("--wheel-url", default="", help="public URL of the llama-cpp-python wheel (GitHub release)")
    ap.add_argument("--backend", choices=["remote", "zerogpu", "llamacpp"], default="remote",
                    help="remote = public CPU gateway + private ZeroGPU worker on the owner's PRO quota (default); "
                         "zerogpu = one ZeroGPU Space (visitors' own anonymous quota); llamacpp = 4-bit GGUF on CPU")
    ap.add_argument("--model-subdir", default="zolak-allam-v2", help="safetensors folder in the model repo (zerogpu)")
    args = ap.parse_args()

    token = get_token()
    if not token:
        sys.exit("Not logged in: run `hf auth login` with a WRITE token first.")
    api = HfApi(token=token)
    user = api.whoami()["name"]
    model_repo, data_repo, fb_repo = f"{user}/zolak-models", f"{user}/zolak-data", f"{user}/zolak-feedback"
    space_repo = f"{user}/{args.space_name}"
    steps = {"model", "data", "gpu", "asr", "space"} if args.step == "all" else {args.step}
    gpu_repo = f"{user}/{args.space_name}-gpu"
    asr_repo = f"{user}/{args.space_name}-asr"

    if "model" in steps:
        api.create_repo(model_repo, repo_type="model", private=True, exist_ok=True)
        mf = Path(args.model_file)
        print(f"uploading {mf.name} ({mf.stat().st_size / 1e9:.1f} GB) -> {model_repo} (private)")
        api.upload_file(path_or_fileobj=str(mf), path_in_repo=mf.name, repo_id=model_repo, repo_type="model")

    for step, folder in (("weights", STORAGE / "models" / args.model_subdir), ("embed", Path(args.embed_dir))):
        if step in steps:
            if not (folder / "config.json").exists():
                sys.exit(f"{folder} is not a model folder")
            api.create_repo(model_repo, repo_type="model", private=True, exist_ok=True)
            print(f"uploading {folder} -> {model_repo}/{folder.name}/ (private)")
            api.upload_folder(folder_path=str(folder), path_in_repo=folder.name, repo_id=model_repo,
                              repo_type="model", ignore_patterns=["_run/*", "checkpoint-*/*"])

    if "data" in steps:
        # privacy gate: never upload a KB that fails the leak test
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/test_pii_leak.py"], cwd=ROOT,
                           env={**os.environ, "LEAK_INDEX_DIR": str(Path(args.index_dir).resolve())})
        if r.returncode != 0:
            sys.exit("leak test failed — not uploading the KB")
        api.create_repo(data_repo, repo_type="dataset", private=True, exist_ok=True)
        print(f"uploading {args.index_dir} -> {data_repo}/index (private)")
        api.upload_folder(folder_path=args.index_dir, path_in_repo="index", repo_id=data_repo, repo_type="dataset",
                          allow_patterns=["kb.faiss", "kb_q.faiss", "kb.jsonl", "config.json"])

    if "gpu" in steps:
        # PRIVATE ZeroGPU worker: only the owner's token can call it, so GPU time uses the owner's PRO quota.
        api.create_repo(gpu_repo, repo_type="space", space_sdk="gradio", private=True, exist_ok=True)
        api.add_space_secret(gpu_repo, "HF_TOKEN", token)
        for k, v in {"MODEL_REPO": model_repo, "MODEL_SUBDIR": args.model_subdir}.items():
            api.add_space_variable(gpu_repo, k, v)
        api.upload_folder(folder_path=str(ROOT / "space_gpu"), repo_id=gpu_repo, repo_type="space",
                          ignore_patterns=["__pycache__/*"])
        api.request_space_hardware(gpu_repo, "zero-a10g")   # included in PRO (quota-based, never billed per use)
        print(f"GPU worker: https://huggingface.co/spaces/{gpu_repo} (private, zero-a10g)")

    if "asr" in steps:
        # PRIVATE ZeroGPU speech-to-text: only the gateway (owner's token) calls it; nothing is stored there.
        api.create_repo(asr_repo, repo_type="space", space_sdk="gradio", private=True, exist_ok=True)
        api.upload_folder(folder_path=str(ROOT / "space_asr"), repo_id=asr_repo, repo_type="space",
                          ignore_patterns=["__pycache__/*"])
        api.request_space_hardware(asr_repo, "zero-a10g")   # included in PRO (quota-based, never billed per use)
        print(f"speech worker: https://huggingface.co/spaces/{asr_repo} (private, zero-a10g)")

    if "space" in steps:
        if args.backend == "zerogpu":
            req = (ROOT / "space/requirements-zerogpu.txt").read_text()
        elif args.backend == "remote":
            req = (ROOT / "space/requirements-remote.txt").read_text()
        else:
            req = (ROOT / "space/requirements.txt").read_text()
            if "__WHEEL_URL__" in req:
                if not args.wheel_url:
                    sys.exit("space/requirements.txt still has __WHEEL_URL__: pass --wheel-url (GitHub release asset)")
                req = req.replace("__WHEEL_URL__", args.wheel_url)
        api.create_repo(fb_repo, repo_type="dataset", private=True, exist_ok=True)
        api.upload_file(path_or_fileobj=FEEDBACK_CARD.encode(), path_in_repo="README.md", repo_id=fb_repo,
                        repo_type="dataset", commit_message="Dataset card with the feedback schema")
        api.create_repo(space_repo, repo_type="space", space_sdk="gradio", private=False, exist_ok=True)
        api.add_space_secret(space_repo, "HF_TOKEN", token)
        for k, v in {"BACKEND": args.backend, "MODEL_REPO": model_repo, "MODEL_FILE": Path(args.model_file).name,
                     "MODEL_SUBDIR": args.model_subdir, "DATA_REPO": data_repo, "FEEDBACK_REPO": fb_repo,
                     "GPU_SPACE": gpu_repo, "ASR_SPACE": asr_repo,
                     "N_THREADS": "2"}.items():  # cpu-basic = 2 vCPU quota; more threads stall llama.cpp
            api.add_space_variable(space_repo, k, v)
        api.upload_folder(folder_path=str(ROOT / "space"), repo_id=space_repo, repo_type="space",
                          ignore_patterns=["wheels/*", "__pycache__/*", "feedback/*", "requirements*.txt"])
        api.upload_file(path_or_fileobj=req.encode(), path_in_repo="requirements.txt", repo_id=space_repo,
                        repo_type="space")
        # Only hardware included in the flat PRO plan: ZeroGPU (quota-based) or the free cpu-basic. Never paid tiers.
        hw = "zero-a10g" if args.backend == "zerogpu" else "cpu-basic"   # remote gateway runs on free cpu-basic
        api.request_space_hardware(space_repo, hw)
        print("hardware:", hw)
        print(f"Space: https://huggingface.co/spaces/{space_repo}  (API: {space_repo})")


if __name__ == "__main__":
    main()
