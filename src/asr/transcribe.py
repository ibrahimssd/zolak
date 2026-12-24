"""Transcribe the group's voice notes with Omnilingual ASR (chosen on the 15-note test, src/asr/compare.py).

Input : data/interim/parsed.jsonl (records with kind "audio" and a "media" filename) and the export's audio folder
Output: data/interim/asr/transcripts.jsonl  {id, media, ts, dur, text, seconds}
        <export>/transcripts/<audio name>.txt     one text file per voice note, next to the audio folder
        Raw text, NOT anonymized (names said aloud): it stays on this machine and goes through anonymize like
        every other message before anything is built from it. Resumable: notes already transcribed are skipped.
Usage (speech venv):
    CUDA_VISIBLE_DEVICES=$ZOLAK_GPU $ZOLAK_VENVS/asr/bin/python -m src.asr.transcribe
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

from src.asr.compare import MODELS, SR, chunks


def decode(path: Path):
    """Any audio file -> 16 kHz mono float32 (ffmpeg)."""
    import numpy as np
    raw = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(SR),
                          "-f", "f32le", "-"], check=True, capture_output=True).stdout
    return np.frombuffer(raw, dtype=np.float32).copy()


def load_model(name: str = MODELS["omniasr-llm-7b"]):
    """Omnilingual ASR on the first visible GPU: (processor, model)."""
    import torch
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    proc = AutoProcessor.from_pretrained(name)
    return proc, AutoModelForMultimodalLM.from_pretrained(name, torch_dtype=torch.bfloat16, device_map="cuda:0")


def transcribe(proc, model, audio, language: str = "apd_Arab") -> str:
    """16 kHz mono audio -> text, in pieces of at most 30 s cut at quiet points."""
    import torch

    parts = []
    for c in chunks(audio):
        if len(c) < SR // 4:    # under 0.25 s: nothing to say
            continue
        inputs = proc.apply_transcription_request(audio=c, language=language, sampling_rate=SR)
        inputs.to(model.device, dtype=model.dtype)
        with torch.no_grad():
            ids = model.generate(**inputs, max_new_tokens=400)
        parts.append(proc.decode(ids[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip())
    return " ".join(p for p in parts if p)


def export_txt(jsonl: Path, txt_dir: Path) -> int:
    """One .txt per voice note (same name as the audio file), for reading next to the audio."""
    txt_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    for r in map(json.loads, jsonl.open(encoding="utf-8")):
        (txt_dir / (Path(r["media"]).stem + ".txt")).write_text(
            f"{r['ts']}  ({r['dur']:.0f} s)\n\n{r['text']}\n", encoding="utf-8")
        n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parsed", default="data/interim/parsed.jsonl")
    ap.add_argument("--audio", default="data/raw/export_2026-12/audio")
    ap.add_argument("--out", default="data/interim/asr/transcripts.jsonl")
    ap.add_argument("--model", default=MODELS["omniasr-llm-7b"])
    ap.add_argument("--language", default="apd_Arab", help="Omnilingual language code (Sudanese Arabic)")
    ap.add_argument("--txt-dir", default="data/raw/export_2026-12/transcripts")
    args = ap.parse_args()

    notes = [r for r in map(json.loads, open(args.parsed, encoding="utf-8")) if r.get("kind") == "audio"]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["media"] for l in out.open(encoding="utf-8")} if out.exists() else set()
    todo = [r for r in notes if r["media"] not in done]
    print(f"{len(notes)} voice notes, {len(done)} done, {len(todo)} to transcribe", flush=True)
    if not todo:
        print(f"{export_txt(out, Path(args.txt_dir))} text files -> {args.txt_dir}")
        return
    proc, model = load_model(args.model)
    t_all, audio_s = time.time(), 0.0
    with out.open("a", encoding="utf-8") as f:
        for i, r in enumerate(todo, 1):
            t0 = time.time()
            audio = decode(Path(args.audio) / r["media"])
            text = transcribe(proc, model, audio, args.language)
            dur = len(audio) / SR
            audio_s += dur
            f.write(json.dumps({"id": r["id"], "media": r["media"], "ts": r["ts"], "dur": round(dur, 1),
                                "text": text, "seconds": round(time.time() - t0, 1)},
                               ensure_ascii=False) + "\n")
            f.flush()
            if i % 20 == 0 or i == len(todo):
                print(f"{i}/{len(todo)} notes, {audio_s / 60:.0f} min audio in {(time.time() - t_all) / 60:.0f} min",
                      flush=True)
    print(f"{export_txt(out, Path(args.txt_dir))} text files -> {args.txt_dir}")


if __name__ == "__main__":
    main()
