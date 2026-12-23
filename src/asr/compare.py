"""Transcribe a small set of voice notes with several speech models, to choose one for the group's voice notes.

Input : <dir>/manifest.json ([{note, file, ...}]) and <dir>/audio/*.wav (16 kHz mono)
Output: <dir>/transcripts.jsonl  {note, model, text, seconds}   (raw, NOT anonymized: stays on this machine)
Usage (speech venv):
    CUDA_VISIBLE_DEVICES=$ZOLAK_GPU $ZOLAK_VENVS/asr/bin/python -m src.asr.compare --dir data/interim/asr_test
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

MODELS = {
    "whisper-large-v3": "openai/whisper-large-v3",
    "whisper-sudanese-large-v2": "AymanMansour/Whisper-Sudanese-Dialect-large-v2",
    "omniasr-llm-7b": "hf-audio/omniasr-llm-7b-v2",
}
SR = 16000


def load(path: Path):
    import soundfile as sf
    audio, sr = sf.read(str(path), dtype="float32")
    assert sr == SR, f"{path}: {sr} Hz"
    return audio


def chunks(audio, max_s: float = 30.0, min_s: float = 20.0) -> list:
    """Split at the quietest 100 ms between min_s and max_s, so words are not cut in half."""
    import numpy as np
    out, start, n = [], 0, len(audio)
    while n - start > max_s * SR:
        lo, hi = start + int(min_s * SR), start + int(max_s * SR)
        win = SR // 10
        energy = [float(np.mean(audio[i:i + win] ** 2)) for i in range(lo, hi - win, win // 2)]
        cut = lo + int(np.argmin(energy)) * (win // 2) + win // 2
        out.append(audio[start:cut])
        start = cut
    out.append(audio[start:])
    return out


def whisper(model_id: str, files: list[Path]) -> list[tuple[str, float]]:
    import torch
    from transformers import pipeline
    asr = pipeline("automatic-speech-recognition", model=model_id, torch_dtype=torch.float16, device="cuda:0")
    if not model_id.startswith("openai/"):
        # fine-tunes from 2022 ship an old generation config that rejects `language`: use their base model's
        from transformers import GenerationConfig
        base = "openai/whisper-large-v2" if "large-v2" in model_id else "openai/whisper-small"
        asr.model.generation_config = GenerationConfig.from_pretrained(base)
    res = []
    for f in files:
        t0 = time.time()
        parts = [asr(c, generate_kwargs={"language": "arabic", "task": "transcribe"})["text"].strip()
                 for c in chunks(load(f))]
        res.append((" ".join(parts), time.time() - t0))
    return res


def omniasr(model_id: str, files: list[Path], language: str) -> list[tuple[str, float]]:
    import torch
    from transformers import AutoModelForMultimodalLM, AutoProcessor
    proc = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForMultimodalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="cuda:0")
    res = []
    for f in files:
        t0, parts = time.time(), []
        for c in chunks(load(f)):
            inputs = proc.apply_transcription_request(audio=c, language=language, sampling_rate=SR)
            inputs.to(model.device, dtype=model.dtype)
            ids = model.generate(**inputs, max_new_tokens=400)
            parts.append(proc.decode(ids[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip())
        res.append((" ".join(parts), time.time() - t0))
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default="data/interim/asr_test")
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--omni-language", default="apd_Arab", help="Omnilingual language code (Sudanese Arabic)")
    args = ap.parse_args()
    d = Path(args.dir)
    man = json.load(open(d / "manifest.json", encoding="utf-8"))
    files = [d / "audio" / m["file"] for m in man]
    out = d / "transcripts.jsonl"
    done = {(r["note"], r["model"]) for r in map(json.loads, out.open(encoding="utf-8"))} if out.exists() else set()
    for name in args.models:
        if all((m["note"], name) in done for m in man):
            print(f"{name}: already done"); continue
        t0 = time.time()
        res = omniasr(MODELS[name], files, args.omni_language) if name.startswith("omni") else whisper(MODELS[name], files)
        with out.open("a", encoding="utf-8") as f:
            for m, (text, sec) in zip(man, res):
                f.write(json.dumps({"note": m["note"], "model": name, "text": text, "seconds": round(sec, 1)},
                                   ensure_ascii=False) + "\n")
        print(f"{name}: {len(res)} notes in {time.time() - t0:.0f}s")
        import gc, torch
        gc.collect(); torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
