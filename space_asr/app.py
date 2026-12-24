"""Zolak speech-to-text: private ZeroGPU Space (Hugging Face PRO, quota-based, never billed per use).

API: /transcribe (audio: file) -> text. Called only by the public gateway (space/app.py, /transcribe) with the
owner's token, so GPU time counts against the owner's quota. Nothing is stored: the recording is deleted as soon as
it is decoded, the text goes back to the student's page to be checked and edited there.
Model: Omnilingual ASR 7B with the Sudanese Arabic code, as in src/asr/transcribe.py (chosen on the 15-note test).
"""
from __future__ import annotations

import os
import re
import subprocess

import gradio as gr
import numpy as np
import spaces
import torch
from transformers import AutoModelForMultimodalLM, AutoProcessor

MODEL = os.environ.get("ASR_MODEL", "hf-audio/omniasr-llm-7b-v2")
LANGUAGE, SR, MAX_S = "apd_Arab", 16000, 200
proc = AutoProcessor.from_pretrained(MODEL)
model = AutoModelForMultimodalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16)
model.to("cuda")   # on ZeroGPU the weights move to the GPU when one is attached to a call


def decode(path: str) -> np.ndarray:
    raw = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", path, "-ac", "1", "-ar", str(SR), "-f", "f32le",
                          "-"], check=True, capture_output=True).stdout
    return np.frombuffer(raw, dtype=np.float32).copy()


def chunks(audio: np.ndarray, max_s: float = 30.0, min_s: float = 20.0) -> list[np.ndarray]:
    """Split at the quietest 100 ms between min_s and max_s, so words are not cut in half (src/asr/compare.py)."""
    out, start, n = [], 0, len(audio)
    while n - start > max_s * SR:
        lo, hi, win = start + int(min_s * SR), start + int(max_s * SR), SR // 10
        energy = [float(np.mean(audio[i:i + win] ** 2)) for i in range(lo, hi - win, win // 2)]
        cut = lo + int(np.argmin(energy)) * (win // 2) + win // 2
        out.append(audio[start:cut])
        start = cut
    out.append(audio[start:])
    return out


_LOOP_RE = re.compile(r"(?<!\S)((?:\S+\s+){0,5}?\S+)(?:\s+\1){2,}(?!\S)")


def clean(text: str) -> str:
    """The recognizer can loop on a phrase: keep one copy (src/ingest/anonymize.clean_transcript)."""
    prev = None
    while prev != text:
        prev, text = text, _LOOP_RE.sub(r"\1", text)
    return " ".join(text.split())


@spaces.GPU(duration=60)   # 3 minutes of speech take ~10 s; a small reservation stretches the daily quota
def _recognize(audio: np.ndarray) -> str:
    parts = []
    for c in chunks(audio):
        if len(c) < SR // 4:
            continue
        inputs = proc.apply_transcription_request(audio=c, language=LANGUAGE, sampling_rate=SR)
        inputs.to(model.device, dtype=model.dtype)
        with torch.no_grad():
            ids = model.generate(**inputs, max_new_tokens=400)
        parts.append(proc.decode(ids[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip())
    return " ".join(p for p in parts if p)


def transcribe(path: str | None) -> str:
    if not path:
        return ""
    try:
        audio = decode(path)[: MAX_S * SR]
    finally:
        os.remove(path)   # the voice is not kept, not even in Gradio's cache
    return clean(_recognize(audio)) if len(audio) >= SR // 2 else ""


with gr.Blocks(title="Zolak speech", delete_cache=(600, 600)) as demo:
    gr.Markdown("Private speech-to-text worker for Zolak.")
    inp, out = gr.File(type="filepath"), gr.Textbox()
    inp.upload(transcribe, inp, out, api_name="transcribe")

demo.queue(default_concurrency_limit=2, max_size=40)
demo.launch()
