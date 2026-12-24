"""Word and character error rates of the live speech-to-text pipeline on Sudanese Arabic test sets.

Test sets (put under data/raw/asr_eval/, never in git):
  ookeval  OOOK-Eval-Final (AymanMansour/OOOK-Eval-Final @ e256ab53): 797 clips of Sudanese TV, 1.8 h. No licence is
           stated, so it is used for evaluation only and its text stays on this machine.
  sdn      The speaker-disjoint test split (369 clips) of the Sudanese dialect speech corpus (Mansour, Zenodo
           10.5281/zenodo.6869079, CC BY 4.0), from github.com/Saifuddin2Ahmed/sudanese-asr-eval; audio and text from
           the HF mirror AymanMansour/SDN-Dialect-Dataset (its text matches the published references on all 369).
  omni     Omnilingual ASR Corpus, Sudanese Arabic (apd_Arab) test split: 125 spontaneous answers by 2 speakers who
           are not in the corpus's training split. The recognizer was trained on that training split.
  sdn_dev, omni_dev  The matching dev splits (302 and the corpus's dev answers): post-correction rules are chosen
           there, never on the test sets.
  zolak    Our own: students' questions as they would speak them to Zolak, with the German terms in. One folder per
           speaker, <dir>/zolak/<speaker>/NN.<ext> for prompt NN of <dir>/zolak/prompts.tsv (NN<TAB>text), and
           optionally <speaker>/free.tsv (file<TAB>exact words) for questions in the speaker's own words. Any format
           ffmpeg reads (phone voice memos: m4a, ogg, opus, mp3, wav). Recordings stay on this machine.

Both texts are compared after the "norm" view of Ahmed (2026, arXiv:2611.35185), so the numbers can be put next to
the Whisper results published there: NFKC, no diacritics or tatweel, one alef, ى->ي, ؤ->و, ئ->ي, ة->ه, digits to
ASCII, punctuation to spaces, a stand-alone و joined to the next word. Corpus tags (<noise>, <hesitation>) and cut-off
words ending in "-" are removed first. WER and CER are corpus-level, with 95% bootstrap intervals over utterances.

The pipeline is the live one: src/asr/transcribe.transcribe (pieces of at most 30 s) and the loop cleanup
src/ingest/anonymize.clean_transcript, with the language code the speech Space uses. Every system is also scored
as "<system>+fix": after the gateway's correction (space/asr_fix.fix_transcript: Sudanese spellings, German terms
spelled as the knowledge base spells them).

Usage (speech venv, one free GPU):
    CUDA_VISIBLE_DEVICES=<gpu> $ZOLAK_VENVS/asr/bin/python -m src.asr.evaluate --sets ookeval sdn omni
    $ZOLAK_VENVS/asr/bin/python -m src.asr.evaluate --score-only        # tables from the saved transcripts
Output: data/interim/asr_eval/hyps/<set>__<system>.jsonl (resumable) and data/interim/asr_eval/results.json
"""
from __future__ import annotations

import argparse
import csv
import glob
import io
import json
import re
import time
import unicodedata
from pathlib import Path

SR = 16000
DATA = Path("data/raw/asr_eval")
OUT = Path("data/interim/asr_eval")
OOOK_FILE = "ookeval/data/train-00000-of-00001.parquet"
SDN_SPLIT = "sudanese-asr-eval/splits/sdn_split_v1.tsv"
SDN_PARQUETS = "sdn_hf/data/*.parquet"
OMNI_FILE = "omni/data/apd_Arab/{split}-00000-of-00001.parquet"
SYSTEMS = {"omni-apd": "apd_Arab", "omni-arb": "arb_Arab"}   # the live Space uses apd_Arab (Sudanese Arabic)
# Whisper results on the same sets and view, from results/paper_numbers_v2.json of the paper above
PUBLISHED = {"zs_large_v3": "Whisper large-v3", "zs_turbo": "Whisper large-v3-turbo",
             "lora_turbo": "Whisper turbo + LoRA on SDN (3 h)", "mansour2022_small": "Whisper small, Sudanese (2022)"}

# ---------------------------------------------------------------- text
_DIACRITICS = re.compile("[\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")
_TRANS = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ؤ": "و", "ئ": "ي", "ة": "ه",
                        **{chr(0x0660 + i): str(i) for i in range(10)}, **{chr(0x06F0 + i): str(i) for i in range(10)}})
_WAW = re.compile(r"(?:(?<=\s)|^)و\s+(?=\S)")
_TAG = re.compile(r"<[^>]*>|\[[^\]]*\]")
_CUT = re.compile(r"(?<!\S)\S+-(?!\S)")


def norm(s: str) -> str:
    s = _CUT.sub(" ", _TAG.sub(" ", s or ""))
    s = _DIACRITICS.sub("", unicodedata.normalize("NFKC", s)).translate(_TRANS)
    s = "".join(" " if unicodedata.category(c)[0] in "PS" else c for c in s).lower()
    return " ".join(_WAW.sub("و", " ".join(s.split())).split())


# ---------------------------------------------------------------- audio
def to16k(wav, sr: int):
    """Mono 16 kHz float32. Two channels in anti-phase (230 SDN clips) are reduced with (L-R)/2, not the mean."""
    import numpy as np
    if wav.ndim == 2:
        L, R = wav[:, 0].astype(np.float64), wav[:, 1].astype(np.float64) if wav.shape[1] > 1 else wav[:, 0]
        anti = (wav.shape[1] == 2 and L.std() > 0 and R.std() > 0 and np.corrcoef(L, R)[0, 1] < -0.5
                and np.mean((L + R) ** 2) < np.mean((L - R) ** 2))
        wav = ((L - R) / 2 if anti else wav.mean(axis=1)).astype(np.float32)
    if sr != SR:
        import librosa
        wav = librosa.resample(wav.astype(np.float32), orig_sr=sr, target_sr=SR, res_type="soxr_hq")
    return wav.astype(np.float32)


def from_bytes(b: bytes):
    import soundfile as sf
    wav, sr = sf.read(io.BytesIO(b), dtype="float32")
    return to16k(wav, sr)


# ---------------------------------------------------------------- test sets: [(id, reference, audio loader)]
def load_set(name: str, root: Path) -> list[tuple[str, str, object]]:
    import pyarrow.parquet as pq
    if name == "ookeval":
        rows = pq.read_table(root / OOOK_FILE, columns=["id", "title", "text", "audio"]).to_pylist()
        return [(f"{r['id']}{r['title']}", (r["text"] or "").strip(), (lambda b=r["audio"]["bytes"]: from_bytes(b)))
                for r in rows]
    if name in ("sdn", "sdn_dev"):
        lines = [l for l in open(root / SDN_SPLIT, encoding="utf-8") if not l.startswith("#")]
        split = "dev" if name == "sdn_dev" else "test"
        ids = [r["id"] for r in csv.DictReader(lines, delimiter="\t") if r["split"] == split]
        want, got = set(ids), {}
        for f in sorted(glob.glob(str(root / SDN_PARQUETS))):
            for r in pq.read_table(f, columns=["filename", "text", "audio"]).to_pylist():
                if r["filename"] in want:
                    got[r["filename"]] = r
        missing = want - set(got)
        assert not missing, f"{len(missing)} SDN test clips missing from the mirror"
        return [(i, got[i]["text"].strip(), (lambda b=got[i]["audio"]["bytes"]: from_bytes(b))) for i in ids]
    if name in ("omni", "omni_dev"):
        rows = pq.read_table(root / OMNI_FILE.format(split="dev" if name == "omni_dev" else "test"), columns=["speaker_id", "prompt_id", "segment_id", "raw_text",
                                                         "audio"]).to_pylist()
        return [(f"{r['speaker_id']}_{r['prompt_id']}_{r['segment_id']}", r["raw_text"].strip(),
                 (lambda b=r["audio"]["bytes"]: from_bytes(b))) for r in rows]
    if name == "zolak":
        from src.asr.transcribe import decode

        def tsv(path):
            return [l.rstrip("\n").split("\t", 1) for l in open(path, encoding="utf-8")
                    if "\t" in l and not l.startswith("#")] if path.exists() else []
        d = root / "zolak"
        prompts = dict(tsv(d / "prompts.tsv"))
        out = []
        for spk in sorted(x for x in d.iterdir() if x.is_dir()):
            for f in sorted(spk.iterdir()):
                if f.stem in prompts and f.suffix.lower() not in (".tsv", ".txt"):
                    out.append((f"{spk.name}/{f.name}", prompts[f.stem].strip(), (lambda p=f: decode(p))))
            out += [(f"{spk.name}/{f}", t.strip(), (lambda p=spk / f: decode(p))) for f, t in tsv(spk / "free.tsv")]
        return out
    raise ValueError(name)


# ---------------------------------------------------------------- scoring
def score(refs: list[str], hyps: list[str], B: int = 1000, seed: int = 0) -> dict:
    import jiwer
    import numpy as np
    pairs = [(norm(r), norm(h)) for r, h in zip(refs, hyps)]
    pairs = [(r, h) for r, h in pairs if r]
    we, wl, ce, cl = [], [], [], []
    for r, h in pairs:
        o = jiwer.process_words(r, h)
        we.append(o.substitutions + o.deletions + o.insertions); wl.append(len(r.split()))
        c = jiwer.process_characters(r, h)
        ce.append(c.substitutions + c.deletions + c.insertions); cl.append(len(r))
    out = {"n": len(pairs), "words": int(sum(wl))}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(pairs), size=(B, len(pairs)))
    for name, e, l in (("wer", np.array(we), np.array(wl)), ("cer", np.array(ce), np.array(cl))):
        boot = e[idx].sum(1) / np.maximum(l[idx].sum(1), 1)
        out[name] = round(100 * e.sum() / max(l.sum(), 1), 1)
        out[name + "_ci95"] = [round(100 * float(np.percentile(boot, 2.5)), 1),
                               round(100 * float(np.percentile(boot, 97.5)), 1)]
    return out


def published(root: Path) -> dict:
    p = root / "sudanese-asr-eval/results/paper_numbers_v2.json"
    if not p.exists():
        return {}
    main = json.load(open(p, encoding="utf-8")).get("main", {})
    out = {}
    for key, label in PUBLISHED.items():
        for st, ours in (("ookeval", "ookeval"), ("sdn_test", "sdn")):
            m = main.get(f"{key}|{st}")
            if m:
                out.setdefault(ours, {})[label] = {"wer": m["wer_norm"], "cer": m["cer_norm"]}
    return out


# ---------------------------------------------------------------- main
def run(sets: list[str], systems: list[str], root: Path, limit: int | None) -> None:
    from src.asr.transcribe import load_model, transcribe
    from src.ingest.anonymize import clean_transcript
    proc = model = None
    for name in sets:
        items = load_set(name, root)[: limit or None]
        for system in systems:
            path = OUT / "hyps" / f"{name}__{system}.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            done = {json.loads(l)["id"] for l in path.open(encoding="utf-8")} if path.exists() else set()
            todo = [it for it in items if it[0] not in done]
            print(f"{name} / {system}: {len(items)} clips, {len(todo)} to transcribe", flush=True)
            if not todo:
                continue
            if model is None:
                proc, model = load_model()
            t0, audio_s = time.time(), 0.0
            with path.open("a", encoding="utf-8") as f:
                for i, (cid, ref, load) in enumerate(todo, 1):
                    audio = load()
                    audio_s += len(audio) / SR
                    t1 = time.time()
                    hyp = clean_transcript(transcribe(proc, model, audio, SYSTEMS[system]))
                    f.write(json.dumps({"id": cid, "ref": ref, "hyp": hyp, "dur": round(len(audio) / SR, 2),
                                        "seconds": round(time.time() - t1, 2)}, ensure_ascii=False) + "\n")
                    if i % 100 == 0 or i == len(todo):
                        f.flush()
                        print(f"  {i}/{len(todo)}  {audio_s / 60:.0f} min audio in {(time.time() - t0) / 60:.1f} min",
                              flush=True)


def gateway_fix(kb: Path):
    """The gateway's transcript correction, with its vocabulary built from the live knowledge base."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "space"))
    from asr_fix import DomainFixer, fix_transcript
    from dialect_fix import build_vocab
    recs = [json.loads(l) for l in open(kb, encoding="utf-8")]
    fixer = DomainFixer(build_vocab([" ".join([r["question"], r["answer"], *r.get("facts", [])]) for r in recs]))
    return lambda text: fix_transcript(text, fixer)


def report(root: Path, kb: Path | None = None) -> dict:
    res = {"ours": {}, "published": published(root)}
    fix = gateway_fix(kb) if kb and kb.exists() else None
    for path in sorted((OUT / "hyps").glob("*.jsonl")):
        name, system = path.stem.split("__", 1)
        rows = [json.loads(l) for l in path.open(encoding="utf-8")]
        for label, hyps in ((system, [r["hyp"] for r in rows]),
                            *(((system + "+fix", [fix(r["hyp"]) for r in rows]),) if fix else ())):
            m = score([r["ref"] for r in rows], hyps)
            m["hours"] = round(sum(r["dur"] for r in rows) / 3600, 2)
            m["rtf"] = round(sum(r["seconds"] for r in rows) / max(sum(r["dur"] for r in rows), 1e-9), 3)
            res["ours"].setdefault(name, {})[label] = m
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(OUT / "results.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for name, systems in res["ours"].items():
        print(f"\n{name}")
        for system, m in systems.items():
            print(f"  {system:<34} WER {m['wer']:5.1f} {m['wer_ci95']}  CER {m['cer']:5.1f} {m['cer_ci95']}"
                  f"  ({m['n']} clips, {m['hours']} h)")
        for label, m in res["published"].get(name, {}).items():
            print(f"  {label:<34} WER {m['wer']:5.1f}         CER {m['cer']:5.1f}   (published)")
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", nargs="+", default=["ookeval", "sdn", "omni"],
                    choices=["ookeval", "sdn", "omni", "sdn_dev", "omni_dev", "zolak"])
    ap.add_argument("--systems", nargs="+", default=["omni-apd"], choices=list(SYSTEMS))
    ap.add_argument("--data", default=str(DATA))
    ap.add_argument("--limit", type=int, help="first N clips of each set (a quick check)")
    ap.add_argument("--score-only", action="store_true")
    ap.add_argument("--kb", default="data/index_voice_links/kb.jsonl", help="live knowledge base (for the +fix rows)")
    args = ap.parse_args()
    if not args.score_only:
        run(args.sets, args.systems, Path(args.data), args.limit)
    report(Path(args.data), Path(args.kb))


if __name__ == "__main__":
    main()
