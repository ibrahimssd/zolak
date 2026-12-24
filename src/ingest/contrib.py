"""Student contributions from the chat page: fetch them from the private feedback dataset, transcribe the voice
notes, anonymize, keep the transcripts, then delete the recordings for good.

What the page sends (space/contrib.py): experiences/experiences-*.jsonl {ts, id, topic, when, text, audio},
corrections in data/feedback-*.jsonl (a spoken one ends with «🎤 voice/<file>») and the recordings voice/<file>.

  1. download the jsonl files and the recordings             -> data/raw/contrib/hf/      raw, this machine only
  2. transcribe each new recording (Omnilingual ASR, as for the group's voice notes)
                                                              -> data/raw/contrib/transcripts_raw.jsonl
                                                                 raw text, NOT anonymized, never uploaded
  3. anonymize the written texts and the transcripts: numbers, emails, links, group members' names, Arabic NER;
     official contacts stay (an embassy's or office's phone number, an email on an official domain: pii.is_official)
                                                              -> data/processed/contrib.jsonl
     one row per shared experience or correction: the input for adding students' knowledge to the knowledge base
  4. upload the anonymized transcripts (transcripts/transcripts.jsonl in the dataset), then delete each transcribed
     recording: from the dataset together with its stored file (the history is rewritten so that no listed revision
     points to it), and from this machine. The gateway already removed its own copy once the recording was in the
     dataset. Hugging Face's CDN can keep a cached copy of a downloaded file for about a day, reachable only through
     a link the Hub signs for the dataset's owner; there is no API to purge it.
     A recording of 3 s or more in which no words were recognized is kept and listed: listen and decide
     (--delete-unrecognized deletes those too). On noise or silence the recognizer tends to repeat a made-up phrase
     instead: such transcripts get "voice_check": true.

Usage (speech venv, the side-job GPU; resumable: run it whenever new contributions came in):
    CUDA_VISIBLE_DEVICES=$ZOLAK_GPU $ZOLAK_VENVS/asr/bin/python -m src.ingest.contrib
    ... --keep-audio      transcribe and anonymize, delete nothing
"""
from __future__ import annotations

import os

# before huggingface_hub is imported: plain HTTP downloads, the Xet client would keep chunks of the recordings in
# its local cache
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

from . import pii  # noqa: E402
from .anonymize import clean_transcript, compile_name_re  # noqa: E402

VOICE_REF_RE = re.compile(r"🎤 (voice/[\w.-]+)")   # the gateway's pointer in a spoken correction
MIN_WORDS, MIN_SECONDS = 2, 3.0                      # fewer words from a recording this long: keep it for a listen
LOOP_SHARE = 0.5                                     # transcripts whose repeats were over half the words: check
PATTERNS = ["data/*.jsonl", "experiences/*.jsonl", "voice/*"]


def read_jsonl(paths) -> list[dict]:
    return [json.loads(line) for p in paths if Path(p).exists()
            for line in open(p, encoding="utf-8") if line.strip()]


def split_correction(text: str | None) -> tuple[str, str | None]:
    """«الصح كدا\\n🎤 voice/x.webm» -> ("الصح كدا", "voice/x.webm")"""
    m = VOICE_REF_RE.search(text or "")
    return VOICE_REF_RE.sub("", text or "").strip(), (m.group(1) if m else None)


def contributions(hf_dir: Path) -> list[dict]:
    """Shared experiences and corrections (written or spoken), oldest first, one per id."""
    out = {}
    for r in read_jsonl(sorted((hf_dir / "experiences").glob("*.jsonl"))):
        out[f"e-{r['id']}"] = {"id": f"e-{r['id']}", "kind": "experience", "ts": r["ts"], "topic": r.get("topic") or "",
                               "when": r.get("when") or "", "text": r.get("text") or "", "audio": r.get("audio")}
    for r in read_jsonl(sorted((hf_dir / "data").glob("*.jsonl"))):
        if not r.get("correction"):
            continue
        text, audio = split_correction(r["correction"])
        key = "c-" + hashlib.sha1(f"{r['ts']}|{r['question']}|{r['correction']}".encode()).hexdigest()[:12]
        out[key] = {"id": key, "kind": "correction", "ts": r["ts"], "question": r.get("question") or "",
                    "answer": r.get("answer") or "", "entries": r.get("entries") or [], "text": text, "audio": audio}
    return sorted(out.values(), key=lambda c: (c["ts"], c["id"]))


def looped(text: str) -> bool:
    """The recognizer repeated itself for most of the recording (clean_transcript keeps one copy): typical of noise
    or silence, where it makes up a phrase."""
    n = len(text.split())
    return n >= 6 and len(clean_transcript(text).split()) <= n * (1 - LOOP_SHARE)


def recognized(t: dict) -> bool:
    """False for a recording of MIN_SECONDS or more with fewer than MIN_WORDS words: something may have gone wrong."""
    return len(clean_transcript(t["text"]).split()) >= MIN_WORDS or t["seconds"] < MIN_SECONDS


class Scrubber:
    """The export's anonymization layers for free text: numbers, emails and links, group members' names (lexicon
    from src/ingest/anonymize.py), and with ner=True person names found by the Arabic NER model."""

    def __init__(self, lexicon: Path | None = None, ner: bool = True):
        self.name_re = None
        if lexicon and Path(lexicon).exists():
            lex = json.loads(Path(lexicon).read_text(encoding="utf-8"))
            self.name_re = compile_name_re(set(lex.get("full_names", [])), set(lex.get("name_tokens", [])))
        self.ner = None
        if ner:
            from .anonymize import ArabicNER
            self.ner = ArabicNER()

    def __call__(self, texts: list[str]) -> list[str]:
        out = []
        for t in texts:
            counts: dict = {}
            t = pii.scrub_numbers(pii.scrub_urls(pii.normalize_digits(t or ""), counts), counts, keep_official=True)
            out.append(self.name_re.sub(pii.PH_NAME, t) if self.name_re else t)
        return self.ner.scrub(out, {}) if self.ner else out


def build(contribs: list[dict], transcripts: dict[str, dict], scrub) -> tuple[list[dict], list[dict]]:
    """(anonymized contributions, anonymized transcripts). `voice` is the transcript, "" without a recording and
    None while the recording is not transcribed yet."""
    texts = {c["text"] for c in contribs} | {c.get("question", "") for c in contribs} | \
        {clean_transcript(t["text"]) for t in transcripts.values()}
    texts = sorted(t for t in texts if t)
    anon = dict(zip(texts, scrub(texts)))
    anon[""] = ""
    voice = {a: anon[clean_transcript(t["text"])] for a, t in transcripts.items()}
    rows = []
    for c in contribs:
        row = {**c, "text": anon[c["text"]], "voice": voice.get(c["audio"]) if c["audio"] else ""}
        if c["audio"] in transcripts:
            row["voice_check"] = looped(transcripts[c["audio"]]["text"])
        if c["kind"] == "correction":
            row["question"] = anon[c["question"]]
        rows.append(row)
    tr_rows = [{"audio": a, "seconds": t["seconds"], "transcribed": t["transcribed"], "transcript": voice[a]}
               for a, t in sorted(transcripts.items())]
    return rows, tr_rows


def transcribe_new(audio: list[Path], hf_dir: Path, raw_path: Path, language: str) -> tuple[int, list[str]]:
    """Append raw transcripts of the recordings not transcribed yet (resumable). Returns (how many were transcribed,
    recordings that ffmpeg cannot read: kept, and tried again next time)."""
    done = {t["audio"] for t in read_jsonl([raw_path])}
    todo = [p for p in audio if p.relative_to(hf_dir).as_posix() not in done]
    if not todo:
        return 0, []
    from src.asr.compare import SR
    from src.asr.transcribe import decode, load_model, transcribe

    proc = model = None
    n, broken = 0, []
    with raw_path.open("a", encoding="utf-8") as f:
        for i, p in enumerate(todo, 1):
            try:
                wav = decode(p)
            except subprocess.CalledProcessError as e:
                broken.append(p.relative_to(hf_dir).as_posix())
                why = (e.stderr.decode(errors="replace").strip().splitlines() or ["?"])[-1].split(": ")[-1]
                print(f"cannot read {p.name}: {why[:200]}", flush=True)
                continue
            if model is None:   # loaded only when there is something to transcribe
                proc, model = load_model()
            f.write(json.dumps({"audio": p.relative_to(hf_dir).as_posix(), "seconds": round(len(wav) / SR, 1),
                                "text": transcribe(proc, model, wav, language),
                                "transcribed": time.strftime("%Y-%m-%dT%H:%M:%S")}, ensure_ascii=False) + "\n")
            f.flush()
            n += 1
            print(f"transcribed {i}/{len(todo)}", flush=True)
    return n, broken


def delete_recordings(api, repo: str, paths: list[str]) -> int:
    """Delete recordings from the dataset for good: the files (one commit), then their stored objects with every old
    revision that points to them. A recording stored as a plain git file (no LFS rule for its type) is dropped by
    squashing the history. Returns how many were still in the dataset."""
    from huggingface_hub import CommitOperationDelete

    head = set(api.list_repo_files(repo, repo_type="dataset"))
    at_head = [p for p in paths if p in head]
    if at_head:
        api.create_commit(repo, repo_type="dataset", operations=[CommitOperationDelete(path_in_repo=p) for p in at_head],
                          commit_message=f"Delete {len(at_head)} transcribed voice note(s)")
    want = set(paths)
    stored = [f for f in api.list_lfs_files(repo, repo_type="dataset") if f.filename in want]
    if stored:
        api.permanently_delete_lfs_files(repo, stored, rewrite_history=True, repo_type="dataset")
    if set(at_head) - {f.filename for f in stored}:
        api.super_squash_history(repo, repo_type="dataset", commit_message="Squash history: voice notes deleted")
    return len(at_head)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default="", help="feedback dataset (default <user>/zolak-feedback)")
    ap.add_argument("--raw-dir", default="data/raw/contrib")
    ap.add_argument("--out", default="data/processed/contrib.jsonl")
    ap.add_argument("--lexicon", default="data/interim/pii_lexicon.json", help="group members' names")
    ap.add_argument("--no-ner", action="store_true", help="names only from the lexicon (no Arabic NER)")
    ap.add_argument("--language", default="apd_Arab", help="Omnilingual language code (Sudanese Arabic)")
    ap.add_argument("--keep-audio", action="store_true", help="delete no recording")
    ap.add_argument("--delete-unrecognized", action="store_true",
                    help="also delete recordings in which no words were recognized")
    args = ap.parse_args()

    from huggingface_hub import HfApi, snapshot_download

    api = HfApi()
    repo = args.repo or f"{api.whoami()['name']}/zolak-feedback"
    raw = Path(args.raw_dir)
    hf_dir, raw_tr = raw / "hf", raw / "transcripts_raw.jsonl"
    raw.mkdir(parents=True, exist_ok=True)

    # 1. fetch
    snapshot_download(repo, repo_type="dataset", local_dir=hf_dir, allow_patterns=PATTERNS)
    audio = sorted(p for p in (hf_dir / "voice").glob("*") if p.is_file())
    # 2. transcribe
    n_new, broken = transcribe_new(audio, hf_dir, raw_tr, args.language)
    transcripts = {t["audio"]: t for t in read_jsonl([raw_tr])}
    # 3. anonymize
    contribs = contributions(hf_dir)
    rows, tr_rows = build(contribs, transcripts, Scrubber(args.lexicon, ner=not args.no_ner))
    left = [r["id"] for r in rows for k in ("text", "voice", "question")
            if r.get(k) and pii.find_pii(r[k], keep_official=True)]
    left += [t["audio"] for t in tr_rows if pii.find_pii(t["transcript"], keep_official=True)]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    tmp.replace(out)
    # 4. keep the transcripts in the dataset, then delete the recordings
    safe = [t for t in tr_rows if t["audio"] not in left]
    if safe:
        api.upload_file(path_or_fileobj="".join(json.dumps(t, ensure_ascii=False) + "\n" for t in safe).encode(),
                        path_in_repo="transcripts/transcripts.jsonl", repo_id=repo, repo_type="dataset",
                        commit_message="Anonymized transcripts of the voice notes")
    kept = [a for a, t in transcripts.items() if not recognized(t)]
    deleted = 0
    if not args.keep_audio:
        uploaded = {t["audio"] for t in safe}
        gone = sorted(a for a in uploaded if args.delete_unrecognized or a not in kept)
        if gone:
            deleted = delete_recordings(api, repo, gone)
            for a in gone:   # this machine's copy, and the download's bookkeeping for it
                (hf_dir / a).unlink(missing_ok=True)
                (hf_dir / ".cache/huggingface/download" / (a + ".metadata")).unlink(missing_ok=True)
    print(f"{repo}: {sum(r['kind'] == 'experience' for r in rows)} experiences, "
          f"{sum(r['kind'] == 'correction' for r in rows)} corrections -> {out}")
    print(f"recordings: {len(audio)} downloaded, {n_new} transcribed now, {len(transcripts)} transcribed in all, "
          f"{deleted} deleted from the dataset{' (kept: --keep-audio)' if args.keep_audio else ''}")
    waiting = [r["id"] for r in rows if r["voice"] is None and r["audio"] not in broken]
    if waiting:
        print(f"waiting for a recording ({len(waiting)}): {', '.join(waiting)}")
    if kept and not args.delete_unrecognized:
        print(f"kept, no words recognized ({len(kept)}): {', '.join(kept)} — listen in the dataset, then run again "
              "with --delete-unrecognized")
    if broken:
        print(f"kept, cannot be read ({len(broken)}): {', '.join(broken)}")
    if left:
        print(f"WARNING personal data left after anonymizing (not uploaded): {', '.join(sorted(set(left)))}")


if __name__ == "__main__":
    main()
