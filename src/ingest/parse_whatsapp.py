"""Step 1 — parse a WhatsApp text export (Android or iPhone layout) into structured messages.

Output (data/interim/parsed.jsonl, still contains PII — never commit):
    {"id", "ts", "sender", "text", "edited", "kind", "media"}

kind: "message" | "system" | "media" | "deleted" | "contact_card" | "poll" | "file" | "audio"
Only "message" records are used downstream; others are kept for statistics. "audio" records keep the voice note's
file name in "media", so transcripts can be put back in their place in the conversation later.

Usage:
    python -m src.ingest.parse_whatsapp --input data/raw/chat.txt --out data/interim/parsed.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

# Android: "4/18/24, 14:00 - Rest of line" (month first)
HEADER_RE = re.compile(r"^(\d{1,2})/(\d{1,2})/(\d{2,4}), (\d{1,2}):(\d{2}) - (.*)$")
# iPhone: "[24.07.21, 00:26:37] Sender: text" (day first). Lines WhatsApp writes itself (media, deletions, system
# events) start their text with U+200E, so iPhone lines are matched before the marks are cleaned away.
IOS_HEADER_RE = re.compile(r"^\u200e?\[(\d{1,2})[./](\d{1,2})[./](\d{2,4}),? (\d{1,2}):(\d{2})(?::\d{2})?\] (.*)$")
ATTACHED_RE = re.compile(r"<attached: ([^>]+)>\s*$")
AUDIO_EXT = (".opus", ".m4a", ".mp3", ".aac", ".ogg", ".wav", ".amr")

# System events have no "Sender: " prefix. Patterns are matched on the part after " - ".
SYSTEM_PATTERNS = [
    re.compile(p)
    for p in (
        r"Messages and calls are end-to-end encrypted",
        r" created group ",
        r" added ",
        r"\badded you$",
        r" was added$",
        r"was added$",
        r" removed ",
        r" left$",
        r"joined using (this|a) group('s)? (invite )?link",
        r"changed their phone number",
        r"changed (the|this) group",
        r"changed the subject",
        r"changed the group description",
        r"pinned a message",
        r"turned (on|off) disappearing messages",
        r"security code (with|changed)",
        r"is now an admin|no longer an admin",
        r"changed this group's (icon|settings)",
        r"deleted this group's icon",
        r"requested to join",
    )
]

MEDIA_RE = re.compile(r"^<Media omitted>$")
DELETED_RE = re.compile(r"^(This message was deleted|You deleted this message)$")
EDITED_TAG = "<This message was edited>"
VCF_RE = re.compile(r"\.vcf \(file attached\)$")
FILE_RE = re.compile(r"\(file attached\)$")
POLL_RE = re.compile(r"^POLL:")

# Bidi / formatting marks WhatsApp sprinkles around names and RTL text.
# U+2068/U+2069 (FSI/PDI) are KEPT here because they delimit @mentions; anonymize.py handles them.
BIDI_MARKS = re.compile("[‎‏‪-‮⁦⁧​﻿]")
NARROW_NBSP = re.compile("[  ]")


@dataclass
class Message:
    id: int
    ts: str
    sender: str | None
    text: str
    edited: bool
    kind: str
    media: str | None = None    # attached file name (iPhone exports), e.g. the voice note to transcribe


def _clean(s: str) -> str:
    s = BIDI_MARKS.sub("", s)
    s = NARROW_NBSP.sub(" ", s)
    return s


def _parse_ts(mo: re.Match, day_first: bool = False) -> str:
    month, day, year, hh, mm = (int(mo.group(i)) for i in range(1, 6))
    if day_first:
        month, day = day, month
    if year < 100:
        year += 2000
    return datetime(year, month, day, hh, mm).isoformat()


def _split_sender(rest: str) -> tuple[str | None, str]:
    """Return (sender, text) or (None, rest) for system lines."""
    if any(p.search(rest) for p in SYSTEM_PATTERNS) and ": " not in rest[:60]:
        return None, rest
    if ": " in rest:
        sender, text = rest.split(": ", 1)
        # Sender names are short; a long "sender" means we split inside a system line.
        if len(sender) <= 60:
            return sender.strip(), text
    return None, rest


def _classify(text: str) -> tuple[str, str, bool]:
    edited = EDITED_TAG in text
    text = text.replace(EDITED_TAG, "").strip()
    if MEDIA_RE.match(text):
        return "media", text, edited
    if DELETED_RE.match(text):
        return "deleted", text, edited
    if VCF_RE.search(text):
        return "contact_card", text, edited
    if FILE_RE.search(text):
        return "file", text, edited
    if POLL_RE.match(text):
        return "poll", text, edited
    return "message", text, edited


def _classify_ios(text: str, generated: bool) -> tuple[str, str, bool, str | None]:
    """iPhone line: `generated` = WhatsApp wrote the text itself (it starts with U+200E)."""
    edited = EDITED_TAG in text
    text = text.replace(EDITED_TAG, "").strip()
    att = ATTACHED_RE.search(text)
    if att:   # also «file.pdf • 3 pages <attached: …>», which has no leading mark
        name = att.group(1).strip()
        ext = Path(name).suffix.lower()
        kind = "audio" if ext in AUDIO_EXT else "contact_card" if ext == ".vcf" else "file"
        return kind, text, edited, name
    if not generated:
        return "message", text, edited, None
    if text.endswith("omitted"):
        return "media", text, edited, None
    if text.startswith(("This message was deleted", "You deleted this message")):
        return "deleted", text, edited, None
    if POLL_RE.match(text):
        return "poll", text, edited, None
    return "system", text, edited, None   # added / pinned / changed ... (sender may be the group's name)


def parse(lines: list[str]) -> list[Message]:
    msgs: list[Message] = []
    cur: dict | None = None

    def flush():
        if cur is None:
            return
        media = None
        if cur["sender"] is None:
            kind, text, edited = "system", "\n".join(cur["lines"]).strip(), False
        elif cur.get("ios"):
            kind, text, edited, media = _classify_ios("\n".join(cur["lines"]), cur["generated"])
        else:
            kind, text, edited = _classify("\n".join(cur["lines"]))
        sender = cur["sender"] if kind != "system" else None
        msgs.append(Message(len(msgs), cur["ts"], sender, text, edited, kind, media))

    for raw in lines:
        raw = raw.rstrip("\r\n")
        ios = IOS_HEADER_RE.match(raw)
        if ios:
            flush()
            rest = ios.group(6)
            if ": " in rest[:80] or rest.endswith(":"):
                sender, text = rest.split(": ", 1) if ": " in rest else (rest[:-1], "")
            else:
                sender, text = None, rest
            cur = {"ts": _parse_ts(ios, day_first=True), "sender": _clean(sender).strip() if sender else None,
                   "lines": [_clean(text)], "ios": True, "generated": text.startswith("\u200e")}
            continue
        line = _clean(raw)
        mo = HEADER_RE.match(line)
        if mo:
            flush()
            sender, text = _split_sender(mo.group(6))
            cur = {"ts": _parse_ts(mo), "sender": sender, "lines": [text]}
        elif cur is not None:
            cur["lines"].append(line)
    flush()
    return msgs


def _digits(s: str | None) -> str:
    return re.sub(r"\D", "", s or "")


def hold_out(msgs: list[Message], config: Path, root: Path = Path("data/raw/held_out")) -> list[Message]:
    """Members held out until a decision is made: their records (text, media, voice notes) are written to their own
    folder and removed from what the pipeline sees. A member is given by the sender name the export shows, or by phone
    number (an iPhone export shows saved contacts by name, so list both when known)."""
    if not config.exists():
        return msgs
    groups = json.loads(config.read_text(encoding="utf-8"))
    keep, held = [], {g: [] for g in groups}
    for m in msgs:
        g = next((g for g, who in groups.items() for w in who
                  if m.sender and (m.sender == w or (_digits(w) and _digits(m.sender) == _digits(w)))), None)
        (held[g] if g else keep).append(m)
    for g, ms in held.items():
        d = root / g
        d.mkdir(parents=True, exist_ok=True)
        with (d / "messages.jsonl").open("w", encoding="utf-8") as f:
            for m in ms:
                f.write(json.dumps(asdict(m), ensure_ascii=False) + "\n")
        print(f"held out {len(ms)} records -> {d}/messages.jsonl")
    return [Message(i, m.ts, m.sender, m.text, m.edited, m.kind, m.media) for i, m in enumerate(keep)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default="data/raw/chat.txt")
    ap.add_argument("--out", default="data/interim/parsed.jsonl")
    ap.add_argument("--exclude", default="data/raw/excluded_senders.json",
                    help='private JSON {"<folder>": ["<sender as shown in the export>" or "<phone number>", ...]}: '
                         "their records go to data/raw/held_out/<folder>/messages.jsonl, not into the pipeline")
    args = ap.parse_args()

    lines = Path(args.input).read_text(encoding="utf-8").splitlines()
    msgs = parse(lines)
    msgs = hold_out(msgs, Path(args.exclude))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for m in msgs:
            f.write(json.dumps(asdict(m), ensure_ascii=False) + "\n")

    kinds = Counter(m.kind for m in msgs)
    senders = {m.sender for m in msgs if m.sender}
    print(f"parsed {len(msgs)} records from {len(lines)} lines -> {out}")
    print("kinds:", dict(kinds))
    print("distinct senders:", len(senders))
    print("date range:", min(m.ts for m in msgs), "->", max(m.ts for m in msgs))


if __name__ == "__main__":
    main()
