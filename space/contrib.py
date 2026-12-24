"""Student contributions that are not a rating: an experience shared without asking a question, and voice notes
(an experience, or the answer to «أها الصح شنو؟» after 👎).

Stored privately in the feedback dataset (FEEDBACK_REPO), each kind in its own folder:
  experiences/experiences-<replica>.jsonl   {ts, id, topic, when, text, audio}
  voice/<date>-<id>.<ext>                   recordings: webm/opus (Chrome, Firefox, Android) or m4a/aac (Safari)
A voice answer to «أها الصح شنو؟» stays a correction row in data/ (same schema as before); its `correction` text
ends with a line «🎤 voice/<file>» that points to the recording.

Raw user content (a voice also identifies its speaker). A recording leaves the gateway's disk once it is in the
dataset (feedback_scheduler); src/ingest/contrib.py transcribes it, anonymizes the text and then deletes it from
the dataset for good. Client addresses are used only in memory, for the rate limit, and never stored.
"""
from __future__ import annotations

import hashlib
import os
import re
import time
import uuid
from collections import defaultdict, deque

MAX_TEXT = 4000                     # characters of a written experience or correction
MIN_TEXT = 10                       # a shorter written experience without a recording is ignored
MAX_VOICE_BYTES = 6 * 1024 * 1024   # 3 minutes is ~0.7 MB as opus, up to ~3 MB as Safari's aac
MIN_VOICE_BYTES = 1000              # less is an empty recording
TOPICS = {"visa", "blocked_account", "residence", "university", "work", "housing", "passport", "insurance", "other"}
WHEN_RE = re.compile(r"^(?:older|20[12]\d(?:-(?:0[1-9]|1[0-2]))?)$")   # "2025", "2025-03", "older"
VOICE_MARK = "🎤 "


def sniff_audio(head: bytes) -> str | None:
    """File extension from the first bytes of a recording, or None if it is not an audio container we accept."""
    if head[:4] == b"\x1aE\xdf\xa3":
        return "webm"
    if head[:4] == b"OggS":
        return "ogg"
    if head[4:8] == b"ftyp":
        return "m4a"
    if head[:4] == b"RIFF" and head[8:12] == b"WAVE":
        return "wav"
    return None


def clean_text(text: str | None, limit: int = MAX_TEXT) -> str:
    """Trim, keep line breaks (an experience can have steps), drop runs of blank lines and control characters."""
    text = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    text = "\n".join(re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n"))
    return re.sub(r"\n{3,}", "\n\n", text).strip()[:limit]


def clean_topic(topic: str | None) -> str:
    topic = (topic or "").strip()
    return topic if topic in TOPICS else ""


def clean_when(when: str | None) -> str:
    when = (when or "").strip()
    return when if WHEN_RE.match(when) else ""


def voice_name(ext: str) -> str:
    """Path of a new recording inside the dataset: voice/2026-12-24-<12 hex>.webm"""
    return f"voice/{time.strftime('%Y-%m-%d')}-{uuid.uuid4().hex[:12]}.{ext}"


def experience_row(text: str, topic: str, when: str, audio: str | None) -> dict:
    # always the same columns in the same order: the dataset viewer needs one schema across all files
    return {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "id": uuid.uuid4().hex[:12], "topic": topic, "when": when,
            "text": text, "audio": audio}


def correction_with_voice(text: str, audio: str) -> str:
    """The correction field of a voice answer: the typed text (if any), then «🎤 voice/<file>» on its own line."""
    return (text + "\n" if text else "") + VOICE_MARK + audio


def client_key(headers: dict | None, host: str | None, behind_proxy: bool = False) -> str | None:
    """Who is sending, for the rate limit only: the first X-Forwarded-For address, else the peer's address. Behind a
    proxy that sent no X-Forwarded-For the peer is the proxy, shared by every visitor: None (no per-visitor limit)."""
    fwd = (headers or {}).get("x-forwarded-for", "").split(",")[0].strip()
    return fwd or (None if behind_proxy else host or None)


class RateLimit:
    """At most `n` contributions per `window` seconds per visitor. In memory only, and only a salted hash of the
    visitor's address: nothing about the visitor is stored or kept after the window. key None: no limit."""

    def __init__(self, n: int = 12, window: float = 3600):
        self.n, self.window = n, window
        self.salt = os.urandom(16)
        self.seen: dict[str, deque] = defaultdict(deque)

    def allow(self, key: str | None, now: float | None = None) -> bool:
        if key is None:
            return True
        now = time.time() if now is None else now
        if len(self.seen) > 1000:   # forget visitors whose window has passed
            for k in [k for k, q in self.seen.items() if not q or now - q[-1] > self.window]:
                del self.seen[k]
        q = self.seen[hashlib.sha256(self.salt + key.encode()).hexdigest()[:16]]
        while q and now - q[0] > self.window:
            q.popleft()
        if len(q) >= self.n:
            return False
        q.append(now)
        return True


def feedback_scheduler(**kwargs):
    """huggingface_hub's CommitScheduler for the feedback folders, which also removes each recording from this
    replica's disk once it is in the dataset: the dataset then holds the only copy, until it is transcribed."""
    from huggingface_hub import CommitScheduler

    class FeedbackScheduler(CommitScheduler):
        def push_to_hub(self):
            commit = super().push_to_hub()   # raises if the push failed: nothing is removed then
            with self.lock:
                pushed = [p for p in self.last_uploaded if p.parent.name == "voice"]
                for path in pushed:
                    path.unlink(missing_ok=True)
                    del self.last_uploaded[path]
            if pushed:
                print(f"{len(pushed)} voice note(s) in the dataset, removed from this replica", flush=True)
            return commit

    return FeedbackScheduler(**kwargs)


class DailyBytes:
    """Stop accepting recordings after `limit` bytes per day on this replica (a public endpoint can be flooded)."""

    def __init__(self, limit: int = 300 * 1024 * 1024):
        self.limit, self.day, self.used = limit, "", 0

    def take(self, n: int) -> bool:
        day = time.strftime("%Y-%m-%d")
        if day != self.day:
            self.day, self.used = day, 0
        if self.used + n > self.limit:
            return False
        self.used += n
        return True
