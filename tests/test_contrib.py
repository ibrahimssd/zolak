"""Student contributions: experiences and voice notes (space/contrib.py)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "space"))
from contrib import (DailyBytes, RateLimit, clean_text, clean_topic, clean_when, client_key,  # noqa: E402
                     correction_with_voice, experience_row, feedback_scheduler, sniff_audio, voice_name)


def test_sniff_audio_accepts_browser_recordings_only():
    assert sniff_audio(b"\x1aE\xdf\xa3\x01\x00\x00\x00\x00\x00\x00\x1f") == "webm"   # Chrome, Firefox, Android
    assert sniff_audio(b"\x00\x00\x00\x1cftypM4A \x00\x00") == "m4a"                 # Safari
    assert sniff_audio(b"OggS\x00\x02\x00\x00\x00\x00\x00\x00") == "ogg"
    assert sniff_audio(b"RIFF\x24\x08\x00\x00WAVE") == "wav"
    assert sniff_audio(b"%PDF-1.7\n%\xe2\xe3\xcf\xd3") is None
    assert sniff_audio(b"<html><body>") is None
    assert sniff_audio(b"") is None


def test_clean_text_keeps_steps_and_drops_junk():
    t = clean_text("  قدّمت في السفارة\r\n\r\n\r\n\r\n١- الجواز   والصور\x00\n٢- كشف الحساب  ")
    assert t == "قدّمت في السفارة\n\n١- الجواز والصور\n٢- كشف الحساب"
    assert len(clean_text("ا" * 9000)) == 4000
    assert clean_text(None) == ""


def test_topic_and_when_are_checked():
    assert clean_topic("visa") == "visa" and clean_topic("other") == "other"
    assert clean_topic("<script>") == "" and clean_topic(None) == ""
    for ok in ("2025", "2025-03", "2021-12", "older"):
        assert clean_when(ok) == ok
    for bad in ("2025-13", "1999", "2025-3", "yesterday", "2025-03-01", None):
        assert clean_when(bad) == ""


def test_rows_and_names():
    r = experience_row("تجربة", "visa", "2025-03", None)
    assert list(r) == ["ts", "id", "topic", "when", "text", "audio"]
    name = voice_name("webm")
    assert name.startswith("voice/") and name.endswith(".webm") and len(name) == len("voice/2026-12-24-") + 12 + 5
    assert correction_with_voice("", "voice/x.webm") == "🎤 voice/x.webm"
    assert correction_with_voice("الرسوم ٧٥ يورو", "voice/x.webm") == "الرسوم ٧٥ يورو\n🎤 voice/x.webm"


def test_rate_limit_per_client_in_memory():
    rl = RateLimit(n=3, window=60)
    assert all(rl.allow("a", now=t) for t in (0, 1, 2))
    assert not rl.allow("a", now=3)
    assert rl.allow("b", now=3)            # another client is not affected
    assert rl.allow("a", now=62)           # the window moved on
    assert rl.allow(None, now=3)           # no key (proxy without X-Forwarded-For): no limit
    assert "a" not in rl.seen and "b" not in rl.seen   # only salted hashes are kept
    assert client_key({"x-forwarded-for": "1.2.3.4, 10.0.0.1"}, "10.0.0.1") == "1.2.3.4"
    assert client_key({"x-forwarded-for": "1.2.3.4"}, "10.0.0.1", behind_proxy=True) == "1.2.3.4"
    assert client_key({}, "5.6.7.8") == "5.6.7.8"
    assert client_key({}, "10.0.0.1", behind_proxy=True) is None


def test_rate_limit_forgets_old_visitors():
    rl = RateLimit(n=1, window=10)
    for i in range(1001):
        assert rl.allow(f"v{i}", now=0)
    assert rl.allow("new", now=20) and len(rl.seen) == 1


def test_daily_byte_budget():
    b = DailyBytes(limit=100)
    assert b.take(60) and not b.take(50) and b.take(40)


def test_scheduler_removes_pushed_recordings(tmp_path, monkeypatch):
    """After a push, recordings leave the gateway's disk; rows stay (they keep growing); a failed push removes nothing."""
    import threading

    import pytest
    hub = pytest.importorskip("huggingface_hub")
    monkeypatch.setattr(hub.CommitScheduler, "__init__", lambda self, **kw: None)
    for sub in ("data", "voice"):
        (tmp_path / sub).mkdir()
    row, voice, new = tmp_path / "data/f.jsonl", tmp_path / "voice/a.webm", tmp_path / "voice/b.webm"
    for f in (row, voice, new):
        f.write_bytes(b"x")
    s = feedback_scheduler()
    s.lock, s.last_uploaded = threading.Lock(), {}

    def push_fails(self):
        raise RuntimeError("hub down")
    monkeypatch.setattr(hub.CommitScheduler, "push_to_hub", push_fails)
    s.last_uploaded = {row: 1.0, voice: 1.0}
    with pytest.raises(RuntimeError):
        s.push_to_hub()
    assert voice.exists()

    monkeypatch.setattr(hub.CommitScheduler, "push_to_hub", lambda self: "commit")
    assert s.push_to_hub() == "commit"
    assert row.exists() and not voice.exists() and new.exists()   # b.webm not pushed yet: kept
    assert list(s.last_uploaded) == [row]
