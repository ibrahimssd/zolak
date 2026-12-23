"""Voice-note transcripts enter the pipeline as anonymized messages (src.ingest.anonymize)."""
from src.ingest.anonymize import VOICE_PREFIX, clean_transcript, with_transcripts


def test_loops_collapse_but_natural_repeats_stay():
    assert clean_transcript("ايوه دا كلام صاح ايوه دا كلام صاح ايوه دا كلام صاح والله") == "ايوه دا كلام صاح والله"
    assert clean_transcript("لا لا لا لا لا خلاص") == "لا خلاص"
    assert clean_transcript("السفارة قالت السفارة قالت ليهم امشو") == "السفارة قالت السفارة قالت ليهم امشو"


def test_audio_with_transcript_becomes_message():
    recs = [{"id": 1, "kind": "audio", "media": "a.opus", "text": "", "sender": "x"},
            {"id": 2, "kind": "audio", "media": "b.opus", "text": "", "sender": "x"},
            {"id": 3, "kind": "message", "text": "سلام", "sender": "y"}]
    out = with_transcripts(recs, {"a.opus": "السفارة فتحت"})
    assert out[0]["kind"] == "message" and out[0]["voice"] and out[0]["text"] == VOICE_PREFIX + "السفارة فتحت"
    assert out[1]["kind"] == "audio" and out[2] == recs[2]     # no transcript: unchanged
