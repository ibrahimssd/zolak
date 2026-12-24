"""Student contributions from the page: rows, anonymization, which recordings get deleted (src.ingest.contrib)."""
import json

from src.ingest import pii
from src.ingest.contrib import Scrubber, build, contributions, looped, recognized, split_correction


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def test_split_correction():
    assert split_correction("الرسوم ٧٥ يورو\n🎤 voice/2026-12-24-ab12cd34ef56.webm") == \
        ("الرسوم ٧٥ يورو", "voice/2026-12-24-ab12cd34ef56.webm")
    assert split_correction("🎤 voice/x.m4a") == ("", "voice/x.m4a")
    assert split_correction("تصحيح مكتوب بس") == ("تصحيح مكتوب بس", None)
    assert split_correction(None) == ("", None)


def test_contributions_from_the_dataset_folders(tmp_path):
    _write(tmp_path / "experiences/experiences-1.jsonl", [
        {"ts": "2026-12-24T10:00:00", "id": "aaa", "topic": "visa", "when": "2025-03", "text": "تجربتي", "audio": None},
        {"ts": "2026-12-24T09:00:00", "id": "bbb", "topic": "", "when": "", "text": "", "audio": "voice/b.webm"}])
    _write(tmp_path / "data/feedback-1.jsonl", [
        {"ts": "2026-12-24T11:00:00", "rating": "up", "question": "س", "answer": "ج", "entries": [], "model": "m",
         "correction": None},
        {"ts": "2026-12-24T12:00:00", "rating": "down", "question": "س٢", "answer": "ج٢", "entries": ["t1"], "model": "m",
         "correction": "الصح كدا\n🎤 voice/c.webm"}])
    _write(tmp_path / "data/feedback-2.jsonl", [   # the same row pushed twice by a replica: one contribution
        {"ts": "2026-12-24T12:00:00", "rating": "down", "question": "س٢", "answer": "ج٢", "entries": ["t1"], "model": "m",
         "correction": "الصح كدا\n🎤 voice/c.webm"}])
    cs = contributions(tmp_path)
    assert [c["id"][:2] for c in cs] == ["e-", "e-", "c-"]             # oldest first, ratings left out
    assert cs[0]["audio"] == "voice/b.webm" and cs[1]["topic"] == "visa"
    assert cs[2]["text"] == "الصح كدا" and cs[2]["audio"] == "voice/c.webm" and cs[2]["entries"] == ["t1"]


def test_build_anonymizes_and_pairs_transcripts():
    contribs = [
        {"id": "e-1", "kind": "experience", "ts": "1", "topic": "", "when": "", "audio": "voice/a.webm",
         "text": "اتصل على 0151 2345678 او اكتب لي test.user@example.com"},
        {"id": "e-2", "kind": "experience", "ts": "2", "topic": "", "when": "", "text": "قبل شهر", "audio": "voice/b.webm"},
        {"id": "c-1", "kind": "correction", "ts": "3", "question": "شوف https://example.org/x", "answer": "ج",
         "entries": [], "text": "", "audio": None}]
    transcripts = {"voice/a.webm": {"seconds": 12.0, "transcribed": "t", "text": "رقمي 0049 176 1234567 السفارة قالت السفارة قالت السفارة قالت ليهم"}}
    rows, tr = build(contribs, transcripts, Scrubber(ner=False))
    assert pii.PH_NUM in rows[0]["text"] and pii.PH_EMAIL in rows[0]["text"] and "0151" not in rows[0]["text"]
    assert rows[0]["voice"].startswith("رقمي " + pii.PH_NUM) and rows[0]["voice"].count("السفارة قالت") == 1
    assert rows[0]["voice_check"] is False
    assert rows[1]["voice"] is None and "voice_check" not in rows[1]     # recording not transcribed yet
    assert rows[2]["voice"] == "" and pii.PH_URL in rows[2]["question"]
    assert tr == [{"audio": "voice/a.webm", "seconds": 12.0, "transcribed": "t", "transcript": rows[0]["voice"]}]
    assert not any(pii.find_pii(r[k]) for r in rows for k in ("text", "voice", "question") if r.get(k))


def test_member_names_from_the_lexicon(tmp_path):
    lex = tmp_path / "lex.json"
    lex.write_text(json.dumps({"full_names": ["Hamid Osman"], "name_tokens": ["Hamid", "Osman"]}), encoding="utf-8")
    assert Scrubber(lex, ner=False)(["سألت hamid osman عن الفيزا"]) == [f"سألت {pii.PH_NAME} عن الفيزا"]


def test_recordings_without_words_are_kept():
    assert recognized({"seconds": 20.0, "text": "الموافقة الأمنية أخدت شهرين"})
    assert not recognized({"seconds": 20.0, "text": ""})
    assert not recognized({"seconds": 20.0, "text": "اه"})
    assert recognized({"seconds": 1.6, "text": ""})            # a short slip of the finger: nothing lost


def test_made_up_loops_are_flagged():
    # what the recognizer wrote for a 4 s beep in the end-to-end test
    assert looped("تاني شنو ياخذ من الملابس المزيد من الملابس المزيد من الملابس المزيد من الملابس المزيد من الملابس المزيد")
    assert not looped("قدمت على الفيزا في السفارة في القاهرة والموافقة الأمنية أخدت حوالي تلاتة شهور")
    assert not looped("لا لا لا")                          # too short to tell


def test_official_contacts_stay_private_ones_go():
    scrub = Scrubber(ner=False)
    t = scrub(["رقم السفارة السودانية في برلين 030 8906980 والايميل consular@sudanembassy.de",
               "مكتب الأجانب Ausländerbehörde Bonn: +49 228 774433، وكلمني انا على 0176 12345678",
               "ايميلي ahmed.private@gmail.com وتلفوني 0228 123456",
               "visa@diplo.de و info@uni-bonn.de"])
    assert "030 8906980" in t[0] and "consular@sudanembassy.de" in t[0]
    assert "+49 228 774433" in t[1] and "0176" not in t[1]          # a mobile never stays, even near an office
    assert pii.PH_EMAIL in t[2] and "0228" not in t[2]               # no office named: removed
    assert t[3] == "visa@diplo.de و info@uni-bonn.de"
    assert all(not pii.find_pii(x, keep_official=True) for x in t)
    assert pii.find_pii(t[0])                                        # the export's rule: every number is PII
