# pii-scan: ignore-file  (synthetic WhatsApp-format fixture with fake numbers)
from src.ingest.parse_whatsapp import parse

SAMPLE = """4/18/24, 13:16 - Messages and calls are end-to-end encrypted. Only people in this chat can read, listen to, or share them. Learn more.
6/20/21, 14:42 - +49 1521 0000000 created group "‎‫طلاب‬‎"
4/18/24, 13:16 - ~ Someone added you
4/18/24, 14:00 - +49 176 1111111: سلام عليكم
 بسأل عن الحساب المغلق
4/18/24, 14:05 - +249 91 222 3333: <Media omitted>
4/18/24, 14:06 - +249 91 222 3333: This message was deleted
4/18/24, 14:07 - Ali Test: Ali Test.vcf (file attached)
4/18/24, 14:08 - Ali Test: الرقم 11904 يورو <This message was edited>
4/18/24, 14:09 - +49 176 1111111: ملاحظة: ده مهم
"""


def test_parse_kinds_and_multiline():
    msgs = parse(SAMPLE.splitlines())
    kinds = [m.kind for m in msgs]
    assert kinds == ["system", "system", "system", "message", "media", "deleted", "contact_card", "message", "message"]
    assert msgs[3].text == "سلام عليكم\n بسأل عن الحساب المغلق"
    assert msgs[3].ts == "2024-04-18T14:00:00"
    assert msgs[1].ts.startswith("2021-06-20")


def test_edited_tag_and_colon_in_text():
    msgs = parse(SAMPLE.splitlines())
    assert msgs[7].edited and msgs[7].text == "الرقم 11904 يورو"
    # a colon inside the message text must not change the sender
    assert msgs[8].sender == "+49 176 1111111" and msgs[8].text == "ملاحظة: ده مهم"


def test_bidi_marks_removed():
    msgs = parse(SAMPLE.splitlines())
    assert "‎" not in msgs[1].text and "‫" not in msgs[1].text


def test_normalize_keeps_links_verbatim():
    from src.ingest.filter import normalize
    url = "https://www.daad.de/de/studium/Fintiba_blocked_account_info_"
    assert normalize(f"شوف الرابط دا {url} شكراااا") == f"شوف الرابط دا {url} شكراا"
    assert normalize("www.uni-assist.de كتيييير مهم") == "www.uni-assist.de كتيير مهم"


# iPhone layout: day first, seconds, U+200E before text WhatsApp writes itself; fake names and numbers
IOS = ("[24.07.21, 00:26:37] ‪+49 1590 0000000‬: تأكيد الحضور\n1. فلان\n"
       "‎[25.07.21, 10:00:00] Test Group: ‎Admin Test added ~ Someone.\n"
       "‎[25.07.21, 10:01:00] ~ Test Member: ‎<attached: 00000001-AUDIO-2020-01-01-00-00-00.opus>\n"
       "‎[25.07.21, 10:02:00] ~ Test Member: ‎image omitted\n"
       "‎[25.07.21, 10:03:00] Osman Test: ‎This message was deleted.\n"
       "‎[25.07.21, 10:04:00] Osman Test: Example.pdf • ‎3 pages ‎<attached: 00000002-Example.pdf>\n"
       "‎[25.07.21, 10:05:00] Osman Test: ‎<attached: 00000301-Ali Test.vcf>\n"
       "[03.12.26, 09:15:00] Osman Test: Sperrkonto: 11904 يورو ‎<This message was edited>\n"
       "‎[03.12.26, 09:16:00] Osman Test: ‎Admin Test pinned a message.\n"
       "[03.12.26, 09:17:00] Osman Test:\n"
       "[03.12.26, 09:18:00] Osman Test: ‎audio omitted\n")


def test_ios_kinds_dates_and_audio():
    msgs = parse(IOS.splitlines())
    assert [m.kind for m in msgs] == ["message", "system", "audio", "media", "deleted", "file", "contact_card",
                                      "message", "system", "message", "media"]
    assert msgs[0].ts == "2021-07-24T00:26:00" and msgs[7].ts == "2026-12-03T09:15:00"   # day first
    assert msgs[0].sender == "+49 1590 0000000" and msgs[0].text == "تأكيد الحضور\n1. فلان"
    assert msgs[2].media == "00000001-AUDIO-2020-01-01-00-00-00.opus" and msgs[2].sender == "~ Test Member"
    assert msgs[1].sender is None and msgs[8].sender is None          # system events carry no sender
    assert msgs[7].edited and msgs[7].text == "Sperrkonto: 11904 يورو"  # colon in text, edit tag removed
    assert msgs[9].text == ""
