"""Links the retrieved entries don't contain are removed, and so is the label the model wrote in front of them."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "space"))
from prompts import guard_links  # noqa: E402

RECS = [{"links": ["https://www.tk.de/studenten"]}]


def test_unknown_link_and_its_label_removed():
    t = "اتأكد من الجهة الرسمية. رابط التسجيل في uni-assist: https://www.uni-assist.de/register"
    assert guard_links(t, RECS, final=True) == "اتأكد من الجهة الرسمية."
    assert guard_links("الشرح دا.\nالرابط: https://x.example/a.", RECS, final=True) == "الشرح دا.\n"
    assert guard_links("الشرح دا. الرابط الرسمي: https://x.example/a", RECS, final=True) == "الشرح دا."


def test_known_link_and_label_kept():
    t = "سجل في TK. رابط التسجيل: https://www.tk.de/studenten"
    assert guard_links(t, RECS, final=True) == t


def test_word_link_in_a_sentence_untouched():
    t = "الرابط اللي في القروب قديم، اسأل في المكتب."
    assert guard_links(t, RECS, final=True) == t


def test_streaming_keeps_label():
    t = "رابط التسجيل: https://www.uni-assist.de/reg"
    assert guard_links(t, RECS, final=False) == t   # URL at the end may still be incomplete while streaming
