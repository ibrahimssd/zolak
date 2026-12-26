"""German terms in speech-to-text output (space/asr_fix.py). Invented sentences only."""
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "space"))
from asr_fix import DomainFixer, skeleton  # noqa: E402

# ordinary words as the knowledge base would have them (a word seen 3+ times is "common")
VOCAB = Counter({w: 5 for w in ["كارت", "الكارت", "كلك", "سنتر", "جوب", "الحاجة", "تلك", "يقبلوك", "القبول",
                                "السفارة", "الفيزا", "الإقامة", "بيها", "عشان", "مشيت", "عملت", "في", "دين"]})
FX = DomainFixer(VOCAB)


def fix(text):
    changes = []
    return FX.fix(text, changes=changes), changes


def test_heard_spellings_become_the_german_term():
    assert fix("مشيت للاوسلندا عشان الإقامة")[0] == "مشيت لـ Ausländerbehörde عشان الإقامة"
    assert fix("عملت الانملدونق في البيرقرامت")[0] == "عملت Anmeldung في Bürgeramt"
    assert fix("فتحت شبير كونتو في الفنتيبا")[0] == "فتحت Sperrkonto في Fintiba"
    assert fix("قدمت عن طريق اليونيسيست")[0] == "قدمت عن طريق uni-assist"
    assert fix("الفكتسيون بتاخد كم يوم؟")[0] == "Fiktionsbescheinigung بتاخد كم يوم؟"
    assert fix("فتحت حساب في الفنتيبة")[0] == "فتحت حساب في Fintiba"   # final «ة» for «ا»
    assert fix("عايز اعمل اوسبيلدونق او فيرك شتودنت")[0] == "عايز اعمل Ausbildung او Werkstudent"


def test_compounds_heard_as_several_words_are_joined():
    assert fix("قدمت للشتوديون كليج السنة دي")[0] == "قدمت لـ Studienkolleg السنة دي"
    assert fix("مشيت الأوسلندا بيهاردا امبارح")[0] == "مشيت Ausländerbehörde امبارح"
    assert fix("حولت القروش للبلوكت اكاونت")[0] == "حولت القروش لـ Blocked Account"
    assert fix("الجوب سنتر بيدفع الايجار")[0] == "Jobcenter بيدفع الايجار"   # ordinary words, exact listed spelling


def test_a_word_before_the_term_is_not_swallowed():
    out, changes = fix("دين اوفينتهالتستيتل انتهى")
    assert out == "دين Aufenthaltstitel انتهى"
    assert changes == [("اوفينتهالتستيتل", "Aufenthaltstitel")]


def test_ordinary_words_stay():
    for text in ["القبول وصل والفيزا اتأخرت في السفارة", "تلك الحاجة يقبلوك بيها", "دفعت بالكارت",
                 "البرنامج فيه بروجرامات كتيرة", "الشركة بتستهدف الطلاب", "الجامعة بتستضيف مؤتمر",
                 "اشترى الكترونيات", "الامتحان بالغرض"]:
        assert fix(text) == (text, []), text


def test_latin_and_punctuation_are_kept():
    assert fix("Sperrkonto في الفنتيبا، كويس؟")[0] == "Sperrkonto في Fintiba، كويس؟"
    assert fix("الاوسلندر.")[0] == "Ausländerbehörde."


def test_skeleton_merges_letters_german_sounds_are_written_with():
    assert skeleton("انملدونق") == skeleton("انميلدونغ") == skeleton("أنملدونج")
    assert skeleton("شبيركونتو") == skeleton("شبيرقونتو")


def test_sudanese_spelling_of_words_written_the_standard_way():
    from asr_fix import fix_transcript, sudanese_spelling
    assert sudanese_spelling("ايوه عنده ورق كثير اكثر من كذا لانه قالوا") == "ايوا عندو ورق كتير اكتر من كدا لانو قالو"
    assert sudanese_spelling("الثلاثة والاثنين والثانية") == "التلاتة والاتنين والتانية"
    assert sudanese_spelling("ده ومشوا وقالوها") == "ده ومشوا وقالوها"   # left as written (see SPELLING)
    assert fix_transcript("ايوه مشيت للاوسلندا", FX) == "ايوا مشيت لـ Ausländerbehörde"


def test_fixing_twice_changes_nothing_more():
    # a spoken question is fixed once as a transcript and again when it is sent as a question
    for text in ["مشيت للاوسلندا عشان الإقامة", "فتحت شبير كونتو في الفنتيبا", "عملت الانملدونق في البيرقرامت"]:
        once = FX.fix(text)
        assert FX.fix(once) == once
