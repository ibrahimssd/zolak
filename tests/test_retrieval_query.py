"""Follow-up questions are searched together with the previous user question (space/retriever.retrieval_query)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "space"))
from retriever import retrieval_query  # noqa: E402

HIST = [{"role": "user", "content": "شنو المطلوب في كشف الحساب البنكي للسفارة؟"},
        {"role": "assistant", "content": "لازم كشف حساب آخر ٣ شهور ..."}]


def test_followup_word_adds_previous_question():
    assert retrieval_query("بالنسبه للاهلي لازم؟", HIST) == "شنو المطلوب في كشف الحساب البنكي للسفارة؟ بالنسبه للاهلي لازم؟"
    assert retrieval_query("طيب والرسوم كم تقريباً في السفارة دي هسي؟", HIST).startswith("شنو المطلوب")


def test_short_question_adds_previous_question():
    assert retrieval_query("وكم مدته؟", HIST).startswith("شنو المطلوب")


def test_standalone_question_unchanged():
    q = "كيف أجدد الإقامة في Ausländerbehörde وشنو الأوراق المطلوبة؟"
    assert retrieval_query(q, HIST) == q


def test_no_history_unchanged():
    assert retrieval_query("بالنسبه للاهلي لازم؟", []) == "بالنسبه للاهلي لازم؟"
    assert retrieval_query("بالنسبه للاهلي لازم؟", None) == "بالنسبه للاهلي لازم؟"


def test_question_word_starting_with_waw_is_not_a_followup():
    q = "وين بقدر أعمل Anmeldung في برلين بسرعة لو ما عندي عقد سكن؟"   # «وين» = where, a full question
    assert retrieval_query(q, HIST) == q


# --- accepting a topic the last answer offered («في نقاش عن X لو بيفيدك») -------------------------------------
from retriever import accepted_suggestion  # noqa: E402


def _offer(text):
    return [{"role": "user", "content": "هل الشنطة الكبيرة مسموحة؟"}, {"role": "assistant", "content": text}]


OFFER = "ما لقيت نقاش في القروب عن السؤال دا. في نقاش عن شروط الشنطة الظهر مع AJet وPegasus لو بيفيدك."


def test_yes_reply_takes_the_offered_topic():
    for reply in ("تمام جيبها", "ايوه", "أيوه كلمني عنه", "واصل", "yes", "اكيد بيفيدني", "تمام"):
        assert accepted_suggestion(reply, _offer(OFFER)) == "شروط الشنطة الظهر مع AJet وPegasus", reply


def test_offer_variants():
    h = _offer("ما لقيت نقاش عن السؤال دا. في نقاش عن شروط التأمين الصحي للعائلة ودخول الأهل بفيزا سياحية، لو بيفيدك.")
    assert accepted_suggestion("ايوه", h) == "شروط التأمين الصحي للعائلة ودخول الأهل بفيزا سياحية"
    h = _offer("ما عندي معلومات عن المدة. في نقاشات عن شروط الجنسية والرسوم لو بيفيدك.")
    assert accepted_suggestion("ايوا", h) == "شروط الجنسية والرسوم"


def test_no_offer_or_new_question():
    assert accepted_suggestion("ايوه", _offer("لازم كشف حساب آخر ٣ شهور.")) is None
    assert accepted_suggestion("كيف أجدد الإقامة في Ausländerbehörde وشنو الأوراق المطلوبة؟", _offer(OFFER)) is None
    assert accepted_suggestion("بالنسبه للاهلي لازم؟", _offer(OFFER)) is None
    assert accepted_suggestion("ايوه", []) is None


def test_short_standalone_question_is_not_combined():
    """A short question that is a new question of its own is searched alone (the retriever decides)."""
    hist = [{"role": "user", "content": "كيف أقدم ماستر في ألمانيا عن طريق uni-assist؟"},
            {"role": "assistant", "content": "بتعمل حساب في uni-assist ..."}]
    q = "التأمين الصحي للطلاب ياتو أحسن؟"
    assert retrieval_query(q, hist, standalone=lambda s: True) == q
    assert retrieval_query("وكم مدته؟", hist, standalone=lambda s: False).startswith("كيف أقدم ماستر")


INS = [{"role": "user", "content": "شنو أفضل تأمين صحي للطلاب؟"}, {"role": "assistant", "content": "TK أو AOK ..."},
       {"role": "user", "content": "وكم بيكلف في الشهر؟"}, {"role": "assistant", "content": "حوالي ١٤٠ يورو ..."}]


def test_followup_of_followup_keeps_the_topic():
    assert retrieval_query("طيب والأسرة؟", INS) == "شنو أفضل تأمين صحي للطلاب؟ وكم بيكلف في الشهر؟ طيب والأسرة؟"
    # same with the retriever's check, which finds neither short question standalone
    assert retrieval_query("طيب والأسرة؟", INS, standalone=lambda q: False).startswith("شنو أفضل تأمين")


def test_carry_stops_at_a_new_question():
    hist = [{"role": "user", "content": "كيف أقدم ماستر في ألمانيا عن طريق uni-assist؟"},
            {"role": "assistant", "content": "..."}] + INS
    assert retrieval_query("طيب والأسرة؟", hist) == "شنو أفضل تأمين صحي للطلاب؟ وكم بيكلف في الشهر؟ طيب والأسرة؟"
    # a short earlier question the retriever finds standalone starts the topic
    h = [{"role": "user", "content": "كيف أقدم ماستر في ألمانيا عن طريق uni-assist؟"}, {"role": "assistant", "content": "..."},
         {"role": "user", "content": "التأمين الصحي للطلاب ياتو أحسن؟"}, {"role": "assistant", "content": "..."}]
    sa = lambda q: q.startswith("التأمين")
    assert retrieval_query("وكم بيكلف؟", h, standalone=sa) == "التأمين الصحي للطلاب ياتو أحسن؟ وكم بيكلف؟"


def test_carry_is_capped():
    h = [{"role": "user", "content": f"وكم {i}؟"} for i in range(5)]
    assert retrieval_query("طيب والأسرة؟", h) == "وكم 3؟ وكم 4؟ طيب والأسرة؟"


def test_carry_uses_an_accepted_topic():
    h = [{"role": "user", "content": "هل الشنطة الكبيرة مسموحة؟"}, {"role": "assistant", "content": OFFER},
         {"role": "user", "content": "ايوه"}, {"role": "assistant", "content": "AJet بتسمح بشنطة ظهر ..."}]
    assert retrieval_query("وكم وزنها؟", h) == "شروط الشنطة الظهر مع AJet وPegasus وكم وزنها؟"
