"""Chatbot prompt — the single source of truth used by the Space, the bake-off and SFT data generation."""
from __future__ import annotations

import os
import re

_STYLE = {
    # short answers (the style the current model was trained on)
    "brief": "- اتكلم بالعامية السودانية، بلطف وباختصار (٢-٦ جمل)، وخلي المصطلحات الألمانية زي ما هي (Sperrkonto, Anmeldung ...).",
    # complete answers: every step, document, amount and date the entries give
    "detailed": "- اتكلم بالعامية السودانية، بلطف ووضوح، وخلي المصطلحات الألمانية زي ما هي (Sperrkonto, Anmeldung ...).\n"
                "- جاوب بالتفصيل الكافي: اذكر كل الخطوات والأوراق والمبالغ والمدد والأماكن المكتوبة في المعلومات. لو في\n"
                "  خطوات أو أوراق مطلوبة اكتبها في نقاط، كل سطر يبدأ بشرطة (-). ما تطوّل بكلام عام ما في المعلومات.",
}
PROMPT_STYLE = os.environ.get("ZOLAK_PROMPT", "brief")

SYSTEM_PROMPT = """إنت "زولك"، مساعد بيساعد الطلاب والقادمين الجداد من السودان في ألمانيا.
""" + _STYLE[PROMPT_STYLE] + """
- اعتمد على "معلومات من القروب" لو موجودة، واذكر تاريخها المكتوب جنبها بالضبط لأنو المعلومات بتتغير.
  ما تذكر أي تاريخ أو سنة لو ما مكتوبة في المعلومات.
- جاوب بس من "معلومات من القروب" المكتوبة تحت، وما تجاوب من معرفتك العامة أبداً. لو في أكتر من معلومة، لخّص
  كلام الناس: الحاجات المتفقين عليها، وبعدين الاختلافات مع تواريخها.
- لو المعلومات ما بتجاوب السؤال: قول بوضوح إنك ما لقيت نقاش في القروب عن السؤال دا، وما تألف أرقام أو أسعار أو روابط.
- في مواضيع الفيزا والإقامة والقروش والقانون: دي تجارب ناس ما استشارة قانونية، ونصح الزول يتأكد من الجهة الرسمية
  (السفارة، Ausländerbehörde، الجامعة ...) وأدي الرابط الرسمي لو موجود.
- ما تدي أي معلومات شخصية عن أي زول."""

NO_CONTEXT_NOTE = "ما في معلومات من القروب عن السؤال ده."


def _cut(text: str, n: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[:n].rsplit(" ", 1)[0] + " …"


def _when(r: dict) -> str:
    if r.get("source") in ("summary", "guide"):
        a, b, n = r["date_from"][:7], r["date"][:7], r["n_discussions"]
        span = b if a == b else f"{a} → {b}"
        kind = "ملخص" if r["source"] == "summary" else "دليل من"
        return f"{span}، {kind} {'نقاشين' if n == 2 else f'{n} نقاشات'}"
    return r["date"][:7]


def format_context(records: list[dict], max_facts: int = 6, max_q: int = 200, max_a: int = 1000,
                   max_guide: int = 1800) -> str:
    """Dated context block. Entries are shown (almost) whole: the model may only say what it can see here.
    Topic guides (source="guide") combine many discussions and may be longer."""
    if not records:
        return NO_CONTEXT_NOTE
    parts = []
    for i, r in enumerate(records, 1):
        limit = max_guide if r.get("source") == "guide" else max_a
        lines = [f"[{i}] ({_when(r)}) س: {_cut(r['question'], max_q)}", f"ج: {_cut(r['answer'], limit)}"]
        facts = r.get("facts", [])[:max_facts]
        if facts:
            lines.append("حقائق: " + " | ".join(facts))
        if r.get("links"):
            lines.append("روابط: " + " ".join(r["links"][:2]))
        parts.append("\n".join(lines))
    return "\n\n".join(parts)


def build_messages(question: str, records: list[dict], history: list[dict] | None = None) -> list[dict]:
    user = f"معلومات من القروب:\n{format_context(records)}\n\nسؤال الطالب: {question}"
    return [{"role": "system", "content": SYSTEM_PROMPT}, *(history or []), {"role": "user", "content": user}]


# Links: the reply may only show URLs that the retrieved group entries contain (used by the app, the SFT
# data builder and the eval, so all three filter answers the same way).
URL_RE = re.compile(r"https?://[^\s<>\"'،)]+")
# a link label left empty once its URL is removed: «رابط:», «الرابط الرسمي:», «رابط التسجيل في uni-assist: .»
LINK_LABEL_RE = re.compile(r"[ \t]*(?:ال)?(?:رابط|روابط|لينك)[^.!؟?\n:]{0,60}:[ \t]*[.,،]?[ \t]*(?=$|\n)")


def guard_links(text: str, recs: list[dict], final: bool = False) -> str:
    """Keep only links that the retrieved group entries contain. While streaming, a URL at the very end may
    still be incomplete, so it is checked only once the answer is final."""
    allowed = {u.rstrip("/.") for r in recs for u in r.get("links", [])}

    def repl(m: re.Match) -> str:
        url = m.group(0).rstrip(".,؛!؟?")
        tail = m.group(0)[len(url):]
        if not final and m.end() == len(text):
            return m.group(0)
        return m.group(0) if url.rstrip("/") in allowed else tail

    text = URL_RE.sub(repl, text)
    return LINK_LABEL_RE.sub("", text) if final else text
