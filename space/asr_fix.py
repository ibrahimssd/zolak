"""Speech-to-text output, cleaned before the student sees it: Sudanese spellings (sudanese_spelling) and German office
and paperwork terms written the way the knowledge base writes them (DomainFixer); fix_transcript does both.

The speech model writes German terms in Arabic letters, and differently each time («الاوسلندا», «للاوسلندر»,
«شبير كونتو», «اليونيسيست»), while the knowledge base and the students' own typing use the German spelling
(Ausländerbehörde, Sperrkonto, uni-assist). A heard word is reduced to a consonant skeleton (vowel letters dropped,
letters that German sounds are written with merged: ق غ ج ك -> G, س ص ز ث -> S ...) and compared with the skeletons
of a few spellings of each term; up to four neighbouring words are also tried joined, for compounds heard as
several words. A word that is common in the knowledge base is never changed unless it is one of the listed
spellings, so ordinary Arabic words are left alone. Terms students usually type in Arabic (فيزا، جوته، شباركاسه،
ترمين) are not listed.

The student sees the result in the text box and can still change it; it is applied before anything is sent.
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter

# canonical spelling (as the knowledge base writes it): spellings heard or typed in Arabic letters
TERMS: dict[str, list[str]] = {
    "Ausländerbehörde": ["اوسلندر", "اوسلاندر", "اوسلندا", "اوسلاندا", "اوسليندر", "اوسلنده", "اوزلندر",
                         "اوسلندربيهورده", "اوسلاندربيهورده", "اوسلايندربيهورده", "اوسلندر بيهورده"],
    "Sperrkonto": ["شبيركونتو", "شبير كونتو", "اشبيركونتو", "سبيركونتو", "شبيرر كونتو", "شبيركنتو", "شباركونتو"],
    "Blocked Account": ["بلوكد اكاونت", "بلوكت اكاونت", "بلوك اكاونت", "بلوكد اكونت"],
    "Anmeldung": ["انملدونق", "انميلدونق", "انميلدونغ", "انملدونغ", "انملدنغ", "انمالدونق", "انمولدونق"],
    "Abmeldung": ["ابملدونق", "ابميلدونق", "ابملدونغ", "ابميلدونغ"],
    "Ummeldung": ["اوملدونق", "اوميلدونق", "اوملدونغ"],
    "Studienkolleg": ["شتودينكوليج", "شتودين كوليج", "ستودين كوليج", "شتودينكوليغ", "ستودينكوليغ", "ستودينكولك",
                      "شتودين كولج", "شتوديين كوليج", "كوليج", "كوليجا", "كوليغ", "كولج"],
    "uni-assist": ["يوني اسيست", "يونياسيست", "يونيسيست", "يوني اسست", "يونيسست"],
    "Aufenthaltstitel": ["اوفنتهالتستيتل", "اوفينتهالتستيتل", "اوفنتهالت تيتل", "اوفنتهالتس تيتل",
                         "اوفينت هالت تيتل"],
    "Aufenthaltserlaubnis": ["اوفنتهالتسيرلاوبنس", "اوفنتهالتس ارلاوبنس", "اوفينتهالتس ايرلاوبنس"],
    "Fiktionsbescheinigung": ["فكتسيون", "فيكتسيون", "فيكتسيونس", "فكسيون", "فيكسيون", "فيكتسيونسبيشاينيقونق",
                              "فيكتسيونس بيشاينيقونق"],
    "Bürgeramt": ["بيرقرامت", "بيرغرامت", "بورقرامت", "بيرجر امت", "بورغر امت", "بيرقر امت", "بيرغر امت"],
    "Rathaus": ["راتهاوس", "رات هاوس", "راتهوس"],
    "Standesamt": ["شتاندسامت", "شتاندس امت", "ستاندسامت", "شتاندز امت"],
    "Finanzamt": ["فينانتسامت", "فينانس امت", "فينانز امت", "فينانتس امت"],
    "Agentur für Arbeit": ["اقينتور فور اربايت", "اجنتور فير اربايت", "اغينتور فور اربايت", "اقنتور فير اربيت"],
    "Jobcenter": ["جوب سنتر", "جوبسنتر", "جوب سينتر", "جوب سنتا"],
    "Krankenkasse": ["كرانكنكاسه", "كرانكن كاسه", "كرانكين كاسا", "كرنكن كاسه", "كرانكن كاسا"],
    "Krankenversicherung": ["كرانكنفيرزيشرونق", "كرانكن فيرزيشرونق", "كرانكن فرزيخرونق"],
    "Werkstudent": ["فيركشتودنت", "فيرك شتودنت", "ويرك ستيودنت", "فيركستودنت", "فيرك ستودنت", "فيرك شتودينت"],
    "Ausbildung": ["اوسبيلدونق", "اوسبيلدونغ", "اوسبلدونق", "اوسبلدنغ", "اوسبيلدونج", "اوسبيلدنق", "اوسبلدونغ"],
    "Weiterbildung": ["فايتربيلدونق", "فايتر بيلدونق", "فايتربلدونغ"],
    "Verpflichtungserklärung": ["فيربفليشتونقسيركليرونق", "فيربفليشتونقس ايركليرونق", "فيربفلشتونغس اركليرونغ",
                                "فربفلختونقس اركليرونق"],
    "Chancenkarte": ["شانسنكارته", "شانسن كارته", "شانسن كارتا", "شانسناكارتي", "شانسن كارت"],
    "Blue Card": ["بلو كارد", "بلوكارد", "بلو كارت", "بلوكارت", "بلاو كارتا", "بلاوكارتا", "بلاوه كارته"],
    "Kindergeld": ["كيندرقيلد", "كندرجلد", "كيندر قيلد", "كيندرغيلد"],
    "Elterngeld": ["التيرنقيلد", "الترن قيلد", "التيرن غيلد"],
    "Arbeitslosengeld": ["اربايتسلوزنقيلد", "اربايتس لوزن قيلد", "اربايتسلوزن غيلد"],
    "Rundfunkbeitrag": ["روندفونك بايتراق", "روندفونكبايتراغ", "روندفونكبايتراق", "رونفونك بايتراغ"],
    "Mietvertrag": ["ميتفيرتراق", "ميت فيرتراغ", "ميتفرتراغ"],
    "Hausarzt": ["هاوس ارتست", "هاوسارتست", "هاوس ارزت"],
    "Exmatrikulation": ["اكسماتريكولاتسيون", "اكس ماتريكولاتسيون", "ايكسماتريكولاتسيون"],
    "Immatrikulation": ["اماتريكولاتسيون", "ايماتريكولاتسيون", "اماتريكولاشن"],
    "Beglaubigung": ["بيقلاوبيقونق", "بقلاوبيقونق", "بيجلاوبيجونج", "بيغلاوبيغونغ"],
    "Meldebescheinigung": ["ميلدبيشاينيقونق", "ميلده بيشاينيقونق", "ميلدبشاينيغونغ"],
    "Feststellungsprüfung": ["فيستشتيلونقس بروفونق", "فيست شتيلونقس بروفونق", "فيستشتيلونغسبروفونغ"],
    "Einbürgerung": ["اينبيرقرونق", "انبيرغرونغ", "اينبورقرونق", "اينبيرغرونغ"],
    "Niederlassungserlaubnis": ["نيدرلاسونقس ارلاوبنس", "نيدرلاسونقسيرلاوبنس", "نيدرلاسونغس ايرلاوبنس"],
    "Familiennachzug": ["فاميليين ناختسوق", "فاميلين ناخ تسوق", "فاميلين ناختسوك", "فاميليان ناختسوغ"],
    "Anerkennung": ["انركنونق", "انيركنونق", "انركينونق", "انيركينونغ", "انيركنونغ"],
    "Apostille": ["ابوستيل", "ابوستيلا", "ابوستيله"],
    "Abitur": ["ابيتور", "ابيتوغ"],
    "BAföG": ["بافوق", "بافوغ", "بافوج", "بافيك"],
    "TestDaF": ["تست داف", "تيست داف", "تستداف", "تيستداف"],
    "IELTS": ["ايلتس", "ايلتز", "ايلز"],
    "TOEFL": ["توفل", "توفيل"],
    "Fintiba": ["فينتيبا", "فنتيبا"],
    "Expatrio": ["اكسباتريو", "اكسبتريو", "اكسباتريوو"],
    "Coracle": ["كوراكل", "كوريكل"],
    "Revolut": ["ريفولوت", "ريفوليوت"],
    "Deutschlandticket": ["دويتشلاند تيكت", "دويتشلاندتيكت", "دوتشلاند تكت"],
}

# Sudanese spellings of words the recognizer writes the Egyptian or standard way. Kept only where the group mostly
# types the Sudanese form (كتير 93%, اكتر 86%, انو 76%, لانو 69%, ايوا 64%, قالو 63%, عندو 61%) and the rule
# removed errors on both dev sets (Sudanese TV corpus, Omnilingual corpus); «ده»→«دا» and «-وا»→«-و» were left
# out because the corpus transcribers themselves write «ده» and «-وا».
_W, _E = r"(?<![\w])", r"(?![\w])"
SPELLING = [(re.compile(_W + pat + _E), rep) for pat, rep in [
    (r"([اأإ])يوه", r"\1يوا"),
    (r"([وف]?)عنده", r"\1عندو"),
    (r"([وف]?)ل([اأ])نه", r"\1ل\2نو"),
    (r"([وف]?)([اأإ])نه", r"\1\2نو"),
    (r"([وف]?)قالوا", r"\1قالو"),
    (r"([وف]?)(ا?)كثير(ه|ة|ين|ات)?", r"\1\2كتير\3"),
    (r"([وف]?)([اأ])كثر", r"\1\2كتر"),
    (r"([وفب]?)(ال)?([اإ]?)ثنين", r"\1\2\3تنين"),
    (r"([وف]?)(ال)?ثلاث(ه|ة|ين|ات)?", r"\1\2تلات\3"),
    (r"([وف]?)(ال)?ثاني(ه|ة)?", r"\1\2تاني\3"),
    (r"([وف]?)كذا", r"\1كدا"),
    (r"([وف]?)ذاك", r"\1داك"),
    (r"([وف]?)ذلك", r"\1داك"),
]]


def sudanese_spelling(text: str) -> str:
    for rx, rep in SPELLING:
        text = rx.sub(rep, text)
    return text


# clitics in front of a word: «و» and, «ف» so, «ب» in/with, «ل» to, «ك» like, «ال» the
_PREFIXES = ("وبال", "فبال", "وال", "فال", "بال", "كال", "لل", "ال", "و", "ف", "ب", "ل")
_KEEP = {"وبال": "وب", "فبال": "فب", "وال": "و", "فال": "ف", "بال": "ب", "كال": "ك", "لل": "ل", "ال": ""}
_DIACRITICS = re.compile("[\u064B-\u065F\u0670\u0640]")
_NORM = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ة": "ه", "ؤ": "و", "ئ": "ي"})
_SKEL = {**dict.fromkeys("اويىءئؤعه", ""), **dict.fromkeys("قغجكگ", "G"), **dict.fromkeys("تط", "T"),
         **dict.fromkeys("دض", "D"), **dict.fromkeys("سصزثذظ", "S"), "ش": "X", **dict.fromkeys("فڤ", "F"),
         **dict.fromkeys("بپ", "B"), **dict.fromkeys("حخ", "H"), "ل": "L", "م": "M", "ن": "N", "ر": "R"}
_ARABIC_WORD = re.compile(r"^[\u0621-\u064A\u0660-\u0669\u064B-\u065F\u0670\u0640]+$")
MAX_JOIN = 4


def _norm(w: str) -> str:
    return _DIACRITICS.sub("", unicodedata.normalize("NFKC", w)).translate(_NORM)


def skeleton(word: str) -> str:
    return "".join(_SKEL.get(c, "") for c in _norm(word))


def _splits(word: str) -> list[tuple[str, str]]:
    """(prefix, rest) for every clitic prefix the word starts with, and ("", word)."""
    out = [("", word)]
    for p in _PREFIXES:
        if word.startswith(p) and len(word) - len(p) >= 3:
            out.append((p, word[len(p):]))
    return out


def _close(a: str, b: str, limit: int) -> bool:
    """Edit distance <= limit (early exit)."""
    if abs(len(a) - len(b)) > limit:
        return False
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
        if min(cur) > limit:
            return False
        prev = cur
    return prev[-1] <= limit


class DomainFixer:
    def __init__(self, vocab: Counter | None = None, common: int = 3, terms: dict[str, list[str]] = TERMS):
        """vocab: word counts of the knowledge base (dialect_fix.build_vocab); a word seen at least `common` times
        there is an ordinary word and is not changed unless it is one of the listed spellings."""
        self.spellings: dict[str, str] = {}          # normalized spelling without spaces -> canonical
        self.keys: dict[str, str] = {}               # skeleton -> canonical
        self.forms: dict[str, set[str]] = {}         # canonical -> its spellings, with and without a prefix
        for canon, forms in terms.items():
            for f in forms:
                joined = _norm(f).replace(" ", "")
                self.spellings[joined] = canon
                if joined[-1] in "اه":   # a final «ا» and «ه» (ة) are written for the same sound: «فنتيبا» = «فنتيبة»
                    self.spellings.setdefault(joined[:-1] + ("ه" if joined[-1] == "ا" else "ا"), canon)
                for _, rest in _splits(joined):
                    self.forms.setdefault(canon, set()).add(rest)
                    sk = skeleton(rest)
                    if len(sk) >= 4:
                        self.keys.setdefault(sk, canon)
        self.common = {_norm(w) for w, c in (vocab or {}).items() if c >= common} - set(self.spellings)

    def _match(self, word: str, fuzzy: bool = True) -> tuple[str, str] | None:
        """(prefix, canonical) if the word (or several words joined) is a spelling of a term."""
        splits = sorted(_splits(word), key=lambda s: -len(s[0]))
        for prefix, rest in splits:
            if rest in self.spellings:
                return prefix, self.spellings[rest]
        if not fuzzy or word in self.common or any(p and rest in self.common for p, rest in splits):
            return None   # an ordinary word, also behind a prefix («بالكارت» = بال + كارت, with the card)
        for prefix, rest in splits:
            sk = skeleton(rest)
            if len(sk) < 5:
                continue
            limit = 2 if len(sk) >= 10 else 1 if len(sk) >= 6 else 0
            cands = [self.keys[sk]] if sk in self.keys else []
            cands += [c for k, c in self.keys.items() if limit and len(k) >= 6 and c not in cands and _close(sk, k, limit)]
            for canon in cands:
                # the consonants agree; the whole spelling must be close too («بروجرامات» programmes has the
                # consonants of «بيرقرامت» Bürgeramt, but not its letters)
                if any(_close(rest, f, 1 if len(f) <= 7 else int(0.35 * len(f))) for f in self.forms[canon]):
                    return prefix, canon
        return None

    def _part_of(self, word: str, canon: str, end: bool) -> bool:
        """The word sounds like the beginning (or the end) of the term: «الشتوديوم» + «كليج» = Studienkolleg,
        «الأوسلندا» + «بيهاردا» = Ausländerbehörde; «دين» + ... or ... + «انتهى» are not part of it."""
        for p, rest in _splits(word):
            if end and p:
                continue
            sk = skeleton(rest)
            for f in self.forms[canon]:
                fs = skeleton(f)
                part = fs[-len(sk):] if end else fs[:len(sk)]
                if len(sk) >= 2 and len(fs) > len(sk) and _close(sk, part, len(sk) // 3):
                    return True
        return False

    def fix(self, text: str, counts: Counter | None = None, changes: list | None = None) -> str:
        """The text with every heard spelling of a listed term replaced by its canonical spelling. `changes`
        collects (heard words, canonical) pairs."""
        words = text.split()
        out, i = [], 0
        while i < len(words):
            hit = None
            for n in range(min(MAX_JOIN, len(words) - i), 0, -1):   # longest join first
                parts = words[i:i + n]
                core = [p.rstrip("،,.؟?!:؛") for p in parts]
                if not all(_ARABIC_WORD.match(c) for c in core):
                    continue
                if n > 1 and not all(skeleton(c) for c in core):
                    continue   # «او», «يا»: no consonants, never part of a term
                # joining ordinary words only on an exact listed spelling («جوب سنتر»), never on a near match
                fuzzy = n == 1 or not any(_norm(c) in self.common for c in core)
                m = self._match(_norm("".join(core)), fuzzy)
                if m and n > 1 and not self._match(_norm("".join(core)), fuzzy=False):
                    same = lambda ws: (self._match(_norm("".join(ws))) or (None, None))[1] == m[1]  # noqa: E731
                    if same(core[1:]) and not self._part_of(_norm(core[0]), m[1], end=False):
                        continue   # the first word is not part of the term
                    if same(core[:-1]) and not self._part_of(_norm(core[-1]), m[1], end=True):
                        continue   # the last word is not part of the term
                if m:
                    hit = (n, m, parts[-1][len(core[-1]):])
                    break
            if hit:
                n, (prefix, canon), trail = hit
                keep = _KEEP.get(prefix, prefix)
                if keep and keep[-1] in "بلفك":
                    keep += "ـ"   # «لـ Ausländerbehörde»: the letter stays joined in writing, the term a word of its own
                out.append((keep + " " if keep else "") + canon + trail)
                if counts is not None:
                    counts[canon] += 1
                if changes is not None:
                    changes.append((" ".join(words[i:i + n]), canon))
                i += n
            else:
                out.append(words[i])
                i += 1
        return " ".join(out)


def fix_transcript(text: str, fixer: DomainFixer | None = None) -> str:
    """Speech-to-text output as the student will see it: Sudanese spellings, then German terms."""
    text = sudanese_spelling(text)
    return fixer.fix(text) if fixer else text
