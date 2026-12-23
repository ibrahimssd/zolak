"""Hybrid retriever shared by the index builder (offline) and the Hugging Face Space (runtime).

dense : BAAI/bge-m3 embeddings, FAISS inner-product (cosine; vectors are normalized)
sparse: BM25 over Arabic-normalized tokens (catches German terms: Sperrkonto, Anmeldung, ...)
fusion: reciprocal-rank fusion (RRF) of question similarity (weight 2), record similarity and BM25

Index directory layout (built by src/rag/build_index.py):
    kb.faiss         dense index of whole records (row i == line i of kb.jsonl)
    kb_q.faiss       dense index of the records' questions only (optional)
    kb.jsonl         the knowledge-base records
    config.json      {"embed_model": ..., "dim": ...}
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

AR_DIACRITICS = re.compile("[ؐ-ًؚ-ٰٟۖ-ۭـ]")
AR_NORMALIZE = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ة": "ه", "ؤ": "و", "ئ": "ي"})
DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "0123456789" * 2)
# very frequent function words (MSA + Sudanese) that only add noise to BM25
STOP = set("""في من على الى إلى عن مع ده دا دي ديل دة هو هي انا انت انتو نحن هم ما لا لو او أو و يا ال الي اللي البي
بتاع بتاعت تبع كدا كده برضو بس عشان علشان ممكن زول شنو كيف وين متين هل كان بكون يكون عندي عندو عندها ليك ليه ليها
the a an of to in on for and or is are be with from at by der die das und ist ein eine""".split())


def normalize_ar(text: str) -> str:
    t = AR_DIACRITICS.sub("", text.translate(DIGITS)).translate(AR_NORMALIZE).lower()
    return re.sub(r"(.)\1{2,}", r"\1\1", t)


def tokenize(text: str) -> list[str]:
    toks = re.findall(r"[^\W_]+", normalize_ar(text))
    out = []
    for t in toks:
        if t in STOP or len(t) < 2:
            continue
        # light Arabic prefix stripping: ال / وال / بال / فال / لل  (keeps the stem searchable)
        t2 = re.sub(r"^(وال|بال|فال|كال|ال|لل)(?=..)", "", t)
        out.append(t2)
    return out


def doc_text(rec: dict) -> str:
    """Text that represents a KB record for both dense and sparse search."""
    return "\n".join([rec["question"], rec["answer"], *rec.get("facts", []), " ".join(rec.get("german_terms", []))])


STANDALONE_SIM = 0.65   # see HybridRetriever.is_standalone


@dataclass
class Hit:
    rec: dict
    score: float                 # fused RRF score (ranking only)
    dense_rank: int | None
    bm25_rank: int | None
    dense_sim: float = 0.0       # cosine similarity question<->record (use for relevance thresholds)


class HybridRetriever:
    def __init__(self, index_dir: str | Path, embed_model=None, device: str = "cpu"):
        import faiss
        from rank_bm25 import BM25Okapi

        d = Path(index_dir)
        self.cfg = json.loads((d / "config.json").read_text())
        self.records = [json.loads(l) for l in (d / "kb.jsonl").open(encoding="utf-8")]
        self.index = faiss.read_index(str(d / "kb.faiss"))
        # question-only index: a student's question is closest to the record's question (FAQ-style matching)
        qpath = d / "kb_q.faiss"
        self.qindex = faiss.read_index(str(qpath)) if qpath.exists() else None
        self.bm25 = BM25Okapi([tokenize(doc_text(r)) for r in self.records])
        # group record id -> summary of its question cluster (a summary consolidates several discussions)
        # (config "summary_swap": false turns this off: in the 2026-12 build the broad summary often replaced the
        #  exact entry and cost 2.5 points of correctness)
        self.summary_of = {m: r for r in self.records if r.get("source") == "summary" for m in r.get("members", [])} \
            if self.cfg.get("summary_swap", True) else {}
        if embed_model is None:
            from sentence_transformers import SentenceTransformer
            embed_model = SentenceTransformer(self.embed_path(), device=device)
        self.embedder = embed_model

    def embed_path(self) -> str:
        """Hub id of the embedder, or a local copy of a fine-tuned one kept in a private model repo
        (config "embed_repo"; LOCAL_EMBED overrides for offline runs)."""
        name = self.cfg["embed_model"]
        if not self.cfg.get("embed_repo"):
            return name
        if os.environ.get("LOCAL_EMBED"):
            return os.environ["LOCAL_EMBED"]
        from huggingface_hub import snapshot_download
        root = snapshot_download(self.cfg["embed_repo"], allow_patterns=[f"{name}/*"], token=os.environ.get("HF_TOKEN"))
        return str(Path(root) / name)

    def embed(self, texts: list[str]):
        return self.embedder.encode(texts, normalize_embeddings=True, convert_to_numpy=True).astype("float32")

    def search(self, query: str, k: int = 3, pool: int = 30, rrf_k: int = 60, qvec=None) -> list[Hit]:
        """RRF over question-similarity (weight 2), whole-record similarity and BM25.
        Hit.dense_sim = max(question sim, record sim), used for the relevance threshold."""
        import numpy as np

        qv = self.embed([query]) if qvec is None else qvec.reshape(1, -1)
        n = min(pool, len(self.records))
        dscores, didx = self.index.search(qv, n)
        dense = [int(i) for i in didx[0] if i >= 0]
        sim = {int(i): float(s) for i, s in zip(didx[0], dscores[0]) if i >= 0}
        qlist: list[int] = []
        if self.qindex is not None:
            qscores, qidx = self.qindex.search(qv, n)
            qlist = [int(i) for i in qidx[0] if i >= 0]
            for i, s in zip(qidx[0], qscores[0]):
                if i >= 0:
                    sim[int(i)] = max(sim.get(int(i), -1.0), float(s))
        bscores = self.bm25.get_scores(tokenize(query))
        sparse = [int(i) for i in np.argsort(-bscores)[:pool] if bscores[i] > 0]
        fused: dict[int, float] = {}
        for weight, ranking in ((2.0, qlist), (1.0, dense), (1.0, sparse)):
            for rank, i in enumerate(ranking):
                fused[i] = fused.get(i, 0) + weight / (rrf_k + rank + 1)
        top = sorted(fused, key=fused.get, reverse=True)[:k]
        missing = [i for i in top if i not in sim]
        if missing:  # BM25-only hits: compute their similarity directly
            vecs = self.index.reconstruct_batch(np.array(missing, dtype="int64"))
            sim.update({i: float(v @ qv[0]) for i, v in zip(missing, vecs)})
        return [Hit(self.records[i], fused[i], dense.index(i) if i in dense else None,
                    sparse.index(i) if i in sparse else None, sim[i]) for i in top]

    def candidates(self, query: str, n: int, exclude_ids: set | frozenset = frozenset()) -> list[dict]:
        """Up to n distinct entries in hybrid-ranking order. A hit that belongs to a summarized cluster is replaced
        by that cluster's summary, and duplicates collapse, so the entries cover different discussions.
        `exclude_ids` hides records (and summaries), e.g. the held-out eval records while building training data."""
        out, seen = [], set()
        for h in self.search(query, k=4 * n + len(exclude_ids)):
            if h.rec["id"] in exclude_ids:
                continue
            rec = self.summary_of.get(h.rec["id"], h.rec)
            if rec["id"] in exclude_ids:
                rec = h.rec
            if rec["id"] not in seen:
                seen.add(rec["id"])
                out.append(rec)
                if len(out) == n:
                    break
        return out

    def top_entries(self, query: str, k: int = 2, exclude_ids: set | frozenset = frozenset()) -> list[dict]:
        """The k entries the chatbot answers from, with no similarity cut-off. With a re-ranker (set_reranker),
        the hybrid top `rerank_top` candidates are re-ordered by a cross-encoder before taking k."""
        if self.reranker is None:
            return self.candidates(query, k, exclude_ids)
        cands = self.candidates(query, max(k, self.rerank_top), exclude_ids)
        if len(cands) <= k:
            return cands
        scores = self.reranker.predict([(query, doc_text(r)) for r in cands], show_progress_bar=False)
        order = sorted(range(len(cands)), key=lambda i: -float(scores[i]))
        return [cands[i] for i in order[:k]]

    reranker = None
    rerank_top = 8

    def is_standalone(self, question: str, min_sim: float = STANDALONE_SIM) -> bool:
        """The question alone closely matches an entry (cosine >= min_sim): a new question, not a follow-up.
        Follow-ups («وكم مدته؟», «بالنسبه للاهلي لازم؟») matched at most 0.56 in a check of 36; short new questions
        have median 0.73."""
        hits = self.search(question, k=1)
        return bool(hits) and hits[0].dense_sim >= min_sim

    def set_reranker(self, model, top: int = 8) -> None:
        """model: a sentence_transformers CrossEncoder (or anything with .predict(pairs)), or None to switch off."""
        self.reranker, self.rerank_top = model, top


# Follow-up questions («بالنسبه للاهلي لازم؟») mean little on their own: search with the previous question too.
FOLLOWUP_RE = re.compile(r"^\W*(?:طيب|طب|بالنسب[ةه]|وكمان|وبرضو|ولو|يعني|ولا|وكيف|وشنو|وكم|وهل|ووين|ومتين|وياتو)"
                         r"(?!\w)")


# The refusal may offer a related topic: «ما لقيت نقاش ... في نقاش عن شروط الجنسية والرسوم لو بيفيدك.»
SUGGEST_RE = re.compile(r"في (?:نقاش|نقاشات|كلام|تجارب)(?: في القروب)? عن (.{3,160}?)[،,]?\s*"
                        r"(?:لو (?:بيفيدك|بتفيدك|بفيدك|يفيدك|تفيدك|داير|دايره|عايز|حابب)|[.؟?!\n]|$)")
# A short «yes / go on» reply to that offer: «ايوه», «تمام جيبها», «واصل», «كلمني عنه», «yes»
YES_RE = re.compile(r"^\W*(?:ايوه|أيوه|ايوا|أيوا|ايو|أيو|اي|إي|ايي|نعم|اكيد|أكيد|تمام|طيب|ماشي|اوكي|أوكي|اوك|حلو|"
                    r"يلا|واصل|كمل|كمّل|جيب|جيبها|جيبو|جيبه|هات|هاتها|هاتو|قول|قولها|اتكلم|كلمني|احكي|احكيلي|"
                    r"وريني|ورّيني|داير|دايره|عايز|بيفيدني|بفيدني|يفيدني|ok|okay|yes|yeah|sure)(?!\w)", re.I)


def accepted_suggestion(question: str, history: list[dict] | None, max_words: int = 6) -> str | None:
    """The topic the last answer offered («في نقاش عن X لو بيفيدك») when the question is a short yes/go-on reply
    to it, else None. The caller then searches for X and asks the model «كلمني عن X»: on its own, «تمام جيبها»
    looks unanswered to the model, which refused again."""
    last = next((m for m in reversed(history or []) if m.get("role") in ("user", "assistant")), None)
    if not last or last["role"] != "assistant" or len(question.split()) > max_words or not YES_RE.match(question):
        return None
    m = SUGGEST_RE.search(last.get("content") or "")
    return m.group(1).strip() if m else None


def retrieval_query(question: str, history: list[dict] | None, max_words: int = 6, standalone=None,
                    max_carry: int = 2) -> str:
    """The text to search with: the question itself, or, when the question is a follow-up (starts with a follow-up
    word, or has at most `max_words` words) and there is a previous user question, the earlier questions of its topic
    + the question. `standalone(question) -> bool` (HybridRetriever.is_standalone) overrides that for a short question
    that is a new question of its own («التأمين الصحي للطلاب ياتو أحسن؟» after a uni-assist question was searched as
    uni-assist + insurance, and the model refused; asked again, the previous question was itself and it answered).

    A follow-up of a follow-up keeps the question that started the topic: «شنو أفضل تأمين للطلاب؟» → «وكم بيكلف في
    الشهر؟» → «طيب والأسرة؟» is searched with all three (with only the previous one, «وكم بيكلف … والأسرة؟», the
    insurance was lost and the model refused). At most `max_carry` earlier questions; an earlier «ايوه» to an offered
    topic counts as that topic."""
    msgs = [m for m in (history or []) if m.get("role") in ("user", "assistant") and m.get("content")]

    def follows(q: str, before: list[dict]) -> bool:
        if not any(m["role"] == "user" for m in before):
            return False
        if not (FOLLOWUP_RE.match(q) or len(q.split()) <= max_words):
            return False
        return not (standalone is not None and standalone(q))

    if not follows(question, msgs):
        return question
    parts, end = [question], len(msgs)
    while len(parts) <= max_carry:
        j = next((i for i in range(end - 1, -1, -1) if msgs[i]["role"] == "user"), None)
        if j is None:
            break
        q, before = msgs[j]["content"], msgs[:j]
        topic = accepted_suggestion(q, before)
        parts.append(topic or q)
        if topic or not follows(q, before):
            break
        end = j
    return " ".join(reversed(parts))
