"""Zolak — Hugging Face Space (free CPU): hybrid retrieval over the community KB + llama.cpp generation.

Environment (Space settings → Variables and secrets):
  HF_TOKEN        secret; read private model/dataset, write feedback
  MODEL_REPO      private model repo holding the GGUF            (e.g. <user>/zolak-models)
  MODEL_FILE      GGUF file name                                 (default zolak-allam-v1-Q4_K_M.gguf, the LoRA fine-tune)
  DATA_REPO       private dataset repo with index/{kb.faiss,kb.jsonl,config.json}
  FEEDBACK_REPO   private dataset repo for 👍/👎 feedback, corrections, shared experiences and voice notes (optional)
Local testing: LOCAL_MODEL=/path/model.gguf LOCAL_INDEX=/path/index python app.py

API (used by the GitHub Pages site via @gradio/client):
  /ask       (question: str, history: list[{"role","content"}]) -> streamed answer text;
             the final chunk contains SOURCES_SEP followed by a short sources line
  /feedback  (question: str, answer: str, rating: "up"|"down") -> "ok"
  /correction (question: str, answer: str, correction: str) -> "ok"   the student's answer to «أها الصح شنو؟» after 👎
  /correction_voice (question, answer, correction: str, audio: file) -> "ok"   the same answer as a voice note
  /experience (text: str, topic: str, when: str, audio: file | None) -> "ok"   «شارك تجربتك»: an experience or a
             correction shared without asking a question, written and/or recorded (contrib.py)
  /transcribe (audio: file) -> {"text"} or {"error"}   «🎤»: a recording (question, experience, correction) as text
             the student checks and edits before sending; done by the private speech Space ASR_SPACE, nothing kept.
             The page now sends only the edited text: /correction_voice and /experience's audio stay for old pages.
FEEDBACK_REPO folders (schemas in the dataset card written by deploy_hf.py):
  data/feedback-*.jsonl        {ts, rating, question, answer, entries: [ids of the 2 retrieved KB entries], model,
                               correction (null unless sent; a voice answer ends with «🎤 voice/<file>»)}
  experiences/experiences-*.jsonl   {ts, id, topic, when, text, audio (voice/<file> or null)}
  voice/<date>-<id>.<ext>      the recordings, until src/ingest/contrib.py has transcribed them (then deleted)
  transcripts/transcripts.jsonl   the anonymized transcripts (written by src/ingest/contrib.py)
"""
from __future__ import annotations

import json
import os
import re
import shutil
import threading
import time
import uuid
from pathlib import Path

# Pin every thread pool BEFORE the libraries load. Inside a container the libraries see all host cores
# (e.g. 384) while the CPU quota is 2: OpenMP (faiss), the tokenizers pool and torch would start hundreds of
# busy-waiting threads and starve llama.cpp (measured: no answer after 8 min instead of ~1 min).
def _available_cpus() -> int:
    """CPUs this process may really use: the container's CFS quota (cgroup v2/v1), else the affinity mask.
    os.cpu_count() reports the host's cores (16 on a Hugging Face cpu-basic Space with a 2-vCPU quota)."""
    try:
        quota, period = open("/sys/fs/cgroup/cpu.max").read().split()[:2]
        if quota != "max":
            return max(1, int(int(quota) / int(period)))
    except (OSError, ValueError):
        pass
    try:
        quota = int(open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read())
        period = int(open("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read())
        if quota > 0:
            return max(1, quota // period)
    except (OSError, ValueError):
        pass
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except AttributeError:
        return os.cpu_count() or 2


_THREADS = os.environ.get("N_THREADS") or str(_available_cpus())
os.environ["N_THREADS"] = _THREADS
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ.setdefault(_var, _THREADS)
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import gradio as gr
from huggingface_hub import hf_hub_download, snapshot_download

from contrib import (MAX_VOICE_BYTES, MIN_TEXT, MIN_VOICE_BYTES, DailyBytes, RateLimit, clean_text, clean_topic,
                     clean_when, client_key, correction_with_voice, experience_row, feedback_scheduler, sniff_audio,
                     voice_name)
from asr_fix import DomainFixer, fix_transcript
from throttle import Throttle, is_throttled
from dialect_fix import build_vocab, sudanize_text
from prompts import build_messages, guard_links
from retriever import HybridRetriever, accepted_suggestion, retrieval_query

TOKEN = os.environ.get("HF_TOKEN")
# BACKEND: "zerogpu" = full-precision model with PyTorch on Hugging Face ZeroGPU (included in PRO, quota-based)
#          "llamacpp" = 4-bit GGUF on CPU (any machine)
BACKEND = os.environ.get("BACKEND", "llamacpp")
MODEL_REPO = os.environ.get("MODEL_REPO", "")
MODEL_FILE = os.environ.get("MODEL_FILE", "zolak-allam-v2-Q4_K_M.gguf")     # llamacpp
MODEL_SUBDIR = os.environ.get("MODEL_SUBDIR", "zolak-allam-v2")             # zerogpu (safetensors folder)
DATA_REPO = os.environ.get("DATA_REPO", "")
FEEDBACK_REPO = os.environ.get("FEEDBACK_REPO", "")
N_THREADS = int(_THREADS)
try:  # torch's own pools (intra-op and inter-op) follow the same limit
    import torch
    torch.set_num_threads(N_THREADS)
    torch.set_num_interop_threads(1)
except (ImportError, RuntimeError):
    pass
# Always the 2 most relevant group entries (no similarity cut-off): the model answers ONLY from them and says so
# when they don't cover the question.
TOP_K, MAX_TOKENS, HISTORY_TURNS = 2, 220, 2
SOURCES_SEP = "\n\n---\n"
# greetings / thanks: no retrieval, so the reply doesn't quote unrelated group entries
SMALLTALK_RE = re.compile(
    r"^(?:(?:ال)?سلام(?: عليكم)?(?: ورحمة الله(?: وبركاته)?)?|مرحب[اًا]?|هلا|اهلين|أهلين|اهلا|أهلا|كيفك|كيف الحال|"
    r"صباح الخير|مساء الخير|شكرا(?: جزيلا)?|شكراً|مشكور|تسلم|يسلمو|الله يديك العافية|hi|hello|hey|thanks?|thank you|"
    r"ok|okay|تمام|طيب|اوكي)[\s!.،؟?🙏❤️👍😊]*$", re.IGNORECASE)

# ---------------------------------------------------------------- load
t0 = time.time()
index_dir = os.environ.get("LOCAL_INDEX") or str(
    Path(snapshot_download(DATA_REPO, repo_type="dataset", allow_patterns=["index/*"], token=TOKEN)) / "index")
retriever = HybridRetriever(index_dir)   # embedder stays on CPU: GPU quota is spent only on generation
# words of the knowledge base: the dialect normalizer strips Egyptian «ما ...ش» only around known stems
VOCAB = build_vocab([" ".join([r["question"], r["answer"], *r.get("facts", [])]) for r in retriever.records])
ASR_FIX = DomainFixer(VOCAB)   # German terms in transcripts and questions, spelled as the knowledge base spells them

THROTTLE = Throttle()


def _restart_self() -> None:
    time.sleep(3)   # let the reply that noticed it go out first
    try:
        from huggingface_hub import HfApi
        HfApi(token=TOKEN).restart_space(os.environ["SPACE_ID"])
    except Exception as e:
        print(f"self-restart failed: {type(e).__name__}: {e}", flush=True)


def note_throttled(where: str) -> None:
    """A call to a worker was refused with «429 Too Many Requests» (see throttle.py): restart this Space when that
    has gone on for 5 minutes (and the Space has run for 10)."""
    print(f"{where}: refused by the proxy (429)", flush=True)
    if THROTTLE.hit() and TOKEN and os.environ.get("SPACE_ID"):
        print("calls to the workers keep being refused: restarting this Space", flush=True)
        threading.Thread(target=_restart_self, daemon=True).start()
if BACKEND == "zerogpu":
    from threading import Thread

    import spaces
    from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

    model_dir = os.environ.get("LOCAL_MODEL") or str(
        Path(snapshot_download(MODEL_REPO, allow_patterns=[f"{MODEL_SUBDIR}/*"], token=TOKEN)) / MODEL_SUBDIR)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    hf_model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.bfloat16)
    hf_model.to("cuda")  # on ZeroGPU the weights move to the GPU when one is attached to a call

    @spaces.GPU(duration=60)
    def generate(msgs: list[dict]):
        ids = tokenizer.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to("cuda")
        streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
        kwargs = dict(input_ids=ids, attention_mask=torch.ones_like(ids), streamer=streamer, max_new_tokens=MAX_TOKENS,
                      do_sample=False, repetition_penalty=1.1)
        Thread(target=hf_model.generate, kwargs=kwargs).start()
        yield from streamer
elif BACKEND == "remote":
    # Generation runs in the private ZeroGPU worker Space (space_gpu/). Calling it with the owner's token makes
    # GPU time count against the owner's PRO quota instead of each anonymous visitor's tiny quota.
    import httpx
    from gradio_client import Client

    GPU_SPACE = os.environ.get("GPU_SPACE", "ibrahimssd11/zolak-gpu")
    # A call that hangs (e.g. the worker went to sleep and the cached client is stale) would hold one of the queue's
    # slots forever and make every later visitor wait. Give up, reconnect and let answer() retry once.
    FIRST_CHUNK_S, TOTAL_S = 120, 210
    _gpu = {"client": None}

    def _gpu_client():
        if _gpu["client"] is None:
            _gpu["client"] = Client(GPU_SPACE, hf_token=TOKEN, verbose=False)
        return _gpu["client"]

    _wake: dict[str, float] = {}

    def wake_worker(force: bool = False, space: str = GPU_SPACE) -> str:
        """Restart a worker Space if Hugging Face put it to sleep (the pings below do not always prevent that; a
        sleeping private Space answers "Could not fetch config" instead of waking up). Restarting costs no GPU
        quota. At most once every 5 minutes per Space. Returns the stage seen."""
        from huggingface_hub import HfApi
        try:
            api = HfApi(token=TOKEN)
            stage = api.get_space_runtime(space).stage
            if stage in ("SLEEPING", "PAUSED", "STOPPED", "RUNTIME_ERROR") and \
                    (force or time.time() - _wake.get(space, 0.0) > 5 * 60):
                _wake[space] = time.time()
                api.restart_space(space)
                print(f"{space} was {stage}: restart requested", flush=True)
            return stage
        except Exception as e:
            print(f"wake check failed: {type(e).__name__}: {e}", flush=True)
            return "UNKNOWN"

    def _keep_awake():
        """Every 15 min: wake the workers if they sleep, and ping them so they stay awake (a cold start reloads a
        14 GB model). The ping only reaches the web server; no GPU is attached, so it costs no ZeroGPU quota."""
        while True:
            for space in filter(None, (GPU_SPACE, os.environ.get("ASR_SPACE", ""))):
                wake_worker(space=space)
                url = "https://" + space.replace("/", "-").replace(".", "-").lower() + ".hf.space"
                try:
                    r = httpx.get(f"{url}/config", headers={"Authorization": f"Bearer {TOKEN}"}, timeout=120)
                    if r.status_code == 429:   # counts towards the self-restart; a 200 here does not clear it
                        # which limit it is (Hugging Face names it in these headers); no tokens or user data in them
                        info = {k: v for k, v in r.headers.items()
                                if k.lower().startswith(("ratelimit", "retry-after", "x-error", "x-request-id"))}
                        print(f"429 from {space}: {info} {r.text[:200]!r}", flush=True)
                        note_throttled(f"keep-awake ping {space}")
                except Exception as e:
                    print(f"keep-awake ping {space} failed: {type(e).__name__}: {e}", flush=True)
            time.sleep(5 * 60 if THROTTLE.since is not None else 15 * 60)   # refused: check again sooner

    threading.Thread(target=_keep_awake, daemon=True).start()

    def generate(msgs: list[dict]):
        try:
            job = _gpu_client().submit(json.dumps(msgs, ensure_ascii=False), api_name="/generate")
            prev, t0 = "", time.time()
            while True:
                outs = job.outputs()
                out = outs[-1] if outs else ""
                if out and len(out) > len(prev):
                    yield out[len(prev):]
                    prev = out
                if job.done():
                    break
                waited = time.time() - t0
                if (not prev and waited > FIRST_CHUNK_S) or waited > TOTAL_S:
                    job.cancel()
                    raise TimeoutError(f"GPU worker sent {'no answer' if not prev else 'no end'} in {waited:.0f}s")
                time.sleep(0.2)
            outs = job.outputs()
            out = outs[-1] if outs else ""
            if out and len(out) > len(prev):
                yield out[len(prev):]
                prev = out
            if not prev and job.exception() is not None:
                raise job.exception()
        except Exception:
            _gpu["client"] = None   # reconnect next time (a restarted worker has a new session)
            raise
else:
    from llama_cpp import Llama

    model_path = os.environ.get("LOCAL_MODEL") or hf_hub_download(MODEL_REPO, MODEL_FILE, token=TOKEN)
    llm = Llama(model_path=model_path, n_ctx=4096, n_threads=N_THREADS, n_batch=512, verbose=False)
    is_qwen3 = "qwen3" in Path(model_path).name.lower()

    def generate(msgs: list[dict]):
        if is_qwen3:
            msgs[-1]["content"] += " /no_think"
        for chunk in llm.create_chat_completion(messages=msgs, stream=True, temperature=0.0,
                                                max_tokens=MAX_TOKENS, repeat_penalty=1.1):
            delta = chunk["choices"][0]["delta"].get("content")
            if delta:
                yield delta

print(f"loaded {BACKEND} model + {len(retriever.records)} KB records in {time.time() - t0:.0f}s (threads={N_THREADS})")
# Shown only when the error really says the ZeroGPU quota is used up; a refused call (429) gets THROTTLED and every
# other failure WAKING.
BUSY = "⏳ زولك عليه ضغط شديد هسي (حصة الـ GPU اليومية خلصت). جرب تاني بعد شوية."
THROTTLED = "⏳ زولك عليه زحمة هسي وما قدر يرد. جرب تاني بعد دقيقتين."
WAKING = "⏳ زولك كان نايم وبيصحى هسي 😴 جرب تاني بعد دقيقة."

# A local copy of the private feedback dataset's folders (see the docstring); the scheduler pushes new and grown
# files every 10 minutes and then removes the pushed recordings from this disk. Each replica writes its own files.
FEEDBACK_DIR = Path("feedback")
REPLICA = uuid.uuid4()
FEEDBACK_FILE = FEEDBACK_DIR / "data" / f"feedback-{REPLICA}.jsonl"
EXPERIENCE_FILE = FEEDBACK_DIR / "experiences" / f"experiences-{REPLICA}.jsonl"
for _sub in ("data", "experiences", "voice"):
    (FEEDBACK_DIR / _sub).mkdir(parents=True, exist_ok=True)
scheduler = None
if FEEDBACK_REPO and TOKEN:
    scheduler = feedback_scheduler(repo_id=FEEDBACK_REPO, repo_type="dataset", folder_path=FEEDBACK_DIR,
                                   path_in_repo="", allow_patterns=["data/*.jsonl", "experiences/*.jsonl", "voice/*"],
                                   every=10, private=True, token=TOKEN)
# the scheduler reads the files under this lock: a row or a recording is never pushed half written
WRITE_LOCK = scheduler.lock if scheduler else threading.Lock()
CONTRIB_LIMIT = RateLimit(n=12, window=3600)   # experiences + voice notes per visitor and hour
VOICE_BUDGET = DailyBytes(300 * 1024 * 1024)   # recordings per day and replica


# ---------------------------------------------------------------- core
def _clean_history(history: list | None) -> list[dict]:
    msgs = []
    for m in (history or [])[-2 * HISTORY_TURNS:]:
        if isinstance(m, dict) and m.get("role") in ("user", "assistant") and isinstance(m.get("content"), str):
            msgs.append({"role": m["role"], "content": m["content"].split(SOURCES_SEP)[0][:1500]})
    return msgs


# the model's refusal opening ("للأسف ما لقيت نقاش في القروب ...")
NOT_FOUND_RE = re.compile(r"^\W*(?:للأسف|معليش|والله)?[،,!\s]*ما (?:لقيت|لقينا|في) (?:أي )?(?:نقاش|تجارب|معلومات?)")


def _sources_line(recs: list[dict], answer_text: str = "") -> str:
    if not recs:
        return ""
    if NOT_FOUND_RE.match(answer_text.strip()):   # the model said the group never discussed it
        return "ℹ️ ما لقيت نقاش في القروب عن السؤال دا."
    parts = []
    for r in recs:
        if r.get("source") in ("summary", "guide"):
            a, b, n = r["date_from"][:7], r["date"][:7], r["n_discussions"]
            kind = "ملخص" if r["source"] == "summary" else "دليل من"
            parts.append((f"{kind} نقاشين" if n == 2 else f"{kind} {n} نقاشات") + (f" ({b})" if a == b else f" ({a} → {b})"))
        else:
            parts.append(f"نقاش {r['date'][:7]}")
    return "📅 من القروب: " + "، ".join(parts) + " — المعلومات بتتغير، اتأكد من الجهات الرسمية."


def _clean(text: str, recs: list[dict], final: bool = False) -> str:
    """Sudanese dialect forms («ما فيش» -> «ما في», «هذا» -> «دا», ...) and only links from the retrieved entries."""
    return guard_links(sudanize_text(text, VOCAB), recs, final=final)


def answer(question: str, history: list | None = None):
    question = re.sub(r"\s+", " ", (question or "")).strip()[:1000]
    if not question:
        yield "اكتب سؤالك 🙂"
        return
    question = ASR_FIX.fix(question)   # «الأنملدونق» -> «Anmeldung»: the KB and the search know the German spelling
    hist = _clean_history(history)
    # «ايوه» to the topic the last answer offered: search for that topic (with the question that led to the offer,
    # which finds the entries the offer came from more often) and ask the model about it
    topic = accepted_suggestion(question, hist)
    asked = f"كلمني عن {topic}" if topic else question
    if topic:
        prev = next((m["content"] for m in reversed(hist) if m["role"] == "user"), "")
        recs = retriever.top_entries(f"{prev} {topic}".strip(), k=TOP_K)
    else:  # a follow-up («بالنسبه للاهلي لازم؟») is searched together with the previous question
        recs = [] if SMALLTALK_RE.match(question) else \
            retriever.top_entries(retrieval_query(question, hist, standalone=retriever.is_standalone), k=TOP_K)
    print(f"retrieved: {[r['id'] for r in recs]}{' (suggested topic)' if topic else ''}", flush=True)
    msgs = build_messages(asked, recs, hist)
    text = ""
    for attempt in (1, 2):
        try:
            for piece in generate(msgs):
                text += piece
                yield _clean(text, recs)
            THROTTLE.ok()
            break
        except Exception as e:  # ZeroGPU: quota used up or no GPU free right now (never billed)
            print(f"generation error (attempt {attempt}): {type(e).__name__}: {e}", flush=True)
            quota = "quota" in str(e).lower()
            throttled = is_throttled(e)
            if attempt == 1 and not quota and not text:
                time.sleep(2)
                continue
            if throttled:   # the worker is awake; the proxy refused the call before it got there
                note_throttled("generation")
            elif not quota and BACKEND == "remote":
                wake_worker()
            # every final message ends with SOURCES_SEP so the web page knows the answer is complete
            msg = BUSY if quota else THROTTLED if throttled else WAKING
            yield (_clean(text, recs, final=True) + "\n\n" if text else "") + msg + SOURCES_SEP + "⏳"
            return
    text = _clean(text.strip(), recs, final=True)
    yield text + SOURCES_SEP + _sources_line(recs, text)


MODEL_NAME = MODEL_SUBDIR if BACKEND in ("zerogpu", "remote") else MODEL_FILE


def _append(path: Path, row: dict) -> None:
    """Append one row to one of this replica's files; the CommitScheduler pushes it to the private dataset."""
    with WRITE_LOCK:
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _log_feedback(row: dict) -> None:
    _append(FEEDBACK_FILE, row)


def _feedback_row(question: str, answer_text: str, rating: str) -> dict:
    question = re.sub(r"\s+", " ", (question or "")).strip()[:1000]
    try:  # retrieval is deterministic: these are the 2 entries the answer was written from (for later training)
        entries = [] if not question or SMALLTALK_RE.match(question) else \
            [r["id"] for r in retriever.top_entries(question, k=TOP_K)]
    except Exception as e:
        print(f"feedback retrieval failed: {type(e).__name__}: {e}", flush=True)
        entries = []
    # always the same columns in the same order: the dataset viewer needs one schema across all files
    return {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "rating": rating, "question": question,
            "answer": (answer_text or "")[:3000], "entries": entries, "model": MODEL_NAME, "correction": None}


def feedback(question: str, answer_text: str, rating: str) -> str:
    if rating not in ("up", "down"):
        return "ignored"
    _log_feedback(_feedback_row(question, answer_text, rating))
    return "ok"


def correction(question: str, answer_text: str, correction_text: str) -> str:
    """After 👎 the page asks «أها الصح شنو؟»; the student's correction is kept with the question, the wrong
    answer and the retrieved entries. It is raw user text: anonymize it before any training use."""
    correction_text = (correction_text or "").strip()[:2000]
    if not correction_text:
        return "ignored"
    row = _feedback_row(question, answer_text, "down")
    row["correction"] = correction_text
    _log_feedback(row)
    return "ok"


ON_SPACE = bool(os.environ.get("SPACE_ID"))   # behind Hugging Face's proxy


def _visitor(request: gr.Request | None) -> str | None:
    if request is None:
        return None
    headers = {k.lower(): v for k, v in dict(request.headers).items()}
    if ON_SPACE and "x-forwarded-for" not in headers:
        print("no X-Forwarded-For: no per-visitor limit for this request", flush=True)
    return client_key(headers, request.client.host if request.client else None, behind_proxy=ON_SPACE)


def _save_voice(audio_path: str | None) -> tuple[str | None, str]:
    """Keep an uploaded recording in voice/. Returns (its path in the dataset, "ok") or (None, why not)."""
    if not audio_path:
        return None, "none"
    src = Path(audio_path)
    try:
        size = src.stat().st_size
        with src.open("rb") as f:
            ext = sniff_audio(f.read(16))
        if size < MIN_VOICE_BYTES:
            return None, "empty"
        if size > MAX_VOICE_BYTES:
            return None, "too_big"
        if not ext:
            return None, "not_audio"
        if not VOICE_BUDGET.take(size):
            return None, "busy"
        name = voice_name(ext)
        with WRITE_LOCK:
            shutil.copyfile(src, FEEDBACK_DIR / name)
        print(f"voice note saved: {name} ({size // 1024} KB)", flush=True)
        return name, "ok"
    except OSError as e:
        print(f"voice note failed: {type(e).__name__}: {e}", flush=True)
        return None, "error"
    finally:
        try:   # the upload's copy in Gradio's cache: keep the voice in one place only
            src.unlink(missing_ok=True)
        except OSError:
            pass


def correction_voice(question: str, answer_text: str, correction_text: str, audio: str | None,
                     request: gr.Request = None) -> str:
    """«أها الصح شنو؟» answered with a voice note (and maybe text): a correction row in data/ like the written ones;
    the correction text ends with «🎤 voice/<file>»."""
    if not audio:
        return correction(question, answer_text, correction_text)
    if not CONTRIB_LIMIT.allow(_visitor(request)):
        return "limit"
    name, why = _save_voice(audio)
    if not name:   # the recording was refused: keep the typed part, if any
        if (correction_text or "").strip():
            correction(question, answer_text, correction_text)
            return "ok_text"
        return why
    row = _feedback_row(question, answer_text, "down")
    row["correction"] = correction_with_voice((correction_text or "").strip()[:2000], name)
    _log_feedback(row)
    return "ok"


ASR_SPACE = os.environ.get("ASR_SPACE", "")
ASR_LIMIT = RateLimit(n=30, window=3600)   # recordings to text per visitor and hour
ASR_DAILY = DailyBytes(400)                 # ... and per day in all (counted, not bytes): the GPU quota is shared
_asr = {"client": None}


def transcribe(audio: str | None, request: gr.Request = None) -> dict:
    """«🎤»: a recording -> text that the student checks and edits on the page before sending it. The private speech
    Space does the work; Sudanese spellings and German terms are set right here (asr_fix). The recording is deleted
    here and there, nothing about it is kept."""
    try:
        if not audio:
            return {"error": "empty"}
        size = Path(audio).stat().st_size
        with open(audio, "rb") as f:
            kind = sniff_audio(f.read(16))
        if size < MIN_VOICE_BYTES:
            return {"error": "empty"}
        if size > MAX_VOICE_BYTES or not kind:
            return {"error": "not_audio"}
        if not ASR_SPACE:
            return {"error": "off"}
        if not ASR_LIMIT.allow(_visitor(request)):
            return {"error": "limit"}
        if not ASR_DAILY.take(1):
            return {"error": "busy"}
        from gradio_client import Client, handle_file
        try:
            if _asr["client"] is None:
                _asr["client"] = Client(ASR_SPACE, hf_token=TOKEN, verbose=False)
            text = _asr["client"].submit(handle_file(audio), api_name="/transcribe").result(timeout=170)
        except Exception as e:
            _asr["client"] = None   # reconnect next time (a restarted worker has a new session)
            print(f"transcribe failed: {type(e).__name__}: {e}", flush=True)
            if is_throttled(e):
                note_throttled("transcribe")
            elif BACKEND == "remote":
                wake_worker(space=ASR_SPACE)
            return {"error": "asr"}   # the page says «try again shortly, or type»: true for a refused call too
        THROTTLE.ok()
        return {"text": clean_text(fix_transcript(text, ASR_FIX))}
    finally:
        if audio:
            Path(audio).unlink(missing_ok=True)


def experience(text: str, topic: str, when: str, audio: str | None, request: gr.Request = None) -> str:
    """«شارك تجربتك»: an experience (or a correction) shared without asking a question, written and/or recorded.
    Raw user content: transcribe and anonymize before any use."""
    text = clean_text(text)
    if len(text) < MIN_TEXT and not audio:
        return "ignored"
    if not CONTRIB_LIMIT.allow(_visitor(request)):
        return "limit"
    name, why = _save_voice(audio)
    if not name and len(text) < MIN_TEXT:
        return why
    _append(EXPERIENCE_FILE, experience_row(text, clean_topic(topic), clean_when(when), name))
    return "ok" if name or not audio else "ok_text"


# ---------------------------------------------------------------- UI
EXAMPLES = [
    "الحساب المغلق Sperrkonto بفتحو كيف؟",
    "الموافقة الأمنية للفيزا بتاخد قدر شنو؟",
    "جوازي السوداني قرب يخلص وانا في ألمانيا، اجدده وين؟",
    "ممكن اشتغل وانا طالب؟ كم ساعة مسموح؟",
]
HEADER = """## زولك 🇸🇩 — مساعد الطلاب السودانيين في ألمانيا
بيجاوب من تجارب أعضاء قروب «طلاب السودان في ألمانيا» (بعد حذف أي معلومات شخصية).
⚠️ دي تجارب ناس ما استشارة قانونية — اتأكد دايماً من الجهات الرسمية."""

# delete_cache: uploads left in Gradio's cache (normally removed at once by _save_voice) go after an hour
with gr.Blocks(title="Zolak", theme=gr.themes.Soft(), delete_cache=(3600, 3600)) as demo:
    gr.Markdown(HEADER, rtl=True)
    gr.ChatInterface(
        fn=answer, type="messages", examples=EXAMPLES, cache_examples=False,
        chatbot=gr.Chatbot(type="messages", rtl=True, height=480),
        textbox=gr.Textbox(placeholder="اكتب سؤالك هنا…", rtl=True),
    )
    with gr.Row(visible=False):  # API-only endpoints for the GitHub Pages front-end
        q_in, h_in, a_out = gr.Textbox(), gr.JSON(), gr.Textbox()
        fq, fa, fr, f_out = gr.Textbox(), gr.Textbox(), gr.Textbox(), gr.Textbox()
        cq, ca, cc, c_out = gr.Textbox(), gr.Textbox(), gr.Textbox(), gr.Textbox()
        vq, va, vc, v_file, v_out = gr.Textbox(), gr.Textbox(), gr.Textbox(), gr.File(type="filepath"), gr.Textbox()
        et, e_topic, e_when, e_file, e_out = gr.Textbox(), gr.Textbox(), gr.Textbox(), gr.File(type="filepath"), \
            gr.Textbox()
        t_file, t_out = gr.File(type="filepath"), gr.JSON()
    q_in.submit(answer, [q_in, h_in], a_out, api_name="ask")
    fr.submit(feedback, [fq, fa, fr], f_out, api_name="feedback")
    cc.submit(correction, [cq, ca, cc], c_out, api_name="correction")
    vc.submit(correction_voice, [vq, va, vc, v_file], v_out, api_name="correction_voice")
    et.submit(experience, [et, e_topic, e_when, e_file], e_out, api_name="experience")
    t_file.upload(transcribe, t_file, t_out, api_name="transcribe")

demo.queue(default_concurrency_limit=4 if BACKEND == "remote" else 1, max_size=40)

if __name__ == "__main__":
    # CORS: Gradio echoes the caller's origin whenever the server's own host name is not localhost, so the GitHub
    # Pages site can call https://<domain>/ behind the reverse proxy without extra settings.
    # max_file_size: the only uploads are voice notes (3 minutes in the page, MAX_VOICE_BYTES in contrib.py)
    demo.launch(server_name=os.environ.get("HOST", "0.0.0.0"), server_port=int(os.environ.get("PORT", 7860)),
                max_file_size="8mb")
