// Zolak front-end (GitHub Pages) -> chatbot backend (Gradio app) via @gradio/client.
import { Client } from "https://cdn.jsdelivr.net/npm/@gradio/client@1.19.1/dist/index.min.js";

const CONFIG = {
  // Gradio backend: a Hugging Face Space id ("user/space") or a full https URL. Empty = not deployed yet.
  backend: "ibrahimssd11/zolak",
  repo: "https://github.com/ibrahimssd/zolak",
};
const SOURCES_SEP = "\n\n---\n";
const TOPICS = [
  { key: "visa", ico: "✈️", title: "الفيزا والسفارة", hint: "مواعيد، موافقة أمنية، أوراق", q: "الموافقة الأمنية للفيزا بتاخد قدر شنو؟", c: "var(--nile)" },
  { key: "blocked_account", ico: "🏦", title: "الحساب المغلق", hint: "Sperrkonto، تحويل القروش", q: "ممكن أحول مبلغ الحساب المغلق Sperrkonto على دفعات؟", c: "var(--sun)" },
  { key: "residence", ico: "🪪", title: "الإقامة", hint: "Ausländerbehörde، تجديد، Fiktion", q: "كيف أجدد الإقامة في Ausländerbehörde وشنو الأوراق المطلوبة؟", c: "var(--indigo)" },
  { key: "university", ico: "🎓", title: "الجامعة والقبول", hint: "uni-assist، ماستر، معادلة", q: "كيف أقدم ماستر في ألمانيا عن طريق uni-assist؟", c: "var(--palm)" },
  { key: "work", ico: "💼", title: "الشغل", hint: "Werkstudent، Minijob، Ausbildung", q: "ممكن اشتغل وانا طالب؟ كم ساعة مسموح؟", c: "var(--clay)" },
  { key: "housing", ico: "🏠", title: "السكن والتسجيل", hint: "WG، سكن طلاب، Anmeldung", q: "Anmeldung دي شنو وبعملها وين؟", c: "var(--blue-nile)" },
  { key: "passport", ico: "🛂", title: "الجواز السوداني", hint: "تجديد، السفارة السودانية", q: "جوازي السوداني قرب يخلص وانا في ألمانيا، اجدده وين؟", c: "var(--sun)" },
  { key: "insurance", ico: "🩺", title: "التأمين الصحي", hint: "TK، AOK، تأمين طلاب", q: "التأمين الصحي للطلاب ياتو أحسن؟", c: "var(--nile)" },
];

// The Gradio client sends credentialed requests. Hugging Face's edge proxy answers the CORS preflight without
// Access-Control-Allow-Credentials, so browsers block them. The public Space needs no cookies: drop credentials
// for Hugging Face hosts only.
const nativeFetch = window.fetch.bind(window);
window.fetch = (input, init = {}) => {
  const url = typeof input === "string" ? input : input?.url || String(input);
  if (/\.hf\.space\/|huggingface\.co\//.test(url)) init = { ...init, credentials: "omit" };
  return nativeFetch(input, init);
};

const $ = (id) => document.getElementById(id);
const chat = $("chat"), form = $("ask"), q = $("q"), send = $("send"), statusEl = $("status"), notice = $("notice");
let client = null;
let history = [];   // [{role, content}] — last turns go to the backend
let busy = false;

$("src-link").href = CONFIG.repo;

// ---------- helpers
function escapeHtml(s) {
  return s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}
// Minimal, safe formatting: escape first, then lists / line breaks / https links.
function render(text) {
  const lines = escapeHtml(text.trim()).split("\n");
  let html = "", inList = false;
  for (const line of lines) {
    const m = line.match(/^\s*(?:[-•*]|\d+[.)])\s+(.*)$/);
    if (m) { if (!inList) { html += "<ul>"; inList = true; } html += `<li>${m[1]}</li>`; continue; }
    if (inList) { html += "</ul>"; inList = false; }
    html += line ? `${line}<br>` : "<br>";
  }
  if (inList) html += "</ul>";
  // links as small buttons with the site's name («🔗 uni-assist.de») instead of long raw URLs
  return html.replace(/https:\/\/[^\s<]+/g, (m) => {
    const tail = (m.match(/[.,،؛:!?؟)\]]+$/) || [""])[0];
    const url = tail ? m.slice(0, -tail.length) : m;
    let host = url;
    try { host = new URL(url.replace(/&amp;/g, "&")).hostname.replace(/^www\./, ""); } catch (_) { /* keep the URL */ }
    return `<a class="link-btn" href="${url}" target="_blank" rel="noopener nofollow" title="${url}">🔗 ${host}</a>${tail}`;
  });
}
const setStatus = (t) => { statusEl.hidden = !t; statusEl.textContent = t || ""; };
const showNotice = (t) => { notice.hidden = !t; notice.textContent = t || ""; };
const scrollChat = () => { chat.scrollTop = chat.scrollHeight; };

const AVATAR = '<span class="avatar" aria-hidden="true"><svg viewBox="0 0 64 64"><use href="#jebena"/></svg></span>';
// a message bubble in its row (the bot's row also has the jebena avatar); returns the bubble
function addMessage(role, text = "") {
  const row = document.createElement("div");
  row.className = `msg-row ${role}`;
  if (role === "bot") row.innerHTML = AVATAR;
  const el = document.createElement("div");
  el.className = `msg ${role}`;
  if (text) el.textContent = text;
  row.appendChild(el);
  chat.appendChild(row);
  scrollChat();
  return el;
}
// «📅 من القروب: … — المعلومات بتتغير، …»: the date part as a pill, the reminder as small text
function sourcesHtml(sources) {
  const [when, ...rest] = sources.trim().split(" — ");
  return `<div class="sources"><span class="pill">${escapeHtml(when)}</span>` +
    (rest.length ? `<small>${escapeHtml(rest.join(" — "))}</small>` : "") + "</div>";
}
function fillBot(el, full, done) {
  const [body, sources] = full.split(SOURCES_SEP);
  el.innerHTML = render(body || "") + (sources ? sourcesHtml(sources) : "");
  el.classList.toggle("cursor", !done);
}
function addFeedback(el, question, answer) {
  const bar = document.createElement("div");
  bar.className = "actions";
  for (const [rating, icon, label] of [["up", "👍", "مفيد"], ["down", "👎", "ما مفيد"]]) {
    const b = document.createElement("button");
    b.type = "button"; b.textContent = icon; b.title = label; b.setAttribute("aria-label", label);
    b.onclick = async () => {
      bar.querySelectorAll("button").forEach((x) => (x.disabled = true));
      b.classList.add("chosen");
      if (rating === "down") askCorrection(el, question, answer);
      try { await client.predict("/feedback", [question, answer, rating]); } catch (e) { console.warn(e); }
    };
    bar.appendChild(b);
  }
  el.appendChild(bar);
}
// After 👎: ask the student for the right answer; corrections are kept privately to improve the model.
function askCorrection(el, question, answer) {
  const box = document.createElement("form");
  box.className = "correct";
  box.innerHTML = `<label>أها الصح شنو؟</label>
    <textarea rows="2" maxlength="2000" aria-label="الإجابة الصحيحة" placeholder="اكتب التصحيح بالتفصيل: شنو الغلط، والصح من تجربتك، ومتين (الشهر والسنة)… (ما تكتب أسماء أو أرقام تلفونات)"></textarea>
    <div class="rec-slot"></div>
    <div class="row"><button type="submit" class="send-fix">أرسل التصحيح</button><button type="button" class="ghost">تخطي</button></div>
    <small class="form-msg" role="status"></small>`;
  const ta = box.querySelector("textarea"), sendBtn = box.querySelector(".send-fix"), note = box.querySelector(".form-msg");
  const rec = addDictation(box, ta, note);
  ta.addEventListener("input", () => (note.textContent = ""));
  box.querySelector(".ghost").onclick = () => { rec?.cancel(); box.remove(); };
  ta.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); box.requestSubmit(); }
  });
  box.addEventListener("submit", async (e) => {
    e.preventDefault();
    if (sendBtn.disabled) return;
    if (rec?.active()) { await rec.stop(); return; }   // the text first: the student checks it, then sends
    const text = ta.value.trim();
    if (!text) { ta.focus(); return; }
    lockForm(box, true); note.textContent = "";
    try {
      const c = await connect();
      const res = await c.predict("/correction", [question, answer, text]);
      const out = String(res?.data?.[0] ?? "");
      if (!out.startsWith("ok")) throw new Error(out);
      box.replaceWith(doneNote("شكراً يا زول 🙏 تصحيحك حيساعدنا نحسّن زولك."));
    } catch (err) {
      console.warn(err);
      lockForm(box, false);
      note.textContent = sendError(err);
      sendBtn.textContent = "جرب تاني";
    }
  });
  el.appendChild(box);
  ta.focus();
  scrollChat();
}

// ---------- shared by the correction and the «شارك تجربتك» forms
const lockForm = (box, on) => box.querySelectorAll("textarea, select, button").forEach((x) => (x.disabled = on));
const doneNote = (text) => Object.assign(document.createElement("div"), { className: "correct done", textContent: text });
function sendError(err) {
  const why = String(err?.message || "");
  if (why === "limit") return "أرسلت كتير في وقت قصير 🙂 جرب تاني بعد ساعة.";
  return "ما اترسل، في مشكلة في الاتصال. جرب تاني بعد شوية.";
}

// ---------- voice: «🎤» records (opus in webm or ogg; aac in mp4 on Safari), a private speech worker turns the
// recording into text, and the text lands in the box for the student to check and edit before sending. Only the
// text is ever sent with a question, an experience or a correction; the recording is not kept anywhere.
// The client uploads a Blob found in the inputs by itself (its handle_file() throws on a Blob in browsers).
const VOICE_MAX_S = 180, QUESTION_MAX_S = 60;
const CAN_RECORD = Boolean(window.isSecureContext && window.MediaRecorder && navigator.mediaDevices?.getUserMedia);
let activeRec = null;   // the dictation holding the microphone
const mmss = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
const CHECK_TEXT = "✍️ دا كلامك مكتوب: راجعو وعدّل أي حاجة غلط، وبعدها أرسل.";
function transcribeError(why) {
  if (why === "limit") return "سجّلت كتير في وقت قصير: اكتب بدل كدا، أو جرب بعد ساعة.";
  if (why === "busy") return "خدمة الصوت عليها ضغط النهارده: اكتب بدل كدا.";
  if (why === "nothing") return "ما سمعت كلام واضح: جرب تاني وإنت قريب من المايك.";
  if (why === "short") return "التسجيل قصير شديد، جرب تاني.";
  return "ما قدرنا نحوّل صوتك لنص هسي: جرب تاني بعد شوية، أو اكتب.";
}
// «🎤 سجّل بصوتك» in a form's .rec-slot, writing into `ta` and talking through `note`; null where the browser
// cannot record
function addDictation(box, ta, note) {
  const slot = box.querySelector(".rec-slot");
  if (!CAN_RECORD) { slot.remove(); return null; }
  const rec = makeDictation(ta, { say: (t) => { note.textContent = t; } });
  slot.replaceWith(rec.el);
  return rec;
}
// rec.active(): recording or turning it into text. rec.stop(): end the recording; resolves once its text is in
// the box. rec.cancel(): end it and throw it away.
function makeDictation(ta, { maxS = VOICE_MAX_S, compact = false, say = () => {} } = {}) {
  const el = document.createElement("div");
  el.className = compact ? "rec mic" : "rec";
  const rec = { el };
  let mr = null, stream = null, chunks = [], timer = null, t0 = 0, keep = true, busy = false, onDone = null;

  function idle(msg = "") {
    busy = false;
    el.innerHTML = compact
      ? '<button type="button" class="mic-btn" aria-label="قول سؤالك بصوتك" title="قول سؤالك بصوتك">🎤</button>'
      : '<button type="button" class="rec-btn">🎤 سجّل بصوتك</button>' +
        '<small class="rec-note">بنكتب كلامك عشان تراجعو قبل ما ترسل · التسجيل ما بنحفظو</small>';
    el.querySelector("button").onclick = start;
    say(msg);
    const done = onDone; onDone = null; done?.();
  }
  async function start() {
    await activeRec?.stop();
    say("");
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true } });
    } catch (err) {
      console.warn(err);
      idle(err?.name === "NotFoundError" ? "ما لقينا مايك في جهازك، اكتب بدل كدا."
        : "المايك ما اشتغل: اسمح للصفحة تستخدم المايك، أو اكتب.");
      return;
    }
    const type = ["audio/webm;codecs=opus", "audio/ogg;codecs=opus", "audio/mp4", "audio/webm"]
      .find((t) => MediaRecorder.isTypeSupported?.(t));
    try { mr = new MediaRecorder(stream, { ...(type ? { mimeType: type } : {}), audioBitsPerSecond: 32000 }); }
    catch (_) { mr = new MediaRecorder(stream); }
    chunks = []; keep = true; busy = true; activeRec = rec; t0 = Date.now();
    mr.ondataavailable = (e) => { if (e.data?.size) chunks.push(e.data); };
    mr.onstop = stopped;
    mr.start(1000);
    el.innerHTML = `<span class="rec-dot" aria-hidden="true"></span><span class="rec-time">0:00 / ${mmss(maxS)}</span>` +
      `<button type="button" class="rec-stop" aria-label="وقّف التسجيل">⏹${compact ? "" : " وقّف"}</button>` +
      `<button type="button" class="ghost rec-cancel" aria-label="إلغاء التسجيل">${compact ? "✕" : "إلغاء"}</button>`;
    el.querySelector(".rec-stop").onclick = () => rec.stop();
    el.querySelector(".rec-cancel").onclick = () => rec.cancel();
    timer = setInterval(() => {
      const secs = (Date.now() - t0) / 1000, t = el.querySelector(".rec-time");
      if (t) t.textContent = `${mmss(secs)} / ${mmss(maxS)}`;
      if (secs >= maxS) rec.stop();
    }, 250);
  }
  async function stopped() {
    clearInterval(timer);
    stream?.getTracks().forEach((t) => t.stop());   // the browser's microphone indicator goes off
    stream = null;
    if (activeRec === rec) activeRec = null;
    const secs = (Date.now() - t0) / 1000, blob = new Blob(chunks, { type: mr?.mimeType || "audio/webm" });
    mr = null; chunks = [];
    if (!keep) return idle();
    if (secs < 1 || blob.size < 1000) return idle(transcribeError("short"));
    el.innerHTML = '<span class="rec-wait">⏳ بنكتب كلامك…</span>';
    const slow = setTimeout(() => say("⏳ خدمة الصوت كانت نايمة وبتصحى، ممكن تاخد دقيقة…"), 8000);
    try {
      const c = await connect();
      const res = await c.predict("/transcribe", [blob]);
      const out = res?.data?.[0] || {};
      if (out.error) return idle(transcribeError(out.error));
      const text = String(out.text || "").trim();
      if (!text) return idle(transcribeError("nothing"));
      const before = ta.value.trim();
      ta.value = (before ? before + (compact ? " " : "\n") : "") + text;
      ta.dispatchEvent(new Event("input", { bubbles: true }));
      ta.focus();
      ta.setSelectionRange(ta.value.length, ta.value.length);
      idle(CHECK_TEXT);
    } catch (err) {
      console.warn(err);
      idle(transcribeError("asr"));
    } finally { clearTimeout(slow); }
  }
  rec.active = () => busy;
  rec.stop = () => new Promise((resolve) => {
    if (!busy) { resolve(); return; }
    onDone = resolve;
    if (mr && mr.state !== "inactive") mr.stop();
  });
  rec.cancel = () => { keep = false; return rec.stop(); };
  idle();
  return rec;
}

// ---------- «شارك تجربتك»: an experience or a correction, written and/or spoken, without asking a question first
const SHARE_TOPICS = [...TOPICS.map((t) => [t.key, t.title]), ["other", "حاجة تانية"]];
const MONTHS = ["يناير", "فبراير", "مارس", "أبريل", "مايو", "يونيو", "يوليو", "أغسطس", "سبتمبر", "أكتوبر", "نوفمبر", "ديسمبر"];
function shareExperience() {
  const open = chat.querySelector(".share-msg form");
  if (open) {   // one form at a time: go back to it
    openChat();
    open.closest(".msg-row").scrollIntoView({ block: "nearest" });
    if (!PHONE.matches) open.querySelector("textarea").focus({ preventScroll: true });
    return;
  }
  $("topics").hidden = true;
  openChat();
  const el = addMessage("bot");
  el.classList.add("share-msg");
  el.innerHTML = '<p class="share-lead">عندك تجربة أو معلومة صحيحة؟ احكيها لينا 👂 ما محتاج تسأل سؤال، وتجربتك بتفيد الطلاب الجايين.</p>';
  const y = new Date().getFullYear(), years = [y, y - 1, y - 2, y - 3];
  const box = document.createElement("form");
  box.className = "correct share";
  box.innerHTML = `
    <div class="row selects">
      <select name="topic" aria-label="الموضوع"><option value="">الموضوع (اختياري)</option>${SHARE_TOPICS.map(([k, t]) => `<option value="${k}">${escapeHtml(t)}</option>`).join("")}</select>
      <select name="year" aria-label="سنة التجربة"><option value="">متين؟ (اختياري)</option>${years.map((v) => `<option value="${v}">${v}</option>`).join("")}<option value="older">قبل ${years.at(-1)}</option></select>
      <select name="month" aria-label="شهر التجربة" disabled><option value="">الشهر</option>${MONTHS.map((m, i) => `<option value="${String(i + 1).padStart(2, "0")}">${m}</option>`).join("")}</select>
    </div>
    <textarea rows="4" maxlength="4000" aria-label="تجربتك" placeholder="احكي بالتفصيل: شنو عملت، الخطوات والأوراق، المدة والرسوم، وفي ياتو مدينة أو سفارة… (ما تكتب أسماء أو أرقام تلفونات)"></textarea>
    <div class="rec-slot"></div>
    <small class="privacy">🔒 بتتحفظ بخصوصية وما بتتنشر زي ما هي: بنراجعها ونمسح منها المعلومات الشخصية (أرقام وعناوين السفارات والمكاتب الرسمية بنخليها)، وبعدها ممكن تدخل في معرفة زولك.</small>
    <div class="row"><button type="submit" class="send-fix">أرسل</button><button type="button" class="ghost">إلغاء</button></div>
    <small class="form-msg" role="status"></small>`;
  const f = box.elements, ta = box.querySelector("textarea"), sendBtn = box.querySelector(".send-fix");
  const note = box.querySelector(".form-msg");
  const rec = addDictation(box, ta, note);
  ta.addEventListener("input", () => { if (note.textContent !== CHECK_TEXT) note.textContent = ""; });
  f.year.onchange = () => { f.month.disabled = !/^\d{4}$/.test(f.year.value); if (f.month.disabled) f.month.value = ""; };
  box.querySelector(".ghost").onclick = () => {
    rec?.cancel();
    el.closest(".msg-row").remove();
    if (!chat.querySelector(".msg-row:not(.intro)")) $("topics").hidden = false;
  };
  box.addEventListener("submit", async (e) => {
    e.preventDefault();
    if (sendBtn.disabled) return;
    if (rec?.active()) { await rec.stop(); return; }   // the text first: the student checks it, then sends
    const text = ta.value.trim();
    if (text.length < 10) {
      note.textContent = CAN_RECORD ? "اكتب تجربتك (جملة كاملة على الأقل) أو سجّلها بصوتك 🙂" : "اكتب تجربتك (جملة كاملة على الأقل) 🙂";
      ta.focus(); return;
    }
    const when = f.year.value && f.month.value ? `${f.year.value}-${f.month.value}` : f.year.value;
    lockForm(box, true); note.textContent = "⏳ بيترسل…";
    try {
      const c = await connect();
      const res = await c.predict("/experience", [text, f.topic.value, when, null]);
      const out = String(res?.data?.[0] ?? "");
      if (!out.startsWith("ok")) throw new Error(out);
      box.replaceWith(doneNote("شكراً يا زول 🙏 تجربتك وصلت، وحتساعد الطلاب الجايين."));
      scrollChat();
    } catch (err) {
      console.warn(err);
      lockForm(box, false);
      f.month.disabled = !/^\d{4}$/.test(f.year.value);
      note.textContent = sendError(err);
      sendBtn.textContent = "جرب تاني";
    }
  });
  el.appendChild(box);
  scrollChat();
  if (!PHONE.matches) ta.focus({ preventScroll: true });
}

// ---------- backend connection (free backends sleep when idle)
const NOT_READY = "🚧 زولك لسه في مرحلة التجهيز وقريب حيكون جاهز للأسئلة. ارجع لينا بعد شوية 🙏";
async function connect() {
  if (client) return client;
  if (!CONFIG.backend) throw new Error("not-deployed");
  const slow = setTimeout(() => setStatus("⏳ الخادم كان نايم وبيصحى هسي… ممكن ياخد دقيقة أو اتنين"), 4000);
  try {
    client = await Client.connect(CONFIG.backend, { events: ["data", "status"] });
    showNotice("");
    return client;
  } finally { clearTimeout(slow); setStatus(""); }
}

// ---------- memory: the backend only sees the last MEMORY_MSGS messages (2 questions + 2 answers)
const MEMORY_MSGS = 4;
// the student refers back to something said earlier («قبل شوية», «السؤال الأول», «زي ما قلت ليك» ...)
const BACK_REF = /(قبل شوي[ةه]|قبل كد[اه]|السؤال الأول|أول سؤال|اول سؤال|زي ما قلت|زي ما قلتو|القلت[وه]? لي|قلت لي|قلتلي|اتكلمنا|اتكلمت عن|سألتك|سالتك|الموضوع الفات|الموضوع القبل|الكلام الفات|نرجع ل)/;
let memoryNoted = false;
function memoryNote(botEl, question) {
  if (history.length <= MEMORY_MSGS) return;               // nothing forgotten yet
  const backRef = BACK_REF.test(question);
  if (memoryNoted && !backRef) return;                     // say it once, and again when the student refers back
  memoryNoted = true;
  const n = document.createElement("div");
  n.className = "correct done memory";
  n.textContent = backRef
    ? "🧠 زولك بيتذكر آخر سؤالين بس. لو قصدك حاجة اتكلمنا عنها قبل كدا، اكتب الموضوع تاني في سؤالك."
    : "🧠 للعلم: زولك بيتذكر آخر سؤالين بس. لو رجعت لموضوع قديم، اكتبو تاني في سؤالك.";
  botEl.appendChild(n);
}

// ---------- phones: once the conversation starts, the chat fills the screen (the phone's back button leaves it)
const PHONE = window.matchMedia("(max-width: 640px)");
function openChat() {
  if (!PHONE.matches || document.body.classList.contains("chat-open")) return;
  document.body.classList.add("chat-open");
  window.history.pushState({ zolakChat: 1 }, "");
}
function closeChat() { document.body.classList.remove("chat-open"); activeRec?.stop(); }
$("close-chat").onclick = () => { if (window.history.state?.zolakChat) window.history.back(); else closeChat(); };
window.addEventListener("popstate", closeChat);
if (PHONE.matches) q.placeholder = "اكتب سؤالك هنا…";   // the long example wraps on phones
PHONE.addEventListener("change", (e) => { if (!e.matches) closeChat(); });

// ---------- ask
async function ask(question) {
  question = (question || "").trim();
  if (busy || !question) return;
  busy = true; send.disabled = true;
  $("topics").hidden = true;
  openChat();
  addMessage("user", question);
  const botEl = addMessage("bot");
  botEl.innerHTML = '<span class="typing" aria-label="زولك بيكتب"><i></i><i></i><i></i></span>';
  let full = "";
  // Watchdog: never leave the input disabled if a reply stalls.
  const watchdog = setTimeout(() => {
    busy = false; send.disabled = false; setStatus("");
    botEl.classList.remove("cursor");
    if (!full) botEl.textContent = "معليش، الرد اتأخر شديد. جرب تاني بعد شوية.";
  }, 300000);
  // ZeroGPU can take a while to attach a GPU after a quiet period: tell the student instead of looking stuck.
  const waking = setTimeout(() => {
    if (!full) setStatus("⏳ زولك بيصحى… أول سؤال بعد فترة هدوء ممكن ياخد دقيقة أو اتنين، الأسئلة الجاية بتكون أسرع.");
  }, 12000);
  try {
    const c = await connect();
    const job = c.submit("/ask", [question, history.slice(-MEMORY_MSGS)]);
    // The job's message stream stays open after the last answer, so stop on "complete" (or on the final chunk,
    // which carries the sources line) instead of waiting for the stream to end.
    for await (const msg of job) {
      if (msg.type === "status") {
        if (msg.stage === "pending" && typeof msg.position === "number" && msg.position > 0) {
          setStatus(`في ${msg.position} قبلك في الصف… لحظة`);
        } else if (msg.stage === "error") {
          throw new Error(msg.message || "error");
        } else if (msg.stage === "complete") {
          break;
        } else { setStatus(""); }
      } else if (msg.type === "data") {
        full = String(msg.data?.[0] ?? "");
        clearTimeout(waking); setStatus("");
        fillBot(botEl, full, false);
        scrollChat();
        if (full.includes(SOURCES_SEP)) break;   // final chunk
      }
    }
    try { job.cancel?.(); } catch (_) { /* stream already closed */ }
    fillBot(botEl, full, true);
    const answer = full.split(SOURCES_SEP)[0];
    history.push({ role: "user", content: question }, { role: "assistant", content: answer });
    addFeedback(botEl, question, answer);
    memoryNote(botEl, question);
  } catch (err) {
    if (String(err?.message) !== "not-deployed") console.error(err);
    botEl.classList.remove("cursor");
    if (String(err?.message) === "not-deployed") {
      botEl.textContent = NOT_READY;
    } else {
      botEl.classList.add("error");
      botEl.textContent = "معليش، حصلت مشكلة في الاتصال. جرب تاني بعد شوية.";
    }
  } finally {
    clearTimeout(watchdog); clearTimeout(waking); setStatus(""); busy = false; send.disabled = false;
  }
}

// ---------- UI wiring
for (const t of TOPICS) {
  const b = document.createElement("button");
  b.type = "button"; b.className = "topic"; b.style.setProperty("--c", t.c);
  b.innerHTML = `<span class="ico" aria-hidden="true">${t.ico}</span><strong>${escapeHtml(t.title)}</strong><small>${escapeHtml(t.hint)}</small>`;
  b.onclick = () => { if (!PHONE.matches) $("chat-card").scrollIntoView({ block: "start" }); ask(t.q); };
  $("topic-grid").appendChild(b);
}
$("cta").onclick = (e) => {
  e.preventDefault();
  $("chat-card").scrollIntoView({ behavior: "smooth", block: "start" });
  setTimeout(() => q.focus({ preventScroll: true }), 450);
};
const qMic = CAN_RECORD ? makeDictation(q, { maxS: QUESTION_MAX_S, compact: true, say: (t) => setStatus(t) }) : null;
if (qMic) form.insertBefore(qMic.el, send);
form.addEventListener("submit", async (e) => {
  e.preventDefault();
  if (qMic?.active()) { await qMic.stop(); return; }   // the text first: the student checks it, then sends
  const v = q.value; q.value = ""; autosize(); setStatus(""); ask(v);
});
q.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); form.requestSubmit(); }
});
function autosize() { q.style.height = "auto"; q.style.height = Math.min(q.scrollHeight, 160) + "px"; }
q.addEventListener("input", autosize);
q.addEventListener("input", () => { if (statusEl.textContent === CHECK_TEXT && !q.value.trim()) setStatus(""); });
$("share").onclick = shareExperience;
$("share-card").onclick = shareExperience;
if (!CAN_RECORD) $("share-card").querySelector("small").textContent = "احكي لينا تجربتك — بتساعد الطلاب الجايين.";
$("new-chat").onclick = () => {
  activeRec?.cancel();
  history = []; memoryNoted = false;
  chat.querySelectorAll(".msg-row:not(.intro)").forEach((m) => m.remove());
  $("topics").hidden = false;
  chat.scrollTop = 0;
};

if (!CONFIG.backend) showNotice(NOT_READY);
else connect().catch(() => showNotice(NOT_READY));   // start waking the backend early
