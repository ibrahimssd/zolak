// Zolak front-end (GitHub Pages) -> chatbot backend (Gradio app) via @gradio/client.
import { Client } from "https://cdn.jsdelivr.net/npm/@gradio/client@1.19.1/dist/index.min.js";

const CONFIG = {
  // Gradio backend: a Hugging Face Space id ("user/space") or a full https URL. Empty = not deployed yet.
  backend: "ibrahimssd11/zolak",
  repo: "https://github.com/ibrahimssd/zolak",
};
const SOURCES_SEP = "\n\n---\n";
const TOPICS = [
  { ico: "✈️", title: "الفيزا والسفارة", hint: "مواعيد، موافقة أمنية، أوراق", q: "الموافقة الأمنية للفيزا بتاخد قدر شنو؟", c: "var(--nile)" },
  { ico: "🏦", title: "الحساب المغلق", hint: "Sperrkonto، تحويل القروش", q: "ممكن أحول مبلغ الحساب المغلق Sperrkonto على دفعات؟", c: "var(--sun)" },
  { ico: "🪪", title: "الإقامة", hint: "Ausländerbehörde، تجديد، Fiktion", q: "كيف أجدد الإقامة في Ausländerbehörde وشنو الأوراق المطلوبة؟", c: "var(--indigo)" },
  { ico: "🎓", title: "الجامعة والقبول", hint: "uni-assist، ماستر، معادلة", q: "كيف أقدم ماستر في ألمانيا عن طريق uni-assist؟", c: "var(--palm)" },
  { ico: "💼", title: "الشغل", hint: "Werkstudent، Minijob، Ausbildung", q: "ممكن اشتغل وانا طالب؟ كم ساعة مسموح؟", c: "var(--clay)" },
  { ico: "🏠", title: "السكن والتسجيل", hint: "WG، سكن طلاب، Anmeldung", q: "Anmeldung دي شنو وبعملها وين؟", c: "var(--blue-nile)" },
  { ico: "🛂", title: "الجواز السوداني", hint: "تجديد، السفارة السودانية", q: "جوازي السوداني قرب يخلص وانا في ألمانيا، اجدده وين؟", c: "var(--sun)" },
  { ico: "🩺", title: "التأمين الصحي", hint: "TK، AOK، تأمين طلاب", q: "التأمين الصحي للطلاب ياتو أحسن؟", c: "var(--nile)" },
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
    <div class="row"><button type="submit" class="send-fix">أرسل التصحيح</button><button type="button" class="ghost">تخطي</button></div>`;
  const ta = box.querySelector("textarea"), sendBtn = box.querySelector(".send-fix");
  box.querySelector(".ghost").onclick = () => box.remove();
  ta.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); box.requestSubmit(); }
  });
  box.addEventListener("submit", async (e) => {
    e.preventDefault();
    const text = ta.value.trim();
    if (!text) { ta.focus(); return; }
    ta.disabled = sendBtn.disabled = true;
    try {
      await client.predict("/correction", [question, answer, text]);
      box.replaceWith(Object.assign(document.createElement("div"),
        { className: "correct done", textContent: "شكراً يا زول 🙏 تصحيحك حيساعدنا نحسّن زولك." }));
    } catch (err) {
      console.warn(err);
      ta.disabled = sendBtn.disabled = false;
      sendBtn.textContent = "ما اترسل، جرب تاني";
    }
  });
  el.appendChild(box);
  ta.focus();
  scrollChat();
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
function closeChat() { document.body.classList.remove("chat-open"); }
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
form.addEventListener("submit", (e) => { e.preventDefault(); const v = q.value; q.value = ""; autosize(); ask(v); });
q.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); form.requestSubmit(); }
});
function autosize() { q.style.height = "auto"; q.style.height = Math.min(q.scrollHeight, 160) + "px"; }
q.addEventListener("input", autosize);
$("new-chat").onclick = () => {
  history = []; memoryNoted = false;
  chat.querySelectorAll(".msg-row:not(.intro)").forEach((m) => m.remove());
  $("topics").hidden = false;
  chat.scrollTop = 0;
};

if (!CONFIG.backend) showNotice(NOT_READY);
else connect().catch(() => showNotice(NOT_READY));   // start waking the backend early
