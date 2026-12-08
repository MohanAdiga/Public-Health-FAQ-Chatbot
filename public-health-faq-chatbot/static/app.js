const $ = (id) => document.getElementById(id);
const log = $("log"), form = $("form"), q = $("q"), send = $("send"), newChat = $("newChat");
let previousId = null;
let sessionId = newSessionId();
let busy = false;

function newSessionId() {
  if (window.crypto && typeof window.crypto.randomUUID === "function") {
    return window.crypto.randomUUID();
  }
  return "sess-" + Date.now().toString(36) + "-" + Math.random().toString(36).slice(2, 10);
}

const esc = (s) => String(s || "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

// Minimal, safe formatting: escape first, then allow **bold**, "- " lists and paragraphs.
function render(text) {
  text = esc((text || "").replace(/(\[S\d+\]|【[^】]*】)/g, ""));
  const blocks = text.split(/\n{2,}/).map((b) => {
    const lines = b.split("\n");
    const isBullet = (l) => /^\s*[-*•]\s+/.test(l);
    if (lines.every(isBullet)) {
      return "<ul>" + lines.map((l) => "<li>" + l.replace(/^\s*[-*•]\s+/, "") + "</li>").join("") + "</ul>";
    }
    const firstBullet = lines.findIndex(isBullet);
    if (firstBullet > 0 && lines.slice(firstBullet).every(isBullet)) {
      const intro = "<p>" + lines.slice(0, firstBullet).join("<br>") + "</p>";
      const list = "<ul>" + lines.slice(firstBullet).map((l) => "<li>" + l.replace(/^\s*[-*•]\s+/, "") + "</li>").join("") + "</ul>";
      return intro + list;
    }
    return "<p>" + lines.join("<br>") + "</p>";
  });
  return blocks.join("").replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
}

function add(kind, html, extra = "") {
  const d = document.createElement("div");
  d.className = `msg ${kind} ${extra}`.trim();
  d.innerHTML = html;
  log.appendChild(d);
  log.scrollTop = log.scrollHeight;
  return d;
}

function setBusyState(isBusy) {
  busy = isBusy;
  send.disabled = isBusy;
  send.textContent = isBusy ? "Sending…" : "Send";
  newChat.disabled = isBusy;
  log.setAttribute("aria-busy", isBusy ? "true" : "false");
  document.querySelectorAll("#topicList button").forEach((btn) => {
    btn.disabled = isBusy;
  });
}

function resetPanel() {
  const el = $("verify");
  el.className = "slip idle";
  el.innerHTML = "<p class='state'>No answer yet</p><p>After each answer, this panel shows whether it is verified from approved health materials.</p>";
}

function setPanel(data) {
  const el = $("verify");
  const label = {
    general_info: "General information",
    service_directory: "Service directory",
    appointment: "Appointments",
    personal_medical: "Personal health question",
    urgent: "Urgent",
    out_of_scope: "Outside scope",
    blocked: "Blocked",
  }[data.category] || "";

  if (data.status === "emergency") {
    el.className = "slip emerg";
    const ruleText = data.emergency_rule
      ? "Triggered automatically by emergency keyword rules. Call the numbers shown. This chatbot cannot help in an emergency."
      : "Safety escalation notice. Call the numbers shown. This chatbot cannot help in an emergency.";
    el.innerHTML = `<span class='v-tag not-verified'>Not verified — Emergency rule</span><p class='state'>Emergency guidance</p><p>${ruleText}</p>`;
  } else if (data.verified) {
    el.className = "slip ok";
    const items = (data.sources || []).map((s) => {
      const snip = s.snippet ? `<p class='snippet'>“${esc(s.snippet)}”</p>` : "";
      return `<li><strong>${esc(s.title)}</strong>${snip}</li>`;
    }).join("");
    el.innerHTML = "<span class='v-tag verified'>Verified</span><p class='state'>Based on approved materials</p><ul class='src-list'>" +
      items + `</ul><p class='cat'>${esc(label)}</p>`;
  } else {
    el.className = "slip warn";
    el.innerHTML = `<span class='v-tag not-verified'>Not verified</span><p class='state'>No approved source used</p><p>Treat this reply with care and contact the health centre to confirm.</p><p class='cat'>${esc(label)}</p>`;
  }
}

function friendlyErrorMessage(status, data) {
  if (data && data.detail) return data.detail;
  if (status === 429) return "Too many requests right now (rate limit reached). Please wait a moment and try again.";
  if (status === 504) return "The AI service took too long to respond (timeout). Please try again in a moment.";
  if (status === 503) return "The AI service is unavailable or missing a valid API key. Check settings or switch to Demo mode.";
  return "Something went wrong. Please try again or call the helpline.";
}

async function ask(text) {
  if (busy || !text.trim()) return;
  setBusyState(true);
  add("user", esc(text));
  q.value = "";
  const wait = add("bot", "Looking up approved information…", "typing");
  try {
    const r = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        message: text,
        previous_response_id: previousId,
        session_id: sessionId,
      }),
    });
    let data = {};
    try {
      data = await r.json();
    } catch {
      data = {};
    }
    wait.remove();
    if (!r.ok) {
      add("bot", esc(friendlyErrorMessage(r.status, data)), "notice");
    } else {
      previousId = data.response_id || previousId;
      let html = render(data.reply);
      if (data.emergency) {
        const note = data.emergency_rule
          ? "Inline safety note: This reply came automatically from built-in emergency rules (no AI model answer was generated)."
          : "Inline safety note: This reply came from safety escalation checks (no AI model answer was generated).";
        html += `<p class="rule-note">${note}</p>`;
      }
      add("bot", html, data.emergency ? "emergency" : "");
      setPanel(data);
    }
  } catch {
    wait.remove();
    add("bot", "Network appears down — I can't reach the service right now. Check your connection and try again.", "notice");
  } finally {
    setBusyState(false);
    q.focus();
  }
}

function welcome() {
  log.innerHTML = "";
  previousId = null;
  add("bot", "<p>Hello. I can share general health-service information and approved health education.</p><p>Choose a topic on the left or type a question. I can't diagnose or give personal medical advice.</p>");
}

function updateProviderBadge(cfg) {
  const badge = $("providerBadge");
  if (cfg.demo_mode || cfg.provider === "demo") {
    badge.textContent = "Demo mode";
    badge.className = "badge badge-demo";
    badge.hidden = false;
  } else if (cfg.provider === "groq") {
    badge.textContent = "Groq";
    badge.className = "badge badge-live";
    badge.hidden = false;
  } else if (cfg.provider === "openai") {
    badge.textContent = "OpenAI";
    badge.className = "badge badge-live";
    badge.hidden = false;
  } else {
    badge.hidden = true;
  }
}

form.addEventListener("submit", (e) => { e.preventDefault(); ask(q.value); });
q.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    ask(q.value);
  }
});
newChat.addEventListener("click", () => {
  if (busy) return;
  const oldSession = sessionId;
  sessionId = newSessionId();
  fetch("/api/session/clear", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ session_id: oldSession }),
  }).catch(() => {});
  welcome();
  resetPanel();
  q.focus();
});

fetch("/api/config")
  .then((r) => r.json())
  .then((c) => {
    $("org").textContent = c.org_name;
    $("emNum").textContent = c.emergency;
    $("ambNum").textContent = c.ambulance;
    $("phone").textContent = c.contact_phone;
    $("phone").href = "tel:" + c.contact_phone;
    $("book").href = c.appointment_url;
    updateProviderBadge(c);
    $("topicList").innerHTML = "";
    c.topics.forEach((t) => {
      const li = document.createElement("li");
      const b = document.createElement("button");
      b.type = "button";
      b.textContent = t.label;
      b.addEventListener("click", () => ask(t.prompt));
      li.appendChild(b);
      $("topicList").appendChild(li);
    });
  })
  .catch(() => {
    $("org").textContent = "Could not load clinic configuration.";
  });

welcome();
