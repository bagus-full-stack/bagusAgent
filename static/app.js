"use strict";
// Tout le contenu dynamique passe par textContent (jamais innerHTML): pas d'injection depuis le LLM ou le journal.
const $ = (id) => document.getElementById(id);
const store = (() => { try { return window.sessionStorage; } catch { return null; } })();

$("key").value = store?.getItem("agent_key") ?? "";
$("workspace").value = store?.getItem("agent_ws") ?? "";

const auth = () => ({ Authorization: "Bearer " + $("key").value.trim() });

function cell(tr, text, cls) {
  const td = document.createElement("td");
  td.textContent = text;
  if (cls) td.className = cls;
  tr.appendChild(td);
}

async function loadRuns() {
  const body = $("runs");
  try {
    const res = await fetch("/agent/runs?limit=30", { headers: auth() });
    if (!res.ok) { body.replaceChildren(); $("stats").textContent = res.status === 401 ? "Clé API invalide." : "Erreur " + res.status; return; }
    const runs = await res.json();
    body.replaceChildren(...runs.map((r) => {
      const tr = document.createElement("tr");
      cell(tr, (r.ts || "").replace("T", " "));
      cell(tr, r.status, r.status === "success" ? "ok" : "ko");
      cell(tr, String(r.retries));
      cell(tr, r.duration_s + " s");
      cell(tr, (r.causes || []).join(", "));
      cell(tr, r.request || "", "req");
      tr.lastChild.title = r.request || "";
      return tr;
    }));
    const n = runs.length, ok = runs.filter((r) => r.status === "success").length, first = runs.filter((r) => r.first_try).length;
    $("stats").textContent = n ? `${n} derniers runs: ${ok} réussis, ${first} du premier coup.` : "Aucun run.";
  } catch (e) {
    $("stats").textContent = "Impossible de charger les runs.";
  }
}

async function post(url, body) {
  const res = await fetch(url, { method: "POST", headers: { ...auth(), "Content-Type": "application/json" }, body: JSON.stringify(body || {}) });
  if (!res.ok) {
    const d = await res.json().then((j) => (typeof j.detail === "string" ? j.detail : "")).catch(() => "");
    throw new Error(res.status + (d ? " — " + d : ""));
  }
  return res.json();
}

function diffNode(text) {
  const pre = document.createElement("pre");
  pre.className = "diff";
  for (const line of text.split("\n")) {
    const s = document.createElement("span");
    s.textContent = line + "\n";
    if (line.startsWith("+") && !line.startsWith("+++")) s.className = "add";
    else if (line.startsWith("-") && !line.startsWith("---")) s.className = "del";
    pre.appendChild(s);
  }
  return pre;
}

async function loadChanges() {
  const box = $("changes");
  try {
    const res = await fetch("/agent/changes", { headers: auth() });
    if (!res.ok) { box.replaceChildren(); return; }
    const items = await res.json();
    if (!items.length) { box.textContent = "Aucun changement en attente."; return; }
    box.replaceChildren(...items.map((c) => {
      const card = document.createElement("div");
      card.className = "card";
      const h = document.createElement("strong");
      h.textContent = `Run ${c.run_id} (${c.status}) — ${c.origin}`;
      const req = document.createElement("p");
      req.className = "warn";
      req.textContent = c.request;
      card.append(h, req);
      const checks = [];
      for (const f of c.files) {
        const d = document.createElement("details");
        d.open = c.files.length === 1;
        const sum = document.createElement("summary");
        const cb = document.createElement("input");
        cb.type = "checkbox"; cb.checked = true; cb.value = f.path;
        cb.addEventListener("click", (e) => e.stopPropagation());
        checks.push(cb);
        sum.append(cb, document.createTextNode(" " + f.path + (f.new ? " (nouveau)" : "") + (f.deleted ? " (SUPPRIMÉ)" : "")));
        d.append(sum, diffNode(f.diff));
        card.appendChild(d);
      }
      const msg = document.createElement("p");
      const apply = document.createElement("button");
      apply.textContent = "Appliquer la sélection";
      apply.addEventListener("click", async () => {
        const paths = checks.filter((c2) => c2.checked).map((c2) => c2.value);
        if (!paths.length) { msg.textContent = "Aucun fichier sélectionné."; return; }
        const gone = c.files.filter((f) => f.deleted && paths.includes(f.path)).map((f) => f.path);
        const warn = gone.length ? `

ATTENTION, suppression de: ${gone.join(", ")}` : "";
        if (!window.confirm(`Écrire ${paths.length} fichier(s) dans ${c.origin} ?${warn}`)) return;
        try { await post(`/agent/changes/${c.run_id}/apply`, { confirm: true, paths }); loadChanges(); }
        catch (e) { msg.textContent = String(e.message || e); }
      });
      const rej = document.createElement("button");
      rej.className = "link";
      rej.textContent = "Rejeter";
      rej.addEventListener("click", async () => {
        if (!window.confirm("Rejeter définitivement ces changements ?")) return;
        try { await post(`/agent/changes/${c.run_id}/reject`); loadChanges(); }
        catch (e) { msg.textContent = String(e.message || e); }
      });
      card.append(apply, rej, msg);
      return card;
    }));
  } catch (e) {
    box.textContent = "Impossible de charger les changements.";
  }
}

function setState(text, cls) {
  const el = $("run-state");
  el.textContent = text;
  el.className = "badge " + (cls || "");
}

function addStep(node, message) {
  const li = document.createElement("li");
  const tag = document.createElement("small");
  tag.textContent = node + " ";
  li.append(tag, document.createTextNode(message.split("\n")[0].slice(0, 300)));
  $("steps").appendChild(li);
}

// EventSource ne peut pas envoyer d'en-tête Authorization: lecture du flux SSE avec fetch.
async function follow(url) {
  const res = await fetch(url, { headers: auth() });
  if (!res.ok || !res.body) throw new Error("flux indisponible (" + res.status + ")");
  const reader = res.body.getReader();
  const dec = new TextDecoder();
  let buf = "";
  for (;;) {
    const { done, value } = await reader.read();
    if (done) return;
    buf += dec.decode(value, { stream: true });
    let i;
    while ((i = buf.indexOf("\n\n")) >= 0) {
      const line = buf.slice(0, i).trim();
      buf = buf.slice(i + 2);
      if (!line.startsWith("data:")) continue;
      let ev;
      try { ev = JSON.parse(line.slice(5)); } catch { continue; }
      if (ev.type === "progress") {
        if (ev.node === "LangGraph") continue; // événement racine: répète le résumé final
        if (ev.node === "finalize") { $("summary").hidden = false; $("summary").textContent = ev.message; }
        else addStep(ev.node, ev.message);
      } else if (ev.type === "error") { setState("erreur", "ko"); addStep("erreur", ev.message); }
      else if (ev.type === "changes") addStep("à valider", `${ev.count} fichier(s) en attente: voir « Changements à valider »`);
      else if (ev.type === "timeout") { setState("délai dépassé", "ko"); return; }
      else if (ev.type === "done") return;
    }
  }
}

$("form").addEventListener("submit", async (e) => {
  e.preventDefault();
  store?.setItem("agent_key", $("key").value);
  store?.setItem("agent_ws", $("workspace").value);
  $("go").disabled = true;
  $("steps").replaceChildren();
  $("summary").hidden = true;
  $("run").hidden = false;
  $("run-id").textContent = "";
  setState("démarrage…");
  try {
    const res = await fetch("/agent/run", {
      method: "POST",
      headers: { ...auth(), "Content-Type": "application/json" },
      body: JSON.stringify({
        user_request: $("request").value,
        workspace_root: $("workspace").value.trim(),
        max_retries: Number($("retries").value),
        parallel_mode: $("parallel").checked,
      }),
    });
    if (!res.ok) {
      const detail = await res.json().then((j) => (typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail))).catch(() => "");
      throw new Error(res.status + (detail ? " — " + detail : ""));
    }
    const { run_id, stream_url } = await res.json();
    $("run-id").textContent = run_id;
    setState("en cours…");
    await follow(stream_url);
    const ok = !$("summary").hidden && $("summary").textContent.startsWith("## ✅");
    if ($("run-state").className.indexOf("ko") < 0) setState(ok ? "terminé" : "échec", ok ? "ok" : "ko");
  } catch (err) {
    setState("erreur", "ko");
    addStep("erreur", String(err.message || err));
  } finally {
    $("go").disabled = false;
    loadRuns();
    loadChanges();
  }
});

$("refresh").addEventListener("click", loadRuns);
$("refresh-changes").addEventListener("click", loadChanges);
if ($("key").value) { loadRuns(); loadChanges(); }
