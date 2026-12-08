"""Interactive reviewer for the LLM-judge calibration sample.

    python review_judge.py                       # newest eval_reports/judge_sample_*.json
    python review_judge.py path/to/sample.json   # a specific sample
    python review_judge.py --all                 # review every judged edit, not just the 20-item sample

Opens a local page (http://127.0.0.1:8765) showing one edit at a time: the change as a diff in context, the
most relevant source sentences, and (once you've decided, or on demand) the judge's verdict. Labels are saved
straight back into the JSON file after every click, so you can stop and resume at any time. When you're done,
`python evaluate.py --calibrate <file>` reports judge/human agreement.

Standard library only; nothing leaves your machine.
"""

import argparse
import json
import re
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from editor.apply_edits import tokens

MAPPING = {m["article_id"]: m for m in json.loads(Path("article_mapping.json").read_text())}
LABELS = ("supported", "unsupported", "style_only")
STOP = set("the a an of to in on for and or but with by at from as is was were are be been it its this that "
           "these those has have had he she they his her their which who will would also not".split())


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def _content(toks):
    return {t for t in toks if t not in STOP and (len(t) > 2 or t[0].isdigit())}


def source_evidence(item, source, top=3):
    """Rank source sentences by overlap with the edit (changed words weigh double)."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", source) if len(s.split()) >= 4]
    key = _content(tokens(item["old"] + " " + item["new"]))
    ctx = _content(tokens(item.get("pre", "") + " " + item.get("post", "")))
    scored = []
    for i, s in enumerate(sentences):
        st = _content(tokens(s))
        score = 2 * len(key & st) + len(ctx & st)
        if score:
            scored.append((score, i, s))
    scored.sort(key=lambda x: (-x[0], x[1]))
    return [s for _, _, s in scored[:top]]


class Store:
    def __init__(self, path: Path, review_all: bool):
        self.path = path
        self.lock = threading.Lock()
        self.data = json.loads(path.read_text(encoding="utf-8"))
        self.key = "all_results" if review_all else "items"
        if self.key not in self.data:
            sys.exit(f"{path} has no '{self.key}' list")
        self.sources = {}
        for it in self.data[self.key]:
            aid = it["id"]
            if aid not in self.sources:
                self.sources[aid] = Path(MAPPING[aid]["source_file"]).read_text(encoding="utf-8")
            if "evidence" not in it:
                it["evidence"] = source_evidence(it, self.sources[aid])

    @property
    def items(self):
        return self.data[self.key]

    def payload(self):
        return {"file": str(self.path), "mode": self.key, "items": self.items,
                "sources": {k: v for k, v in self.sources.items()}}

    def label(self, idx, human, note):
        with self.lock:
            it = self.items[idx]
            if human in LABELS:
                it["human"] = human
            elif human == "":
                it.pop("human", None)
            if note is not None:
                it["note"] = note
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.data, indent=2, ensure_ascii=False), encoding="utf-8")
            tmp.replace(self.path)
            return it


# ---------------------------------------------------------------------------
# Server
# ---------------------------------------------------------------------------

def make_handler(store: Store):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype="application/json"):
            data = body.encode("utf-8") if isinstance(body, str) else body
            self.send_response(code)
            self.send_header("Content-Type", f"{ctype}; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/":
                self._send(200, PAGE, "text/html")
            elif self.path == "/favicon.ico":
                self.send_response(204)
                self.end_headers()
            elif self.path == "/api/data":
                self._send(200, json.dumps(store.payload(), ensure_ascii=False))
            else:
                self._send(404, '{"error":"not found"}')

        def do_POST(self):
            if self.path != "/api/label":
                return self._send(404, '{"error":"not found"}')
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                it = store.label(int(body["index"]), body.get("human"), body.get("note"))
                if "human" in body:
                    print(f"  saved item {int(body['index']) + 1}: {it['id']}#{it['k']} -> {it.get('human') or '(cleared)'}",
                          flush=True)
                self._send(200, json.dumps({"ok": True, "item": it}, ensure_ascii=False))
            except Exception as e:  # bad index / payload
                self._send(400, json.dumps({"ok": False, "error": str(e)}))

    return Handler


PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Judge review</title>
<style>
  :root {
    --bg: #f6f5f2; --panel: #ffffff; --ink: #1d1d1b; --muted: #6b6a66; --line: #e4e2dc;
    --del-bg: #fde8e6; --del-ink: #a3261b; --ins-bg: #e3f4e6; --ins-ink: #17643a;
    --sup: #1f7a4a; --uns: #b3361f; --sty: #8a6a12; --accent: #2b5fd9; --hl: #fff1b8;
  }
  @media (prefers-color-scheme: dark) {
    :root {
      --bg: #161615; --panel: #1f1f1d; --ink: #ecebe6; --muted: #9b9a94; --line: #34332f;
      --del-bg: #3d1f1c; --del-ink: #ff9a8c; --ins-bg: #173322; --ins-ink: #86dca6;
      --sup: #5cc98c; --uns: #ff7d66; --sty: #e0b84f; --accent: #7ea2ff; --hl: #4a4220;
    }
  }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--bg); color: var(--ink);
         font: 15px/1.55 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
  header { position: sticky; top: 0; z-index: 2; background: var(--bg); border-bottom: 1px solid var(--line);
           padding: 12px 24px; display: flex; gap: 20px; align-items: center; flex-wrap: wrap; }
  header h1 { font-size: 15px; margin: 0; font-weight: 600; }
  .bar { flex: 1; min-width: 160px; height: 6px; background: var(--line); border-radius: 3px; overflow: hidden; }
  .bar > div { height: 100%; background: var(--accent); transition: width .2s; }
  .stat { color: var(--muted); font-size: 13px; white-space: nowrap; }
  .stat b { color: var(--ink); font-variant-numeric: tabular-nums; }
  main { max-width: 900px; margin: 0 auto; padding: 24px; }
  .card { background: var(--panel); border: 1px solid var(--line); border-radius: 10px; padding: 22px 24px; }
  .meta { display: flex; justify-content: space-between; align-items: baseline; color: var(--muted);
          font-size: 13px; margin-bottom: 14px; }
  .meta .id { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; color: var(--ink); }
  .label-tag { font-size: 12px; font-weight: 600; padding: 2px 8px; border-radius: 999px; border: 1px solid currentColor; }
  h2 { font-size: 12px; text-transform: uppercase; letter-spacing: .06em; color: var(--muted);
       margin: 22px 0 8px; font-weight: 600; }
  .ctx { font-size: 17px; line-height: 1.7; }
  .ctx .dim { color: var(--muted); }
  del { background: var(--del-bg); color: var(--del-ink); text-decoration: line-through; padding: 1px 3px; border-radius: 3px; }
  ins { background: var(--ins-bg); color: var(--ins-ink); text-decoration: none; padding: 1px 3px; border-radius: 3px; font-weight: 600; }
  .empty { font-style: italic; opacity: .8; }
  ul.ev { margin: 0; padding: 0; list-style: none; }
  ul.ev li { border-left: 3px solid var(--line); padding: 4px 0 4px 12px; margin-bottom: 8px; }
  mark { background: var(--hl); color: inherit; padding: 0 1px; border-radius: 2px; }
  .linkish { background: none; border: 0; color: var(--accent); cursor: pointer; padding: 0; font: inherit; font-size: 13px; }
  .source { white-space: pre-wrap; max-height: 360px; overflow: auto; font-size: 13.5px; background: var(--bg);
            border: 1px solid var(--line); border-radius: 6px; padding: 12px; margin-top: 8px; }
  .judge { display: flex; gap: 10px; align-items: baseline; padding: 10px 12px; border-radius: 6px; background: var(--bg); }
  .judge.hidden-v { color: var(--muted); }
  .actions { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; margin-top: 22px; }
  .actions button { font: inherit; font-weight: 600; padding: 12px; border-radius: 8px; cursor: pointer;
                    background: var(--panel); border: 1.5px solid var(--line); color: var(--ink); }
  .actions button kbd { font-weight: 400; color: var(--muted); margin-left: 6px; font-size: 12px; }
  .actions button[data-l="supported"]:hover, .actions button[data-l="supported"].on { border-color: var(--sup); color: var(--sup); }
  .actions button[data-l="unsupported"]:hover, .actions button[data-l="unsupported"].on { border-color: var(--uns); color: var(--uns); }
  .actions button[data-l="style_only"]:hover, .actions button[data-l="style_only"].on { border-color: var(--sty); color: var(--sty); }
  .actions button.on { border-width: 2.5px; }
  textarea { width: 100%; margin-top: 12px; font: inherit; font-size: 14px; padding: 8px 10px; border-radius: 6px;
             border: 1px solid var(--line); background: var(--panel); color: var(--ink); resize: vertical; min-height: 38px; }
  .nav { display: flex; justify-content: space-between; align-items: center; margin-top: 16px; }
  .nav button { font: inherit; padding: 8px 14px; border-radius: 6px; border: 1px solid var(--line);
                background: var(--panel); color: var(--ink); cursor: pointer; }
  .nav button:disabled { opacity: .4; cursor: default; }
  .dots { display: flex; gap: 4px; flex-wrap: wrap; justify-content: center; max-width: 60%; }
  .dots span { width: 12px; height: 12px; border-radius: 3px; background: var(--line); cursor: pointer; }
  .dots span.supported { background: var(--sup); } .dots span.unsupported { background: var(--uns); }
  .dots span.style_only { background: var(--sty); } .dots span.cur { outline: 2px solid var(--accent); outline-offset: 1px; }
  .help { color: var(--muted); font-size: 12.5px; margin-top: 18px; text-align: center; }
  kbd { font-family: ui-monospace, Menlo, monospace; font-size: 11.5px; border: 1px solid var(--line);
        border-bottom-width: 2px; border-radius: 4px; padding: 0 5px; }
  .banner { display: none; background: var(--del-bg); color: var(--del-ink); border: 1px solid var(--del-ink);
            border-radius: 8px; padding: 10px 14px; margin-bottom: 16px; font-size: 14px; }
  .banner.show { display: block; }
  .saved { margin-top: 12px; font-weight: 600; color: var(--sup); min-height: 1.4em; }
  .toast { pointer-events: none; position: fixed; bottom: 18px; right: 18px; background: var(--ink); color: var(--bg); font-size: 13px;
           padding: 6px 12px; border-radius: 6px; opacity: 0; transition: opacity .2s; }
  .toast.show { opacity: .9; }
  .summary table { border-collapse: collapse; margin-top: 8px; font-variant-numeric: tabular-nums; }
  .summary td, .summary th { border: 1px solid var(--line); padding: 6px 10px; text-align: center; font-size: 13px; }
  .summary th { color: var(--muted); font-weight: 600; }
  .summary code { word-break: break-all; }
</style>
</head>
<body>
<header>
  <h1>Judge review</h1>
  <div class="bar"><div id="prog"></div></div>
  <span class="stat">Labelled <b id="s-done">0</b>/<b id="s-total">0</b></span>
  <span class="stat">Agreement with judge <b id="s-agree">–</b></span>
  <label class="stat"><input type="checkbox" id="blind" checked> Hide judge until I label</label>
  <label class="stat"><input type="checkbox" id="auto" checked> Auto-advance</label>
</header>
<main>
  <div class="banner" id="banner"></div>
  <div class="card" id="card"></div>
  <div class="nav">
    <button id="prev">← Prev</button>
    <div class="dots" id="dots"></div>
    <button id="next">Next →</button>
  </div>
  <div class="help">
    <kbd>1</kbd> supported · <kbd>2</kbd> unsupported · <kbd>3</kbd> style only · <kbd>0</kbd> clear ·
    <kbd>←</kbd>/<kbd>→</kbd> move · <kbd>u</kbd> next unlabelled · <kbd>j</kbd> show judge · <kbd>s</kbd> full source · <kbd>n</kbd> note
  </div>
  <div class="card summary" id="summary" style="margin-top:20px; display:none"></div>
</main>
<div class="toast" id="toast">Saved</div>
<script>
const LABELS = {supported: "Supported", unsupported: "Unsupported", style_only: "Style only"};
let D = null, cur = 0, showJudge = false, showSource = false, busy = false;

function banner(msg) { const b = document.getElementById("banner"); b.innerHTML = msg; b.classList.toggle("show", !!msg); }
window.addEventListener("error", e => banner("Page error: " + esc(e.message) + " — please tell Claude this message."));
window.addEventListener("unhandledrejection", e => banner("Page error: " + esc(e.reason && e.reason.message || e.reason)));

const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const toks = s => (String(s).toLowerCase().match(/\d[\d,.]*\d|\d|[^\W_]+/gu) || [])
                    .map(t => /^\d/.test(t) ? t.replace(/,/g, "") : t);
const STOP = new Set("the a an of to in on for and or but with by at from as is was were are be been it its this that these those has have had he she they his her their which who will would also not".split(" "));

function highlight(text, keys) {
  // Mark words of `text` whose normalised token is one of the edit's key words.
  return esc(text).replace(/(\S+)/g, w => {
    const t = toks(w.replace(/&\w+;/g, ""));
    return t.some(x => keys.has(x)) ? `<mark>${w}</mark>` : w;
  });
}

async function load() {
  try { D = await (await fetch("/api/data")).json(); }
  catch (e) { banner("Couldn't load data from the review server. Is <code>python review_judge.py</code> still running?"); return; }
  const firstOpen = D.items.findIndex(it => !it.human);
  cur = firstOpen >= 0 ? firstOpen : 0;
  render();
}

function stats() {
  const done = D.items.filter(it => it.human);
  const agree = done.filter(it => it.human === it.verdict).length;
  document.getElementById("s-done").textContent = done.length;
  document.getElementById("s-total").textContent = D.items.length;
  document.getElementById("s-agree").textContent = done.length ? `${agree}/${done.length} (${Math.round(100*agree/done.length)}%)` : "–";
  document.getElementById("prog").style.width = (100 * done.length / D.items.length) + "%";
  renderSummary(done);
}

function renderSummary(done) {
  const el = document.getElementById("summary");
  if (!done.length) { el.style.display = "none"; return; }
  const keys = Object.keys(LABELS);
  let rows = keys.map(h => `<tr><th>${LABELS[h]}</th>` + keys.map(j =>
      `<td>${done.filter(it => it.human === h && it.verdict === j).length || ""}</td>`).join("") + "</tr>").join("");
  el.style.display = "";
  el.innerHTML = `<h2 style="margin-top:0">Your label (rows) vs judge verdict (columns)</h2>
    <table><tr><th></th>${keys.map(k => `<th>${LABELS[k]}</th>`).join("")}</tr>${rows}</table>
    <p class="stat" style="margin-bottom:0">Saved to <code>${esc(D.file)}</code> · run
    <code>python evaluate.py --calibrate ${esc(D.file)}</code></p>`;
}

function render() {
  const it = D.items[cur];
  const keys = new Set([...toks(it.old + " " + it.new)].filter(t => !STOP.has(t) && (t.length > 2 || /^\d/.test(t))));
  const judgeVisible = showJudge || !document.getElementById("blind").checked || it.human;
  const vColor = {supported: "var(--sup)", unsupported: "var(--uns)", style_only: "var(--sty)"}[it.verdict] || "var(--muted)";
  const src = D.sources[it.id] || "";
  document.getElementById("card").innerHTML = `
    <div class="meta">
      <span><span class="id">${esc(it.id)}</span> · edit #${it.k} · item ${cur + 1} of ${D.items.length}</span>
      ${it.human ? `<span class="label-tag" style="color:${({supported:"var(--sup)",unsupported:"var(--uns)",style_only:"var(--sty)"})[it.human]}">You: ${LABELS[it.human]}</span>` : ""}
    </div>
    <h2 style="margin-top:0">Edit in context</h2>
    <div class="ctx"><span class="dim">…${esc(it.pre)}</span>
      ${it.old ? `<del>${esc(it.old)}</del>` : ""} ${it.new ? `<ins>${esc(it.new)}</ins>` : `<ins class="empty">(deleted)</ins>`}
      <span class="dim">${esc(it.post)}…</span></div>

    <h2>Most relevant source sentences</h2>
    ${it.evidence && it.evidence.length
      ? `<ul class="ev">${it.evidence.map(s => `<li>${highlight(s, keys)}</li>`).join("")}</ul>`
      : `<p class="stat">No overlapping source sentence found: open the full source.</p>`}
    <button class="linkish" id="tsrc">${showSource ? "Hide" : "Show"} full source (s)</button>
    ${showSource ? `<div class="source">${highlight(src, keys)}</div>` : ""}

    <h2>Judge</h2>
    ${judgeVisible
      ? `<div class="judge"><b style="color:${vColor}">${esc(LABELS[it.verdict] || it.verdict)}</b><span>${esc(it.why)}</span></div>`
      : `<div class="judge hidden-v">Hidden until you label it, so it doesn't anchor you. <button class="linkish" id="tj">Show now (j)</button></div>`}

    <div class="actions">
      ${Object.entries(LABELS).map(([k, v], i) =>
        `<button data-l="${k}" class="${it.human === k ? "on" : ""}">${v}<kbd>${i + 1}</kbd></button>`).join("")}
    </div>
    <div class="saved" id="saved"></div>
    <textarea id="note" placeholder="Optional note (press n to focus, Esc to leave)">${esc(it.note || "")}</textarea>`;

  const note = document.getElementById("note");
  note.onchange = () => save({index: cur, note: note.value});
  if (showSource) { const m = document.querySelector(".source mark"); if (m) m.scrollIntoView({block: "center"}); }

  document.getElementById("dots").innerHTML = D.items.map((x, i) =>
    `<span class="${x.human || ""} ${i === cur ? "cur" : ""}" title="${esc(x.id)}#${x.k}${x.human ? " · " + LABELS[x.human] : ""}" data-i="${i}"></span>`).join("");
  document.getElementById("prev").disabled = cur === 0;
  document.getElementById("next").disabled = cur === D.items.length - 1;
  stats();
}

async function save(body) {
  let j;
  try {
    const r = await fetch("/api/label", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)});
    j = await r.json();
  } catch (e) {
    banner("Not saved: the review server isn't responding. Restart it with <code>python review_judge.py</code> " +
           "and reload this page; labels saved so far are kept.");
    return false;
  }
  if (!j.ok) { banner("Not saved: " + esc(j.error)); return false; }
  banner("");
  D.items[body.index] = Object.assign(D.items[body.index], j.item);
  toast("Saved");
  return true;
}

async function setLabel(l) {
  if (busy || !D) return;
  busy = true;
  const at = cur, note = document.getElementById("note");
  try {
    const ok = await save({index: at, human: l, note: note ? note.value : undefined});
    if (!ok) return;
    render();  // shows the chosen button highlighted and the judge's verdict
    const flash = document.getElementById("saved");
    if (flash) flash.textContent = l ? `Saved: ${LABELS[l]} ✓` : "Label cleared";
    if (l && document.getElementById("auto").checked && at < D.items.length - 1) {
      await new Promise(res => setTimeout(res, 700));
      if (cur === at) go(at + 1);
    }
  } finally { busy = false; }
}

function go(i) { cur = Math.max(0, Math.min(D.items.length - 1, i)); showJudge = false; showSource = false; render(); window.scrollTo(0, 0); }
function nextOpen() { const n = D.items.findIndex((it, i) => i > cur && !it.human); const f = D.items.findIndex(it => !it.human);
  if (n >= 0) go(n); else if (f >= 0) go(f); else toast("Everything is labelled"); }
let tt; function toast(m) { const t = document.getElementById("toast"); t.textContent = m; t.classList.add("show"); clearTimeout(tt); tt = setTimeout(() => t.classList.remove("show"), 1100); }

// One delegated click handler: keeps working no matter how often the card is re-rendered.
document.addEventListener("click", e => {
  const t = e.target.closest("button, .dots span");
  if (!t || !D) return;
  if (t.dataset.l) setLabel(t.dataset.l);
  else if (t.id === "prev") go(cur - 1);
  else if (t.id === "next") go(cur + 1);
  else if (t.id === "tsrc") { showSource = !showSource; render(); }
  else if (t.id === "tj") { showJudge = true; render(); }
  else if (t.dataset.i !== undefined) go(+t.dataset.i);
});
document.getElementById("blind").onchange = render;
document.addEventListener("keydown", e => {
  if (e.target.tagName === "TEXTAREA") { if (e.key === "Escape") e.target.blur(); return; }
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  const map = {"1": "supported", "2": "unsupported", "3": "style_only"};
  if (map[e.key]) setLabel(map[e.key]);
  else if (e.key === "0") setLabel("");
  else if (e.key === "ArrowRight") go(cur + 1);
  else if (e.key === "ArrowLeft") go(cur - 1);
  else if (e.key === "u") nextOpen();
  else if (e.key === "j") { showJudge = !showJudge; render(); }
  else if (e.key === "s") { showSource = !showSource; render(); }
  else if (e.key === "n") { e.preventDefault(); document.getElementById("note").focus(); }
});
load();
</script>
</body>
</html>
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sample", nargs="?", help="judge sample JSON (default: newest in eval_reports/)")
    ap.add_argument("--all", action="store_true", help="review every judged edit instead of the sample")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    path = Path(a.sample) if a.sample else max(Path("eval_reports").glob("judge_sample_*.json"), default=None)
    if not path or not path.exists():
        sys.exit("No judge sample found. Run: python evaluate.py --judge")
    store = Store(path, a.all)
    url = f"http://127.0.0.1:{a.port}/"
    server = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(store))
    print(f"Reviewing {len(store.items)} edits from {path}\nOpen {url}  (Ctrl+C to stop; labels save on every click)")
    if not a.no_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped. Agreement: python evaluate.py --calibrate", path)


if __name__ == "__main__":
    main()
