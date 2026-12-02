#!/usr/bin/env python3
"""Simple local web UI to manually test and compare kiln_decide embedding models.

Usage:
    KILN_LIB=build/host/libkiln.dylib conda run -n ML python experiments/decide/web_ui.py
    # Then open http://127.0.0.1:8765
"""
import argparse
import glob
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
sys.path.insert(0, SCRIPT_DIR)

if "KILN_LIB" not in os.environ:
    mac_lib = os.path.join(REPO_ROOT, "build/host/libkiln.dylib")
    lin_lib = os.path.join(REPO_ROOT, "build/host/libkiln.so")
    os.environ["KILN_LIB"] = mac_lib if os.path.exists(mac_lib) else lin_lib

import kiln_py as k  # noqa: E402

TYPES = {"choice": k.CHOICE, "noul": k.NOUL, "score": k.SCORE}

_MODEL_LOCK = threading.Lock()
_LOADED_MODELS: dict[str, k.Model] = {}


def discover_models() -> list[dict]:
    models_dir = os.path.join(REPO_ROOT, "models")
    patterns = [
        "eg2-tier2b-18L-en20k-Q4_0-imat.gguf",
        "eg2-tier2b-18L-en20k-Q4_K_XL-imat.gguf",
        "eg2-tier1-en20k-v2-Q4_0-imat.gguf",
        "embeddinggemma-2-UD-Q4_K_XL-en36k-v2.gguf",
        "embeddinggemma-2-UD-Q4_K_XL-en36k.gguf",
        "embeddinggemma-2-UD-Q4_K_XL-en64k.gguf",
        "embeddinggemma-2-UD-Q4_K_XL.gguf",
    ]
    labels = {
        "eg2-tier2b-18L-en20k-Q4_0-imat.gguf": "Tier 2B — 18L / 20k Q4_0 Distilled (Recommended)",
        "eg2-tier2b-18L-en20k-Q4_K_XL-imat.gguf": "Tier 2B — 18L / 20k Q4_K_XL Distilled",
        "eg2-tier1-en20k-v2-Q4_0-imat.gguf": "Tier 1 — 24L / 20k Q4_0 + imatrix",
        "embeddinggemma-2-UD-Q4_K_XL-en36k-v2.gguf": "Vocab Trim — 24L / 36k Q4_K_XL (v2)",
        "embeddinggemma-2-UD-Q4_K_XL-en36k.gguf": "Vocab Trim — 24L / 36k Q4_K_XL",
        "embeddinggemma-2-UD-Q4_K_XL-en64k.gguf": "Vocab Trim — 24L / 64k Q4_K_XL",
        "embeddinggemma-2-UD-Q4_K_XL.gguf": "Baseline — 24L / 262k Q4_K_XL (Full)",
    }
    found = []
    seen = set()
    for name in patterns:
        p = os.path.join(models_dir, name)
        if os.path.exists(p):
            seen.add(name)
            found.append({
                "id": name,
                "label": labels.get(name, name),
                "mb": round(os.path.getsize(p) / (1024 * 1024), 2),
            })
    for p in sorted(glob.glob(os.path.join(models_dir, "*.gguf"))):
        name = os.path.basename(p)
        if name in seen:
            continue
        low = name.lower()
        if ("embeddinggemma" in low or low.startswith("eg2-")) and "f16" not in low and "mmproj" not in low:
            found.append({
                "id": name,
                "label": name,
                "mb": round(os.path.getsize(p) / (1024 * 1024), 2),
            })
    return found


def get_model(model_id: str) -> k.Model:
    # Restrict to basename inside models/
    safe = os.path.basename(model_id)
    path = os.path.join(REPO_ROOT, "models", safe)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model not found: {safe}")
    if safe not in _LOADED_MODELS:
        _LOADED_MODELS[safe] = k.Model(path, threads=6, n_ctx=2048)
    return _LOADED_MODELS[safe]


def run_decide(model_id: str, qtype: str, instructions: str, options: list[list[str]], text: str, qid: str) -> dict:
    with _MODEL_LOCK:
        m = get_model(model_id)
        if qtype == "noul":
            opts = [("no", options[0][1]), ("yes", options[1][1])]
        else:
            opts = [(str(o[0]), str(o[1])) for o in options]
        probs, ans = m.decide(text, TYPES[qtype], instructions, opts, qid=qid)
        p_list = [round(float(x), 5) for x in probs]
        best_idx = int(ans.best)
        best_key = opts[best_idx][0] if 0 <= best_idx < len(opts) else ""
        return {
            "model": model_id,
            "best": best_idx,
            "best_key": best_key,
            "probs": p_list,
            "ms": round(float(ans.ms), 2),
            "options": [{"key": o[0], "desc": o[1], "prob": p_list[i]} for i, o in enumerate(opts)],
        }


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Kiln Decision Model Playground</title>
<style>
  :root {
    --bg: #0f1117;
    --card: #171a23;
    --card-2: #1e2230;
    --border: #2a3042;
    --text: #e6e9f2;
    --muted: #94a0b8;
    --accent: #6c8cff;
    --accent-2: #34d399;
    --warn: #fbbf24;
    --danger: #f87171;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.45;
  }
  .wrap { max-width: 1120px; margin: 0 auto; padding: 24px 20px 60px; }
  header {
    display: flex; align-items: center; justify-content: space-between;
    flex-wrap: wrap; gap: 12px; margin-bottom: 20px;
    border-bottom: 1px solid var(--border); padding-bottom: 16px;
  }
  h1 { margin: 0; font-size: 20px; font-weight: 650; letter-spacing: -0.01em; }
  .sub { color: var(--muted); font-size: 13px; margin-top: 3px; }
  .pill {
    display: inline-flex; align-items: center; gap: 6px;
    background: rgba(52, 211, 153, 0.12); color: var(--accent-2);
    border: 1px solid rgba(52, 211, 153, 0.3);
    padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 600;
  }
  .presets { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 18px; }
  .preset-btn {
    background: var(--card); color: var(--text); border: 1px solid var(--border);
    padding: 8px 14px; border-radius: 8px; cursor: pointer; font-size: 13px; font-weight: 500;
    transition: all 0.12s;
  }
  .preset-btn:hover { border-color: var(--accent); background: var(--card-2); }
  .preset-btn.active { background: var(--accent); border-color: var(--accent); color: #fff; }
  .grid { display: grid; grid-template-columns: 1.05fr 0.95fr; gap: 18px; }
  @media (max-width: 860px) { .grid { grid-template-columns: 1fr; } }
  .card {
    background: var(--card); border: 1px solid var(--border);
    border-radius: 12px; padding: 18px;
  }
  .card h2 {
    margin: 0 0 12px; font-size: 14px; font-weight: 600; color: var(--muted);
    text-transform: uppercase; letter-spacing: 0.04em;
  }
  label { display: block; font-size: 12px; color: var(--muted); margin: 10px 0 5px; font-weight: 500; }
  select, input[type="text"], textarea {
    width: 100%; background: var(--card-2); color: var(--text);
    border: 1px solid var(--border); border-radius: 8px;
    padding: 9px 11px; font-size: 13.5px; font-family: inherit;
    outline: none;
  }
  select:focus, input:focus, textarea:focus { border-color: var(--accent); }
  textarea { resize: vertical; min-height: 88px; }
  .row { display: flex; gap: 10px; align-items: center; }
  .row > * { flex: 1; }
  .samples { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; }
  .sample-chip {
    background: rgba(108, 140, 255, 0.1); color: #b8c7ff;
    border: 1px solid rgba(108, 140, 255, 0.25);
    padding: 5px 9px; border-radius: 6px; font-size: 12px; cursor: pointer;
    max-width: 100%; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
  }
  .sample-chip:hover { background: rgba(108, 140, 255, 0.22); }
  .opt-row { display: grid; grid-template-columns: 110px 1fr 28px; gap: 6px; margin-bottom: 6px; }
  .icon-btn {
    background: transparent; color: var(--muted); border: 1px solid var(--border);
    border-radius: 6px; cursor: pointer; font-size: 14px;
  }
  .icon-btn:hover { color: var(--danger); border-color: var(--danger); }
  .add-opt {
    background: transparent; color: var(--accent); border: 1px dashed var(--border);
    width: 100%; padding: 6px; border-radius: 7px; cursor: pointer; font-size: 12.5px; margin-top: 4px;
  }
  .add-opt:hover { border-color: var(--accent); }
  .run-btn {
    margin-top: 14px; width: 100%; padding: 11px;
    background: var(--accent); color: #fff; border: none; border-radius: 9px;
    font-size: 14px; font-weight: 600; cursor: pointer;
  }
  .run-btn:hover { filter: brightness(1.08); }
  .run-btn:disabled { opacity: 0.55; cursor: wait; }
  .res-box {
    background: var(--card-2); border: 1px solid var(--border);
    border-radius: 10px; padding: 14px; margin-bottom: 14px;
  }
  .res-head {
    display: flex; justify-content: space-between; align-items: center; gap: 8px;
    margin-bottom: 10px; flex-wrap: wrap;
  }
  .res-model { font-size: 12.5px; font-weight: 600; color: var(--muted); }
  .res-ms { font-size: 12px; color: var(--accent-2); font-family: ui-monospace, monospace; }
  .winner {
    font-size: 18px; font-weight: 700; margin-bottom: 10px;
    display: flex; align-items: center; gap: 8px;
  }
  .winner-badge {
    font-size: 12px; font-weight: 600; padding: 2px 8px; border-radius: 6px;
    background: rgba(52, 211, 153, 0.16); color: var(--accent-2);
  }
  .bar-row { margin-bottom: 8px; }
  .bar-top { display: flex; justify-content: space-between; font-size: 12.5px; margin-bottom: 3px; }
  .bar-track { height: 8px; background: #12151e; border-radius: 999px; overflow: hidden; }
  .bar-fill { height: 100%; background: var(--accent); border-radius: 999px; transition: width 0.25s ease; }
  .bar-fill.best { background: var(--accent-2); }
  .status { font-size: 12.5px; color: var(--muted); min-height: 18px; margin-top: 8px; }
  .agree-tag {
    display: inline-block; font-size: 12px; padding: 3px 8px; border-radius: 6px; margin-bottom: 10px; font-weight: 600;
  }
  .agree-yes { background: rgba(52, 211, 153, 0.15); color: var(--accent-2); }
  .agree-no { background: rgba(251, 191, 36, 0.15); color: var(--warn); }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>Kiln Decision Model Playground</h1>
      <div class="sub">Test <code>kiln_decide</code> on your 62.7 MB 18L/20k distilled model and compare live with the 167.5 MB baseline</div>
    </div>
    <span class="pill" id="device-pill">Local kiln runtime</span>
  </header>

  <div class="presets" id="presets"></div>

  <div class="grid">
    <div class="card">
      <h2>Setup &amp; Input</h2>
      <div class="row">
        <div>
          <label for="model-select">Primary Model</label>
          <select id="model-select"></select>
        </div>
        <div>
          <label for="compare-select">Compare Against (Optional)</label>
          <select id="compare-select"></select>
        </div>
      </div>

      <label for="text-input">Input Text (State)</label>
      <textarea id="text-input" placeholder="Type any English text to classify..."></textarea>
      <div class="samples" id="sample-chips"></div>

      <div class="row">
        <div style="flex: 0 0 145px;">
          <label for="qtype">Decision Type</label>
          <select id="qtype">
            <option value="choice">choice (pick 1)</option>
            <option value="noul">noul (no / yes)</option>
            <option value="score">score (1..N)</option>
          </select>
        </div>
        <div>
          <label for="instructions">Question / Instructions</label>
          <input type="text" id="instructions" />
        </div>
      </div>

      <label>Options (key &amp; description)</label>
      <div id="options-list"></div>
      <button class="add-opt" id="add-opt-btn">+ Add option</button>

      <button class="run-btn" id="run-btn">Run Decision (Cmd/Ctrl + Enter)</button>
      <div class="status" id="status"></div>
    </div>

    <div class="card">
      <h2>Predictions</h2>
      <div id="results-area">
        <div style="color: var(--muted); font-size: 13.5px;">
          Pick an example preset or type your own text and click <b>Run Decision</b>.
          First run loads the model (~1s); subsequent calls run in ~10 ms.
        </div>
      </div>
    </div>
  </div>
</div>

<script>
const PRESETS = [
  {
    id: "banking",
    name: "Banking Intent",
    type: "choice",
    instructions: "What does the bank customer want?",
    options: [
      ["lost_card", "Lost or stolen card: freeze or replace a missing debit or credit card."],
      ["refund", "Refund or duplicate charge: customer was billed twice or wants money back."],
      ["exchange_rate", "Exchange rate: asking about currency conversion rates or international fees."],
      ["pin_reset", "Reset PIN: forgot card PIN or account passcode and needs to unlock it."],
      ["card_arrival", "Card arrival: asking when a newly ordered physical card will be delivered."],
      ["cash_withdrawal", "ATM cash withdrawal: issue taking cash out from an ATM machine."]
    ],
    samples: [
      "I think someone stole my wallet on the train, please freeze my Visa right now!",
      "Why did the coffee shop charge me $14.50 twice on my statement?",
      "What rate do I get if I convert 500 USD into Euros today?",
      "I entered the wrong PIN three times at the shop and my card got blocked.",
      "It has been two weeks since I ordered my new debit card and it still hasn't arrived."
    ]
  },
  {
    id: "news",
    name: "News Topic (AG News)",
    type: "choice",
    instructions: "Which section of a news site does this article belong to?",
    options: [
      ["world", "World news: politics, governments, wars, diplomacy and international affairs."],
      ["sports", "Sports: games, matches, athletes, teams and tournaments."],
      ["business", "Business: companies, markets, stocks, the economy and earnings."],
      ["sci_tech", "Science and technology: computers, software, the internet, space and research."]
    ],
    samples: [
      "Quarterly revenue jumped 18% as cloud demand lifted earnings past Wall Street forecasts.",
      "NASA's new space telescope captured high-resolution infrared spectra of a distant exoplanet.",
      "United scored twice in stoppage time to seal a dramatic comeback victory in the cup final.",
      "Foreign ministers met in Geneva today to negotiate a renewed trade and security treaty."
    ]
  },
  {
    id: "sentiment",
    name: "Movie Sentiment (Yes/No)",
    type: "noul",
    instructions: "Is this movie review positive?",
    options: [
      ["no", "A negative review: the writer disliked the movie."],
      ["yes", "A positive review: the writer liked the movie."]
    ],
    samples: [
      "An absolute masterpiece — deeply moving, sharp writing, and unforgettable performances.",
      "Painfully slow and predictable; I checked my watch four times before the credits rolled.",
      "Great visuals and soundtrack, even though the second half dragged a little bit."
    ]
  },
  {
    id: "rating",
    name: "Customer Rating (1-5 Stars)",
    type: "score",
    instructions: "How satisfied is the customer, from 1 to 5 stars?",
    options: [
      ["1", "1 star: a terrible experience, the customer is angry and will not return."],
      ["2", "2 stars: a poor experience with more bad than good."],
      ["3", "3 stars: an average experience, some good and some bad."],
      ["4", "4 stars: a good experience with small complaints."],
      ["5", "5 stars: an excellent experience, the customer loved it."]
    ],
    samples: [
      "Best ramen in the city! Broth was rich, staff were super friendly, zero wait.",
      "Food was okay, nothing special, and the music was a bit too loud.",
      "Waited 50 minutes for cold pasta and the waiter never even apologized. Never coming back."
    ]
  },
  {
    id: "expense",
    name: "Receipt / Expense Category",
    type: "choice",
    instructions: "Which personal expense category does this transaction belong to?",
    options: [
      ["groceries", "Groceries and supermarket food shopping."],
      ["dining", "Restaurants, cafes, coffee shops, and takeout meals."],
      ["transport", "Uber, taxi, fuel, gas station, bus, train, or parking."],
      ["utilities", "Electricity, water, internet, mobile phone bill, or rent."],
      ["health", "Pharmacy, medicine, doctor visit, clinic, or hospital."]
    ],
    samples: [
      "Paid $6.75 at Blue Bottle Coffee for an iced latte and croissant.",
      "CVS Pharmacy — ibuprofen, vitamin D, and prescription refill $34.20.",
      "Monthly fiber internet bill auto-pay $59.99.",
      "Uber trip from downtown to airport terminal 2 — $28.40."
    ]
  }
];

let currentPreset = PRESETS[0];

function renderPresets() {
  const el = document.getElementById("presets");
  el.innerHTML = "";
  PRESETS.forEach(p => {
    const b = document.createElement("button");
    b.className = "preset-btn" + (p.id === currentPreset.id ? " active" : "");
    b.textContent = p.name;
    b.onclick = () => selectPreset(p);
    el.appendChild(b);
  });
}

function renderOptions(opts) {
  const list = document.getElementById("options-list");
  list.innerHTML = "";
  opts.forEach(([k, d], idx) => {
    const row = document.createElement("div");
    row.className = "opt-row";
    row.innerHTML = `
      <input type="text" class="opt-key" value="${escapeHtml(k)}" placeholder="key" />
      <input type="text" class="opt-desc" value="${escapeHtml(d)}" placeholder="description" />
      <button class="icon-btn" title="Remove">&times;</button>
    `;
    row.querySelector(".icon-btn").onclick = () => {
      if (list.children.length > 2) row.remove();
    };
    list.appendChild(row);
  });
}

function escapeHtml(s) {
  return String(s).replace(/&/g,"&amp;").replace(/"/g,"&quot;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
}

function selectPreset(p) {
  currentPreset = p;
  renderPresets();
  document.getElementById("qtype").value = p.type;
  document.getElementById("instructions").value = p.instructions;
  renderOptions(p.options);
  document.getElementById("text-input").value = p.samples[0];
  const chips = document.getElementById("sample-chips");
  chips.innerHTML = "";
  p.samples.forEach((s, i) => {
    const c = document.createElement("button");
    c.className = "sample-chip";
    c.title = s;
    c.textContent = `Example ${i + 1}: ${s.slice(0, 48)}${s.length > 48 ? "..." : ""}`;
    c.onclick = () => {
      document.getElementById("text-input").value = s;
      runDecision();
    };
    chips.appendChild(c);
  });
}

function readOptions() {
  const rows = document.querySelectorAll("#options-list .opt-row");
  return Array.from(rows).map(r => [
    r.querySelector(".opt-key").value.trim() || "opt",
    r.querySelector(".opt-desc").value.trim()
  ]);
}

function renderResultCard(res, label) {
  const sorted = [...res.options].sort((a, b) => b.prob - a.prob);
  const top = sorted[0];
  const bars = sorted.map((o, i) => `
    <div class="bar-row">
      <div class="bar-top">
        <span><b>${escapeHtml(o.key)}</b> <span style="color:var(--muted)">${escapeHtml(o.desc.slice(0, 52))}${o.desc.length > 52 ? "..." : ""}</span></span>
        <span style="font-family:ui-monospace,monospace">${(o.prob * 100).toFixed(1)}%</span>
      </div>
      <div class="bar-track"><div class="bar-fill ${i === 0 ? "best" : ""}" style="width:${(o.prob * 100).toFixed(2)}%"></div></div>
    </div>
  `).join("");
  return `
    <div class="res-box">
      <div class="res-head">
        <span class="res-model">${escapeHtml(label)}</span>
        <span class="res-ms">${res.ms.toFixed(1)} ms</span>
      </div>
      <div class="winner">
        <span>${escapeHtml(top.key)}</span>
        <span class="winner-badge">${(top.prob * 100).toFixed(1)}%</span>
      </div>
      ${bars}
    </div>
  `;
}

async function runDecision() {
  const btn = document.getElementById("run-btn");
  const status = document.getElementById("status");
  const model = document.getElementById("model-select").value;
  const compare = document.getElementById("compare-select").value;
  const text = document.getElementById("text-input").value.trim();
  const qtype = document.getElementById("qtype").value;
  const instructions = document.getElementById("instructions").value.trim();
  const options = readOptions();

  if (!text) { status.textContent = "Please enter some text."; return; }
  btn.disabled = true;
  status.textContent = "Running kiln_decide...";
  try {
    const resp = await fetch("/api/decide", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({ model, compare_model: compare || null, type: qtype, instructions, options, text })
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || "Request failed");

    let html = "";
    if (data.compare) {
      const same = data.primary.best_key === data.compare.best_key;
      html += `<div class="agree-tag ${same ? "agree-yes" : "agree-no"}">${same ? "✓ Both models agree: " + escapeHtml(data.primary.best_key) : "≠ Models differ (" + escapeHtml(data.primary.best_key) + " vs " + escapeHtml(data.compare.best_key) + ")"}</div>`;
    }
    const mLabel = document.getElementById("model-select").selectedOptions[0].textContent;
    html += renderResultCard(data.primary, mLabel);
    if (data.compare) {
      const cLabel = document.getElementById("compare-select").selectedOptions[0].textContent;
      html += renderResultCard(data.compare, cLabel);
    }
    document.getElementById("results-area").innerHTML = html;
    status.textContent = "Done.";
  } catch (e) {
    status.textContent = "Error: " + e.message;
  } finally {
    btn.disabled = false;
  }
}

document.getElementById("add-opt-btn").onclick = () => {
  const opts = readOptions();
  opts.push(["option_" + (opts.length + 1), ""]);
  renderOptions(opts);
};
document.getElementById("run-btn").onclick = runDecision;
document.addEventListener("keydown", e => {
  if ((e.metaKey || e.ctrlKey) && e.key === "Enter") runDecision();
});

async function init() {
  const resp = await fetch("/api/models");
  const data = await resp.json();
  const sel = document.getElementById("model-select");
  const csel = document.getElementById("compare-select");
  csel.innerHTML = `<option value="">None (single model)</option>`;
  data.models.forEach(m => {
    const label = `${m.label} [${m.mb} MB]`;
    sel.add(new Option(label, m.id));
    csel.add(new Option(label, m.id));
  });
  // Default compare to Baseline 262k if present
  const baseline = data.models.find(m => m.id === "embeddinggemma-2-UD-Q4_K_XL.gguf");
  if (baseline) csel.value = baseline.id;
  selectPreset(PRESETS[0]);
  runDecision();
}
init();
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _send_json(self, code: int, obj: dict) -> None:
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path == "/" or self.path.startswith("/?"):
            raw = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
        elif self.path == "/api/models":
            self._send_json(200, {"models": discover_models()})
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path != "/api/decide":
            self.send_error(404)
            return
        try:
            ln = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(ln).decode("utf-8"))
            model = body["model"]
            compare = body.get("compare_model")
            qtype = body["type"]
            instructions = body["instructions"]
            options = body["options"]
            text = body["text"]
            qid = f"ui:{qtype}:{hash((instructions, tuple(tuple(o) for o in options)))}"
            primary = run_decide(model, qtype, instructions, options, text, qid)
            out = {"primary": primary}
            if compare and compare != model:
                out["compare"] = run_decide(compare, qtype, instructions, options, text, qid)
            self._send_json(200, out)
        except Exception as e:
            self._send_json(500, {"error": str(e)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Kiln Decision UI running at http://{args.host}:{args.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
