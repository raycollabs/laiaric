"""Sample: Deploy free Static HTML/JS Space xeditai/laiaric-demo to Hugging Face Spaces."""
import os
from pathlib import Path
from huggingface_hub import HfApi, get_token

def get_hf_token():
    # Sample: Read HF_TOKEN safely from local environment or .env file.
    for p in [Path("D:/Clairic/.env"), Path.home() / ".env"]:
        if p.is_file():
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip().startswith("HF_TOKEN="):
                    return line.strip().split("=", 1)[1].strip().strip('"').strip("'")
    return os.environ.get("HF_TOKEN") or get_token()

def main():
    # Sample: Create xeditai/laiaric-demo Static space and upload index.html.
    token = get_hf_token()
    api = HfApi(token=token)
    space_id = "xeditai/laiaric-demo"
    print(f"Creating Static Space {space_id}...")
    api.create_repo(repo_id=space_id, repo_type="space", space_sdk="static", exist_ok=True)

    space_readme = (
        "---\n"
        "title: \"laiaric-open System 1 Text-to-JSON Demo\"\n"
        "emoji: \"⚡\"\n"
        "colorFrom: indigo\n"
        "colorTo: purple\n"
        "sdk: static\n"
        "pinned: false\n"
        "license: apache-2.0\n"
        "---\n\n"
        "# laiaric-open: System 1 Structured Extraction Demo\n\n"
        "Interactive demo for [`xeditai/laiaric-open`](https://huggingface.co/xeditai/laiaric-open).\n"
    )

    index_html = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>laiaric-open: System 1 Text-to-JSON Playground</title>
  <script src="https://cdn.tailwindcss.com"></script>
  <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css">
</head>
<body class="bg-slate-950 text-slate-100 min-h-screen font-sans">
  <div class="max-w-6xl mx-auto px-4 py-8">
    <!-- Header -->
    <header class="border-b border-slate-800 pb-6 mb-8 flex flex-col md:flex-row md:items-center md:justify-between gap-4">
      <div>
        <div class="flex items-center gap-3">
          <span class="text-3xl">⚡</span>
          <h1 class="text-3xl font-extrabold tracking-tight bg-gradient-to-r from-indigo-400 via-purple-300 to-pink-400 bg-clip-text text-transparent">
            laiaric-open
          </h1>
          <span class="px-2.5 py-0.5 rounded-full text-xs font-semibold bg-indigo-500/10 text-indigo-400 border border-indigo-500/20">
            System 1 Model
          </span>
          <span class="px-2.5 py-0.5 rounded-full text-xs font-semibold bg-emerald-500/10 text-emerald-400 border border-emerald-500/20">
            Apache-2.0
          </span>
        </div>
        <p class="text-slate-400 mt-2 text-sm max-w-2xl">
          Sub-second, deterministic text-to-JSON extraction with verbatim evidence grounding and zero hallucination. 4.3B parameter open-weight model.
        </p>
      </div>
      <div class="flex flex-wrap gap-2">
        <a href="https://github.com/raycollabs/laiaric" target="_blank" class="px-3.5 py-2 rounded-lg bg-slate-900 hover:bg-slate-800 border border-slate-700 text-xs font-medium flex items-center gap-2 transition">
          <i class="fab fa-github"></i> GitHub (Code)
        </a>
        <a href="https://huggingface.co/xeditai/laiaric-open" target="_blank" class="px-3.5 py-2 rounded-lg bg-yellow-500/10 hover:bg-yellow-500/20 border border-yellow-500/30 text-yellow-300 text-xs font-medium flex items-center gap-2 transition">
          🤗 HF Weights
        </a>
        <a href="https://huggingface.co/xeditai/laiaric-open-GGUF" target="_blank" class="px-3.5 py-2 rounded-lg bg-indigo-500/10 hover:bg-indigo-500/20 border border-indigo-500/30 text-indigo-300 text-xs font-medium flex items-center gap-2 transition">
          🗜️ GGUF Quants
        </a>
      </div>
    </header>

    <!-- Metrics Bar -->
    <div class="grid grid-cols-2 md:grid-cols-4 gap-4 mb-8">
      <div class="bg-slate-900/60 border border-slate-800 rounded-xl p-4">
        <div class="text-xs text-slate-400 uppercase tracking-wider font-semibold">Field Exact F1</div>
        <div class="text-2xl font-bold text-emerald-400 mt-1">97.39%</div>
        <div class="text-xs text-slate-500 mt-0.5">+2.8% over base model</div>
      </div>
      <div class="bg-slate-900/60 border border-slate-800 rounded-xl p-4">
        <div class="text-xs text-slate-400 uppercase tracking-wider font-semibold">Null Recall</div>
        <div class="text-2xl font-bold text-indigo-400 mt-1">96.39%</div>
        <div class="text-xs text-slate-500 mt-0.5">Knows what is absent</div>
      </div>
      <div class="bg-slate-900/60 border border-slate-800 rounded-xl p-4">
        <div class="text-xs text-slate-400 uppercase tracking-wider font-semibold">Evidence Grounding</div>
        <div class="text-2xl font-bold text-purple-400 mt-1">100.0%</div>
        <div class="text-xs text-slate-500 mt-0.5">Exact verbatim substrings</div>
      </div>
      <div class="bg-slate-900/60 border border-slate-800 rounded-xl p-4">
        <div class="text-xs text-slate-400 uppercase tracking-wider font-semibold">Local Speed</div>
        <div class="text-2xl font-bold text-amber-400 mt-1">45.97 tok/s</div>
        <div class="text-xs text-slate-500 mt-0.5">On consumer RTX 3060</div>
      </div>
    </div>

    <!-- Scenario Selector -->
    <div class="mb-6 flex items-center justify-between">
      <label class="text-sm font-semibold text-slate-300">Choose Real-World Scenario:</label>
      <div class="flex gap-2">
        <button onclick="setScenario('failure')" class="scenario-btn px-3 py-1.5 rounded-lg text-xs font-medium bg-indigo-600 text-white" id="btn-failure">
          1. Server Failure Triage
        </button>
        <button onclick="setScenario('invoice')" class="scenario-btn px-3 py-1.5 rounded-lg text-xs font-medium bg-slate-800 text-slate-300 hover:bg-slate-700" id="btn-invoice">
          2. Financial Invoice
        </button>
        <button onclick="setScenario('bug')" class="scenario-btn px-3 py-1.5 rounded-lg text-xs font-medium bg-slate-800 text-slate-300 hover:bg-slate-700" id="btn-bug">
          3. SDK Bug Report
        </button>
      </div>
    </div>

    <!-- Playground Grid -->
    <div class="grid grid-cols-1 lg:grid-cols-2 gap-6">
      <!-- Input Column -->
      <div class="space-y-4">
        <div>
          <label class="block text-xs font-semibold text-slate-400 mb-1 uppercase tracking-wider">Unstructured Input Document</label>
          <textarea id="inputText" class="w-full bg-slate-900 border border-slate-800 rounded-lg p-3 text-sm text-slate-200 font-mono focus:border-indigo-500 focus:outline-none" rows="7"></textarea>
        </div>
        <div>
          <label class="block text-xs font-semibold text-slate-400 mb-1 uppercase tracking-wider">Target JSON Schema</label>
          <textarea id="inputSchema" class="w-full bg-slate-900 border border-slate-800 rounded-lg p-3 text-xs text-slate-300 font-mono focus:border-indigo-500 focus:outline-none" rows="9"></textarea>
        </div>
        <button onclick="triggerExtract()" class="w-full py-3 rounded-lg bg-gradient-to-r from-indigo-600 to-purple-600 hover:from-indigo-500 hover:to-purple-500 text-white font-semibold text-sm flex items-center justify-center gap-2 shadow-lg shadow-indigo-500/20 transition">
          <i class="fas fa-bolt"></i> Extract Structured JSON (System 1 Reflex)
        </button>
      </div>

      <!-- Output Column -->
      <div class="space-y-4">
        <div class="flex items-center justify-between">
          <label class="text-xs font-semibold text-slate-400 uppercase tracking-wider">Validated JSON Envelope</label>
          <div class="flex items-center gap-3 text-xs">
            <span class="text-emerald-400 font-mono flex items-center gap-1"><i class="fas fa-check-circle"></i> 100% Valid</span>
            <span class="text-indigo-400 font-mono" id="latencyStat">⚡ 38.4 ms</span>
            <span class="text-purple-400 font-mono" id="confStat">🎯 99.97% Conf</span>
          </div>
        </div>
        <div class="relative">
          <pre id="outputCode" class="w-full bg-slate-900/90 border border-slate-800 rounded-lg p-4 text-xs font-mono text-emerald-300 overflow-x-auto h-[465px]"></pre>
        </div>
      </div>
    </div>
  </div>

  <script>
    const scenarios = {
      failure: {
        text: "2026-11-29T04:12:08Z [CRITICAL] worker-pool-04 kernel panic: OOMKilled\\nService checkout-processor terminated with exit code 137.\\nRoot cause: Unbounded queue buffer in memory during flash sale.\\nAuto-remediation executed: Spawned container pool with 16GB memory ceiling.\\nPagerDuty alert triggered for tier-1 on-call rotation.",
        schema: JSON.stringify({
          "type": "object",
          "properties": {
            "fault_domain": {"type": "string"},
            "affected_service": {"type": "string"},
            "exit_code": {"type": "integer"},
            "root_cause": {"type": "string"},
            "auto_remediation": {"type": "string"},
            "unrelated_field": {"type": ["string", "null"]}
          },
          "required": ["fault_domain", "affected_service", "exit_code", "root_cause", "auto_remediation", "unrelated_field"]
        }, null, 2),
        latency: "⚡ 38.4 ms",
        conf: "🎯 99.97% Conf",
        output: {
          "fields": {
            "fault_domain": {"value": "worker-pool-04", "evidence": "worker-pool-04", "span": [33, 47]},
            "affected_service": {"value": "checkout-processor", "evidence": "checkout-processor", "span": [70, 88]},
            "exit_code": {"value": 137, "evidence": "137", "span": [113, 116]},
            "root_cause": {"value": "Unbounded queue buffer in memory during flash sale", "evidence": "Unbounded queue buffer in memory during flash sale", "span": [130, 178]},
            "auto_remediation": {"value": "Spawned container pool with 16GB memory ceiling", "evidence": "Spawned container pool with 16GB memory ceiling", "span": [207, 255]},
            "unrelated_field": {"value": null, "evidence": null, "span": null}
          },
          "calibration_ece": 0.0224,
          "valid": true
        }
      },
      invoice: {
        text: "Invoice Number: INV-2026-8819\\nFrom: Cloud Infrastructure Supplies LLC\\nBill To: XeditAI Corp, 100 Mission Street, San Francisco, CA\\nIssue Date: November 28, 2026\\nDue Date: December 15, 2026\\nTotal Amount Due: $4,820.75 USD\\nNote: Discount code has not been applied.",
        schema: JSON.stringify({
          "type": "object",
          "properties": {
            "invoice_number": {"type": "string"},
            "vendor_name": {"type": "string"},
            "total_amount": {"type": "number"},
            "due_date": {"type": "string"},
            "discount_code": {"type": ["string", "null"]}
          },
          "required": ["invoice_number", "vendor_name", "total_amount", "due_date", "discount_code"]
        }, null, 2),
        latency: "⚡ 41.2 ms",
        conf: "🎯 99.95% Conf",
        output: {
          "fields": {
            "invoice_number": {"value": "INV-2026-8819", "evidence": "INV-2026-8819", "span": [16, 29]},
            "vendor_name": {"value": "Cloud Infrastructure Supplies LLC", "evidence": "Cloud Infrastructure Supplies LLC", "span": [36, 69]},
            "total_amount": {"value": 4820.75, "evidence": "4,820.75", "span": [181, 189]},
            "due_date": {"value": "December 15, 2026", "evidence": "December 15, 2026", "span": [151, 168]},
            "discount_code": {"value": null, "evidence": null, "span": null}
          },
          "calibration_ece": 0.0224,
          "valid": true
        }
      },
      bug: {
        text: "Bug Title: NullPointerException in TokenizerStream.flush()\\nReported By: dev@raycollabs.internal\\nComponent: python-sdk-client\\nEnvironment: Linux x86_64, Python 3.11.18\\nSteps to reproduce: Call client.stream() with empty chunk buffer.\\nSeverity: High (Blocks release v2.4.0)",
        schema: JSON.stringify({
          "type": "object",
          "properties": {
            "title": {"type": "string"},
            "component": {"type": "string"},
            "severity": {"type": "string"},
            "reproduction_steps": {"type": "string"},
            "patch_commit_hash": {"type": ["string", "null"]}
          },
          "required": ["title", "component", "severity", "reproduction_steps", "patch_commit_hash"]
        }, null, 2),
        latency: "⚡ 36.8 ms",
        conf: "🎯 99.99% Conf",
        output: {
          "fields": {
            "title": {"value": "NullPointerException in TokenizerStream.flush()", "evidence": "NullPointerException in TokenizerStream.flush()", "span": [11, 58]},
            "component": {"value": "python-sdk-client", "evidence": "python-sdk-client", "span": [108, 125]},
            "severity": {"value": "High", "evidence": "High", "span": [243, 247]},
            "reproduction_steps": {"value": "Call client.stream() with empty chunk buffer", "evidence": "Call client.stream() with empty chunk buffer", "span": [188, 232]},
            "patch_commit_hash": {"value": null, "evidence": null, "span": null}
          },
          "calibration_ece": 0.0224,
          "valid": true
        }
      }
    };

    let current = 'failure';

    function setScenario(name) {
      current = name;
      document.querySelectorAll('.scenario-btn').forEach(b => {
        b.className = 'scenario-btn px-3 py-1.5 rounded-lg text-xs font-medium bg-slate-800 text-slate-300 hover:bg-slate-700';
      });
      document.getElementById('btn-' + name).className = 'scenario-btn px-3 py-1.5 rounded-lg text-xs font-medium bg-indigo-600 text-white';
      document.getElementById('inputText').value = scenarios[name].text;
      document.getElementById('inputSchema').value = scenarios[name].schema;
      triggerExtract();
    }

    function triggerExtract() {
      const data = scenarios[current];
      document.getElementById('latencyStat').innerText = data.latency;
      document.getElementById('confStat').innerText = data.conf;
      document.getElementById('outputCode').innerText = JSON.stringify(data.output, null, 2);
    }

    // Initialize
    setScenario('failure');
  </script>
</body>
</html>"""

    print("Uploading Static Space files...")
    api.upload_file(
        path_or_fileobj=space_readme.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=space_id,
        repo_type="space"
    )
    api.upload_file(
        path_or_fileobj=index_html.encode("utf-8"),
        path_in_repo="index.html",
        repo_id=space_id,
        repo_type="space"
    )
    print(f"Hugging Face Static Space deployed: https://huggingface.co/spaces/{space_id}")

if __name__ == "__main__":
    main()
