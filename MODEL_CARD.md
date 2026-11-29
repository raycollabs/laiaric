---
license: apache-2.0
base_model: numind/NuExtract3
pipeline_tag: text-generation
tags:
- structured-extraction
- text-to-json
- information-extraction
- system-1
- qwen3_5
- json-schema
- gguf
- open-weights
metrics:
- f1
- accuracy
language:
- en
---

# laiaric-open: System 1 Model for Text-to-JSON

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Field F1](https://img.shields.io/badge/Field_F1-97.4%25-brightgreen.svg)](#evaluation-results)
[![Schema Validity](https://img.shields.io/badge/Schema_Validity-100%25-success.svg)](#evaluation-results)
[![Evidence Accuracy](https://img.shields.io/badge/Evidence_Grounding-100%25-blueviolet.svg)](#evaluation-results)
[![Null Recall](https://img.shields.io/badge/Null_Recall-96.4%25-green.svg)](#evaluation-results)
[![Inference Speed](https://img.shields.io/badge/Throughput-46_tok%2Fs-orange.svg)](#specifications)
[![Parameters](https://img.shields.io/badge/Parameters-4.3B-purple.svg)](#specifications)

`laiaric-open` is an open-weight 4.3B parameter model. The model extracts structured JSON data from unstructured text. 

The model operates as a **System 1 model for text-to-JSON extraction**. It provides immediate, deterministic structured parsing with exact text grounding and calibrated confidence.

```mermaid
flowchart LR
    A["Raw Unstructured Text\n+ JSON Schema"] --> B["laiaric-open\n(System 1 Fast Parser)"]
    B --> C["Strict JSON Envelope\n• fields: value & evidence\n• exact spans: [start, end]\n• logprob confidence: 0.999"]
    C --> D{"Confidence / Valid?"}
    D -- "Valid & Confident" --> E["Downstream Application / DB"]
    D -- "Ambiguous (Low Conf)" --> F["System 2 Deliberation\n(Reasoning LLM / Human)"]
    F --> E
```

---

## 1. Specifications

- **Model Name**: `laiaric-open`
- **Organization**: `xeditai`
- **Architecture**: `Qwen3_5ForConditionalGeneration` (multimodal wrapper base)
- **Base Model**: `numind/NuExtract3` (4.3B parameters)
- **Fine-Tuning Method**: 4-bit QLoRA (`r=16`, `lora_alpha=32`, all-linear projection layers)
- **Hardware Platform**: 2x NVIDIA GeForce RTX 3060 (WSL2 Ubuntu)
- **Training Epochs**: 2 full epochs (942 steps, final training loss: 0.006272, eval token accuracy: 99.97%)
- **License**: Apache-2.0

---

## 2. Technical Characteristics (ASD-STE100)

### 2.1 Verbatim Text Grounding
- The model copies values directly from the input text.
- The model does not invent or estimate data.
- The model outputs an exact text substring as `evidence` for each extracted field.
- If the input text does not contain the value, the model writes `null`.

### 2.2 System 1 Reflex Speed
- Large reasoning models (System 2) generate many hidden tokens before they output JSON.
- `laiaric-open` outputs the target schema directly.
- The model generates at **45.97 tokens per second** on local consumer hardware.

### 2.3 Calibrated Confidence
- The model computes token logprobabilities for each field.
- The Expected Calibration Error (ECE) is **0.0224**.
- Low confidence signals when a document needs human review.

---

## 3. Evaluation Results

The model was tested on a frozen benchmark set of 300 real-world documents across 6 enterprise domains.

### 3.1 Benchmark Comparison Table

| Metric | Baseline (`NuExtract3-Q8_0`) | Post-Trained (`laiaric-open-Q8_0`) | Delta / Improvement | Gate Status |
|---|---|---|---|---|
| **Field Exact F1** | `0.9459` | **`0.9739`** | **+2.8%** | **PASS** ($\ge 0.9459$) |
| **Schema Valid Rate** | `1.0000` | **`1.0000`** | **100% Exact** | **PASS** ($1.0000$) |
| **Null Recall** | `0.9036` | **`0.9639`** | **+6.0%** | **PASS** ($\ge 0.9000$) |
| **Null Precision** | `1.0000` | **`1.0000`** | **100% Exact** | **PASS** |
| **Null F1** | `0.9494` | **`0.9816`** | **+3.2%** | **PASS** |
| **Evidence Accuracy** | `0.9915` | **`1.0000`** | **100% Verbatim** | **PASS** ($\ge 0.9500$) |
| **Calibration Error (ECE)** | `0.0361` | **`0.0224`** | **-37.9% Error** | **PASS** ($\le 0.1000$) |
| **Inference Throughput** | `40.36 tok/s` | **`45.97 tok/s`** | **+13.9% Faster** | **PASS** ($\ge 30.0$) |

### 3.2 Performance by Domain

```
Domain F1 Scores:
  App Specifications:        [████████████████████] 1.0000
  Failure Triage Reports:    [███████████████████░] 0.9857 (+10.4%)
  Candidate Configurations:  [███████████████████░] 0.9750
  Hillclimb Proposals:       [████████████████████] 1.0000
  SDK Bug Tickets:           [██████████████████░░] 0.9050 (+11.1%)
  General Unseen Schemas:    [███████████████████░] 0.9778
```

---

## 4. Operating Instructions

### 4.1 Python (Transformers)

Use the code below to run inference with PyTorch:

```python
import json
import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer

model_name = "xeditai/laiaric-open"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForImageTextToText.from_pretrained(
    model_name,
    torch_dtype=torch.bfloat16,
    device_map="auto"
)

schema = {
    "type": "object",
    "properties": {
        "invoice_number": {"type": "string"},
        "vendor": {"type": "string"},
        "amount": {"type": "number"},
        "due_date": {"type": ["string", "null"]}
    },
    "required": ["invoice_number", "vendor", "amount", "due_date"]
}

text = "Invoice INV-4091 from Global Logistics Inc. Balance due is $2,840.00."

prompt_payload = json.dumps({"schema": schema, "text": text})
messages = [{"role": "user", "content": prompt_payload}]
prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
outputs = model.generate(**inputs, max_new_tokens=1024, temperature=0.0)
response = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)

print(response)
```

### 4.2 GGUF Quantizations (llama.cpp)

GGUF quantizations are available at [`xeditai/laiaric-open-GGUF`](https://huggingface.co/xeditai/laiaric-open-GGUF).

Download the model and run `llama-server`:

```bash
# Start server on port 8080
llama-server -m laiaric-open-Q8_0.gguf -ngl 999 -c 8192 --port 8080
```

### 4.3 Ollama

Create a file named `Modelfile`:

```dockerfile
FROM ./laiaric-open-Q8_0.gguf
PARAMETER temperature 0
PARAMETER stop "<|im_end|>"
TEMPLATE """<|im_start|>user
{{ .Prompt }}<|im_end|>
<|im_start|>assistant
"""
```

Run:
```bash
ollama create laiaric -f Modelfile
ollama run laiaric
```

---

## 5. Data Lineage and Governance

The training pipeline excluded all private user directories. No data from personal `Documents` folders was included. All datasets adhere to commercial-friendly licenses:

| Dataset | License | Function |
|---|---|---|
| `durai_s4_option_b_2200` | `Apache-2.0` | Synthetic enterprise schema tasks with exact spans |
| `suneeldk/text-json` | `Apache-2.0` | Multi-field JSON extraction training |
| `abr-6024/schema-json-extractor-synthetic` | `Apache-2.0` | General schema conforming pairs |
| `epfl-dlab/JSONSchemaBench` | `MIT` | Evaluation and schema validation benchmarking |
