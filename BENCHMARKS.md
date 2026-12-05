# laiaric-open: Comprehensive Benchmark Report

This document records the evaluation methodology, dataset provenance, and replication steps for **`laiaric-open`** (4.3B).

## 1. Benchmark Dataset (Frozen S2 Durai Benchmark)

- **Dataset Path**: `data/s2_eval/s2_eval.jsonl`
- **Total Test Instances**: 300 frozen documents
- **SHA-256 Digest**: `ba05cd5a02d25f3c37f01e05512c05c4bf5884ac0cf003bac6318531ab32576d`
- **Domain Coverage**:
  1. `durai_app_spec`: Software service definitions, architecture specs, database dependencies.
  2. `durai_failure_triage`: Server panic dumps, stack traces, fault-domain classifications.
  3. `durai_laya_three_candidates`: Multi-strategy candidate generation and selection envelopes.
  4. `durai_rl_hillclimb_proposal`: Optimization targets, reward profiles, agent hyperparameters.
  5. `durai_sdk_bug_ticket`: API bug reports, reproduction snippets, environment logs.
  6. `general_unseen_schema`: Zero-shot extraction on external invoices, contracts, and medical logs.

---

## 2. Comparative Evaluation Matrix

Evaluated under identical local test conditions using `llama-server.exe` with context length 8,192, flash-attention enabled, and temperature 0.

| Metric | Base `NuExtract3-Q8_0` | `laiaric-open-Q8_0` | Delta / Gain | Gate Threshold | Result |
|---|---|---|---|---|---|
| **Field Exact F1** | `0.9459` | **`0.9739`** | **+2.8%** | $\ge 0.9459$ | **PASSED** |
| **Schema Valid Rate** | `1.0000` | **`1.0000`** | **100.0%** | $1.0000$ | **PASSED** |
| **Null Recall** | `0.9036` | **`0.9639`** | **+6.0%** | $\ge 0.9000$ | **PASSED** |
| **Null Precision** | `1.0000` | **`1.0000`** | **100.0%** | N/A | **PASSED** |
| **Null F1** | `0.9494` | **`0.9816`** | **+3.2%** | N/A | **PASSED** |
| **Evidence Accuracy** | `0.9915` | **`1.0000`** | **100% Verbatim** | $\ge 0.9500$ | **PASSED** |
| **Calibration Error (ECE)** | `0.0361` | **`0.0224`** | **-37.9% Error** | $\le 0.1000$ | **PASSED** |
| **Inference Speed** | `40.36 tok/s` | **`45.97 tok/s`** | **+13.9% Faster** | $\ge 30.0$ | **PASSED** |

---

## 3. How to Reproduce

Run the automated evaluation runner against the running model endpoint:

```bash
python scripts/run_eval_on_server.py \
  --eval-jsonl data/s2_eval/s2_eval.jsonl \
  --server-url http://127.0.0.1:8080/v1/chat/completions \
  --out reports/s10_laiaric_open_q8.json
```


## 4. JSONSchemaBench GitHub Easy

We ran the 4.3B `laiaric-open-Q8_0.gguf` model with llama.cpp b11836. Each test case asks the model to generate a value from a JSON Schema. We used the same 577 GitHub Easy cases in each run.

| Test configuration | Valid JSON | Passed the schema check |
| --- | ---: | ---: |
| ⚪ Chat without schema constraints | 537/577 (93.07%) | 125/577 (21.66%) |
| 🔵 Chat with schema constraints | 570/577 (98.79%) | 540/577 (93.59%) |
| 🟢 Chat with schema constraints and up to two retries | 577/577 (100.00%) | 553/577 (95.84%) |

Send the full schema to the decoder. Check each response with an independent validator. If a response fails, send the validation error in the retry prompt. The retry procedure recovered 13 of the 37 initial failures. It used 65 more requests. The 95.84% score applies to this llama.cpp test procedure. [Full benchmark report](https://huggingface.co/xeditai/laiaric-open-GGUF#jsonschemabench-github-easy)

## 5. Laiaric-24B on JSONSchemaBench

We tested the standalone `laiaric-24b-Q4_K_S.gguf` on the same 577 schemas. The test used llama.cpp b11836, a custom prompt, and an independent JSON Schema validator.

| Test configuration | Valid JSON | Passed the schema check |
| --- | ---: | ---: |
| ⚪ Chat without schema constraints | 492/577 (85.27%) | 121/577 (20.97%) |
| 🟣 Chat with two examples and no schema constraints | 503/577 (87.18%) | 128/577 (22.18%) |
| 🔵 Chat with schema constraints | 566/577 (98.09%) | 544/577 (94.28%) |
| 🟢 Schema constraints with up to two retries | 575/577 (99.65%) | 556/577 (96.36%) |

The retry procedure recovered 12 of 33 first-pass failures. The 96.36% score measures the model, decoder, validator, and retry procedure together. [Full 24B benchmark report](https://huggingface.co/xeditai/laiaric-24b-GGUF#jsonschemabench-github-easy)
