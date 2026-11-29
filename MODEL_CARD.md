# laiaric-open

- **License**: `Apache-2.0`
- **Base model**: `numind/NuExtract3` (4.3B, `Qwen3_5ForConditionalGeneration`)
- **Input format**: Text with JSON Schema
- **Output format**: Verbatim structured extraction envelope (`fields`, `value`, `evidence`, `spans`, `confidence`)
- **Training**: 4-bit QLoRA, 2 epochs across 2x NVIDIA RTX 3060 (WSL2), 7,528 verified pairs. Final training loss: `0.006272`, eval token accuracy: `99.97%`.
- **Quantizations**:
  - `laiaric-open-Q8_0.gguf` (4.2 GB, 8.5 BPW) [Compatibility alias: `clairic-open-Q8_0.gguf`]
  - `laiaric-open-Q4_K_M.gguf` (2.6 GB, 5.1 BPW) [Compatibility alias: `clairic-open-Q4_K_M.gguf`]
  - `laiaric-open-BF16.gguf` (7.9 GB, 16.0 BPW)

## Evaluation Metrics (Frozen S2 Durai Benchmark)

Evaluated against the frozen S2 Durai test benchmark (6 domains: `durai_app_spec`, `durai_failure_triage`, `durai_laya_three_candidates`, `durai_rl_hillclimb_proposal`, `durai_sdk_bug_ticket`, `general_unseen_schema`).

| Metric | Baseline (`NuExtract3-Q8_0`) | Post-Trained (`laiaric-open-Q8_0`) | Delta / Improvement | Release Gate Status |
|---|---|---|---|---|
| **Field F1** | `0.9459` | **`0.9739`** | **+2.8%** | **PASS** ($\ge 0.9459$) |
| **Schema Valid Rate** | `1.0000` | **`1.0000`** | **100% Exact** | **PASS** ($1.0000$) |
| **Null Recall** | `0.9036` | **`0.9639`** | **+6.0%** | **PASS** ($\ge 0.9000$) |
| **Null Precision** | `1.0000` | **`1.0000`** | **100% Exact** | **PASS** |
| **Null F1** | `0.9494` | **`0.9816`** | **+3.2%** | **PASS** |
| **Evidence Accuracy** | `0.9915` | **`1.0000`** | **100% Verbatim** | **PASS** ($\ge 0.9500$) |
| **Calibration Error (ECE)** | `0.0361` | **`0.0224`** | **-37.9% Error** | **PASS** ($\le 0.1000$) |
| **Speed (tokens / sec)** | `40.36` | **`45.97`** | **+13.9% Faster** | **PASS** ($\ge 30.0$) |

### Per-Domain Field F1 Scores

- `durai_app_spec`: **1.0000** (Base: 1.0000)
- `durai_failure_triage`: **0.9857** (Base: 0.8813, **+10.4%**)
- `durai_laya_three_candidates`: **0.9750** (Base: 1.0000)
- `durai_rl_hillclimb_proposal`: **1.0000** (Base: 1.0000)
- `durai_sdk_bug_ticket`: **0.9050** (Base: 0.7938, **+11.1%**)
- `general_unseen_schema`: **0.9778** (Base: 1.0000)

## Data Sources & Provenance

Strictly excluded all private directories (no `Documents` folder data). Fully Apache-2.0 and MIT compliant.

| Source ID | License | Purpose |
|---|---|---|
| `durai_s4_option_b_2200` | `Apache-2.0` | Synthetic Durai schema tasks with verbatim spans |
| `suneeldk/text-json` | `Apache-2.0` | Multi-field JSON extraction pairs |
| `abr-6024/schema-json-extractor-synthetic` | `Apache-2.0` | General schema conformant extraction |
| `epfl-dlab/JSONSchemaBench` | `MIT` | Schema validation and edge-case benchmarking |
