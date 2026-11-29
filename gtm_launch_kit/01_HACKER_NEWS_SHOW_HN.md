# Hacker News: Show HN Submission Draft

**Submission Title**:  
`Show HN: laiaric-open – Fast, open-weight text-to-JSON model with verbatim grounding (Apache-2.0)`

**Link**:  
`https://github.com/raycollabs/laiaric`

**Submission Text / Top Comment (Post this immediately upon submitting)**:

```markdown
Hi HN!

We built **laiaric-open**, an Apache-2.0 4.3B parameter model designed as a "System 1" reflex model for converting unstructured text into strict JSON.

### The Problem
Almost everyone building agent workflows or data pipelines today sends raw text to giant reasoning LLMs (o3, DeepSeek-R1, Claude 3.5, GPT-4o) just to extract structured data. This causes:
1. High latency (15–30 seconds waiting for chain-of-thought tokens).
2. High inference bills for a task that is fundamentally perception, not philosophical reasoning.
3. Subtle hallucinations where the model paraphrases numbers or keys instead of extracting verbatim truth.

Cloudflare recently published research on their internal model "Clairic", demonstrating that small, dedicated extraction models can outperform 70B models on structured tasks. But Clairic was not released as open weights. We wanted an open-weight, locally hostable model that developers can run on edge hardware.

### What is laiaric-open?
- **Text-Only Input**: Accepts unstructured text + target JSON schema. No vision token overhead.
- **Verbatim Evidence Grounding**: Every extracted value is paired with an exact substring `evidence` span and character offsets. It never invents data.
- **Superior Null Calibration**: Achieves 96.4% Null Recall and an Expected Calibration Error (ECE) of 0.022. If a field is unmentioned in the text, it reliably writes `null` instead of hallucinating.
- **Local & Lightweight**: Generates at 46 tokens/sec on an RTX 3060 via llama.cpp. The Q4_K_M GGUF fits in 2.6 GB VRAM.

### Benchmark Numbers (300 Real-World Documents)
Tested against frozen enterprise datasets across 6 domains (server panic dumps, SDK bug tickets, service specs, contracts):
- Field Exact F1: 0.9739 (vs 0.9459 base NuExtract3)
- Schema Validity: 100.0%
- Evidence Accuracy: 100.0%
- Null Recall: 96.39%

### Quick Links
- GitHub: https://github.com/raycollabs/laiaric
- Hugging Face Model: https://huggingface.co/xeditai/laiaric-open
- GGUF Quantizations: https://huggingface.co/xeditai/laiaric-open-GGUF

We'd love to hear your feedback on the schema enforcement and calibration!
```
