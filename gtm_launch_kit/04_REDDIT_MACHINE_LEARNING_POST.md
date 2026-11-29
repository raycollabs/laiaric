# Reddit r/MachineLearning Post Draft

**Post Title**:  
`[R] laiaric-open: Improving Calibration (ECE 0.022) and Null Recall (96.4%) in Open-Weight Structured Extraction Models (Apache-2.0)`

**Flair**: `Research / Project`

**Post Body**:

```markdown
Hi r/MachineLearning,

We are sharing research and open weights for **laiaric-open**, a 4.3B parameter model fine-tuned for deterministic text-to-JSON extraction under strict schema conformance.

### Motivation
While general-purpose LLMs excel at generation, they exhibit two critical failure modes in information extraction:
1. **Poor calibration on unmentioned fields**: LLMs hallucinate plausible values instead of emitting null when an attribute is missing.
2. **Paraphrasing drift**: Extracted values drift from verbatim source spans, complicating auditability in healthcare, legal, and financial pipelines.

### Methodology & Training
- **Base Model**: `numind/NuExtract3` (4.3B `Qwen3_5ForConditionalGeneration`).
- **Input Representation**: Text-only constraint. Prompts wrap target JSON schemas and source documents into structured envelopes.
- **SFT Setup**: 4-bit QLoRA (`r=16, alpha=32, target_modules=all-linear`) across 2x RTX 3060 over 2 epochs (942 steps).
- **Final Metrics**: Final training loss 0.006272, evaluation token accuracy 99.97%.

### Calibration & Benchmark Findings
Evaluated on a frozen 300-document multi-domain test set:
- **Expected Calibration Error (ECE)** decreased from 0.0361 to **0.0224** (-37.9%), demonstrating that token logprobabilities accurately reflect correctness.
- **Null Recall** rose from 90.36% to **96.39%**, significantly reducing false-positive entity recognition.
- **Verbatim Evidence Accuracy** reached **100.0%**, with every field producing an exact substring span and character offsets.

All model weights (BF16 & GGUF) and evaluation scripts are released under Apache-2.0:
- Paper / Documentation: https://github.com/raycollabs/laiaric/blob/main/BENCHMARKS.md
- Weights: https://huggingface.co/xeditai/laiaric-open
- Code: https://github.com/raycollabs/laiaric
```
