# Reddit r/LocalLLaMA Post Draft

**Post Title**:  
`[Release] laiaric-open: 4.3B Apache-2.0 "System 1" model for unstructured text-to-JSON (46 tok/s on RTX 3060, 2.6GB GGUF, 100% verbatim evidence)`

**Flair**: `Model / Release`

**Post Body**:

```markdown
Hey r/LocalLLaMA!

We just released **laiaric-open**, an Apache-2.0 fine-tuned 4.3B parameter model built specifically for local, deterministic text-to-JSON extraction.

### Why did we build this?
If you run local agents or RAG pipelines, asking giant models to output JSON usually wastes GPU VRAM and takes tens of seconds. 

Inspired by Cloudflare's Clairic paper, we built `laiaric-open` to act as **System 1 (fast perception)**:
- Input: Text + JSON schema.
- Output: Validated JSON with exact verbatim substrings as evidence spans.
- Speed: 46 tokens/sec on an RTX 3060 via llama.cpp.

### Key Metrics vs Base Model (NuExtract3-Q8_0):
- **Field Exact F1**: 0.9459 -> **0.9739** (+2.8%)
- **Schema Validity**: **100.0%**
- **Null Recall**: 90.36% -> **96.39%** (+6.0%!)
- **Evidence Accuracy**: **100.0% verbatim grounding**
- **Expected Calibration Error (ECE)**: 0.0361 -> **0.0224** (-37.9% error)

### Hardware Requirements
- **laiaric-open-Q4_K_M.gguf**: **2.6 GB VRAM** (runs on literally any GPU, laptop, or M-series Mac).
- **laiaric-open-Q8_0.gguf**: **4.2 GB VRAM** (near-lossless fidelity).
- **BF16 SafeTensors**: 9.08 GB.

### 1-Line Ollama Quickstart
```dockerfile
FROM ./laiaric-open-Q8_0.gguf
PARAMETER temperature 0
PARAMETER stop "<|im_end|>"
TEMPLATE """<|im_start|>user
{{ .Prompt }}<|im_end|>
<|im_start|>assistant
"""
```

```bash
ollama create laiaric -f Modelfile
ollama run laiaric
```

### Links
- 🗜️ **Hugging Face GGUF**: https://huggingface.co/xeditai/laiaric-open-GGUF
- 📦 **Hugging Face BF16**: https://huggingface.co/xeditai/laiaric-open
- 💻 **GitHub Repo**: https://github.com/raycollabs/laiaric

Let me know what schemas you test it against!
```
