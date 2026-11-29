# Twitter / X Viral Launch Thread

**Tweet 1 (The Hook)**:
Stop burning reasoning tokens on JSON extraction. 🛑

We spend millions of tokens letting giant LLMs "think" for 30s just to get JSON from an email, ticket, or log.

Today we're releasing **laiaric-open**: a 4.3B Apache-2.0 System 1 model that extracts strict JSON in <1s with 100% exact verbatim evidence.

🧵👇

---

**Tweet 2 (The Cloudflare Inspiration)**:
Cloudflare showed the power of dedicated extraction models with "Clairic", but didn't release open weights.

`laiaric-open` gives the community what we needed:
⚡ Pure text input (0 vision overhead)
⚡ 46 tokens/sec on an RTX 3060
⚡ Fits in 2.6GB VRAM on your laptop (GGUF)
⚡ Apache-2.0 license

---

**Tweet 3 (The Benchmarks)**:
Tested on 300 frozen real-world docs across 6 enterprise domains:

📊 Field F1: 0.9459 ➔ 0.9739
🎯 Schema Validity: 100%
🛡️ Evidence Grounding: 100% exact substring match
🔍 Null Recall: 96.4% (knows when to write null instead of hallucinating!)
⚡ Speed: 46 tok/s

---

**Tweet 4 (Code Quickstart)**:
Run locally with @llama_cpp or Ollama in seconds:

```bash
llama-server -m laiaric-open-Q8_0.gguf -ngl 999 -c 8192 --port 8080
```

Or run via @huggingface Transformers:
`AutoModelForImageTextToText.from_pretrained("xeditai/laiaric-open")`

---

**Tweet 5 (Links & CTA)**:
Everything is open-source and free to commercialize:

⭐ GitHub: https://github.com/raycollabs/laiaric
🤗 Hugging Face Base: https://huggingface.co/xeditai/laiaric-open
🗜️ Hugging Face GGUF: https://huggingface.co/xeditai/laiaric-open-GGUF

Tagging the builders: @huggingface @Ollama @llama_cpp @jxnlco
What unstructured schemas should we benchmark next?
