# Ollama Library Inclusion Request

**To submit to Ollama's official library / community registry**:

### 1. Direct Modelfile
```dockerfile
FROM ./laiaric-open-Q8_0.gguf

PARAMETER temperature 0
PARAMETER stop "<|im_end|>"
PARAMETER stop "<|endoftext|>"

TEMPLATE """<|im_start|>user
{{ .Prompt }}<|im_end|>
<|im_start|>assistant
"""

SYSTEM "Copy values only from the text. Do not guess. Write null when absent. Include exact evidence."
```

### 2. Push to Ollama Hub
Ensure you have an Ollama account logged in on your machine:
```bash
ollama create xeditai/laiaric-open -f ./examples/Modelfile
ollama push xeditai/laiaric-open
```

Once pushed, anyone in the world can run it with:
```bash
ollama run xeditai/laiaric-open
```
