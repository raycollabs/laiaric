# Clairic

Clairic is an Apache-2.0 open-weight structured JSON extractor. It runs locally through `llama.cpp` (`llama-server.exe`) and targets Durai workflows.

## Environment

- Code path: `D:\Clairic`
- Python training environment: `/home/rms/clairic-env` in WSL2 `Ubuntu`
- Windows serving binary: `D:\llama-flint\llama-server.exe`
- Conversion script: `D:\llama.cpp-prism\convert_hf_to_gguf.py`

## Verification

Run unit tests:

```powershell
C:\Users\rigmain\AppData\Local\Programs\Python\Python311\python.exe -m pytest
```
