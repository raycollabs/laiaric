"""Sample: Build convert_hf_to_gguf.py and llama-quantize commands for BF16, Q8_0, and Q4_K_M exports."""
import os
from pathlib import Path
import shutil
import subprocess
import sys


DEFAULT_CONVERTER = Path("D:/llama.cpp-prism/convert_hf_to_gguf.py" if os.name == "nt" else "/mnt/d/llama.cpp-prism/convert_hf_to_gguf.py")
DEFAULT_QUANTIZER = Path("D:/llama-flint/llama-quantize.exe" if os.name == "nt" else "/mnt/d/llama-flint/llama-quantize.exe")


def _to_windows_path_if_exe(cmd_path, target_path):
    # Sample: Translate /mnt/d/dir/file.gguf to D:/dir/file.gguf when calling Windows .exe binary from WSL2.
    target_str = str(target_path)
    if str(cmd_path).lower().endswith(".exe") and target_str.startswith("/mnt/"):
        parts = target_str[len("/mnt/"):].split("/", 1)
        if len(parts) == 2:
            return f"{parts[0].upper()}:/{parts[1]}"
    return target_str


def build_quantize_plan(merged_dir, output_prefix, converter_script=DEFAULT_CONVERTER, quantizer_bin=DEFAULT_QUANTIZER, python_bin=sys.executable):
    # Sample: Pass D:/models/merged-bf16 and prefix D:/models/laiaric-open. Return bf16, q8, and q4 paths and commands.
    merged = Path(merged_dir)
    prefix = Path(output_prefix)
    bf16_gguf = Path(f"{prefix}-BF16.gguf")
    q8_gguf = Path(f"{prefix}-Q8_0.gguf")
    q4_gguf = Path(f"{prefix}-Q4_K_M.gguf")

    q_bf16 = _to_windows_path_if_exe(quantizer_bin, bf16_gguf)
    q_q8 = _to_windows_path_if_exe(quantizer_bin, q8_gguf)
    q_q4 = _to_windows_path_if_exe(quantizer_bin, q4_gguf)

    convert_cmd = [str(python_bin), str(converter_script), str(merged), "--outtype", "bf16", "--outfile", str(bf16_gguf)]
    q8_cmd = [str(quantizer_bin), q_bf16, q_q8, "Q8_0"]
    q4_cmd = [str(quantizer_bin), q_bf16, q_q4, "Q4_K_M"]
    return {
        "bf16_gguf": str(bf16_gguf),
        "q8_gguf": str(q8_gguf),
        "q4_gguf": str(q4_gguf),
        "convert_cmd": convert_cmd,
        "q8_cmd": q8_cmd,
        "q4_cmd": q4_cmd,
    }


def run_quantize_plan(plan, create_compat_aliases=True):
    # Sample: Execute BF16 conversion then Q8_0 and Q4_K_M quantization steps in order and link aliases.
    for key in ("convert_cmd", "q8_cmd", "q4_cmd"):
        subprocess.run(plan[key], check=True)
    if create_compat_aliases:
        for g_key in ("q8_gguf", "q4_gguf", "bf16_gguf"):
            src = Path(plan[g_key])
            if not src.exists():
                continue
            alt_name = None
            if "laiaric-open" in src.name:
                alt_name = src.name.replace("laiaric-open", "clairic-open")
            elif "clairic-open" in src.name:
                alt_name = src.name.replace("clairic-open", "laiaric-open")
            if alt_name:
                alt = src.parent / alt_name
                if not alt.exists():
                    try:
                        alt.hardlink_to(src)
                    except Exception:
                        shutil.copy2(src, alt)
    return {"bf16_gguf": plan["bf16_gguf"], "q8_gguf": plan["q8_gguf"], "q4_gguf": plan["q4_gguf"]}
