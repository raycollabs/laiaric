"""Sample: Validate 12B weight limit and configure 4-bit QLoRA SFT runs on WSL2 GPUs."""
from dataclasses import dataclass
import os

os.environ.setdefault("HF_HOME", "/mnt/d/hf-cache")
os.environ.setdefault("HF_DATASETS_CACHE", "/mnt/d/hf-cache/datasets")


@dataclass
class SftConfig:
    base_model: str
    lora_r: int = 64
    lora_alpha: int = 128
    lora_dropout: float = 0.05
    learning_rate: float = 1e-4
    num_train_epochs: int = 2
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 16
    max_length: int = 8192
    long_context_max_length: int = 32768
    save_steps: int = 500
    warmup_ratio: float = 0.03
    load_in_4bit: bool = True


def validate_model_limit(param_billions, max_billions=12.0):
    # Sample: Check 9.0B -> ok. Check 27.0B -> raise ValueError MODEL_TOO_LARGE: 27.0B > 12.0B.
    if float(param_billions) > float(max_billions):
        raise ValueError(f"MODEL_TOO_LARGE: {param_billions}B > {max_billions}B")
    return True


def build_qlora_spec(cfg):
    # Sample: Build QLoRA dict from SftConfig with rank 64, alpha 128, and assistant-only loss flag.
    return {
        "base_model": cfg.base_model,
        "load_in_4bit": cfg.load_in_4bit,
        "lora": {
            "r": cfg.lora_r,
            "lora_alpha": cfg.lora_alpha,
            "lora_dropout": cfg.lora_dropout,
            "target_modules": "all-linear",
            "task_type": "CAUSAL_LM",
        },
        "train": {
            "learning_rate": cfg.learning_rate,
            "lr_scheduler_type": "cosine",
            "warmup_ratio": cfg.warmup_ratio,
            "num_train_epochs": cfg.num_train_epochs,
            "per_device_train_batch_size": cfg.per_device_train_batch_size,
            "gradient_accumulation_steps": cfg.gradient_accumulation_steps,
            "max_length": cfg.max_length,
            "save_steps": cfg.save_steps,
            "completion_only_loss": True,
        },
    }


def messages_to_prompt_completion(row):
    # Sample: Split 3-role messages list into prompt ([system, user]) and completion ([assistant]) dicts.
    msgs = row.get("messages", [])
    return {
        "prompt": [m for m in msgs if m.get("role") != "assistant"],
        "completion": [m for m in msgs if m.get("role") == "assistant"],
    }


def resolve_model_loader_spec(architectures):
    # Sample: Choose AutoModelForImageTextToText and language_model linear regex for Qwen3_5ForConditionalGeneration.
    archs = list(architectures or [])
    if any("ForConditionalGeneration" in a for a in archs):
        return (
            "AutoModelForImageTextToText",
            r"model\.language_model\.layers\.\d+\..*(in_proj_qkv|in_proj_z|in_proj_a|in_proj_b|out_proj|q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)",
        )
    return "AutoModelForCausalLM", "all-linear"


def run_sft(cfg, train_jsonl, val_jsonl, output_dir, max_steps=-1):
    # Sample: Train 4-bit QLoRA adapter in WSL2 Ubuntu Python 3.11 and save adapter weights to output_dir.
    import torch
    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig as TrlSFTConfig, SFTTrainer

    model_cfg = AutoConfig.from_pretrained(cfg.base_model)
    loader_name, target_mods = resolve_model_loader_spec(getattr(model_cfg, "architectures", []))
    model_cls = AutoModelForImageTextToText if loader_name == "AutoModelForImageTextToText" else AutoModelForCausalLM

    bnb = BitsAndBytesConfig(
        load_in_4bit=cfg.load_in_4bit,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model)
    model = model_cls.from_pretrained(
        cfg.base_model,
        quantization_config=bnb,
        dtype=torch.bfloat16,
        device_map="auto",
    )
    lora_cfg = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=target_mods,
        task_type="CAUSAL_LM",
    )
    raw_ds = load_dataset("json", data_files={"train": str(train_jsonl), "validation": str(val_jsonl)})
    ds = raw_ds.map(messages_to_prompt_completion, remove_columns=["messages"])
    eff_batch = max(cfg.per_device_train_batch_size * cfg.gradient_accumulation_steps, 1)
    est_steps = max_steps if max_steps > 0 else max(1, int((len(ds["train"]) / eff_batch) * cfg.num_train_epochs))
    warmup_steps = max(1, int(round(est_steps * cfg.warmup_ratio)))
    args = TrlSFTConfig(
        output_dir=str(output_dir),
        learning_rate=cfg.learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=warmup_steps,
        num_train_epochs=cfg.num_train_epochs,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        max_length=cfg.max_length,
        save_steps=cfg.save_steps,
        max_steps=max_steps,
        eval_strategy="steps",
        eval_steps=cfg.save_steps,
        bf16=True,
        gradient_checkpointing=True,
        completion_only_loss=True,
    )
    trainer = SFTTrainer(
        model=model,
        args=args,
        train_dataset=ds["train"],
        eval_dataset=ds["validation"],
        peft_config=lora_cfg,
        processing_class=tokenizer,
    )
    trainer.train()
    trainer.save_model(str(output_dir))
    return str(output_dir)
