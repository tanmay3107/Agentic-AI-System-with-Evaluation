# src/train_lora.py
import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

from src.dataset import SAMPLES


def train(model_name: str = "Qwen/Qwen2.5-0.5B-Instruct", output_dir: str = "outputs/lora-adapter") -> None:
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype)

    lora_cfg = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05, target_modules=["q_proj", "v_proj"])
    model = get_peft_model(model, lora_cfg)

    rows = [{"text": f"### Input:\n{s['prompt']}\n### Response:\n{s['answer']}{tokenizer.eos_token}"} for s in SAMPLES]
    ds = Dataset.from_list(rows)

    def tok(batch):
        enc = tokenizer(batch["text"], truncation=True, padding="max_length", max_length=128)
        enc["labels"] = enc["input_ids"].copy()
        return enc

    tokenized = ds.map(tok, batched=True)
    args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=1,
        num_train_steps=3,
        learning_rate=2e-4,
        logging_steps=1,
        save_strategy="no",
        report_to="none",
    )
    trainer = Trainer(model=model, args=args, train_dataset=tokenized)
    trainer.train()
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)


if __name__ == "__main__":
    train()