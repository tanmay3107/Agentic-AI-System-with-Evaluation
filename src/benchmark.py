# src/benchmark.py
import time
import torch
from peft import PeftModel
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.dataset import SAMPLES


def _generate(model, tokenizer, prompt: str, max_new_tokens: int = 24) -> tuple[str, float]:
    t0 = time.perf_counter()
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    gen_ids = out[0][inputs["input_ids"].shape[1] :]
    text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    return text, round((time.perf_counter() - t0) * 1000, 2)


def run_benchmark(base_model_name: str = "Qwen/Qwen2.5-0.5B-Instruct", adapter_dir: str = "outputs/lora-adapter") -> None:
    tokenizer = AutoTokenizer.from_pretrained(base_model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    base_model = AutoModelForCausalLM.from_pretrained(base_model_name, torch_dtype=dtype, device_map="auto")

    corpus = [s["context"] for s in SAMPLES]
    vec = TfidfVectorizer().fit(corpus)
    corpus_mat = vec.transform(corpus)

    metrics = {"prompting": [], "rag": [], "lora": []}

    lora_model = PeftModel.from_pretrained(base_model, adapter_dir) if torch.cuda.is_available() or True else None

    for s in SAMPLES:
        expected_key = s["answer"].split("-")[0].strip().lower()

        # 1. Prompting
        p_out, p_lat = _generate(base_model, tokenizer, f"### Input:\n{s['prompt']}\n### Response:\n")
        metrics["prompting"].append((expected_key in p_out.lower(), p_lat))

        # 2. RAG
        q_vec = vec.transform([s["prompt"]])
        best_idx = int(cosine_similarity(q_vec, corpus_mat).argmax())
        rag_prompt = f"Context: {corpus[best_idx]}\nQuestion: {s['prompt']}\nAnswer:"
        r_out, r_lat = _generate(base_model, tokenizer, rag_prompt)
        metrics["rag"].append((expected_key in r_out.lower(), r_lat))

        # 3. LoRA
        if lora_model is not None:
            l_out, l_lat = _generate(lora_model, tokenizer, f"### Input:\n{s['prompt']}\n### Response:\n")
            metrics["lora"].append((expected_key in l_out.lower(), l_lat))

    for mode, vals in metrics.items():
        acc = sum(1 for ok, _ in vals if ok) / len(vals)
        avg_ms = round(sum(lat for _, lat in vals) / len(vals), 2)
        print(f"{mode:10s} | accuracy={acc:.2f} | avg_latency_ms={avg_ms} | est_cost_usd=$0.0000")


if __name__ == "__main__":
    run_benchmark()