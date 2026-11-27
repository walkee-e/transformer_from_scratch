import csv
import json
import math
import time
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset
from torch.utils.data import Dataset, DataLoader
from decoding_strategies import greedy, top_k, top_p, beamsearch

seed = 42
num_samples = 1000
batch_size = 32
beam_batch_size = 32
metric_batch_size = 8
max_output_tokens = 50
p = 0.9
k = 20
beams = 2
output_dir = Path(__file__).resolve().parent / "results"

class MyDataset(Dataset):
    def __init__(self, dataset):
        self.prompt = dataset["prompt"]
        self.continuation = dataset["continuation"]

    def __len__(self):
        return len(self.prompt)

    def __getitem__(self, idx):

        prompt = self.prompt[idx]
        continuation = self.continuation[idx]

        return prompt , continuation

def collate_fn(batch):
    prompts, continuations = zip(*batch)
    tokens = tokenizer(
        list(prompts),
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=model.config.max_position_embeddings - max_output_tokens
    )

    return tokens, list(prompts), list(continuations)

def generate(dataloader, model, tokenizer, use_greedy : bool, use_topp : bool, use_topk : bool, use_beamsearch : bool,
             k=k, p=p, beams=beams, output_file=None):
    if sum([use_greedy, use_topp, use_topk, use_beamsearch]) != 1:
        raise ValueError("Select exactly one decoding strategy.")

    device = model.device
    predictions = []
    references = []
    total_log_prob = 0.0
    total_tokens = 0
    total_time = 0.0

    model.eval()
    with torch.inference_mode():
        for i, data in enumerate(dataloader):
            tokens, list_prompts, list_continuations = data
            tokens = {
                key: value.to(device)
                for key, value in tokens.items()
            }

            input_ids = tokens["input_ids"]
            attention_mask = tokens["attention_mask"]
            context_length = input_ids.size(1)

            eos_token_id = tokenizer.eos_token_id

            finished = torch.zeros(input_ids.size(0), dtype=torch.bool, device=device)
            scores = torch.zeros(input_ids.size(0), device=device)
            lengths = torch.zeros(input_ids.size(0), dtype=torch.long, device=device)

            if device.type == "mps":
                torch.mps.synchronize()
            start = time.perf_counter()

            if use_beamsearch:
                generated_ids, scores, lengths = beamsearch(input_ids, attention_mask, model, beams,
                                                           max_output_tokens, tokenizer, return_scores=True)

            else:
                past_key_values = None
                for step in range(max_output_tokens):

                    model_input = input_ids if past_key_values is None else input_ids[:, -1:]
                    output = model(input_ids=model_input, attention_mask=attention_mask,
                                   past_key_values=past_key_values, use_cache=True, logits_to_keep=1)
                    past_key_values = output.past_key_values
                    logits = output.logits[:, -1, :].float()

                    if use_greedy:
                        next = greedy(logits)
                    elif use_topk:
                        next = top_k(logits, k)
                    elif use_topp:
                        next = top_p(logits, p)
                    eos_tokens = torch.full_like(next, eos_token_id)
                    next= torch.where(finished.unsqueeze(-1), eos_tokens, next)

                    # Score with the original model distribution, before top-k/top-p filtering.
                    log_probs = torch.log_softmax(logits, dim=-1)
                    scores += log_probs.gather(-1, next).squeeze(-1) * (~finished)
                    lengths += (~finished).long()

                    input_ids = torch.cat((input_ids, next), dim=1)
                    new_mask = torch.ones((attention_mask.size(0), 1), dtype=attention_mask.dtype, device=device)
                    attention_mask = torch.cat((attention_mask, new_mask), dim=1)

                    finished |= (next.squeeze(-1) == eos_token_id)

                    if finished.all():
                        break

                generated_ids = input_ids

            if device.type == "mps":
                torch.mps.synchronize()
            total_time += time.perf_counter() - start
            total_log_prob += scores.sum().item()
            total_tokens += lengths.sum().item()

            # Compare only the new continuation, excluding the prompt and left padding.
            generated_text = tokenizer.batch_decode(generated_ids[:, context_length:], skip_special_tokens=True)
            predictions.extend(generated_text)
            references.extend(list_continuations)

            if output_file is not None:
                for prompt, reference, prediction in zip(list_prompts, list_continuations, generated_text):
                    output_file.write(json.dumps({"prompt": prompt, "reference": reference,
                                                  "generation": prediction}, ensure_ascii=False) + "\n")

            if (i + 1) % 25 == 0 or i + 1 == len(dataloader):
                print(f"Completed {len(predictions)} / {len(dataloader.dataset)} samples", flush=True)

    metrics = calculate_metrics(predictions, references, tokenizer)
    metrics["perplexity"] = math.exp(-total_log_prob / total_tokens)
    metrics["generation_seconds"] = total_time
    metrics["seconds_per_sample"] = total_time / len(predictions)
    metrics["tokens_per_second"] = total_tokens / total_time
    metrics["generated_tokens"] = total_tokens
    metrics["samples"] = len(predictions)
    return metrics

def calculate_metrics(predictions, references, tokenizer):
    prediction_tokens = tokenizer([text.strip() for text in predictions], add_special_tokens=False)["input_ids"]
    reference_tokens = tokenizer([text.strip() for text in references], add_special_tokens=False)["input_ids"]
    correct = 0
    positions = 0
    overlap = 0
    predicted = 0
    expected = 0
    exact = 0

    for prediction, reference in zip(prediction_tokens, reference_tokens):
        correct += sum(a == b for a, b in zip(prediction, reference))
        positions += max(len(prediction), len(reference))
        overlap += sum((Counter(prediction) & Counter(reference)).values())
        predicted += len(prediction)
        expected += len(reference)
        exact += int(prediction == reference)

    # Micro precision/recall/F1 use token overlap with repeated tokens counted.
    precision = overlap / predicted if predicted else 0.0
    recall = overlap / expected if expected else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"accuracy": correct / positions if positions else 0.0,
            "precision": precision, "recall": recall, "f1": f1,
            "exact_match": exact / len(predictions)}

def reference_perplexity(dataset, model, tokenizer):

    device = model.device
    total_loss = 0.0
    total_tokens = 0
    model.eval()

    with torch.inference_mode():
        for i in range(0, len(dataset), metric_batch_size):
            rows = dataset[i:i + metric_batch_size]
            prompts = tokenizer(list(rows["prompt"]), add_special_tokens=False)["input_ids"]
            continuations = tokenizer([" " + text.strip() for text in rows["continuation"]],
                                      add_special_tokens=False)["input_ids"]
            sequences = []
            targets = []

            for prompt, continuation in zip(prompts, continuations):
                prompt = prompt[-(model.config.max_position_embeddings - len(continuation)):]
                sequences.append(prompt + continuation)
                targets.append([-100] * len(prompt) + continuation)

            length = max(len(sequence) for sequence in sequences)
            input_ids = torch.full((len(sequences), length), tokenizer.pad_token_id, dtype=torch.long, device=device)
            attention_mask = torch.zeros_like(input_ids)
            labels = torch.full_like(input_ids, -100)

            for j, (sequence, target) in enumerate(zip(sequences, targets)):
                input_ids[j, :len(sequence)] = torch.tensor(sequence, device=device)
                attention_mask[j, :len(sequence)] = 1
                labels[j, :len(target)] = torch.tensor(target, device=device)

            output = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
            loss = torch.nn.functional.cross_entropy(output.logits[:, :-1, :].float().reshape(-1, model.config.vocab_size),
                                                     labels[:, 1:].reshape(-1), ignore_index=-100, reduction="sum")
            total_loss += loss.item()
            total_tokens += (labels[:, 1:] != -100).sum().item()
            del output, loss

            if (i // metric_batch_size + 1) % 25 == 0:
                print(f"Scored {min(i + metric_batch_size, len(dataset))} / {len(dataset)} references", flush=True)

    return math.exp(total_loss / total_tokens)

def save_results(results):
    with open(output_dir / "metrics.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)

    with open(output_dir / "metrics.json", "w") as file:
        json.dump(results, file, indent=4)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    beam_results = [result for result in results if result["strategy"] == "beam_search"]
    if beam_results:
        widths = [result["beams"] for result in beam_results]
        times = [result["generation_seconds"] for result in beam_results]
        fig, ax = plt.subplots()
        ax.plot(widths, times, marker="o")
        ax.set_xticks(widths)
        ax.set_xlabel("Beam width")
        ax.set_ylabel("Generation time (seconds)")
        ax.set_title(f"Beam search on the same {beam_results[0]['samples']} test samples")
        fig.tight_layout()
        fig.savefig(output_dir / "beam_time.png", dpi=150)
        plt.close(fig)

    # Keep a few matched examples together for manual comparison of generations.
    examples = []
    for result in results:
        path = output_dir / f"{result['name']}.jsonl"
        if not path.exists():
            continue
        with open(path) as file:
            for i, line in enumerate(file):
                if i == 10:
                    break
                row = json.loads(line)
                if i == len(examples):
                    examples.append({"prompt": row["prompt"], "reference": row["reference"], "generations": {}})
                examples[i]["generations"][result["name"]] = row["generation"]
    with open(output_dir / "examples.json", "w") as file:
        json.dump(examples, file, indent=4, ensure_ascii=False)

def main():
    global tokenizer, model
    if num_samples < 1000:
        raise ValueError("Use at least 1000 test samples for the decoding benchmark.")
    torch.manual_seed(seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    dtype = torch.float16 if device.type == "mps" else torch.float32

    tokenizer = AutoTokenizer.from_pretrained("EleutherAI/pythia-160m")
    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained("EleutherAI/pythia-160m", dtype=dtype)
    model.to(device)
    model.eval()

    ds = load_dataset("hamishivi/ROCStories")
    inference_ds = ds["test"].shuffle(seed=seed).select(range(num_samples))
    my_dataset = MyDataset(inference_ds)
    dataloader = DataLoader(my_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
    beam_dataloader = DataLoader(my_dataset, batch_size=beam_batch_size, shuffle=False, collate_fn=collate_fn)
    output_dir.mkdir(parents=True, exist_ok=True)


    with torch.inference_mode():
        warmup = tokenizer([inference_ds[0]["prompt"]] * (beam_batch_size * 4), return_tensors="pt", padding=True).to(device)
        output = model(**warmup, use_cache=True, logits_to_keep=1)
        next = output.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        mask = torch.cat((warmup["attention_mask"], torch.ones_like(next)), dim=1)
        model(input_ids=next, attention_mask=mask, past_key_values=output.past_key_values,
              use_cache=True, logits_to_keep=1)
        del output, warmup
    if device.type == "mps":
        torch.mps.synchronize()

    print(f"Using {device}, {dtype}, {num_samples} test samples", flush=True)
    print("Computing reference perplexity once...", flush=True)
    test_perplexity = reference_perplexity(inference_ds, model, tokenizer)
    print(f"Reference perplexity: {test_perplexity:.4f}", flush=True)

    configs = [
        {"name": "greedy", "strategy": "greedy"},
        {"name": "beam_1", "strategy": "beam_search", "beams": 1},
        {"name": "beam_2", "strategy": "beam_search", "beams": 2},
        {"name": "beam_4", "strategy": "beam_search", "beams": 4},
        {"name": "top_k_20", "strategy": "top_k", "k": 20},
        {"name": "top_p_0.9", "strategy": "top_p", "p": 0.9},
    ]

    metadata = {"model": "EleutherAI/pythia-160m", "dataset": "hamishivi/ROCStories", "split": "test",
                "seed": seed, "samples": num_samples, "max_output_tokens": max_output_tokens,
                "batch_size": batch_size, "beam_batch_size": beam_batch_size, "metric_batch_size": metric_batch_size,
                "device": str(device), "dtype": str(dtype), "configs": configs,
                "accuracy": "Positional token matches / max(prediction length, reference length), summed over samples.",
                "precision_recall_f1": "Micro token multiset overlap after stripping text and tokenizing with Pythia.",
                "perplexity": "exp(-sum generated-token log probabilities / generated-token count), including first EOS.",
                "reference_perplexity": "Teacher-forced NLL on full gold continuations only; shared by all strategies.",
                "timing": "Synchronized model decoding time; excludes loading, tokenization, metrics and file writes."}
    with open(output_dir / "settings.json", "w") as file:
        json.dump(metadata, file, indent=4)

    results = []
    for config in configs:
        torch.manual_seed(seed)
        strategy = config["strategy"]
        loader = beam_dataloader if strategy == "beam_search" else dataloader
        print(f"Running {config['name']}...", flush=True)

        with open(output_dir / f"{config['name']}.jsonl", "w") as file:
            metrics = generate(loader, model, tokenizer, strategy == "greedy", strategy == "top_p",
                               strategy == "top_k", strategy == "beam_search",
                               k=config.get("k", k), p=config.get("p", p), beams=config.get("beams", beams),
                               output_file=file)

        result = {"name": config["name"], "strategy": strategy, "k": config.get("k"),
                  "p": config.get("p"), "beams": config.get("beams"),
                  "max_output_tokens": max_output_tokens, "reference_perplexity": test_perplexity, **metrics}
        results.append(result)
        save_results(results)
        print(json.dumps(result, indent=4), flush=True)

if __name__ == "__main__":
    main()
