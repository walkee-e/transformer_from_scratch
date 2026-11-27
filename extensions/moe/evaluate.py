"""Evaluate saved checkpoints: English perplexity, BLEU, and source expert usage."""

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from datasets import load_dataset
from sacrebleu.metrics import BLEU
from torch.nn import functional as F
from torch.utils.data import DataLoader, IterableDataset
from tqdm import tqdm
from transformers import AutoTokenizer

from moe.model import DecoderOnlyTransformer, TransformerConfig
from moe.train import DATASET_NAME, HERE, TranslationDataset, parameter_counts
from moe.utils import MOE

VARIANTS = ("dense", "moe_top1", "moe_top2", "moe_shared", "moe_active_matched")
LANGUAGES = ("vi", "ja")


def get_device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    return torch.device(name)


def load_checkpoint(path, device="cpu"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = TransformerConfig(**checkpoint["config"])
    model = DecoderOnlyTransformer(config, **checkpoint["variant"])
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return model.to(device).eval(), checkpoint


class PerplexityWindows(IterableDataset):
    """Score every English token and EOS once, including targets longer than context."""

    def __init__(self, dataset):
        self.dataset = dataset

    def __iter__(self):
        context = self.dataset.context_size
        stride = context // 2
        for index in range(len(self.dataset)):
            prompt, target, language = self.dataset.translation_tokens(index)
            sequence = prompt + target + [self.dataset.tokenizer.eos_token_id]
            first = True
            for score_start in range(len(prompt) - 1, len(sequence) - 1, stride):
                score_end = min(score_start + stride, len(sequence) - 1)
                window_start = max(0, score_end - context)
                inputs = sequence[window_start:score_end]
                labels = sequence[window_start + 1:score_end + 1]
                labels[:score_start - window_start] = [-100] * (score_start - window_start)
                size = len(inputs)
                source_mask = [False] * context
                if first:
                    # Count each original source token once; exclude language/BOS/SEP.
                    source_mask[2:len(prompt) - 1] = [True] * (len(prompt) - 3)
                first = False
                yield {
                    "input_ids": torch.tensor(inputs + [self.dataset.tokenizer.pad_token_id] * (context - size)),
                    "labels": torch.tensor(labels + [-100] * (context - size)),
                    "padding_mask": torch.tensor([False] * size + [True] * (context - size)),
                    "source_mask": torch.tensor(source_mask),
                    "language": torch.tensor(LANGUAGES.index(language)),
                }


@torch.no_grad()
def score_perplexity(model, dataset, device, batch_size):
    loss_sums = torch.zeros(2, dtype=torch.float64)
    token_counts = torch.zeros(2, dtype=torch.int64)
    moe_layers = [block.ffn for block in model.decoder_list if isinstance(block.ffn, MOE)]
    activations = [torch.zeros(2, layer.numexperts, dtype=torch.int64) for layer in moe_layers]
    source_counts = torch.zeros(2, dtype=torch.int64)
    loader = DataLoader(PerplexityWindows(dataset), batch_size=batch_size)
    for batch in tqdm(loader, desc="Test perplexity / expert activations"):
        labels = batch["labels"].to(device)
        logits = model(batch["input_ids"].to(device), batch["padding_mask"].to(device))
        losses = F.cross_entropy(logits.transpose(1, 2), labels, ignore_index=-100, reduction="none")
        for language_id in range(2):
            rows = batch["language"] == language_id
            device_rows = rows.to(device)
            loss_sums[language_id] += losses[device_rows].sum().item()
            token_counts[language_id] += (labels[device_rows] != -100).sum().item()
            source_mask = batch["source_mask"] & rows[:, None]
            count = source_mask.sum().item()
            source_counts[language_id] += count
            for layer_id, layer in enumerate(moe_layers):
                selected = layer.last_selected_experts[source_mask.to(device)].reshape(-1).cpu()
                routed_count = len(layer.experts)
                activations[layer_id][language_id, :routed_count] += torch.bincount(selected, minlength=routed_count)
                activations[layer_id][language_id, routed_count:] += count
    if (token_counts == 0).any():
        raise ValueError("The test set must contain English targets for both languages")
    overall_loss = loss_sums.sum().item() / token_counts.sum().item()
    scores = {"loss": overall_loss, "perplexity": math.exp(min(overall_loss, 700)),
              "target_tokens": token_counts.sum().item(), "per_language": {}}
    for i, language in enumerate(LANGUAGES):
        loss = loss_sums[i].item() / token_counts[i].item()
        scores["per_language"][language] = {"loss": loss, "perplexity": math.exp(min(loss, 700)),
                                            "target_tokens": token_counts[i].item()}
    usage = None
    if moe_layers:
        frequencies = [counts / source_counts.clamp_min(1)[:, None] for counts in activations]
        usage = {"languages": list(LANGUAGES),
                 "experts": [f"routed_{i}" for i in range(len(moe_layers[0].experts))]
                            + [f"shared_{i}" for i in range(moe_layers[0].numshared)],
                 "source_tokens": source_counts.tolist(),
                 "counts_by_layer": [counts.tolist() for counts in activations],
                 "frequency_by_layer": [frequency.tolist() for frequency in frequencies],
                 "mean_frequency": torch.stack(frequencies).mean(0).tolist(),
                 "definition": "Fraction of real input-language tokens activating each expert; excludes padding, markers, and English."}
    return scores, usage


@torch.no_grad()
def score_bleu(model, dataset, device, batch_size, max_new_tokens, output_path):
    # Batch equal-length prompts so generation never starts after a padding token.
    buckets = defaultdict(list)
    translations = []

    def generate_group(group):
        inputs = torch.tensor([item[1] for item in group], device=device)
        generated = model.generate(inputs, max_new_tokens=max_new_tokens,
                                   eos_token_id=dataset.tokenizer.eos_token_id).cpu()
        for row, (index, prompt, language) in zip(generated, group):
            tokens = row[len(prompt):].tolist()
            if dataset.tokenizer.eos_token_id in tokens:
                tokens = tokens[:tokens.index(dataset.tokenizer.eos_token_id)]
            triplet = dataset.triplets[index // 2]
            translations.append({"index": index, "language": language, "source": triplet[language],
                                 "reference": triplet["en"],
                                 "prediction": dataset.tokenizer.decode(tokens, skip_special_tokens=True)})

    for index in tqdm(range(len(dataset)), desc="Test translation / BLEU"):
        prompt, _, language = dataset.translation_tokens(index)
        group = buckets[len(prompt)]
        group.append((index, prompt, language))
        if len(group) == batch_size:
            generate_group(group)
            group.clear()
    for group in buckets.values():
        if group:
            generate_group(group)
    translations.sort(key=lambda item: item["index"])
    with Path(output_path).open("w", encoding="utf-8") as stream:
        for item in translations:
            stream.write(json.dumps(item, ensure_ascii=False) + "\n")

    bleu = BLEU(tokenize="13a")  # Output/reference language is English for both directions.
    overall = bleu.corpus_score([row["prediction"] for row in translations],
                                [[row["reference"] for row in translations]])
    scores = {"bleu": overall.score, "bleu_signature": str(bleu.get_signature()),
              "translations": len(translations), "per_language": {}}
    for language in LANGUAGES:
        rows = [row for row in translations if row["language"] == language]
        scores["per_language"][language] = {
            "bleu": bleu.corpus_score([row["prediction"] for row in rows], [[row["reference"] for row in rows]]).score,
            "translations": len(rows),
        }
    return scores


def plot_expert_usage(usage, path, name):
    matrices = [usage["mean_frequency"]] + usage["frequency_by_layer"]
    columns = min(3, len(matrices))
    rows = math.ceil(len(matrices) / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(5 * columns, 2.7 * rows), squeeze=False,
                             layout="constrained")
    for index, (axis, matrix) in enumerate(zip(axes.flat, matrices)):
        heatmap = axis.imshow(matrix, vmin=0, vmax=1, cmap="YlOrRd", aspect="auto")
        axis.set_xticks(range(len(usage["experts"])), usage["experts"], rotation=25, ha="right")
        axis.set_yticks(range(2), ["Vietnamese", "Japanese"])
        axis.set_title("Mean across layers" if index == 0 else f"Decoder layer {index}")
        for language_id, values in enumerate(matrix):
            for expert_id, value in enumerate(values):
                axis.text(expert_id, language_id, f"{value:.2f}", ha="center", va="center",
                          color="white" if value > 0.6 else "black")
    for axis in list(axes.flat)[len(matrices):]:
        axis.set_visible(False)
    fig.colorbar(heatmap, ax=list(axes.flat)[:len(matrices)], label="Source token activation frequency")
    fig.suptitle(f"{name}: expert activation by input language")
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_training(history, path):
    if not history:
        return
    fig, axis = plt.subplots(figsize=(7, 4), layout="constrained")
    epochs = [row["epoch"] for row in history]
    axis.plot(epochs, [row["train_loss"] for row in history], label="Train")
    axis.plot(epochs, [row["validation_loss"] for row in history], label="Validation")
    axis.set(xlabel="Epoch", ylabel="English token cross entropy", title="Training loss")
    axis.legend()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def evaluate_checkpoint(checkpoint_path, output_dir=HERE / "output", device="auto", batch_size=16,
                        max_new_tokens=10, max_test_triplets=1000, cache_dir=HERE / "cache",
                        test_triplets=None, tokenizer=None):
    path = Path(checkpoint_path)
    device = get_device(device)
    model, checkpoint = load_checkpoint(path, device)
    name = checkpoint.get("name", path.parent.name)
    directory = Path(output_dir) / name
    directory.mkdir(parents=True, exist_ok=True)
    if tokenizer is None:
        tokenizer_path = path.parent / "tokenizer"
        if not tokenizer_path.is_dir():
            tokenizer_path = path.parent.parent / "tokenizer"
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
    if len(tokenizer) != model.config.vocab_size:
        raise ValueError("Checkpoint and saved tokenizer vocabularies do not match")
    if test_triplets is None:
        test_triplets = load_dataset(DATASET_NAME, split="test", cache_dir=str(Path(cache_dir) / "dataset"))
    if max_test_triplets:
        size = min(max_test_triplets, len(test_triplets))
        test_triplets = test_triplets.select(range(size)) if hasattr(test_triplets, "select") else test_triplets[:size]
    dataset = TranslationDataset(test_triplets, tokenizer, model.config.context_size)
    perplexity, usage = score_perplexity(model, dataset, device, batch_size)
    bleu = score_bleu(model, dataset, device, batch_size, max_new_tokens, directory / "translations.jsonl")
    scores = {"name": name, "checkpoint": str(path.resolve()), "dataset": DATASET_NAME, "split": "test",
              "triplets": len(test_triplets), "parameters": parameter_counts(model),
              "config": asdict(model.config), "max_new_tokens": max_new_tokens,
              **perplexity, **{key: value for key, value in bleu.items() if key != "per_language"}}
    for language in LANGUAGES:
        scores["per_language"][language].update(bleu["per_language"][language])
    (directory / "metrics.json").write_text(json.dumps(scores, indent=2))
    if usage is not None:
        (directory / "expert_usage.json").write_text(json.dumps(usage, indent=2))
        plot_expert_usage(usage, directory / "expert_heatmap.png", name)
    plot_training(checkpoint.get("history", []), directory / "training_loss.png")
    print(f"{name}: test perplexity={scores['perplexity']:.4f}, BLEU={scores['bleu']:.2f}")
    return scores


def write_comparison(scores, output_dir):
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "summary.json").write_text(json.dumps(scores, indent=2))
    with (directory / "metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("variant", "language", "perplexity", "bleu", "total_parameters", "active_parameters"))
        writer.writeheader()
        for result in scores:
            for language, values in [("overall", result), *result["per_language"].items()]:
                writer.writerow({"variant": result["name"], "language": language,
                                 "perplexity": values["perplexity"], "bleu": values["bleu"],
                                 "total_parameters": result["parameters"]["total"],
                                 "active_parameters": result["parameters"]["active"]})
    for metric in ("perplexity", "bleu"):
        fig, axis = plt.subplots(figsize=(10, 4), layout="constrained")
        positions = torch.arange(len(scores)).numpy()
        for offset, language in enumerate(("overall", *LANGUAGES)):
            values = [row[metric] if language == "overall" else row["per_language"][language][metric] for row in scores]
            axis.bar(positions + (offset - 1) * 0.25, values, width=0.25, label=language)
        axis.set_xticks(positions, [row["name"] for row in scores], rotation=20, ha="right")
        axis.set_ylabel("Test perplexity" if metric == "perplexity" else "Test BLEU")
        axis.legend()
        fig.savefig(directory / f"{metric}.png", dpi=180)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="Evaluate one checkpoint instead of all five")
    parser.add_argument("--checkpoint-dir", type=Path, default=HERE / "checkpoints")
    parser.add_argument("--output-dir", type=Path, default=HERE / "output")
    parser.add_argument("--cache-dir", type=Path, default=HERE / "cache")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=10)
    parser.add_argument("--max-test-triplets", type=int, default=1000,
                        help="Evaluate the first 1000 test triplets by default; 0 uses the entire test split")
    args = parser.parse_args()
    if args.batch_size < 1 or args.max_new_tokens < 1 or args.max_test_triplets < 0:
        parser.error("Use positive batch-size/max-new-tokens and a nonnegative test limit")
    checkpoints = [args.checkpoint] if args.checkpoint else []
    if not args.checkpoint:
        for name in VARIANTS:
            folder = args.checkpoint_dir / name
            final = folder / "final.pt"
            if final.is_file():
                checkpoints.append(final)
            else:
                epochs = list(folder.glob("epoch_*.pt"))
                if not epochs:
                    parser.error(f"No checkpoint found for {name} in {folder}; train the models first")
                checkpoints.append(max(epochs, key=lambda path: int(path.stem.split("_")[-1])))
    triplets = load_dataset(DATASET_NAME, split="test", cache_dir=str(args.cache_dir / "dataset"))
    scores = [evaluate_checkpoint(path, args.output_dir, args.device, args.batch_size,
                                  args.max_new_tokens, args.max_test_triplets, args.cache_dir,
                                  test_triplets=triplets) for path in checkpoints]
    write_comparison(scores, args.output_dir)


if __name__ == "__main__":
    main()
