
import argparse
import json
import math
import sys
import shutil
from dataclasses import asdict
from itertools import count as epoch_counter
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from datasets import load_dataset
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoTokenizer

from moe.model import DecoderOnlyTransformer, TransformerConfig
from moe.utils import MOE


DATASET_NAME = "belumind/en-vi-ja-curated-500k-triplets"
TOKENIZER_NAME = "google/byt5-small"
HERE = Path(__file__).resolve().parent


def configure_tokenizer(tokenizer):
    tokenizer.add_special_tokens({
        "bos_token": "<|bos|>",
        "additional_special_tokens": ["<|vi|>", "<|ja|>", "<|sep|>"],
    })
    if tokenizer.pad_token_id is None or tokenizer.eos_token_id is None:
        raise ValueError("The tokenizer needs padding and EOS tokens")
    return tokenizer


class TranslationDataset(Dataset):
    """Each triplet becomes vi -> en and ja -> en, with English-only labels."""
    def __init__(self, triplets, tokenizer, context_size):
        if context_size < 8 or len(triplets) == 0:
            raise ValueError("Use a nonempty dataset and context_size >= 8")
        self.triplets = triplets
        self.tokenizer = tokenizer
        self.context_size = context_size

    def __len__(self):
        return 2 * len(self.triplets)

    def __getitem__(self, index):
        prompt, target, language = self.translation_tokens(index)
        target_space = self.context_size + 1 - len(prompt) - 1
        sequence = prompt + target[:target_space] + [self.tokenizer.eos_token_id]

        input_ids = sequence[:-1]
        # The SEP position predicts the first English token. Source predictions
        # are ignored, and EOS remains a supervised target.
        labels = [-100] * (len(prompt) - 1) + sequence[len(prompt):]
        size = len(input_ids)
        padding = self.context_size - size
        source_mask = [False] * self.context_size
        source_mask[2:len(prompt) - 1] = [True] * (len(prompt) - 3)
        return {
            "input_ids": torch.tensor(input_ids + [self.tokenizer.pad_token_id] * padding),
            "labels": torch.tensor(labels + [-100] * padding),
            "padding_mask": torch.tensor([False] * size + [True] * padding),
            "source_mask": torch.tensor(source_mask),
            "language": torch.tensor(0 if language == "vi" else 1),
        }

    def translation_tokens(self, index):
        """Return the source prompt and full English target for generation/evaluation."""
        row = self.triplets[index // 2]
        language = "vi" if index % 2 == 0 else "ja"
        source = self.tokenizer.encode(row[language], add_special_tokens=False)
        target = self.tokenizer.encode(row["en"], add_special_tokens=False)

        # Reserve about half the context for English; retain native Unicode text.
        source = source[:self.context_size // 2 - 3]
        prompt = [self.tokenizer.bos_token_id,
                  self.tokenizer.convert_tokens_to_ids(f"<|{language}|>")]
        prompt += source + [self.tokenizer.convert_tokens_to_ids("<|sep|>")]
        return prompt, target, language


def load_data_and_tokenizer(args):
    dataset = load_dataset(DATASET_NAME, cache_dir=str(Path(args.cache_dir) / "dataset"))
    tokenizer = configure_tokenizer(AutoTokenizer.from_pretrained(
        args.tokenizer_name, cache_dir=str(Path(args.cache_dir) / "tokenizer")
    ))
    for split in ("train", "validation", "test"):
        if split not in dataset or not {"en", "vi", "ja"}.issubset(dataset[split].column_names):
            raise ValueError("Expected train/validation/test splits containing en, vi, ja")
    train_triplets = dataset["train"]
    validation_triplets = dataset["validation"]
    if args.max_train_triplets:
        train_triplets = train_triplets.shuffle().select(
            range(min(args.max_train_triplets, len(train_triplets)))
        )
    if args.max_validation_triplets:
        validation_triplets = validation_triplets.select(
            range(min(args.max_validation_triplets, len(validation_triplets)))
        )
    train_dataset = TranslationDataset(train_triplets, tokenizer, args.context_size)
    validation_dataset = TranslationDataset(validation_triplets, tokenizer, args.context_size)
    test_dataset = TranslationDataset(dataset["test"], tokenizer, args.context_size)
    return tokenizer, train_dataset, validation_dataset, test_dataset


def initialize_models(config):

    dense_model = DecoderOnlyTransformer(config, moe_flag=False, experts=0, active=0, shared=0)

    moe_top1_model = DecoderOnlyTransformer(config, moe_flag=True, experts=4, active=1, shared=0)

    moe_top2_model = DecoderOnlyTransformer(config, moe_flag=True, experts=4, active=2, shared=0)

    moe_shared_model = DecoderOnlyTransformer(config, moe_flag=True, experts=4, active=1, shared=1)

    moe_active_matched_model = DecoderOnlyTransformer(
        config, moe_flag=True, experts=4, active=2, shared=0,
        expert_hidden_dim=2 * config.dimension_model,
    )
    return dense_model, moe_top1_model, moe_top2_model, moe_shared_model, moe_active_matched_model


def parameter_counts(model):
    total = sum(parameter.numel() for parameter in model.parameters())
    inactive = 0
    for decoder in model.decoder_list:
        ffn = decoder.ffn
        if isinstance(ffn, MOE):
            expert_size = sum(parameter.numel() for parameter in ffn.experts[0].parameters())
            inactive += (len(ffn.experts) - ffn.numactive) * expert_size

    return {"total": total, "active": total - inactive}


def variant_settings(model):
    ffn = model.decoder_list[0].ffn
    is_moe = isinstance(ffn, MOE)
    return {
        "moe_flag": is_moe, "experts": ffn.numexperts if is_moe else 0,
        "active": ffn.numactive if is_moe else 0, "shared": ffn.numshared if is_moe else 0,
        "expert_hidden_dim": ffn.hidden_dim if is_moe else None,
    }


def limit_batch_tokens(batch, remaining):
    """Keep exactly the remaining non-padding inputs in the final batch."""
    lengths = (~batch["padding_mask"]).sum(dim=1).tolist()
    if sum(lengths) <= remaining:
        return batch

    rows = 0
    for length in lengths:
        rows += 1
        if remaining <= length:
            break
        remaining -= length
    trimmed = {key: value[:rows].clone() for key, value in batch.items()}
    length = lengths[rows - 1]
    if remaining < length:
        # Normally keep the prefix. A very short remainder may contain only
        # source tokens; use a suffix instead so it still has an English/EOS label.
        start = 0
        if not (batch["labels"][rows - 1, :remaining] != -100).any():
            start = length - remaining
        for key, fill in (("input_ids", 0), ("labels", -100),
                          ("padding_mask", True), ("source_mask", False)):
            trimmed[key][-1].fill_(fill)
            trimmed[key][-1, :remaining] = batch[key][rows - 1, start:start + remaining]
    return trimmed


def log_training_batch(tracker, step, epoch, loss, optimizer, input_tokens, target_tokens, history):
    if tracker is not None and (step == 1 or step % 50 == 0):
        tracker.log({
            "train/epoch": epoch + 1, "train/batch_loss": loss.item(),
            "train/learning_rate": optimizer.param_groups[0]["lr"],
            "train/input_tokens": input_tokens + sum(row["input_tokens"] for row in history),
            "train/target_tokens": target_tokens + sum(row["target_tokens"] for row in history),
        })


@torch.no_grad()
def validate(model, validation_loader, device):
    model.eval()
    total_loss = 0.0
    target_tokens = 0
    for batch in validation_loader:
        inputs = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)
        padding_mask = batch["padding_mask"].to(device)
        logits = model(inputs, padding_mask)
        loss = nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)), labels.reshape(-1),
            ignore_index=-100, reduction="sum",
        )
        total_loss += loss.item()
        target_tokens += (labels != -100).sum().item()
    if target_tokens == 0:
        raise ValueError("Validation has no English target tokens")
    return total_loss / target_tokens


def finish_epoch(name, epoch, model, optimizer, train_loss_sum, target_tokens,
                 input_tokens, validation_loader, device, checkpoint_dir, history, tracker=None):
    val_loss = validate(model, validation_loader, device)
    record = {
        "epoch": epoch + 1, "train_loss": train_loss_sum / target_tokens,
        "validation_loss": val_loss, "validation_perplexity": math.exp(min(val_loss, 700)),
        "input_tokens": input_tokens, "target_tokens": target_tokens,
    }
    history.append(record)
    if tracker is not None:
        tracker.log({"epoch": epoch + 1, "train/epoch_loss": record["train_loss"],
                     "validation/loss": val_loss, "validation/perplexity": record["validation_perplexity"],
                     "train/input_tokens": sum(row["input_tokens"] for row in history),
                     "train/target_tokens": sum(row["target_tokens"] for row in history)})
    print(f"{name}: epoch={epoch + 1}, train_loss={record['train_loss']:.4f}, "
          f"validation_loss={val_loss:.4f}, tokens={input_tokens}")
    if checkpoint_dir is not None:
        directory = Path(checkpoint_dir) / name
        directory.mkdir(parents=True, exist_ok=True)
        torch.save({
            "name": name, "config": asdict(model.config), "variant": variant_settings(model),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": epoch + 1, "history": history,
        }, directory / f"epoch_{epoch + 1}.pt")
        (directory / "history.json").write_text(json.dumps(history, indent=2))


def train_dense(model, train_loader, validation_loader, device, epochs=1,
                      learning_rate=3e-4, checkpoint_dir=None, tracker=None, train_tokens=0):
    """Standard two-layer MLP."""
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    history = []
    trained_input_tokens = 0
    if train_tokens < 0 or len(train_loader) == 0:
        raise ValueError("Use a nonnegative token budget and a nonempty training loader")

    # A token budget controls stopping; otherwise --epochs controls the run.
    for epoch in epoch_counter() if train_tokens else range(epochs):
        model.train()
        train_loss_sum = 0.0
        target_tokens = 0
        input_tokens = 0
        progress = tqdm(train_loader, desc=f"dense: pass {epoch + 1}")

        for step, batch in enumerate(progress, start=1):
            if train_tokens:
                batch = limit_batch_tokens(batch, train_tokens - trained_input_tokens)
            inputs = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            padding_mask = batch["padding_mask"].to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs, padding_mask)
            loss = nn.functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)), labels.reshape(-1), ignore_index=-100,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0, error_if_nonfinite=True)
            optimizer.step()

            count = (labels != -100).sum().item()
            train_loss_sum += loss.item() * count
            target_tokens += count
            batch_input_tokens = (~padding_mask).sum().item()
            input_tokens += batch_input_tokens
            trained_input_tokens += batch_input_tokens
            log_training_batch(tracker, step, epoch, loss, optimizer, input_tokens, target_tokens, history)
            progress.set_postfix(loss=f"{loss.item():.4f}", tokens=trained_input_tokens)
            if train_tokens and trained_input_tokens == train_tokens:
                break

        finish_epoch("dense", epoch, model, optimizer, train_loss_sum, target_tokens,
                     input_tokens, validation_loader, device, checkpoint_dir, history, tracker)
        if train_tokens and trained_input_tokens == train_tokens:
            break

    optimizer.zero_grad(set_to_none=True)
    model.cpu()
    return history


def train_moe_top1(model, train_loader, validation_loader, device, epochs=1,
                      learning_rate=3e-4, checkpoint_dir=None, tracker=None, train_tokens=0):
    """Four experts, one routed expert active."""
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    history = []
    trained_input_tokens = 0
    if train_tokens < 0 or len(train_loader) == 0:
        raise ValueError("Use a nonnegative token budget and a nonempty training loader")

    # A token budget controls stopping; otherwise --epochs controls the run.
    for epoch in epoch_counter() if train_tokens else range(epochs):
        model.train()
        train_loss_sum = 0.0
        target_tokens = 0
        input_tokens = 0
        progress = tqdm(train_loader, desc=f"moe_top1: pass {epoch + 1}")

        for step, batch in enumerate(progress, start=1):
            if train_tokens:
                batch = limit_batch_tokens(batch, train_tokens - trained_input_tokens)
            inputs = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            padding_mask = batch["padding_mask"].to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs, padding_mask)
            loss = nn.functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)), labels.reshape(-1), ignore_index=-100,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0, error_if_nonfinite=True)
            optimizer.step()

            count = (labels != -100).sum().item()
            train_loss_sum += loss.item() * count
            target_tokens += count
            batch_input_tokens = (~padding_mask).sum().item()
            input_tokens += batch_input_tokens
            trained_input_tokens += batch_input_tokens
            log_training_batch(tracker, step, epoch, loss, optimizer, input_tokens, target_tokens, history)
            progress.set_postfix(loss=f"{loss.item():.4f}", tokens=trained_input_tokens)
            if train_tokens and trained_input_tokens == train_tokens:
                break

        finish_epoch("moe_top1", epoch, model, optimizer, train_loss_sum, target_tokens,
                     input_tokens, validation_loader, device, checkpoint_dir, history, tracker)
        if train_tokens and trained_input_tokens == train_tokens:
            break

    optimizer.zero_grad(set_to_none=True)
    model.cpu()
    return history


def train_moe_top2(model, train_loader, validation_loader, device, epochs=1,
                      learning_rate=3e-4, checkpoint_dir=None, tracker=None, train_tokens=0):
    """Four experts, two routed experts active."""
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    history = []
    trained_input_tokens = 0
    if train_tokens < 0 or len(train_loader) == 0:
        raise ValueError("Use a nonnegative token budget and a nonempty training loader")

    # A token budget controls stopping; otherwise --epochs controls the run.
    for epoch in epoch_counter() if train_tokens else range(epochs):
        model.train()
        train_loss_sum = 0.0
        target_tokens = 0
        input_tokens = 0
        progress = tqdm(train_loader, desc=f"moe_top2: pass {epoch + 1}")

        for step, batch in enumerate(progress, start=1):
            if train_tokens:
                batch = limit_batch_tokens(batch, train_tokens - trained_input_tokens)
            inputs = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            padding_mask = batch["padding_mask"].to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs, padding_mask)
            loss = nn.functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)), labels.reshape(-1), ignore_index=-100,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0, error_if_nonfinite=True)
            optimizer.step()

            count = (labels != -100).sum().item()
            train_loss_sum += loss.item() * count
            target_tokens += count
            batch_input_tokens = (~padding_mask).sum().item()
            input_tokens += batch_input_tokens
            trained_input_tokens += batch_input_tokens
            log_training_batch(tracker, step, epoch, loss, optimizer, input_tokens, target_tokens, history)
            progress.set_postfix(loss=f"{loss.item():.4f}", tokens=trained_input_tokens)
            if train_tokens and trained_input_tokens == train_tokens:
                break

        finish_epoch("moe_top2", epoch, model, optimizer, train_loss_sum, target_tokens,
                     input_tokens, validation_loader, device, checkpoint_dir, history, tracker)
        if train_tokens and trained_input_tokens == train_tokens:
            break

    optimizer.zero_grad(set_to_none=True)
    model.cpu()
    return history


def train_moe_shared(model, train_loader, validation_loader, device, epochs=1,
                      learning_rate=3e-4, checkpoint_dir=None, tracker=None, train_tokens=0):
    """One always-active shared expert plus one of three routed experts."""
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    history = []
    trained_input_tokens = 0
    if train_tokens < 0 or len(train_loader) == 0:
        raise ValueError("Use a nonnegative token budget and a nonempty training loader")

    # A token budget controls stopping; otherwise --epochs controls the run.
    for epoch in epoch_counter() if train_tokens else range(epochs):
        model.train()
        train_loss_sum = 0.0
        target_tokens = 0
        input_tokens = 0
        progress = tqdm(train_loader, desc=f"moe_shared: pass {epoch + 1}")

        for step, batch in enumerate(progress, start=1):
            if train_tokens:
                batch = limit_batch_tokens(batch, train_tokens - trained_input_tokens)
            inputs = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            padding_mask = batch["padding_mask"].to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs, padding_mask)
            loss = nn.functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)), labels.reshape(-1), ignore_index=-100,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0, error_if_nonfinite=True)
            optimizer.step()

            count = (labels != -100).sum().item()
            train_loss_sum += loss.item() * count
            target_tokens += count
            batch_input_tokens = (~padding_mask).sum().item()
            input_tokens += batch_input_tokens
            trained_input_tokens += batch_input_tokens
            log_training_batch(tracker, step, epoch, loss, optimizer, input_tokens, target_tokens, history)
            progress.set_postfix(loss=f"{loss.item():.4f}", tokens=trained_input_tokens)
            if train_tokens and trained_input_tokens == train_tokens:
                break

        finish_epoch("moe_shared", epoch, model, optimizer, train_loss_sum, target_tokens,
                     input_tokens, validation_loader, device, checkpoint_dir, history, tracker)
        if train_tokens and trained_input_tokens == train_tokens:
            break

    optimizer.zero_grad(set_to_none=True)
    model.cpu()
    return history


def train_moe_active_matched(model, train_loader, validation_loader, device, epochs=1,
                      learning_rate=3e-4, checkpoint_dir=None, tracker=None, train_tokens=0):
    """Four wider experts, two active, matching dense active parameters."""
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    history = []
    trained_input_tokens = 0
    if train_tokens < 0 or len(train_loader) == 0:
        raise ValueError("Use a nonnegative token budget and a nonempty training loader")

    # A token budget controls stopping; otherwise --epochs controls the run.
    for epoch in epoch_counter() if train_tokens else range(epochs):
        model.train()
        train_loss_sum = 0.0
        target_tokens = 0
        input_tokens = 0
        progress = tqdm(train_loader, desc=f"moe_active_matched: pass {epoch + 1}")

        for step, batch in enumerate(progress, start=1):
            if train_tokens:
                batch = limit_batch_tokens(batch, train_tokens - trained_input_tokens)
            inputs = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            padding_mask = batch["padding_mask"].to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs, padding_mask)
            loss = nn.functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)), labels.reshape(-1), ignore_index=-100,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0, error_if_nonfinite=True)
            optimizer.step()

            count = (labels != -100).sum().item()
            train_loss_sum += loss.item() * count
            target_tokens += count
            batch_input_tokens = (~padding_mask).sum().item()
            input_tokens += batch_input_tokens
            trained_input_tokens += batch_input_tokens
            log_training_batch(tracker, step, epoch, loss, optimizer, input_tokens, target_tokens, history)
            progress.set_postfix(loss=f"{loss.item():.4f}", tokens=trained_input_tokens)
            if train_tokens and trained_input_tokens == train_tokens:
                break

        finish_epoch("moe_active_matched", epoch, model, optimizer, train_loss_sum, target_tokens,
                     input_tokens, validation_loader, device, checkpoint_dir, history, tracker)
        if train_tokens and trained_input_tokens == train_tokens:
            break

    optimizer.zero_grad(set_to_none=True)
    model.cpu()
    return history


def start_tracking(name, model, args):
    import wandb
    run = wandb.init(project=args.wandb_project, entity=args.wandb_entity,
                     name=name, group=args.run_group, job_type="train",
                     mode=args.wandb_mode, dir=str(Path(args.checkpoint_dir).resolve()),
                     config={**vars(args), "model": asdict(model.config),
                             "variant": variant_settings(model), "parameters": parameter_counts(model),
                             "dataset": DATASET_NAME})
    run.define_metric("train/input_tokens")
    run.define_metric("train/*", step_metric="train/input_tokens")
    return run


def finish_run(name, model, history, tokenizer, test_dataset, tracker, args, hub_api=None):
    """Save locally first, evaluate the saved weights, then publish the final model."""
    from moe.evaluate import evaluate_checkpoint
    import wandb

    directory = Path(args.checkpoint_dir) / name
    directory.mkdir(parents=True, exist_ok=True)
    checkpoint = directory / "final.pt"
    input_tokens = sum(row["input_tokens"] for row in history)
    target_tokens = sum(row["target_tokens"] for row in history)
    if args.train_tokens and input_tokens != args.train_tokens:
        raise RuntimeError(f"{name} trained on {input_tokens} inputs, expected {args.train_tokens}")
    tracker.summary["train/input_tokens"] = input_tokens
    tracker.summary["train/target_tokens"] = target_tokens
    torch.save({"name": name, "config": asdict(model.config), "variant": variant_settings(model),
                "model_state_dict": model.cpu().state_dict(), "epoch": len(history), "history": history,
                "train_tokens": args.train_tokens, "input_tokens": input_tokens,
                "target_tokens": target_tokens}, checkpoint)
    tokenizer.save_pretrained(directory / "tokenizer")
    for filename, data in (("config.json", asdict(model.config)), ("variant.json", variant_settings(model)),
                           ("parameters.json", parameter_counts(model)), ("history.json", history)):
        (directory / filename).write_text(json.dumps(data, indent=2))
    # Include the custom model implementation so the Hub checkpoint is reloadable.
    source = directory / "source" / "moe"
    source.mkdir(parents=True, exist_ok=True)
    (source / "__init__.py").touch()
    for path in HERE.glob("*.py"):
        shutil.copy2(path, source / path.name)
    shutil.copy2(HERE / "requirements.txt", source / "requirements.txt")
    shutil.copytree(HERE / "utils", source / "utils", dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))

    metrics = evaluate_checkpoint(checkpoint, args.output_dir, args.device, args.batch_size,
                                  args.max_new_tokens, args.max_test_triplets, args.cache_dir,
                                  test_triplets=test_dataset.triplets, tokenizer=tokenizer)
    tracker.log({"test/perplexity": metrics["perplexity"], "test/bleu": metrics["bleu"],
                 **{f"test/{language}/{metric}": values[metric]
                    for language, values in metrics["per_language"].items()
                    for metric in ("perplexity", "bleu")}})
    evaluation_dir = Path(args.output_dir) / name
    plots = list(evaluation_dir.glob("*.png"))
    tracker.log({f"plots/{path.stem}": wandb.Image(str(path)) for path in plots})
    artifact = wandb.Artifact(f"{name}-final", type="model", metadata={"parameters": parameter_counts(model)})
    artifact.add_file(str(checkpoint))
    artifact.add_dir(str(directory / "tokenizer"), name="tokenizer")
    artifact.add_file(str(directory / "config.json"))
    artifact.add_file(str(directory / "variant.json"))
    tracker.log_artifact(artifact)

    hub_url = None
    if hub_api is not None:
        repo_id = f"{args.hf_namespace}/{args.hf_repo_prefix}-{name}"
        hub_api.create_repo(repo_id=repo_id, repo_type="model", private=args.hf_private, exist_ok=True)
        (directory / "README.md").write_text(
            "---\nlanguage:\n- en\n- vi\n- ja\ntags:\n- pytorch\n- translation\n- custom-model\n"
            f"datasets:\n- {DATASET_NAME}\n---\n\n# {name}\n\n"
            "Custom decoder-only PyTorch model for Vietnamese/Japanese to English translation.\n\n"
            "`final.pt` contains weights, architecture settings, FFN variant settings, and training history. "
            "The tokenizer is in `tokenizer/` and the implementation is in `source/moe/`.\n\n"
            "Reload after downloading the repository:\n\n```python\n"
            "import sys\nsys.path.insert(0, '/path/to/download/source')\n"
            "from moe.evaluate import load_checkpoint\n"
            "from transformers import AutoTokenizer\n"
            "model, checkpoint = load_checkpoint('/path/to/download/final.pt')\n"
            "tokenizer = AutoTokenizer.from_pretrained('/path/to/download/tokenizer')\n```\n\n"
            "Install the dependencies in `source/moe/requirements.txt`. Test metrics and plots are in `evaluation/`.\n"
        )
        shutil.copytree(evaluation_dir, directory / "evaluation", dirs_exist_ok=True)
        hub_api.upload_folder(repo_id=repo_id, repo_type="model", folder_path=str(directory),
                              ignore_patterns=["epoch_*.pt", "links.json"],
                              commit_message=f"Upload final {name} checkpoint and test evaluation")
        hub_url = f"https://huggingface.co/{repo_id}"
        tracker.summary["huggingface_model"] = hub_url
    links = {"wandb_run": tracker.url, "huggingface_model": hub_url, "local_checkpoint": str(checkpoint.resolve())}
    (directory / "links.json").write_text(json.dumps(links, indent=2))
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Train the five decoder-only FFN variants")
    parser.add_argument("--epochs", type=int, default=1, help="Used only when --train-tokens is 0")
    parser.add_argument("--train-tokens", type=int, default=20_000_000,
                        help="Non-padding input tokens per model, including source and English; "
                             "0 trains for --epochs instead")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--context-size", type=int, default=256)
    parser.add_argument("--dimension-model", type=int, default=320)
    parser.add_argument("--attention-heads", type=int, default=8)
    parser.add_argument("--decoder-blocks", type=int, default=8)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--tokenizer-name", default=TOKENIZER_NAME)
    parser.add_argument("--cache-dir", default=str(HERE / "cache"))
    parser.add_argument("--checkpoint-dir", default=str(HERE / "checkpoints"))
    parser.add_argument("--output-dir", default=str(HERE / "output"))
    parser.add_argument("--wandb-project", default="transformer-from-scratch-moe")
    parser.add_argument("--wandb-entity", default=None)
    parser.add_argument("--wandb-mode", choices=("online", "offline", "disabled"), default="online")
    parser.add_argument("--run-group", default=None, help="Optional shared W&B group for these five runs")
    parser.add_argument("--hf-namespace", default=None, help="Defaults to the logged-in Hugging Face username")
    parser.add_argument("--hf-repo-prefix", default="transformer-from-scratch-moe")
    parser.add_argument("--hf-private", action="store_true")
    parser.add_argument("--no-hub", action="store_true", help="Skip Hub upload for local checks")
    parser.add_argument("--max-new-tokens", type=int, default=10)
    parser.add_argument("--max-test-triplets", type=int, default=1000,
                        help="Evaluate the first 1000 test triplets by default; 0 uses the entire test split")
    parser.add_argument("--max-train-triplets", type=int, default=0, help="0 means the full train split")
    parser.add_argument("--max-validation-triplets", type=int, default=1000, help="0 means the full validation split")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.learning_rate <= 0 or args.context_size < 8:
        parser.error("Use positive epochs/batch-size/learning-rate and context-size >= 8")
    if args.max_train_triplets < 0 or args.max_validation_triplets < 0 or args.max_test_triplets < 0:
        parser.error("Dataset limits cannot be negative")
    if args.max_new_tokens < 1:
        parser.error("max-new-tokens must be positive")
    if args.train_tokens < 0:
        parser.error("train-tokens cannot be negative")
    hub_api = None
    if not args.no_hub:
        from huggingface_hub import HfApi
        hub_api = HfApi()
        identity = hub_api.whoami()  # Check authentication before a long training run.
        if args.hf_namespace is None:
            args.hf_namespace = identity["name"]

    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    device = torch.device(device_name)
    tokenizer, train_dataset, validation_dataset, test_dataset = load_data_and_tokenizer(args)
    print(f"Device: {device}; train samples: {len(train_dataset)}; "
          f"validation samples: {len(validation_dataset)}; test samples: {len(test_dataset)}")

    # Shuffle once without setting a seed; replay this order for all five models.
    training_order = torch.randperm(len(train_dataset)).tolist()
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, sampler=training_order)
    validation_loader = DataLoader(validation_dataset, batch_size=args.batch_size, shuffle=False)
    # Evaluation below reloads final checkpoints and uses only the test split.
    config = TransformerConfig(
        vocab_size=len(tokenizer), context_size=args.context_size,
        dimension_model=args.dimension_model, attention_heads=args.attention_heads,
        decoder_blocks=args.decoder_blocks,
    )
    dense_model, moe_top1_model, moe_top2_model, moe_shared_model, moe_active_matched_model = initialize_models(config)
    models = (dense_model, moe_top1_model, moe_top2_model, moe_shared_model, moe_active_matched_model)
    counts = [parameter_counts(model) for model in models]
    if len({count["total"] for count in counts[:4]}) != 1:
        raise RuntimeError("The first four variants must have equal total parameters")
    if counts[4]["active"] != counts[0]["active"]:
        raise RuntimeError("The fifth variant must match dense active parameters")
    print("Parameter counts (dense, top1, top2, shared, active-matched):")
    print(json.dumps(counts, indent=2))

    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    torch.save(torch.tensor(training_order), checkpoint_dir / "training_order.pt")
    if args.train_tokens:
        print(f"Training budget: {args.train_tokens:,} non-padding input tokens per model")
    tokenizer.save_pretrained(checkpoint_dir / "tokenizer")
    (checkpoint_dir / "settings.json").write_text(json.dumps({"arguments": vars(args), "parameters": counts}, indent=2))
    training_arguments = {
        "train_loader": train_loader, "validation_loader": validation_loader,
        "device": device, "epochs": args.epochs, "learning_rate": args.learning_rate,
        "checkpoint_dir": checkpoint_dir, "train_tokens": args.train_tokens,
    }

    scores = []
    run = start_tracking("dense", dense_model, args)
    try:
        dense_history = train_dense(dense_model, **training_arguments, tracker=run)
        scores.append(finish_run("dense", dense_model, dense_history, tokenizer, test_dataset, run, args, hub_api))
    finally:
        run.finish()

    run = start_tracking("moe_top1", moe_top1_model, args)
    try:
        top1_history = train_moe_top1(moe_top1_model, **training_arguments, tracker=run)
        scores.append(finish_run("moe_top1", moe_top1_model, top1_history, tokenizer, test_dataset, run, args, hub_api))
    finally:
        run.finish()

    run = start_tracking("moe_top2", moe_top2_model, args)
    try:
        top2_history = train_moe_top2(moe_top2_model, **training_arguments, tracker=run)
        scores.append(finish_run("moe_top2", moe_top2_model, top2_history, tokenizer, test_dataset, run, args, hub_api))
    finally:
        run.finish()

    run = start_tracking("moe_shared", moe_shared_model, args)
    try:
        shared_history = train_moe_shared(moe_shared_model, **training_arguments, tracker=run)
        scores.append(finish_run("moe_shared", moe_shared_model, shared_history, tokenizer, test_dataset, run, args, hub_api))
    finally:
        run.finish()

    run = start_tracking("moe_active_matched", moe_active_matched_model, args)
    try:
        active_matched_history = train_moe_active_matched(moe_active_matched_model, **training_arguments, tracker=run)
        scores.append(finish_run("moe_active_matched", moe_active_matched_model, active_matched_history,
                                 tokenizer, test_dataset, run, args, hub_api))
    finally:
        run.finish()

    histories = {"dense": dense_history, "moe_top1": top1_history, "moe_top2": top2_history,
                 "moe_shared": shared_history, "moe_active_matched": active_matched_history}
    budgets = {tuple((record["input_tokens"], record["target_tokens"]) for record in history)
               for history in histories.values()}
    if len(budgets) != 1:
        raise RuntimeError("The five variants did not train on the same token counts")
    (checkpoint_dir / "all_histories.json").write_text(json.dumps(histories, indent=2))
    from moe.evaluate import write_comparison
    write_comparison(scores, args.output_dir)


if __name__ == "__main__":
    main()
