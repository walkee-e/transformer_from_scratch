
import re
import shutil
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from models.dataset.dataset import Dataset
from models.transformer.transformer import Transformer



VOCAB_SIZE_ENC = 200
VOCAB_SIZE_DEC = 2000
BATCH_SIZE = 16
CONTEXT_SIZE = 256
DIMENSION_MODEL = 256
ATTENTION_HEADS = 8
USE_GQA = False
USE_RMSNORM = False
USE_ROPE = False
ENCODER_BLOCKS = 2
DECODER_BLOCKS = 2
EPOCHS = 10
LEARNING_RATE = 3e-4

CHECKPOINT_DIR = Path(__file__).resolve().parents[3] / "checkpoints"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_VARIANTS = {
    "simple": {"use_gqa": False, "use_rmsnorm": False, "use_rope": False},
    "gqa": {"use_gqa": True, "use_rmsnorm": False, "use_rope": False},
    "rope": {"use_gqa": False, "use_rmsnorm": False, "use_rope": True},
    "rmsnorm": {"use_gqa": False, "use_rmsnorm": True, "use_rope": False},
}



def model_name_from_flags(use_gqa=False, use_rmsnorm=False, use_rope=False):

    if use_gqa:
        return "gqa"
    if use_rope:
        return "rope"
    if use_rmsnorm:
        return "rmsnorm"
    return "simple"


def _make_dataset(
    input_lines,
    output_lines,
    input_vocabulary=None,
    output_vocabulary=None,
):
    return Dataset(
        CONTEXT_SIZE,
        BATCH_SIZE,
        VOCAB_SIZE_ENC,
        VOCAB_SIZE_DEC,
        input_vocabulary=input_vocabulary,
        output_vocabulary=output_vocabulary,
        input_lines=input_lines,
        output_lines=output_lines,
    )


def _make_loader(dataset, shuffle):
    encoder_tokens = torch.stack(dataset.input_encoder)
    decoder_tokens = torch.stack(dataset.input_decoder)
    return DataLoader(
        TensorDataset(encoder_tokens, decoder_tokens),
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        drop_last=False,
    )


def _run_validation(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    batches = 0

    with torch.no_grad():
        progress_bar = tqdm(loader, desc="Validation", unit="batch")
        for source, target_sequence in progress_bar:
            source = source[:, :CONTEXT_SIZE].to(device)
            target_sequence = target_sequence.to(device)
            decoder_input = target_sequence[:, :CONTEXT_SIZE]
            targets = target_sequence[:, 1:CONTEXT_SIZE + 1]

            logits = model(source, decoder_input, inference=False)
            loss = criterion(
                logits.reshape(-1, VOCAB_SIZE_DEC),
                targets.reshape(-1),
            )
            total_loss += loss.item()
            batches += 1

    return total_loss / batches if batches else 0.0


def _checkpoint_epoch(path):
    match = re.fullmatch(r"transformer_epoch_(\d+)\.pt", path.name)
    return int(match.group(1)) if match else -1


def _latest_checkpoint(checkpoint_dir):
    checkpoints = [
        path
        for path in Path(checkpoint_dir).glob("transformer_epoch_*.pt")
        if _checkpoint_epoch(path) >= 1
    ]
    return max(checkpoints, key=_checkpoint_epoch) if checkpoints else None


def _migrate_legacy_simple_checkpoints(checkpoint_root):
    """Move old flat baseline checkpoints into the variant-aware layout.

    Earlier versions of the assignment saved files directly under
    ``checkpoints/``.  Keeping them visible under ``checkpoints/simple/``
    prevents an already-complete baseline run from being repeated and makes
    it uploadable with the other variants.
    """
    checkpoint_root = Path(checkpoint_root)
    variant_dir = checkpoint_root / "simple"
    variant_dir.mkdir(parents=True, exist_ok=True)

    for legacy_path in checkpoint_root.glob("transformer_epoch_*.pt"):
        if _checkpoint_epoch(legacy_path) < 1:
            continue
        migrated_path = variant_dir / legacy_path.name
        if not migrated_path.exists():
            shutil.copy2(legacy_path, migrated_path)


def _model_config(
    use_gqa=False,
    use_rmsnorm=False,
    use_rope=False,
):

    return {
        "vocab_size_enc": VOCAB_SIZE_ENC,
        "vocab_size_dec": VOCAB_SIZE_DEC,
        "batch_size": BATCH_SIZE,
        "context_size": CONTEXT_SIZE,
        "dimension_model": DIMENSION_MODEL,
        "attention_heads": ATTENTION_HEADS,
        "use_gqa": bool(use_gqa),
        "use_rmsnorm": bool(use_rmsnorm),
        "use_rope": bool(use_rope),
        "encoder_blocks": ENCODER_BLOCKS,
        "decoder_blocks": DECODER_BLOCKS,
    }


def _make_model(config, device):
    model = Transformer(
        config["vocab_size_enc"],
        config["vocab_size_dec"],
        config["batch_size"],
        config["context_size"],
        config["dimension_model"],
        config["attention_heads"],
        config["encoder_blocks"],
        config["decoder_blocks"],
        config["use_gqa"],
        config["use_rmsnorm"],
        config["use_rope"],
    ).to(device)
    return model


def train(
    train_input_lines,
    train_output_lines,
    val_input_lines,
    val_output_lines,
    epochs=EPOCHS,
    checkpoint_dir=CHECKPOINT_DIR,
    use_gqa=USE_GQA,
    use_rmsnorm=USE_RMSNORM,
    use_rope=USE_ROPE,
    model_name=None,
    wandb_run=None,
    force_retrain=False,
):

    model_name = model_name or model_name_from_flags(
        use_gqa, use_rmsnorm, use_rope
    )
    if model_name not in MODEL_VARIANTS:
        raise ValueError(f"Unknown model variant: {model_name}")
    if MODEL_VARIANTS[model_name] != {
        "use_gqa": bool(use_gqa),
        "use_rmsnorm": bool(use_rmsnorm),
        "use_rope": bool(use_rope),
    }:
        raise ValueError(
            f"Model name {model_name!r} does not match the requested "
            "specialization flags."
        )

    checkpoint_root = Path(checkpoint_dir)
    if model_name == "simple":
        _migrate_legacy_simple_checkpoints(checkpoint_root)

    checkpoint_dir = checkpoint_root / model_name
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Training device: {device}")

    config = _model_config(use_gqa, use_rmsnorm, use_rope)
    latest_checkpoint = _latest_checkpoint(checkpoint_dir)
    checkpoint = None
    if latest_checkpoint is not None:
        checkpoint = torch.load(
            latest_checkpoint,
            map_location=device,
            weights_only=False,
        )
        saved_config = checkpoint.get("config", {})
        for key in ("use_gqa", "use_rmsnorm", "use_rope"):
            if bool(saved_config.get(key, False)) != config[key]:
                raise ValueError(
                    f"Checkpoint {latest_checkpoint} belongs to a different "
                    f"model specialization ({saved_config})."
                )
        if not force_retrain:
            config.update({key: saved_config[key] for key in config if key in saved_config})

    vocabulary_kwargs = {}
    if checkpoint is not None:
        vocabulary_kwargs = {
            "input_vocabulary": checkpoint["input_vocabulary"],
            "output_vocabulary": checkpoint["output_vocabulary"],
        }

    train_dataset = _make_dataset(
        train_input_lines,
        train_output_lines,
        **vocabulary_kwargs,
    )
    val_dataset = _make_dataset(
        val_input_lines,
        val_output_lines,
        input_vocabulary=train_dataset.input_bpe.vocabulary,
        output_vocabulary=train_dataset.output_bpe.vocabulary,
    )

    train_loader = _make_loader(train_dataset, shuffle=True)
    val_loader = _make_loader(val_dataset, shuffle=False)

    model = _make_model(config, device)

    criterion = nn.CrossEntropyLoss(ignore_index=train_dataset.output_padding_idx)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    history = (
        []
        if force_retrain
        else checkpoint.get("history", []) if checkpoint is not None else []
    )
    start_epoch = 0
    checkpoint_path = latest_checkpoint
    if checkpoint is not None and not force_retrain:
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = int(checkpoint["epoch"])

    if start_epoch >= epochs and not force_retrain:
        if wandb_run is not None:
            # A skipped run still needs its historical curves in W&B.  The
            # values are stored in every checkpoint's history field.
            for record in history:
                wandb_run.log(
                    {
                        "epoch": record["epoch"],
                        "train_loss": record["train_loss"],
                        "val_loss": record["val_loss"],
                    },
                    step=record["epoch"],
                )
            wandb_run.summary["training_skipped"] = True
        print(
            f"Found completed {model_name} checkpoint at epoch {start_epoch}; "
            "skipping training."
        )
        return {
            "model": model,
            "device": device,
            "train_dataset": train_dataset,
            "val_dataset": val_dataset,
            "history": history,
            "checkpoint_path": checkpoint_path,
            "model_name": model_name,
            "trained": False,
        }

    for epoch in range(start_epoch, epochs):
        model.train()
        total_loss = 0.0
        batches = 0
        progress_bar = tqdm(
            train_loader,
            desc=f"Epoch {epoch + 1}/{epochs}",
            unit="batch",
        )

        for source, target_sequence in progress_bar:
            source = source[:, :CONTEXT_SIZE].to(device)
            target_sequence = target_sequence.to(device)
            decoder_input = target_sequence[:, :CONTEXT_SIZE]
            targets = target_sequence[:, 1:CONTEXT_SIZE + 1]

            optimizer.zero_grad(set_to_none=True)
            logits = model(source, decoder_input, inference=False)
            loss = criterion(
                logits.reshape(-1, VOCAB_SIZE_DEC),
                targets.reshape(-1),
            )
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            batches += 1
            progress_bar.set_postfix(loss=f"{loss.item():.4f}")

        train_loss = total_loss / batches if batches else 0.0
        val_loss = _run_validation(model, val_loader, criterion, device)
        history.append(
            {
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "val_loss": val_loss,
            }
        )

        if wandb_run is not None:
            wandb_run.log(
                {
                    "epoch": epoch + 1,
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                },
                step=epoch + 1,
            )

        checkpoint_path = checkpoint_dir / f"transformer_epoch_{epoch + 1}.pt"
        torch.save(
            {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "loss": train_loss,
                "val_loss": val_loss,
                "history": history,
                "model_name": model_name,
                "config": config,
                "input_vocabulary": train_dataset.input_bpe.vocabulary,
                "output_vocabulary": train_dataset.output_bpe.vocabulary,
            },
            checkpoint_path,
        )
        print(
            f"Epoch {epoch + 1}/{epochs}, "
            f"train loss: {train_loss:.4f}, val loss: {val_loss:.4f}"
        )

    return {
        "model": model,
        "device": device,
        "train_dataset": train_dataset,
        "val_dataset": val_dataset,
        "history": history,
        "checkpoint_path": checkpoint_path if epochs else None,
        "model_name": model_name,
        "trained": epochs > start_epoch,
    }


if __name__ == "__main__":
    raise SystemExit("Call train() from main.py with explicit train and validation splits.")
