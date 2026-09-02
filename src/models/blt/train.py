"""Standalone training utilities for the fixed-patch BLT branch."""

import re
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torch.utils.data import Dataset as TorchDataset
from tqdm import tqdm

from models.blt.blt import (
    BEGIN_ID,
    BLTConfig,
    BLTSeq2Seq,
    BYTE_VOCAB_SIZE,
    END_ID,
    PADDING_ID,
    VOCAB_SIZE,
)


BLT_CHECKPOINT_DIR = Path(__file__).resolve().parents[3] / "checkpoints" / "blt"
BLT_EPOCHS = 10
BLT_LEARNING_RATE = 3e-4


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


def bits_to_bytes(bits):
    """Convert an assignment ciphertext bit string into integer byte IDs."""
    bits = bits.strip()
    if len(bits) % 8 != 0:
        raise ValueError("Ciphertext length must be divisible by 8")
    if any(bit not in "01" for bit in bits):
        raise ValueError("Ciphertext must contain only 0 and 1")
    return [
        int(bits[index:index + 8], 2)
        for index in range(0, len(bits), 8)
    ]


def pad_or_truncate(values, length):
    result = torch.full(
        (length,),
        PADDING_ID,
        dtype=torch.long,
    )
    values = list(values)[:length]
    if values:
        result[:len(values)] = torch.tensor(values, dtype=torch.long)
    return result


def make_target_pair(text, max_target_bytes):
    """Build fixed-length teacher-forcing input and target tensors."""
    payload = list(text.encode("utf-8"))[:max_target_bytes - 1]
    sequence = [BEGIN_ID, *payload, END_ID]

    decoder_input = pad_or_truncate(
        sequence[:-1],
        max_target_bytes,
    )
    targets = pad_or_truncate(
        sequence[1:],
        max_target_bytes,
    )
    return decoder_input, targets


class BLTDataset(TorchDataset):
    """Raw-byte dataset for the BLT encoder-decoder."""

    def __init__(self, input_lines, output_lines, config):
        if len(input_lines) != len(output_lines):
            raise ValueError("Input and output line counts must match")
        self.input_lines = list(input_lines)
        self.output_lines = list(output_lines)
        self.config = config

    def __len__(self):
        return len(self.input_lines)

    def __getitem__(self, index):
        source = pad_or_truncate(
            bits_to_bytes(self.input_lines[index]),
            self.config.max_source_bytes,
        )
        decoder_input, targets = make_target_pair(
            self.output_lines[index],
            self.config.max_target_bytes,
        )
        return source, decoder_input, targets


def _device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _run_epoch(model, loader, criterion, optimizer, device, training):
    model.train(training)
    total_loss = 0.0
    batches = 0

    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        progress = tqdm(
            loader,
            desc="Training" if training else "Validation",
            unit="batch",
        )
        for source, decoder_input, targets in progress:
            source = source.to(device)
            decoder_input = decoder_input.to(device)
            targets = targets.to(device)

            if training:
                optimizer.zero_grad(set_to_none=True)

            logits = model(source, decoder_input)
            loss = criterion(
                logits.reshape(-1, VOCAB_SIZE),
                targets.reshape(-1),
            )

            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=1.0,
                )
                optimizer.step()

            total_loss += loss.item()
            batches += 1
            progress.set_postfix(loss=f"{loss.item():.4f}")

    return total_loss / batches if batches else 0.0


def train_blt(
    train_input_lines,
    train_output_lines,
    val_input_lines,
    val_output_lines,
    epochs=BLT_EPOCHS,
    config=None,
    checkpoint_dir=BLT_CHECKPOINT_DIR,
    wandb_run=None,
    force_retrain=False,
):
    """Train BLT independently of the existing BPE training path."""
    config = config or BLTConfig()
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    latest_checkpoint = _latest_checkpoint(checkpoint_dir)
    checkpoint = None
    if latest_checkpoint is not None:
        checkpoint = torch.load(
            latest_checkpoint,
            map_location="cpu",
            weights_only=False,
        )
        saved_config = checkpoint.get("config")
        if saved_config and not force_retrain:
            config = BLTConfig(**saved_config)

    train_dataset = BLTDataset(
        train_input_lines,
        train_output_lines,
        config,
    )
    val_dataset = BLTDataset(
        val_input_lines,
        val_output_lines,
        config,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
    )

    device = _device()
    print(f"BLT training device: {device}")

    model = BLTSeq2Seq(config).to(device)
    criterion = nn.CrossEntropyLoss(ignore_index=PADDING_ID)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=BLT_LEARNING_RATE,
        weight_decay=0.01,
    )

    history = [] if force_retrain or checkpoint is None else checkpoint.get("history", [])
    checkpoint_path = latest_checkpoint
    start_epoch = 0
    if checkpoint is not None and not force_retrain:
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = int(checkpoint["epoch"])

    if start_epoch >= epochs and not force_retrain:
        if wandb_run is not None:
            for record in history:
                wandb_run.log(record, step=record["epoch"])
            wandb_run.summary["training_skipped"] = True
        print(
            f"Found completed BLT checkpoint at epoch {start_epoch}; "
            "skipping training."
        )
        return {
            "model": model,
            "device": device,
            "train_dataset": train_dataset,
            "val_dataset": val_dataset,
            "history": history,
            "checkpoint_path": checkpoint_path,
            "model_name": "blt",
            "trained": False,
        }

    for epoch in range(start_epoch, epochs):
        train_loss = _run_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            training=True,
        )
        val_loss = _run_epoch(
            model,
            val_loader,
            criterion,
            optimizer=None,
            device=device,
            training=False,
        )

        record = {
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_loss": val_loss,
        }
        history.append(record)

        if wandb_run is not None:
            wandb_run.log(
                {
                    **record,
                    "patch_size": config.patch_size,
                    "max_patches": config.max_patches,
                    "model_type": "simplified_blt_fixed",
                },
                step=epoch + 1,
            )

        checkpoint_path = checkpoint_dir / f"transformer_epoch_{epoch + 1}.pt"
        torch.save(
            {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "history": history,
                "model_type": "simplified_blt_fixed",
                "patching_strategy": "fixed",
                "config": vars(config),
                "byte_vocab_size": VOCAB_SIZE,
                "begin_id": BEGIN_ID,
                "end_id": END_ID,
                "padding_id": PADDING_ID,
            },
            checkpoint_path,
        )

        print(
            f"BLT epoch {epoch + 1}/{epochs}, "
            f"train loss: {train_loss:.4f}, "
            f"val loss: {val_loss:.4f}"
        )

    return {
        "model": model,
        "device": device,
        "train_dataset": train_dataset,
        "val_dataset": val_dataset,
        "history": history,
        "checkpoint_path": checkpoint_path,
        "model_name": "blt",
        "trained": epochs > 0,
    }


def decode_byte_ids(byte_ids):
    """Convert generated raw byte IDs back into plaintext text."""
    output = []
    for byte_id in byte_ids:
        byte_id = int(byte_id)
        if byte_id == END_ID:
            break
        if byte_id in (BEGIN_ID, PADDING_ID):
            continue
        if 0 <= byte_id < BYTE_VOCAB_SIZE:
            output.append(byte_id)
    return bytes(output).decode("utf-8", errors="replace")


@torch.no_grad()
def generate_blt_predictions(model, input_lines, device, max_new_tokens=None):
    """Generate plaintext predictions for ciphertext lines."""
    model.eval()
    max_new_tokens = max_new_tokens or model.config.max_target_bytes
    predictions = []

    for line in tqdm(input_lines, desc="BLT testing", unit="sample"):
        source = pad_or_truncate(
            bits_to_bytes(line),
            model.config.max_source_bytes,
        ).unsqueeze(0).to(device)
        generated = model.generate(
            source,
            max_new_tokens=max_new_tokens,
        )
        predictions.append(decode_byte_ids(generated[0].tolist()))

    return predictions
