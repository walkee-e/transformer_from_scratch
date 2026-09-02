
import argparse

from pathlib import Path

import torch
from tqdm import tqdm

from models.blt.blt import BLTConfig, BLTSeq2Seq
from models.blt.train import bits_to_bytes, decode_byte_ids, pad_or_truncate
from models.tokenizer.BPE import BPE
from models.transformer.transformer import Transformer


SPECIAL_TOKENS = {"<begin>", "<end>", "<padding>"}

PROJECT_DIR = Path(__file__).resolve().parents[3]
CHECKPOINT_DIR = PROJECT_DIR / "checkpoints"
CIPHER_INPUT_FILE = PROJECT_DIR / "Dataset_A1" / "brown_cipher.txt"
CIPHER_LINE_INDEX = 0
MAX_NEW_TOKENS = None


def decode_ids(token_ids, vocabulary):
    reverse_vocabulary = {
        index: token for token, index in vocabulary.items()
    }

    pieces = []
    for token_id in token_ids:
        token = reverse_vocabulary[int(token_id)]
        if token == "<end>":
            break
        if token not in SPECIAL_TOKENS:
            pieces.append(token)

    return "".join(pieces).replace("_", " ").strip()


def load_checkpoint(checkpoint_path, device):
    """Load a saved model and its matching BPE vocabularies."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    config = checkpoint["config"]

    # Fall back to the old shared-vocabulary key for older checkpoints.
    shared_vocab_size = config.get("vocab_size")
    vocab_size_enc = config.get("vocab_size_enc", shared_vocab_size)
    vocab_size_dec = config.get("vocab_size_dec", shared_vocab_size)
    if vocab_size_enc is None or vocab_size_dec is None:
        raise KeyError("Checkpoint config must contain encoder/decoder vocabulary sizes")

    model = Transformer(
        vocab_size_enc,
        vocab_size_dec,
        config["batch_size"],
        config["context_size"],
        config["dimension_model"],
        config["attention_heads"],
        config["encoder_blocks"],
        config["decoder_blocks"],
        config.get("use_gqa", False),
        config.get("use_rmsnorm", False),
        config.get("use_rope", False),
    ).to(device)

    missing_keys, unexpected_keys = model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=False,
    )
    allowed_missing_keys = {
        "enc_positional_encoding.pe",
        "dec_positional_encoding.pe",
    }
    unexpected_missing_keys = set(missing_keys) - allowed_missing_keys
    if unexpected_missing_keys or unexpected_keys:
        raise RuntimeError(
            "Checkpoint does not match the model. "
            f"Missing keys: {sorted(unexpected_missing_keys)}, "
            f"unexpected keys: {sorted(unexpected_keys)}"
        )
    model.eval()

    input_bpe = BPE(
        "",
        vocab_size_enc,
        config["context_size"],
        byte_mode=True,
        vocabulary=checkpoint["input_vocabulary"],
    )
    output_bpe = BPE(
        "",
        vocab_size_dec,
        config["context_size"],
        byte_mode=False,
        vocabulary=checkpoint["output_vocabulary"],
    )
    return model, input_bpe, output_bpe


def load_blt_checkpoint(checkpoint_path, device):
    """Load a BLT checkpoint using its saved BLT configuration."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    config = BLTConfig(**checkpoint["config"])
    model = BLTSeq2Seq(config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def latest_checkpoint(checkpoint_dir, model_name=None):
    checkpoint_dir = Path(checkpoint_dir)
    if model_name:
        checkpoint_dir = checkpoint_dir / model_name
    checkpoints = list(checkpoint_dir.glob("transformer_epoch_*.pt"))
    if not checkpoints:
        raise FileNotFoundError(
            f"No transformer checkpoints found in {checkpoint_dir}"
        )
    return max(
        checkpoints,
        key=lambda path: int(path.stem.rsplit("_", 1)[1]),
    )


def _pad_tokens(tokens, length, padding_id):
    if tokens.numel() >= length:
        return tokens[:length]
    padding = tokens.new_tensor([padding_id]).repeat(length - tokens.numel())
    return torch.cat((tokens, padding))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        choices=("simple", "gqa", "rope", "rmsnorm", "blt"),
        default="simple",
        help="Checkpoint variant to use.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Use an explicit checkpoint instead of the latest model checkpoint.",
    )
    parser.add_argument(
        "--line-index",
        type=int,
        default=CIPHER_LINE_INDEX,
        help="Ciphertext line to decode.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=MAX_NEW_TOKENS,
        help="Maximum generated tokens/bytes; defaults to the model context.",
    )
    args = parser.parse_args()

    checkpoint_path = args.checkpoint or latest_checkpoint(CHECKPOINT_DIR, args.model)
    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )
    cipher_lines = CIPHER_INPUT_FILE.read_text(
        encoding="utf-8"
    ).splitlines()
    if not 0 <= args.line_index < len(cipher_lines):
        raise IndexError(
            f"--line-index must be between 0 and {len(cipher_lines) - 1}"
        )

    if args.model == "blt":
        model = load_blt_checkpoint(checkpoint_path, device)
        source = pad_or_truncate(
            bits_to_bytes(cipher_lines[args.line_index]),
            model.config.max_source_bytes,
        ).unsqueeze(0).to(device)
        generated_ids = model.generate(
            source,
            max_new_tokens=args.max_new_tokens,
        )
        plaintext = decode_byte_ids(generated_ids[0].tolist())
    else:
        model, input_bpe, output_bpe = load_checkpoint(
            checkpoint_path,
            device,
        )
        source = input_bpe.tokenize(
            cipher_lines[args.line_index],
            True,
        )
        source = _pad_tokens(
            source,
            input_bpe.c,
            input_bpe.vocabulary["<padding>"],
        ).unsqueeze(0).to(device)

        generated_ids = model.generate(
            source,
            output_bpe.vocabulary["<begin>"],
            output_bpe.vocabulary["<end>"],
            max_new_tokens=args.max_new_tokens,
            progress=tqdm,
        )
        plaintext = decode_ids(
            generated_ids[0].tolist(),
            output_bpe.vocabulary,
        )

    print(f"Checkpoint: {checkpoint_path}")
    print(f"Device: {device}")
    print(f"Plaintext: {plaintext}")


if __name__ == "__main__":
    main()
