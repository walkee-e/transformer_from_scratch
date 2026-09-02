"""Run the assignment's train/validation/test experiments.

Usage examples::

    # Run all five variants (the default).
    python src/main.py --wandb --push-to-hub

    # Run only one variant. These selectors are mutually exclusive.
    python src/main.py --use-rope --wandb --push-to-hub

W&B and Hugging Face credentials are read from environment variables; no
secret is stored in this repository. See ``--help`` for all options.
"""

import argparse
import json
import os
from pathlib import Path

from models.inference.test import calculate_metrics, test
from models.blt.blt import BLTConfig
from models.blt.train import generate_blt_predictions, train_blt
from models.train.train import (
    CHECKPOINT_DIR,
    EPOCHS,
    MODEL_VARIANTS,
    train,
)


# Dataset paths and split sizes are deliberately hard-coded for this assignment.
PROJECT_DIR = Path(__file__).resolve().parents[1]
INPUT_FILE = PROJECT_DIR / "Dataset_A1" / "brown_cipher.txt"
OUTPUT_FILE = PROJECT_DIR / "Dataset_A1" / "brown_plain.txt"
TRAIN_RATIO = 0.80
VALIDATION_RATIO = 0.10
TEST_RATIO = 0.10

BLT_VARIANT_FLAGS = {
    "use_gqa": False,
    "use_rmsnorm": False,
    "use_rope": False,
    "use_blt": True,
}
ALL_MODEL_NAMES = [*MODEL_VARIANTS, "blt"]


def load_parallel_contents(input_file=INPUT_FILE, output_file=OUTPUT_FILE):
    input_lines = input_file.read_text(encoding="utf-8").splitlines()
    output_lines = output_file.read_text(encoding="utf-8").splitlines()
    return input_lines, output_lines


def split_dataset(input_lines, output_lines):
    if len(input_lines) != len(output_lines):
        raise ValueError("Input and output data must be line-aligned")

    total = len(input_lines)
    train_end = int(total * TRAIN_RATIO)
    validation_end = train_end + int(total * VALIDATION_RATIO)
    test_end = validation_end + int(total * TEST_RATIO)
    if test_end != total:
        test_end = total

    return (
        (input_lines[:train_end], output_lines[:train_end]),
        (
            input_lines[train_end:validation_end],
            output_lines[train_end:validation_end],
        ),
        (
            input_lines[validation_end:test_end],
            output_lines[validation_end:test_end],
        ),
    )


def _build_parser():
    parser = argparse.ArgumentParser(
        description="Train and evaluate the cipher translation transformer."
    )
    variant_group = parser.add_mutually_exclusive_group()
    variant_group.add_argument(
        "--all-models",
        action="store_true",
        help="Run all five models, including BLT (default when no selector is given).",
    )
    variant_group.add_argument(
        "--all-models-with-blt",
        action="store_true",
        help="Alias for --all-models; run all five models including BLT.",
    )
    variant_group.add_argument(
        "--simple",
        action="store_true",
        help="Run the baseline transformer without a specialization.",
    )
    variant_group.add_argument(
        "--use-gqa",
        action="store_true",
        help="Run the transformer with grouped-query attention.",
    )
    variant_group.add_argument(
        "--use-rope",
        action="store_true",
        help="Run the transformer with rotary positional embeddings.",
    )
    variant_group.add_argument(
        "--use-rmsnorm",
        action="store_true",
        help="Run the transformer with RMSNorm.",
    )
    variant_group.add_argument(
        "--use-blt",
        action="store_true",
        help="Run the token-free fixed-patch BLT model.",
    )
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--checkpoint-dir", type=Path, default=CHECKPOINT_DIR)
    parser.add_argument(
        "--force-retrain",
        action="store_true",
        help=(
            "Ignore existing checkpoints and retrain every selected model "
            "from epoch 1. Existing checkpoint files are overwritten."
        ),
    )
    parser.add_argument(
        "--wandb",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Enable/disable W&B. With no value, enabled when WANDB_PROJECT "
            "is set. Set WANDB_API_KEY before running."
        ),
    )
    parser.add_argument(
        "--wandb-project",
        default=os.environ.get("WANDB_PROJECT", "anlp-assignment1"),
    )
    parser.add_argument("--wandb-entity", default=os.environ.get("WANDB_ENTITY"))
    parser.add_argument(
        "--wandb-group",
        default=os.environ.get("WANDB_GROUP", "transformer-variants"),
    )
    parser.add_argument(
        "--push-to-hub",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Upload every variant checkpoint directory to Hugging Face. "
            "Set HF_TOKEN and HF_REPO_PREFIX before running."
        ),
    )
    parser.add_argument(
        "--hf-repo-prefix",
        default=os.environ.get("HF_REPO_PREFIX"),
        help="Hub repo prefix, e.g. username/anlp-assignment1; suffixes are added per model.",
    )
    parser.add_argument(
        "--hf-repo-id",
        default=os.environ.get("HF_REPO_ID"),
        help="Exact Hub repo ID when running one model variant.",
    )
    return parser


def _selected_models(args):
    if args.all_models_with_blt or args.all_models or not any(
        (
            args.simple,
            args.use_gqa,
            args.use_rope,
            args.use_rmsnorm,
            args.use_blt,
        )
    ):
        return list(ALL_MODEL_NAMES)

    if args.simple:
        return ["simple"]
    if args.use_gqa:
        return ["gqa"]
    if args.use_rope:
        return ["rope"]
    if args.use_rmsnorm:
        return ["rmsnorm"]
    return ["blt"]


def _variant_flags(model_name):
    if model_name == "blt":
        return dict(BLT_VARIANT_FLAGS)
    return MODEL_VARIANTS[model_name]


def _wandb_enabled(args):
    return args.wandb if args.wandb is not None else bool(os.environ.get("WANDB_PROJECT"))


def _hub_enabled(args):
    return args.push_to_hub if args.push_to_hub is not None else bool(
        os.environ.get("HF_TOKEN") and (args.hf_repo_prefix or args.hf_repo_id)
    )


def _start_wandb(args, model_name, flags):
    try:
        import wandb
    except ImportError as exc:
        raise RuntimeError(
            "W&B logging was requested, but wandb is not installed. "
            "Install it with: python3 -m pip install wandb"
        ) from exc

    api_key = os.environ.get("WANDB_API_KEY")
    if api_key:
        wandb.login(key=api_key, relogin=False)
    run = wandb.init(
        project=args.wandb_project,
        entity=args.wandb_entity,
        group=args.wandb_group,
        name=f"{args.wandb_project}-{model_name}",
        job_type="train-val-test",
        config={
            "model_name": model_name,
            "use_gqa": flags["use_gqa"],
            "use_rmsnorm": flags["use_rmsnorm"],
            "use_rope": flags["use_rope"],
            "use_blt": flags.get("use_blt", False),
            "epochs": args.epochs,
            "force_retrain": args.force_retrain,
        },
    )
    return wandb, run


def _hub_repo_id(args, model_name, model_count):
    if args.hf_repo_id:
        if model_count != 1:
            raise ValueError(
                "--hf-repo-id is only unambiguous for one model. Use "
                "--hf-repo-prefix when uploading all five models."
            )
        return args.hf_repo_id.strip().strip("<>")
    if not args.hf_repo_prefix:
        raise ValueError(
            "Hugging Face upload requires --hf-repo-prefix or --hf-repo-id."
        )
    # It is common to copy the documentation placeholder as
    # ``<username>/repo``.  Remove only those outer marker characters before
    # passing the ID to Hugging Face; they are not part of a valid repo name.
    repo_prefix = args.hf_repo_prefix.strip().strip("<>")
    return f"{repo_prefix.rstrip('-')}-{model_name}"


def _upload_to_hub(args, model_name, model_count, checkpoint_dir):
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise RuntimeError(
            "Hugging Face upload was requested, but huggingface_hub is not "
            "installed. Install it with: python3 -m pip install huggingface_hub"
        ) from exc

    repo_id = _hub_repo_id(args, model_name, model_count)
    api = HfApi(token=os.environ.get("HF_TOKEN"))
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
    variant_checkpoint_dir = Path(checkpoint_dir) / model_name
    if not variant_checkpoint_dir.exists():
        raise FileNotFoundError(
            f"No checkpoint directory exists for {model_name}: "
            f"{variant_checkpoint_dir}"
        )

    api.upload_folder(
        folder_path=str(variant_checkpoint_dir),
        repo_id=repo_id,
        repo_type="model",
        commit_message=f"Upload {model_name} transformer checkpoints",
    )
    return f"https://huggingface.co/{repo_id}"


def _log_test_metrics(wandb_run, metrics):
    if wandb_run is None:
        return
    values = {
        "test/bit_level_accuracy": metrics["bit_level_accuracy"],
        "test/sequence_accuracy": metrics["sequence_accuracy"],
        "test/levenshtein_distance": metrics["levenshtein_distance"],
        "test/bleu": metrics["bleu"],
    }
    values.update(
        {
            f"test/{name}": score
            for name, score in metrics["rouge"].items()
        }
    )
    wandb_run.log(values)


def _log_checkpoint_artifact(wandb_module, wandb_run, model_name, checkpoint_path):
    """Attach the final/resumed checkpoint to the corresponding W&B run."""
    if wandb_run is None or checkpoint_path is None:
        return

    checkpoint_path = Path(checkpoint_path)
    artifact = wandb_module.Artifact(
        name=f"{model_name}-checkpoint",
        type="model",
        metadata={"model_name": model_name, "epoch": checkpoint_path.stem.rsplit("_", 1)[-1]},
    )
    artifact.add_file(str(checkpoint_path), name=checkpoint_path.name)
    wandb_run.log_artifact(artifact)


def _print_metrics(model_name, metrics):
    print(f"\n{model_name} test metrics")
    print(f"Bit-Level Accuracy: {metrics['bit_level_accuracy'] * 100:.2f}%")
    print(f"Sequence Accuracy: {metrics['sequence_accuracy'] * 100:.2f}%")
    print(f"Levenshtein Distance: {metrics['levenshtein_distance']:.4f}")
    print(f"BLEU: {metrics['bleu']:.4f}")
    print("ROUGE:")
    for name, score in metrics["rouge"].items():
        print(f"  {name}: {score:.4f}")


def main(argv=None):
    args = _build_parser().parse_args(argv)
    if args.epochs < 0:
        raise ValueError("--epochs must be non-negative")

    model_names = _selected_models(args)
    input_lines, output_lines = load_parallel_contents()
    (
        (train_input, train_output),
        (val_input, val_output),
        (test_input, test_output),
    ) = split_dataset(input_lines, output_lines)
    print(
        f"Dataset split: train={len(train_input)}, "
        f"val={len(val_input)}, test={len(test_input)}"
    )

    use_wandb = _wandb_enabled(args)
    use_hub = _hub_enabled(args)
    if use_hub and not os.environ.get("HF_TOKEN"):
        raise RuntimeError(
            "Hugging Face upload was requested, but HF_TOKEN is not set."
        )

    results = {}
    for model_name in model_names:
        flags = _variant_flags(model_name)
        wandb_module = None
        wandb_run = None
        hub_url = None
        try:
            if use_wandb:
                wandb_module, wandb_run = _start_wandb(args, model_name, flags)

            if model_name == "blt":
                training = train_blt(
                    train_input,
                    train_output,
                    val_input,
                    val_output,
                    epochs=args.epochs,
                    config=BLTConfig(),
                    checkpoint_dir=args.checkpoint_dir / "blt",
                    wandb_run=wandb_run,
                    force_retrain=args.force_retrain,
                )
                predictions = generate_blt_predictions(
                    training["model"],
                    test_input,
                    training["device"],
                )
                evaluation = {
                    "predictions": predictions,
                    "metrics": calculate_metrics(
                        test_output,
                        predictions,
                    ),
                }
            else:
                training = train(
                    train_input,
                    train_output,
                    val_input,
                    val_output,
                    epochs=args.epochs,
                    checkpoint_dir=args.checkpoint_dir,
                    model_name=model_name,
                    wandb_run=wandb_run,
                    force_retrain=args.force_retrain,
                    **flags,
                )
                evaluation = test(
                    training["model"],
                    test_input,
                    test_output,
                    training["train_dataset"].input_bpe,
                    training["train_dataset"].output_bpe,
                    training["device"],
                )
            metrics = evaluation["metrics"]
            _log_test_metrics(wandb_run, metrics)
            _log_checkpoint_artifact(
                wandb_module,
                wandb_run,
                model_name,
                training["checkpoint_path"],
            )
            if use_hub:
                hub_url = _upload_to_hub(
                    args,
                    model_name,
                    len(model_names),
                    args.checkpoint_dir,
                )
            _print_metrics(model_name, metrics)
            print(f"Checkpoint: {training['checkpoint_path']}")
            if wandb_run is not None:
                print(f"W&B run: {wandb_run.url}")
            if hub_url is not None:
                print(f"Hugging Face model: {hub_url}")
            results[model_name] = {
                "metrics": metrics,
                "hub_url": hub_url,
                "checkpoint": str(training["checkpoint_path"]),
                "trained": training["trained"],
                "wandb_url": wandb_run.url if wandb_run is not None else None,
            }
        finally:
            if wandb_module is not None:
                wandb_module.finish()

    results_path = Path(args.checkpoint_dir).parent / "experiment_results.json"
    results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Experiment summary: {results_path}")

    return results


if __name__ == "__main__":
    main()
