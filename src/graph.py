"""Create the loss plots and test-metric table from the recorded runs."""

import os
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_DIR / ".matplotlib"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


EPOCHS = list(range(1, 11))

# Values copied from the completed terminal runs in the assignment record.
RUNS = {
    "Simple": {
        "train_loss": [6.3222, 5.3547, 4.9747, 4.7880, 4.6577, 4.5411, 4.4305, 4.3224, 4.2144, 4.1078],
        "val_loss": [5.7728, 5.3054, 5.1460, 5.0635, 5.0039, 4.9785, 4.9582, 4.9239, 4.9222, 4.9018],
        "metrics": [0.45317, 0.0000, 537.5260, 0.02092, 0.11871, 0.01543, 0.10694],
    },
    "GQA": {
        "train_loss": [6.3113, 5.3513, 4.9758, 4.7961, 4.6719, 4.5724, 4.4773, 4.3842, 4.2909, 4.1986],
        "val_loss": [5.7656, 5.3036, 5.1367, 5.0637, 5.0136, 4.9876, 4.9554, 4.9505, 4.9321, 4.9169],
        "metrics": [0.44938, 0.0000, 691.2920, 0.02158, 0.11050, 0.01206, 0.09424],
    },
    "RoPE": {
        "train_loss": [6.2404, 5.2148, 4.8095, 4.5647, 4.3706, 4.2051, 4.0552, 3.9161, 3.7789, 3.6510],
        "val_loss": [5.6390, 5.1762, 4.9744, 4.8426, 4.7636, 4.6917, 4.6704, 4.6324, 4.6400, 4.6523],
        "metrics": [0.41560, 0.0000, 623.8140, 0.02657, 0.16303, 0.02252, 0.13157],
    },
    "RMSNorm": {
        "train_loss": [6.3435, 5.3724, 4.9845, 4.7985, 4.6700, 4.5591, 4.4540, 4.3474, 4.2415, 4.1298],
        "val_loss": [5.7982, 5.3042, 5.1406, 5.0650, 5.0138, 4.9747, 4.9425, 4.9328, 4.9073, 4.9069],
        "metrics": [0.42065, 0.0000, 707.7380, 0.02235, 0.10651, 0.01257, 0.09425],
    },
    "BLT": {
        "train_loss": [2.5926, 2.3931, 1.7152, 1.0749, 0.6738, 0.4011, 0.2211, 0.1234, 0.0735, 0.0450],
        "val_loss": [2.4468, 2.3196, 1.3268, 0.8643, 0.5462, 0.3174, 0.1833, 0.1169, 0.0807, 0.0650],
        "metrics": [0.35069, 0.0040, 439.9100, 0.25640, 0.52723, 0.47410, 0.52665],
    },
}

METRIC_HEADERS = [
    "Bit accuracy",
    "Sequence accuracy",
    "Levenshtein",
    "BLEU",
    "ROUGE-1",
    "ROUGE-2",
    "ROUGE-L",
]


def _output_dir() -> Path:
    output_dir = PROJECT_DIR / "output"
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def _save_loss_plot(loss_key: str, title: str, filename: str) -> None:
    output_dir = _output_dir()
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for model_name, run in RUNS.items():
        ax.plot(EPOCHS, run[loss_key], marker="o", linewidth=2, markersize=4, label=model_name)
    ax.set_title(title)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_xticks(EPOCHS)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / filename, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _save_metrics_table() -> None:
    output_dir = _output_dir()
    rows = []
    for model_name, run in RUNS.items():
        bit, sequence, levenshtein, bleu, rouge1, rouge2, rougel = run["metrics"]
        rows.append([
            model_name,
            f"{bit:.2%}",
            f"{sequence:.2%}",
            f"{levenshtein:.4f}",
            f"{bleu:.4f}",
            f"{rouge1:.4f}",
            f"{rouge2:.4f}",
            f"{rougel:.4f}",
        ])

    fig, ax = plt.subplots(figsize=(15, 4.5))
    ax.axis("off")
    ax.set_title("Test metrics for all five models", pad=18, fontsize=14, weight="bold")
    table = ax.table(
        cellText=rows,
        colLabels=["Model"] + METRIC_HEADERS,
        cellLoc="center",
        colLoc="center",
        loc="center",
        colWidths=[0.12, 0.14, 0.16, 0.14, 0.09, 0.10, 0.10, 0.10],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.8)
    for (row, column), cell in table.get_celld().items():
        if row == 0:
            cell.set_facecolor("#2f5597")
            cell.set_text_props(color="white", weight="bold")
        elif row % 2 == 0:
            cell.set_facecolor("#eaf0f8")
    fig.text(
        0.5,
        0.04,
        "Bit/sequence accuracy are percentages; BLEU and ROUGE are reported as scores.",
        ha="center",
        fontsize=9,
    )
    fig.savefig(output_dir / "metrics_table.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    _save_loss_plot("train_loss", "Training loss: all five models", "graph1_train_loss.png")
    _save_loss_plot("val_loss", "Validation loss: all five models", "graph2_val_loss.png")
    _save_metrics_table()
    print(f"Saved plots and metrics table to {_output_dir()}")


if __name__ == "__main__":
    main()
