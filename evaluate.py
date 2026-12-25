from pathlib import Path
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from collect_data import DEFAULT_CSV_PATH
from train import BEST_MODEL_PATH, MudraMLP, load_dataset


CONFUSION_MATRIX_PATH = Path("confusion_matrix.png")


def compute_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, classes: list[str]
) -> tuple[float, np.ndarray, str, str]:
    label_ids = list(range(len(classes)))
    try:
        from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

        acc = float(accuracy_score(y_true, y_pred))
        cm = confusion_matrix(y_true, y_pred, labels=label_ids)
        report = classification_report(
            y_true,
            y_pred,
            labels=label_ids,
            target_names=classes,
            zero_division=0,
        )
        return acc, cm, report, "scikit-learn"
    except ImportError:
        acc = float(np.mean(y_true == y_pred)) if len(y_true) > 0 else 0.0
        cm = np.zeros((len(classes), len(classes)), dtype=np.int64)
        np.add.at(cm, (y_true, y_pred), 1)
        lines = [f"{'class':<16s} {'precision':>9s} {'recall':>9s} {'f1-score':>9s} {'support':>9s}"]
        for i, name in enumerate(classes):
            tp = float(cm[i, i])
            fp = float(cm[:, i].sum() - tp)
            fn = float(cm[i, :].sum() - tp)
            support = int(cm[i, :].sum())
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
            lines.append(f"{name:<16s} {prec:9.2f} {rec:9.2f} {f1:9.2f} {support:9d}")
        return acc, cm, "\n".join(lines), "numpy fallback"


def save_confusion_matrix(
    cm: np.ndarray, classes: list[str], acc: float, out_path: Path
) -> None:
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0)

    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Fraction of true class")

    ticks = np.arange(len(classes))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(classes, rotation=35, ha="right")
    ax.set_yticklabels(classes)
    ax.set_xlabel("Predicted Mudra")
    ax.set_ylabel("True Mudra")
    ax.set_title(f"Mudra Mirror — Test Confusion Matrix (Accuracy: {acc * 100:.2f}%)")

    for i in range(len(classes)):
        for j in range(len(classes)):
            val = cm[i, j]
            color = "white" if cm_norm[i, j] > 0.5 else "black"
            ax.text(j, i, str(val), ha="center", va="center", color=color, fontsize=10)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV_PATH)
    parser.add_argument("--model", type=Path, default=BEST_MODEL_PATH)
    parser.add_argument("--output", type=Path, default=CONFUSION_MATRIX_PATH)
    args = parser.parse_args()

    if not args.model.exists():
        raise FileNotFoundError(f"Model not found at {args.model}. Run train.py first.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.model, map_location=device, weights_only=True)
    classes = list(checkpoint["classes"])
    test_sessions = list(checkpoint["test_sessions"])

    X, y, sessions, _ = load_dataset(args.csv)
    test_mask = np.isin(sessions, test_sessions)
    if not np.any(test_mask):
        raise ValueError(f"No samples found for test sessions: {test_sessions}")

    X_test = X[test_mask]
    y_test = y[test_mask]

    model = MudraMLP(input_dim=int(checkpoint["input_dim"]), num_classes=len(classes)).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    with torch.no_grad():
        tensor_x = torch.from_numpy(X_test).to(device)
        logits = model(tensor_x)
        y_pred = logits.argmax(dim=1).cpu().numpy()

    acc, cm, report, backend = compute_metrics(y_test, y_pred, classes)

    print(f"Checkpoint: {args.model} (best val epoch {checkpoint['best_epoch']}, "
          f"val acc {checkpoint['best_val_acc'] * 100:.2f}%)")
    print(f"Held-out test sessions: {test_sessions}")
    print(f"Test samples: {len(y_test)}")
    print(f"Metrics backend: {backend}")
    print(f"Overall Test Accuracy: {acc * 100:.2f}%\n")
    print(report)

    save_confusion_matrix(cm, classes, acc, args.output)
    print(f"\nSaved confusion matrix to: {args.output}")


if __name__ == "__main__":
    main()
