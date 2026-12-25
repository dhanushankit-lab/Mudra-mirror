from pathlib import Path
import argparse
import csv
import json
import random
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from collect_data import CLASSES, DEFAULT_CSV_PATH


CHECKPOINT_DIR = Path("checkpoints")
BEST_MODEL_PATH = CHECKPOINT_DIR / "best_model.pt"
SPLIT_PATH = Path("data") / "session_split.json"
CURVES_PATH = CHECKPOINT_DIR / "training_curves.png"
SEED = 42


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def preprocess_landmarks(coords: np.ndarray, handedness: str) -> np.ndarray:
    pts = np.asarray(coords, dtype=np.float32).reshape(21, 3).copy()
    pts -= pts[0]
    if handedness == "Left":
        pts[:, 0] = -pts[:, 0]
    scale = float(np.linalg.norm(pts[9]))
    if scale < 1e-6:
        scale = float(np.max(np.linalg.norm(pts, axis=1)))
    if scale > 1e-6:
        pts /= scale
    return pts.reshape(-1).astype(np.float32)


def load_dataset(csv_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {csv_path}. Run collect_data.py first."
        )

    label_to_idx = {name: idx for idx, name in enumerate(CLASSES)}
    features: list[np.ndarray] = []
    labels: list[int] = []
    sessions: list[str] = []
    persons: list[str] = []

    coord_cols = []
    for i in range(21):
        coord_cols.extend([f"x{i}", f"y{i}", f"z{i}"])

    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            label = row.get("label", "").strip()
            if label not in label_to_idx:
                continue
            session_id = row.get("session_id", "").strip()
            person_id = row.get("person_id", "").strip()
            handedness = row.get("handedness", "Right").strip()
            coords = np.array([float(row[col]) for col in coord_cols], dtype=np.float32)
            features.append(preprocess_landmarks(coords, handedness))
            labels.append(label_to_idx[label])
            sessions.append(session_id)
            persons.append(person_id)

    if len(features) == 0:
        raise ValueError(f"No valid samples found in {csv_path}.")

    return (
        np.stack(features, axis=0),
        np.array(labels, dtype=np.int64),
        np.array(sessions),
        np.array(persons),
    )


def split_by_session(
    sessions: np.ndarray, seed: int = SEED
) -> tuple[list[str], list[str], list[str]]:
    unique_sessions = sorted(set(str(s) for s in sessions))
    n = len(unique_sessions)
    if n < 3:
        raise ValueError(
            f"Found only {n} session(s) ({unique_sessions}). "
            "Record at least 3 distinct sessions so train, validation, and test "
            "can be split strictly by recording session."
        )

    rng = random.Random(seed)
    shuffled = unique_sessions[:]
    rng.shuffle(shuffled)

    if n == 3:
        train_sessions, val_sessions, test_sessions = shuffled[:1], shuffled[1:2], shuffled[2:3]
    elif n == 4:
        train_sessions, val_sessions, test_sessions = shuffled[:2], shuffled[2:3], shuffled[3:4]
    else:
        n_test = max(1, int(round(n * 0.15)))
        n_val = max(1, int(round(n * 0.15)))
        if n - n_test - n_val < 1:
            n_test = 1
            n_val = 1
        train_sessions = shuffled[: n - n_val - n_test]
        val_sessions = shuffled[n - n_val - n_test : n - n_test]
        test_sessions = shuffled[n - n_test :]

    return sorted(train_sessions), sorted(val_sessions), sorted(test_sessions)


class MudraMLP(nn.Module):
    def __init__(self, input_dim: int = 63, num_classes: int = 6) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.25),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, float]:
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    correct = 0
    total = 0

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            if is_train:
                optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            if is_train:
                loss.backward()
                optimizer.step()
            bs = y.size(0)
            total_loss += loss.item() * bs
            correct += (logits.argmax(dim=1) == y).sum().item()
            total += bs

    return total_loss / total, correct / total


def save_training_curves(history: dict[str, list[float]], out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    ax1.plot(epochs, history["train_loss"], label="Train Loss")
    ax1.plot(epochs, history["val_loss"], label="Val Loss")
    ax1.set_title("Loss per Epoch")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.plot(epochs, [a * 100 for a in history["train_acc"]], label="Train Acc")
    ax2.plot(epochs, [a * 100 for a in history["val_acc"]], label="Val Acc")
    ax2.set_title("Accuracy per Epoch")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def print_session_summary(sessions: np.ndarray, labels: np.ndarray) -> None:
    print("Samples per session:")
    for sid in sorted(set(str(s) for s in sessions)):
        mask = sessions == sid
        per_class = [f"{CLASSES[i]}={int((labels[mask] == i).sum())}" for i in range(len(CLASSES))]
        print(f"  {sid}: total={int(mask.sum())} | " + ", ".join(per_class))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV_PATH)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    X, y, sessions, persons = load_dataset(args.csv)
    print(f"Loaded {len(y)} samples across {len(set(persons))} person(s).")
    print_session_summary(sessions, y)

    train_sessions, val_sessions, test_sessions = split_by_session(sessions, SEED)
    train_mask = np.isin(sessions, train_sessions)
    val_mask = np.isin(sessions, val_sessions)
    test_mask = np.isin(sessions, test_sessions)

    print("\nSession split (zero frame overlap):")
    print(f"  Train sessions {train_sessions}: {int(train_mask.sum())} samples")
    print(f"  Val sessions   {val_sessions}: {int(val_mask.sum())} samples")
    print(f"  Test sessions  {test_sessions}: {int(test_mask.sum())} samples")

    train_ds = TensorDataset(torch.from_numpy(X[train_mask]), torch.from_numpy(y[train_mask]))
    val_ds = TensorDataset(torch.from_numpy(X[val_mask]), torch.from_numpy(y[val_mask]))
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    model = MudraMLP(input_dim=63, num_classes=len(CLASSES)).to(device)
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {param_count:,}\n")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    SPLIT_PATH.parent.mkdir(parents=True, exist_ok=True)

    split_info = {
        "train_sessions": train_sessions,
        "val_sessions": val_sessions,
        "test_sessions": test_sessions,
        "csv_path": str(args.csv),
        "seed": SEED,
    }
    SPLIT_PATH.write_text(json.dumps(split_info, indent=2), encoding="utf-8")

    best_val_acc = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    history: dict[str, list[float]] = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
    }

    t_start = time.time()
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device, optimizer=None)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        improved = (val_acc > best_val_acc) or (
            abs(val_acc - best_val_acc) < 1e-9 and val_loss < best_val_loss
        )
        note = ""
        if improved:
            best_val_acc = val_acc
            best_val_loss = val_loss
            best_epoch = epoch
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "classes": CLASSES,
                    "input_dim": 63,
                    "best_val_acc": best_val_acc,
                    "best_epoch": best_epoch,
                    "train_sessions": train_sessions,
                    "val_sessions": val_sessions,
                    "test_sessions": test_sessions,
                    "history": history,
                },
                BEST_MODEL_PATH,
            )
            note = " *saved best*"

        if epoch == 1 or epoch % 5 == 0 or improved or epoch == args.epochs:
            print(
                f"Epoch {epoch:3d}/{args.epochs} | "
                f"train_loss={train_loss:.4f} train_acc={train_acc * 100:5.2f}% | "
                f"val_loss={val_loss:.4f} val_acc={val_acc * 100:5.2f}%{note}"
            )

    save_training_curves(history, CURVES_PATH)
    elapsed = time.time() - t_start
    print(f"\nTraining completed in {elapsed:.1f}s.")
    print(f"Best validation accuracy: {best_val_acc * 100:.2f}% (epoch {best_epoch})")
    print(f"Saved model: {BEST_MODEL_PATH}")
    print(f"Saved split: {SPLIT_PATH}")
    print(f"Saved curves: {CURVES_PATH}")


if __name__ == "__main__":
    main()
