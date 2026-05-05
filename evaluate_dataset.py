from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from utils import convert_image_to_base64_and_test


@dataclass(frozen=True)
class EvalResult:
    y_true: List[str]
    y_pred: List[str]
    labels: List[str]
    accuracy: float
    precision_macro: float
    recall_macro: float
    f1_macro: float


def _normalize_label(s: str) -> str:
    return (s or "").strip().lower().replace("_", " ")


def _guess_label_from_result(result: Dict[str, Any]) -> str:
    """
    For this Groq/Llama-based app, we only have coarse labels reliably:
    disease_type ∈ {fungal,bacterial,viral,pest,nutrient deficiency,healthy,invalid_image,unknown}
    """
    return _normalize_label(str(result.get("disease_type", "unknown")))


def iter_images_by_folder(root: Path) -> List[Tuple[Path, str]]:
    """
    Expected dataset format:
      root/
        fungal/
          img1.jpg ...
        healthy/
          ...
    Folder name is treated as the ground-truth label.
    """
    items: List[Tuple[Path, str]] = []
    for label_dir in sorted([p for p in root.iterdir() if p.is_dir()]):
        label = _normalize_label(label_dir.name)
        for p in sorted(label_dir.rglob("*")):
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}:
                items.append((p, label))
    return items


def evaluate(root: Path, limit: int | None = None) -> EvalResult:
    pairs = iter_images_by_folder(root)
    if limit is not None:
        pairs = pairs[:limit]

    y_true: List[str] = []
    y_pred: List[str] = []

    for img_path, true_label in pairs:
        result = convert_image_to_base64_and_test(img_path.read_bytes())
        pred = _guess_label_from_result(result)
        y_true.append(true_label)
        y_pred.append(pred)

    labels = sorted(list(set(y_true) | set(y_pred)))
    acc = float(accuracy_score(y_true, y_pred))
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )

    return EvalResult(
        y_true=y_true,
        y_pred=y_pred,
        labels=labels,
        accuracy=acc,
        precision_macro=float(p),
        recall_macro=float(r),
        f1_macro=float(f1),
    )


def plot_confusion_matrix(cm, labels: List[str], out_path: Path):
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(1, 1, 1)
    im = ax.imshow(cm, interpolation="nearest")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix (disease_type)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Evaluate leaf disease app on a labeled folder dataset.")
    ap.add_argument("--data", required=True, help="Dataset root folder (subfolders are labels).")
    ap.add_argument("--limit", type=int, default=None, help="Optional max images to evaluate.")
    ap.add_argument("--out", default="reports", help="Output folder for metrics/plots.")
    args = ap.parse_args()

    root = Path(args.data).expanduser().resolve()
    out_dir = Path(args.out).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    res = evaluate(root, limit=args.limit)
    cm = confusion_matrix(res.y_true, res.y_pred, labels=res.labels)

    metrics = {
        "accuracy": res.accuracy,
        "precision_macro": res.precision_macro,
        "recall_macro": res.recall_macro,
        "f1_macro": res.f1_macro,
        "labels": res.labels,
        "n": len(res.y_true),
        "classification_report": classification_report(
            res.y_true, res.y_pred, labels=res.labels, zero_division=0
        ),
    }

    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    plot_confusion_matrix(cm, res.labels, out_dir / "confusion_matrix.png")

    print(json.dumps(metrics, indent=2))
    print(f"Wrote: {out_dir / 'metrics.json'}")
    print(f"Wrote: {out_dir / 'confusion_matrix.png'}")


if __name__ == "__main__":
    main()

