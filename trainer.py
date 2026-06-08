"""
trainer.py — حلقه آموزش، ارزیابی، و cross-validation
"""

import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

from dataset import EEGDataset
from config import (
    BATCH, EPOCHS, LR, WD, GRAD_CLIP, SEED, N_FOLDS, PATIENCE,
)


# ---------------------------------------------------------------------------
# Train / Eval epoch (بدون تغییر)
# ---------------------------------------------------------------------------

def train_epoch(model: nn.Module, loader: DataLoader,
                optimizer: torch.optim.Optimizer, device: torch.device) -> tuple:
    model.train()
    total_loss = 0.0
    total_correct = 0
    n = 0

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = F.cross_entropy(logits, y)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optimizer.step()

        total_loss += loss.item() * len(y)
        total_correct += (logits.argmax(1) == y).sum().item()
        n += len(y)

    return total_loss / n, total_correct / n


@torch.no_grad()
def eval_epoch(model: nn.Module, loader: DataLoader,
               device: torch.device) -> dict:
    model.eval()
    all_pred, all_true = [], []
    total_loss = 0.0
    n = 0

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = F.cross_entropy(logits, y)

        total_loss += loss.item() * len(y)
        all_pred.extend(logits.argmax(1).cpu().numpy())
        all_true.extend(y.cpu().numpy())
        n += len(y)

    all_pred = np.array(all_pred)
    all_true = np.array(all_true)

    return {
        "loss": total_loss / n,
        "acc": accuracy_score(all_true, all_pred),
        "f1": f1_score(all_true, all_pred, average="macro", zero_division=0),
        "confusion_matrix": confusion_matrix(all_true, all_pred),
        "predictions": all_pred,
        "targets": all_true,
    }


# ---------------------------------------------------------------------------
# Full training loop — بدون Early Stopping
# ---------------------------------------------------------------------------

def train_model(model: nn.Module,
                train_data: np.ndarray, train_labels: np.ndarray,
                val_data:   np.ndarray, val_labels:   np.ndarray,
                device: torch.device,
                model_name: str = "model",
                epochs: int = EPOCHS,
                verbose: bool = True) -> dict:
    """
    آموزش کامل بدون Early Stopping (تمام epochs اجرا می‌شود)
    """
    train_ds = EEGDataset(train_data, train_labels, augment=True)
    val_ds   = EEGDataset(val_data,   val_labels,   augment=False)

    train_dl = DataLoader(train_ds, batch_size=BATCH, shuffle=True,  num_workers=0, pin_memory=True)
    val_dl   = DataLoader(val_ds,   batch_size=BATCH, shuffle=False, num_workers=0, pin_memory=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD, betas=(0.9, 0.999))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=LR / 20)

    history = {"tr_loss": [], "tr_acc": [], "va_loss": [], "va_acc": [], "va_f1": []}
    t0 = time.perf_counter()

    best_acc = 0.0
    best_state = None

    for ep in range(1, epochs + 1):
        tr_loss, tr_acc = train_epoch(model, train_dl, optimizer, device)
        va_metrics = eval_epoch(model, val_dl, device)
        scheduler.step()

        history["tr_loss"].append(tr_loss)
        history["tr_acc"].append(tr_acc)
        history["va_loss"].append(va_metrics["loss"])
        history["va_acc"].append(va_metrics["acc"])
        history["va_f1"].append(va_metrics["f1"])

        # ذخیره بهترین مدل
        if va_metrics["acc"] > best_acc:
            best_acc = va_metrics["acc"]
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

        if verbose and (ep % 25 == 0 or ep == 1):
            elapsed = time.perf_counter() - t0
            print(f"  [{model_name}] ep={ep:3d}  "
                  f"tr={tr_acc:.3f}  va={va_metrics['acc']:.3f}  "
                  f"f1={va_metrics['f1']:.3f}  "
                  f"({elapsed:.0f}s)", flush=True)

    # بازگرداندن بهترین weights
    if best_state is not None:
        model.load_state_dict(best_state)

    # ارزیابی نهایی
    final_eval = eval_epoch(model, val_dl, device)

    return {
        "best_acc":   best_acc,
        "best_f1":    max(history["va_f1"]),
        "history":    history,
        "final_eval": final_eval,
        "epochs_run": epochs,   # حالا همیشه تمام epochs اجرا می‌شود
    }


# ---------------------------------------------------------------------------
# Cross-Validation (بدون تغییر عمده)
# ---------------------------------------------------------------------------

def run_crossval(model_fn,
                 data:   np.ndarray,
                 labels: np.ndarray,
                 device: torch.device,
                 model_name: str = "model",
                 n_folds: int = N_FOLDS) -> dict:
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=SEED)
    fold_results = []

    for fold, (tr_idx, va_idx) in enumerate(skf.split(data, labels), 1):
        print(f"\n  ── Fold {fold}/{n_folds} ──", flush=True)
        model = model_fn().to(device)
        result = train_model(
            model,
            data[tr_idx], labels[tr_idx],
            data[va_idx], labels[va_idx],
            device, f"{model_name}-F{fold}",
        )
        fold_results.append(result)
        print(f"  Fold {fold}  acc={result['best_acc']:.4f}  f1={result['best_f1']:.4f}  "
              f"epochs={result['epochs_run']}", flush=True)

    accs = [r["best_acc"] for r in fold_results]
    f1s = [r["best_f1"] for r in fold_results]

    print(f"\n  {model_name}  {n_folds}-fold  "
          f"acc={np.mean(accs):.4f}±{np.std(accs):.4f}  "
          f"f1={np.mean(f1s):.4f}±{np.std(f1s):.4f}", flush=True)

    return {
        "mean_acc": np.mean(accs),
        "std_acc": np.std(accs),
        "mean_f1": np.mean(f1s),
        "std_f1": np.std(f1s),
        "fold_results": fold_results,
    }