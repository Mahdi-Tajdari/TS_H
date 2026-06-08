"""
main.py — نقطه ورود اصلی پروژه EEG-Harmonic

اجرا:
    # تست سریع با داده مصنوعی
    python main.py

    # مقایسه همه مدل‌ها
    python main.py --only all

    # فقط Harmonic با BCI2a
    python main.py --dataset bci2a --data_path ./data --subject 1 --only harmonic

    # Cross-validation کامل
    python main.py --crossval --epochs 200
"""

import argparse
import numpy as np
import torch

from config import EPOCHS, HIDDEN, DROPOUT, SEED, SEQ_LEN_DS, N_CHANNELS, N_CLASSES
from dataset import generate_synthetic_data, load_bci2a
from models import build_model, MODEL_REGISTRY
from trainer import train_model, run_crossval, eval_epoch
from torch.utils.data import DataLoader
from dataset import EEGDataset
from config import BATCH


def parse_args():
    p = argparse.ArgumentParser(description="EEG Harmonic SSM Classifier")
    p.add_argument("--dataset",   choices=["synthetic", "bci2a"], default="synthetic")
    p.add_argument("--data_path", default="./data",     help="مسیر فایل‌های BCI2a")
    p.add_argument("--subject",   type=int, default=1,  help="Subject ID برای BCI2a (1-9)")
    p.add_argument("--only",      choices=list(MODEL_REGISTRY) + ["all"], default="all")
    p.add_argument("--epochs",    type=int, default=EPOCHS)
    p.add_argument("--hidden",    type=int, default=HIDDEN)
    p.add_argument("--dropout",   type=float, default=DROPOUT)
    p.add_argument("--crossval",  action="store_true", default=False)
    p.add_argument("--no_preprocess", action="store_true", default=False,
                   help="غیرفعال کردن bandpass + downsample")
    return p.parse_args()


def print_banner(args, tr_data, ev_data):
    print("\n" + "=" * 60)
    print("  EEG Harmonic SSM")
    print("=" * 60)
    print(f"  dataset:  {args.dataset}"
          + (f" (subject {args.subject})" if args.dataset == "bci2a" else ""))
    print(f"  train:    {tr_data.shape}")
    print(f"  eval:     {ev_data.shape}")
    print(f"  hidden:   {args.hidden}  dropout: {args.dropout}")
    print(f"  epochs:   {args.epochs}  crossval: {args.crossval}")
    print("=" * 60 + "\n")


def print_model_params(models_to_run, args):
    print(f"  {'Model':16s}  {'Params':>12}")
    print(f"  {'-'*16}  {'-'*12}")
    for name in models_to_run:
        m = build_model(name, d=args.hidden, dropout=args.dropout)
        n = sum(p.numel() for p in m.parameters())
        print(f"  {name:16s}  {n:>12,}")
    print()


def main():
    args = parse_args()

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}", flush=True)
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

    # --- بارگذاری داده ---
    apply_pp = not args.no_preprocess
    if args.dataset == "bci2a":
        print(f"بارگذاری BCI2a subject {args.subject}...", flush=True)
        tr_data, tr_labels, ev_data, ev_labels = load_bci2a(
            args.data_path, args.subject, apply_preprocess=apply_pp)
    else:
        print("تولید داده مصنوعی...", flush=True)
        data, labels = generate_synthetic_data(apply_preprocess=apply_pp)
        n_tr = int(len(labels) * 0.8)
        tr_data,   tr_labels   = data[:n_tr],  labels[:n_tr]
        ev_data,   ev_labels   = data[n_tr:],  labels[n_tr:]

    print_banner(args, tr_data, ev_data)

    # تعیین مدل‌هایی که باید اجرا شوند
    models_to_run = list(MODEL_REGISTRY) if args.only == "all" else [args.only]
    print_model_params(models_to_run, args)

    results = {}

    if args.crossval:
        # --- Cross-Validation ---
        all_data   = np.concatenate([tr_data, ev_data], axis=0)
        all_labels = np.concatenate([tr_labels, ev_labels], axis=0)

        for name in models_to_run:
            print(f"\n{'='*60}", flush=True)
            print(f"  {name.upper()} — Cross-Validation", flush=True)
            print(f"{'='*60}", flush=True)

            def make_model(n=name, a=args):
                return build_model(n, d=a.hidden, dropout=a.dropout)

            cv_result = run_crossval(make_model, all_data, all_labels, device, name)
            results[name] = cv_result

    else:
        # --- Simple Train / Eval ---
        for name in models_to_run:
            print(f"\n{'='*60}", flush=True)
            print(f"  {name.upper()}", flush=True)
            print(f"{'='*60}", flush=True)

            model = build_model(name, d=args.hidden, dropout=args.dropout).to(device)

            result = train_model(
                model,
                tr_data, tr_labels,
                ev_data, ev_labels,
                device, name,
                epochs=args.epochs,
            )

            # نمایش confusion matrix
            cm = result["final_eval"]["confusion_matrix"]
            classes = ["Left", "Right", "Feet", "Tongue"]
            print(f"\n  Confusion Matrix ({name}):")
            print(f"  {'':8s}  " + "  ".join(f"{c:6s}" for c in classes))
            for i, row in enumerate(cm):
                print(f"  {classes[i]:8s}  " + "  ".join(f"{v:6d}" for v in row))

            results[name] = result

    # --- جدول نهایی ---
    print(f"\n{'='*60}", flush=True)
    print(f"  {'Model':16s}  {'Acc':>8}  {'F1':>8}", flush=True)
    print(f"  {'-'*16}  {'-'*8}  {'-'*8}", flush=True)

    for name, r in results.items():
        if args.crossval:
            print(f"  {name:16s}  {r['mean_acc']:.4f}±{r['std_acc']:.3f}  "
                  f"{r['mean_f1']:.4f}±{r['std_f1']:.3f}", flush=True)
        else:
            print(f"  {name:16s}  {r['best_acc']:.4f}    {r['best_f1']:.4f}", flush=True)

    print(f"{'='*60}", flush=True)


if __name__ == "__main__":
    main()