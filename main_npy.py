"""
main_npy.py — اجرای مدل روی داده BCI2a ذخیره‌شده به فرمت numpy

اجرا (بعد از اجرای run_bci2a_colab.py):
    python main_npy.py --subject 1
    python main_npy.py --subject all
    python main_npy.py --subject 1 --crossval
"""

import argparse
import numpy as np
import torch
import os

from config import EPOCHS, HIDDEN, DROPOUT, SEED, N_CLASSES
from models import build_model, MODEL_REGISTRY
from trainer import train_model, run_crossval
from dataset import preprocess

DATA_DIR = "./data/bci2a_npy"


def load_subject_npy(subject: int, apply_preprocess: bool = True):
    X = np.load(f"{DATA_DIR}/subject_{subject}_X.npy")
    y = np.load(f"{DATA_DIR}/subject_{subject}_y.npy")
    
    print(f"Raw shape: {X.shape}  dtype: {X.dtype}")
    
    if apply_preprocess:
        print("Applying preprocessing...")
        X = preprocess(X, apply_bandpass=True, apply_downsample=True)
        print(f"After preprocess: {X.shape}")
    
    return X, y

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--subject", default="1",
                   help="شماره subject (1-9) یا 'all' برای همه")
    p.add_argument("--only",    choices=list(MODEL_REGISTRY) + ["all"], default="harmonic")
    p.add_argument("--epochs",  type=int, default=EPOCHS)
    p.add_argument("--hidden",  type=int, default=HIDDEN)
    p.add_argument("--dropout", type=float, default=DROPOUT)
    p.add_argument("--crossval", action="store_true")
    p.add_argument("--data_dir", default=DATA_DIR)
    return p.parse_args()


def run_single_subject(subject, args, device):
    print(f"\n{'='*60}")
    print(f"  Subject {subject}")
    print(f"{'='*60}")

    X, y = load_subject_npy(subject)
    print(f"  داده: {X.shape}  کلاس‌ها: {np.bincount(y)}")

    models_to_run = list(MODEL_REGISTRY) if args.only == "all" else [args.only]
    results = {}

    if args.crossval:
        for name in models_to_run:
            def make_model(n=name):
                return build_model(n, d=args.hidden, dropout=args.dropout)
            r = run_crossval(make_model, X, y, device, f"S{subject}-{name}")
            results[name] = r
            print(f"  {name}: acc={r['mean_acc']:.4f}±{r['std_acc']:.4f}  "
                  f"f1={r['mean_f1']:.4f}±{r['std_f1']:.4f}")
    else:
        # 80/20 train/test split
        n_tr = int(len(y) * 0.8)
        idx  = np.random.permutation(len(y))
        tr_X, tr_y = X[idx[:n_tr]],  y[idx[:n_tr]]
        va_X, va_y = X[idx[n_tr:]], y[idx[n_tr:]]

        for name in models_to_run:
            model = build_model(name, d=args.hidden, dropout=args.dropout).to(device)
            r = train_model(model, tr_X, tr_y, va_X, va_y, device,
                            f"S{subject}-{name}", epochs=args.epochs)
            results[name] = r

        # جدول نتایج
        print(f"\n  {'Model':16s}  {'Acc':>8}  {'F1':>8}")
        print(f"  {'-'*16}  {'-'*8}  {'-'*8}")
        for name, r in results.items():
            print(f"  {name:16s}  {r['best_acc']:.4f}    {r['best_f1']:.4f}")

    return results


def main():
    args   = parse_args()
    global DATA_DIR
    DATA_DIR = args.data_dir

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    if not os.path.exists(DATA_DIR):
        print(f"خطا: پوشه {DATA_DIR} پیدا نشد!")
        print("اول run_bci2a_colab.py رو اجرا کن تا داده دانلود بشه.")
        return

    if args.subject == "all":
        subjects = list(range(1, 10))
        all_results = {}
        for s in subjects:
            try:
                r = run_single_subject(s, args, device)
                all_results[s] = r
            except FileNotFoundError:
                print(f"  subject {s} یافت نشد، رد می‌شه")

        # خلاصه کلی
        print(f"\n{'='*60}")
        print("  خلاصه همه subjects")
        print(f"{'='*60}")
        models_to_run = list(MODEL_REGISTRY) if args.only == "all" else [args.only]
        for name in models_to_run:
            accs = []
            for s, r in all_results.items():
                if name in r:
                    if args.crossval:
                        accs.append(r[name]["mean_acc"])
                    else:
                        accs.append(r[name]["best_acc"])
            if accs:
                print(f"  {name}: mean={np.mean(accs):.4f}  std={np.std(accs):.4f}  "
                      f"per_subject={[f'{a:.3f}' for a in accs]}")
    else:
        run_single_subject(int(args.subject), args, device)


if __name__ == "__main__":
    main()