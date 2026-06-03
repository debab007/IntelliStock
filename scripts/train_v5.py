"""
IntelliStock v5 — Full training pipeline.
5-seed ensemble of IntelliStockTFT with walk-forward validation.
Uses fp16 mixed precision on GPU (RTX 3050 compatible).
"""
from __future__ import annotations

import sys, os as _os
sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import argparse
import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler, random_split

os.makedirs("logs", exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("logs/sanity_checks.log"),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger(__name__)

SEEDS = [42, 7, 13, 21, 99]


# ── Memmap builder ────────────────────────────────────────────────────────────

def build_memmap(
    parquet_files: list,
    cutoff_date: str | None,
    split: str,
    cache_dir: str = "data/memmap",
    n_features: int = 73,
    seq_length: int = 60,
) -> tuple:
    """
    Convert parquet files to numpy memmap on disk (written once, reused).
    Returns (X_mm, y5_mm, y22_mm) as read-only memmaps.
    """
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    tag = f"{split}_{cutoff_date or 'all'}"
    x_path  = Path(cache_dir) / f"X_{tag}.npy"
    y5_path = Path(cache_dir) / f"y5_{tag}.npy"
    y22_path= Path(cache_dir) / f"y22_{tag}.npy"

    if x_path.exists() and y5_path.exists() and y22_path.exists():
        log.info(f"Loading memmap from cache: {x_path}")
        n = np.load(str(y5_path), mmap_mode="r").shape[0]
        X_mm  = np.load(str(x_path),  mmap_mode="r")
        y5_mm = np.load(str(y5_path), mmap_mode="r")
        y22_mm= np.load(str(y22_path),mmap_mode="r")
        return X_mm, y5_mm, y22_mm

    log.info(f"Building memmap for split={split} …")
    feat_cols = [f"f{fi}_t{ti}" for fi in range(n_features) for ti in range(seq_length)]

    # First pass: count rows
    total = 0
    for path in parquet_files:
        try:
            df = pd.read_parquet(path, columns=["date", "y_5d", "y_22d"])
            df["date"] = pd.to_datetime(df["date"])
            if split in ("train", "val") and cutoff_date:
                df = df[df["date"] < cutoff_date]
            elif split == "test" and cutoff_date:
                df = df[df["date"] >= cutoff_date]
            n = len(df)
            if split == "train":   n = int(n * 0.8)
            elif split == "val":   n = n - int(n * 0.8)
            total += n
        except Exception:
            pass

    if total == 0:
        empty_x  = np.zeros((0, seq_length, n_features), dtype=np.float32)
        empty_y  = np.zeros(0, dtype=np.int64)
        np.save(str(x_path),  empty_x)
        np.save(str(y5_path), empty_y)
        np.save(str(y22_path),empty_y)
        return empty_x, empty_y, empty_y

    X_mm  = np.lib.format.open_memmap(str(x_path),  mode="w+", dtype=np.float32, shape=(total, seq_length, n_features))
    y5_mm = np.lib.format.open_memmap(str(y5_path), mode="w+", dtype=np.int64,   shape=(total,))
    y22_mm= np.lib.format.open_memmap(str(y22_path),mode="w+", dtype=np.int64,   shape=(total,))

    # Second pass: fill
    cursor = 0
    for path in parquet_files:
        try:
            df = pd.read_parquet(path, columns=["date", "y_5d", "y_22d"] + feat_cols)
            df["date"] = pd.to_datetime(df["date"])
            if split in ("train", "val") and cutoff_date:
                df = df[df["date"] < cutoff_date]
            elif split == "test" and cutoff_date:
                df = df[df["date"] >= cutoff_date]
            if len(df) == 0:
                continue
            if split == "train":   df = df.iloc[:int(len(df) * 0.8)]
            elif split == "val":   df = df.iloc[int(len(df) * 0.8):]
            n = len(df)
            X_mm[cursor:cursor+n]  = df[feat_cols].values.astype(np.float32).reshape(n, seq_length, n_features)
            y5_mm[cursor:cursor+n] = (np.nan_to_num(df["y_5d"].values.astype(float), nan=0.0) + 1).clip(0, 2).astype(np.int64)
            y22_mm[cursor:cursor+n]= (np.nan_to_num(df["y_22d"].values.astype(float), nan=0.0) + 1).clip(0, 2).astype(np.int64)
            cursor += n
        except Exception as e:
            log.warning(f"Skipping {path}: {e}")

    X_mm.flush(); y5_mm.flush(); y22_mm.flush()
    log.info(f"Memmap built: {cursor} rows → {x_path}")
    return (np.load(str(x_path), mmap_mode="r"),
            np.load(str(y5_path), mmap_mode="r"),
            np.load(str(y22_path), mmap_mode="r"))


# ── Dataset ───────────────────────────────────────────────────────────────────

class V5SequenceDataset(Dataset):
    """Memmap-backed dataset — zero extra RAM beyond one batch at a time."""

    def __init__(self, parquet_files: list, cutoff_date: str | None, split: str,
                 n_features: int = 73, seq_length: int = 60):
        self.X, self.y5, self.y22 = build_memmap(
            parquet_files, cutoff_date, split, n_features=n_features, seq_length=seq_length
        )

    def __len__(self) -> int:
        return len(self.y5)

    def __getitem__(self, idx: int) -> dict:
        return {
            "x":         torch.from_numpy(self.X[idx].copy()),
            "label_5d":  torch.tensor(int(self.y5[idx]),  dtype=torch.long),
            "label_22d": torch.tensor(int(self.y22[idx]), dtype=torch.long),
            "ret_5d":    torch.tensor(0.0),
            "ret_22d":   torch.tensor(0.0),
        }


# ── Data loading ──────────────────────────────────────────────────────────────

def collect_parquet_files(
    tickers: list[str],
    features_dir: str = "data/features",
) -> list[Path]:
    """Return list of existing v5 sequence parquet paths."""
    paths = []
    for ticker in tickers:
        path = Path(features_dir) / f"{ticker}_v5_sequences.parquet"
        if path.exists():
            paths.append(path)
        else:
            log.warning(f"[{ticker}] No v5 sequences found, skipping.")
    if not paths:
        raise RuntimeError("No training data found. Run merge_features.py first.")
    log.info(f"Found {len(paths)} ticker parquet files.")
    return paths


# ── Training ──────────────────────────────────────────────────────────────────

def train_single_seed(
    seed: int,
    parquet_files: list,
    cutoff_date: str,
    config: dict,
    n_features: int = 73,
    seq_length: int = 60,
    max_epochs: int = 50,
    batch_size: int = 32,
    output_dir: str = "models/v5",
) -> pl.LightningModule:
    """Train one ensemble member."""
    from utils.config import set_all_seeds
    from models_arch.tft_model import IntelliStockTFT, TFT_CONFIG
    set_all_seeds(seed)

    cfg = {**TFT_CONFIG, **config}

    train_ds = V5SequenceDataset(parquet_files, cutoff_date, "train", n_features, seq_length)
    val_ds   = V5SequenceDataset(parquet_files, cutoff_date, "val",   n_features, seq_length)
    log.info(f"[Seed {seed}] train={len(train_ds)}, val={len(val_ds)}")

    # WeightedRandomSampler: inverse class-frequency weighting on y_22d labels
    # Labels are 0=DOWN, 1=NEUTRAL, 2=UP after +1 shift. NEUTRAL is ~83% so
    # heavily undersample it relative to minority UP/DOWN classes.
    labels_22d = train_ds.y22  # memmap of int64
    class_counts = np.bincount(labels_22d, minlength=3).astype(float)
    class_counts = np.where(class_counts == 0, 1.0, class_counts)   # avoid /0
    class_weights = 1.0 / class_counts
    sample_weights = torch.from_numpy(class_weights[labels_22d]).float()
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True,
    )
    log.info(f"[Seed {seed}] Class counts (0=DOWN,1=NEUT,2=UP): {class_counts.astype(int).tolist()}"
             f" → weights: {np.round(class_weights / class_weights.sum(), 4).tolist()}")

    train_dl = DataLoader(train_ds, batch_size=batch_size, sampler=sampler,
                          num_workers=2, pin_memory=torch.cuda.is_available())
    val_dl   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                          num_workers=2)

    model = IntelliStockTFT(config=cfg, n_features=n_features)

    ckpt_dir = Path(output_dir) / f"seed_{seed}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=10, mode="min"),
        ModelCheckpoint(dirpath=str(ckpt_dir), monitor="val_loss",
                        save_top_k=1, mode="min", filename="best"),
    ]

    precision = "32"
    accelerator = "gpu" if torch.cuda.is_available() else "cpu"

    trainer = pl.Trainer(
        max_epochs=max_epochs,
        callbacks=callbacks,
        precision=precision,
        gradient_clip_val=cfg.get("gradient_clip_val", 1.0),
        devices=1,
        accelerator=accelerator,
        enable_progress_bar=True,
        log_every_n_steps=10,
    )
    trainer.fit(model, train_dl, val_dl)
    log.info(f"[Seed {seed}] Training complete → {ckpt_dir}")
    return model


def train_ensemble(
    tickers: list[str],
    cutoff_date: str = "2024-10-01",
    seeds: list[int] = SEEDS,
    n_features: int = 73,
    seq_length: int = 60,
    max_epochs: int = 50,
    batch_size: int = 32,
    output_dir: str = "models/v5",
    config: dict | None = None,
) -> None:
    """Train all 5 ensemble seeds."""
    parquet_files = collect_parquet_files(tickers)
    cfg = config or {}
    for seed in seeds:
        log.info(f"\n{'='*50}\nTraining seed {seed}\n{'='*50}")
        train_single_seed(
            seed, parquet_files, cutoff_date, cfg,
            n_features=n_features, seq_length=seq_length,
            max_epochs=max_epochs, batch_size=batch_size,
            output_dir=output_dir,
        )


# ── Walk-forward validation ───────────────────────────────────────────────────

def walk_forward_validation(
    tickers: list[str],
    cutoff_date: str = "2024-10-01",
    n_folds: int = 5,
    n_features: int = 73,
    seq_length: int = 60,
    batch_size: int = 32,
    output_dir: str = "models/v5",
) -> pd.DataFrame:
    """5-fold chronological walk-forward validation. Saves results CSV."""
    from models_arch.tft_model import IntelliStockTFT, TFT_CONFIG
    from utils.config import set_all_seeds

    parquet_files = collect_parquet_files(tickers)
    # Load only dates + labels for fold splitting (lightweight)
    date_chunks = []
    for p in parquet_files:
        try:
            df = pd.read_parquet(p, columns=["date", "y_5d", "y_22d"])
            df["date"] = pd.to_datetime(df["date"])
            df = df[df["date"] < cutoff_date]
            df["_src"] = str(p)
            date_chunks.append(df)
        except Exception:
            pass
    all_meta = pd.concat(date_chunks, ignore_index=True).sort_values("date").reset_index(drop=True)
    n = len(all_meta)
    fold_size = n // n_folds
    results = []

    for fold in range(n_folds):
        test_start = fold * fold_size
        test_end   = (fold + 1) * fold_size if fold < n_folds - 1 else n

        if test_start < seq_length * 10:
            log.warning(f"Fold {fold}: insufficient training data, skipping.")
            continue

        # Build cutoff dates for this fold
        fold_train_end = all_meta.iloc[test_start]["date"].strftime("%Y-%m-%d")
        fold_val_end   = all_meta.iloc[test_end - 1]["date"].strftime("%Y-%m-%d")

        set_all_seeds(42)
        model = IntelliStockTFT(config=TFT_CONFIG, n_features=n_features)

        train_ds = V5SequenceDataset(parquet_files, fold_train_end, "train", n_features, seq_length)
        val_ds   = V5SequenceDataset(parquet_files, fold_train_end, "val",   n_features, seq_length)
        train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=False, num_workers=0)
        val_dl   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=0)

        accelerator = "gpu" if torch.cuda.is_available() else "cpu"
        trainer = pl.Trainer(
            max_epochs=20, precision="32", accelerator=accelerator,
            devices=1, enable_progress_bar=False, logger=False,
            gradient_clip_val=1.0,
        )
        trainer.fit(model, train_dl)

        # Evaluate
        model.eval()
        all_preds, all_labels = [], []
        with torch.no_grad():
            for batch in val_dl:
                out   = model(batch["x"])
                preds = out["cls_22d"].argmax(dim=-1).cpu().numpy()
                lbls  = batch["label_22d"].numpy()
                all_preds.extend(preds)
                all_labels.extend(lbls)

        acc = np.mean(np.array(all_preds) == np.array(all_labels))
        results.append({"fold": fold, "accuracy_22d": acc, "n_test": len(val_ds)})
        log.info(f"Walk-forward fold {fold}: acc_22d={acc:.4f}")

    results_df = pd.DataFrame(results)
    out_path   = Path("models/evaluation/v5_walkforward.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(out_path, index=False)
    log.info(f"Walk-forward results → {out_path}")
    print(f"\nWalk-forward mean acc_22d: {results_df['accuracy_22d'].mean():.4f} "
          f"± {results_df['accuracy_22d'].std():.4f}")
    return results_df


# ── Ensemble inference ───────────────────────────────────────────────────────

def generate_ensemble_predictions(
    tickers: list[str],
    cutoff_date: str = "2024-10-01",
    seeds: list[int] = SEEDS,
    n_features: int = 73,
    seq_length: int = 60,
    batch_size: int = 32,
    output_dir: str = "models/v5",
) -> None:
    """
    Run each seed's best checkpoint on the test split and ensemble by averaging
    softmax probabilities. Saves data/features/v5_predictions.parquet.
    """
    from models_arch.tft_model import IntelliStockTFT, TFT_CONFIG

    parquet_files = collect_parquet_files(tickers)

    # Build date+ticker metadata in same order as memmap
    feat_cols_check = [f"f0_t0"]
    meta_rows = []
    for path in parquet_files:
        try:
            df = pd.read_parquet(path, columns=["date", "y_22d"])
            df["date"] = pd.to_datetime(df["date"])
            df = df[df["date"] >= cutoff_date].reset_index(drop=True)
            ticker = Path(path).stem.replace("_v5_sequences", "")
            df["ticker"] = ticker
            meta_rows.append(df[["date", "ticker"]])
        except Exception:
            pass
    meta_df = pd.concat(meta_rows, ignore_index=True) if meta_rows else pd.DataFrame(columns=["date","ticker"])

    test_ds = V5SequenceDataset(parquet_files, cutoff_date, "test", n_features, seq_length)
    if len(test_ds) == 0:
        log.warning("No test data found (post-cutoff). Skipping prediction generation.")
        return

    test_dl = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=2)
    device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Accumulate softmax probabilities across seeds
    cls5_probs_list, cls22_probs_list = [], []
    labels5, labels22 = [], []

    for seed in seeds:
        ckpt_path = Path(output_dir) / f"seed_{seed}" / "best.ckpt"
        if not ckpt_path.exists():
            log.warning(f"[Seed {seed}] No checkpoint found, skipping.")
            continue
        model = IntelliStockTFT.load_from_checkpoint(str(ckpt_path), config=TFT_CONFIG,
                                                      n_features=n_features)
        model.eval().to(device)

        seed_cls5, seed_cls22 = [], []
        with torch.no_grad():
            for i, batch in enumerate(test_dl):
                x = batch["x"].to(device)
                out = model(x)
                seed_cls5.append(torch.softmax(out["cls_5d"],  dim=-1).cpu().numpy())
                seed_cls22.append(torch.softmax(out["cls_22d"], dim=-1).cpu().numpy())
                if seed == seeds[0]:
                    labels5.extend(batch["label_5d"].numpy())
                    labels22.extend(batch["label_22d"].numpy())

        cls5_probs_list.append(np.concatenate(seed_cls5,  axis=0))
        cls22_probs_list.append(np.concatenate(seed_cls22, axis=0))
        log.info(f"[Seed {seed}] Inference done.")

    if not cls5_probs_list:
        log.error("No checkpoints found. Skipping prediction generation.")
        return

    avg5  = np.mean(cls5_probs_list,  axis=0)  # (N, 3)
    avg22 = np.mean(cls22_probs_list, axis=0)

    pred5  = avg5.argmax(axis=1)   # 0=down, 1=neutral, 2=up  (mapped from -1,0,1)
    pred22 = avg22.argmax(axis=1)

    n = len(pred5)
    # Align metadata
    if len(meta_df) >= n:
        dates   = meta_df["date"].values[:n]
        tkrs    = meta_df["ticker"].values[:n]
    else:
        dates   = np.array([pd.NaT] * n)
        tkrs    = np.array(["UNKNOWN"] * n)

    out_df = pd.DataFrame({
        "date":      dates,
        "ticker":    tkrs,
        "pred_5d":   pred5  - 1,
        "pred_22d":  pred22 - 1,
        "conf_5d":   avg5.max(axis=1),
        "conf_22d":  avg22.max(axis=1),
        "prob_up":   avg22[:, 2],
        "prob_neutral": avg22[:, 1],
        "prob_down": avg22[:, 0],
        "actual_5d": np.array(labels5)  - 1 if labels5  else np.zeros(n),
        "actual_22d":np.array(labels22) - 1 if labels22 else np.zeros(n),
        "ret_22d":   np.zeros(n),
        "pred_ret":  (avg22[:, 2] - avg22[:, 0]) * 0.05,
    })

    out_path = Path("data/features/v5_predictions.parquet")
    out_df.to_parquet(out_path, index=False)
    log.info(f"Ensemble predictions saved → {out_path} ({len(out_df)} rows)")
    print(f"\nTest set accuracy 22d: {(out_df['pred_22d'] == out_df['actual_22d']).mean():.4f}")


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train IntelliStock v5 ensemble")
    parser.add_argument("--tickers",     nargs="+", default=["all"])
    parser.add_argument("--seeds",       nargs="+", type=int, default=SEEDS)
    parser.add_argument("--seed",        type=int,  default=None,
                        help="Train a single seed only (e.g. --seed 42)")
    parser.add_argument("--folds",       type=int,  default=5)
    parser.add_argument("--cutoff",      default="2024-10-01")
    parser.add_argument("--epochs",      type=int,  default=50)
    parser.add_argument("--batch-size",  type=int,  default=32,
                        help="Lower if GPU OOM (e.g. 16)")
    parser.add_argument("--device",      default="auto")
    parser.add_argument("--output-dir",  default="models/v5")
    parser.add_argument("--mode",        default="train",
                        choices=["train", "predict", "walkforward"],
                        help="train=full pipeline, predict=generate predictions only, "
                             "walkforward=walk-forward only")
    parser.add_argument("--compare",     action="store_true",
                        help="After predicting, print class distribution comparison")
    args = parser.parse_args()

    # --seed overrides --seeds for a single-seed run
    if args.seed is not None:
        args.seeds = [args.seed]

    from utils.config import SECTOR_MAP
    all_tickers = list(SECTOR_MAP.keys())
    tickers = all_tickers if args.tickers == ["all"] else args.tickers

    # ── Sanity check ──────────────────────────────────────────────────────────
    print("\n=== Sanity check: train_v5 ===")
    try:
        from models_arch.tft_model import IntelliStockTFT, TFT_CONFIG
        m = IntelliStockTFT(TFT_CONFIG)
        dummy = torch.zeros(2, 60, 73)
        out   = m(dummy)
        PASS  = set(out.keys()) == {"reg_5d", "reg_22d", "cls_5d", "cls_22d", "embedding"}
    except Exception as e:
        PASS = False
        print(f"Model init error: {e}")

    status = "PASS" if PASS else "FAIL"
    print(f"TFT forward pass: {status}")
    log.info(f"train_v5.py sanity: {status}")

    if args.mode in ("train",):
        print("\nStarting ensemble training …")
        train_ensemble(
            tickers, cutoff_date=args.cutoff,
            seeds=args.seeds, max_epochs=args.epochs,
            batch_size=args.batch_size, output_dir=args.output_dir,
        )

    if args.mode in ("train", "walkforward"):
        print("\nRunning walk-forward validation …")
        walk_forward_validation(
            tickers, cutoff_date=args.cutoff, n_folds=args.folds,
            batch_size=args.batch_size, output_dir=args.output_dir,
        )

    if args.mode in ("train", "predict"):
        print("\nGenerating ensemble predictions on test set …")
        generate_ensemble_predictions(
            tickers, cutoff_date=args.cutoff, seeds=args.seeds,
            batch_size=args.batch_size, output_dir=args.output_dir,
        )

        if args.compare:
            # Print prediction distribution
            pred_path = Path("data/features/v5_predictions.parquet")
            if pred_path.exists():
                p = pd.read_parquet(pred_path)
                print("\n── Prediction distribution (22d) ──")
                vc = p["pred_22d"].value_counts(normalize=True) * 100
                for cls in sorted(vc.index):
                    label = {-1: "DOWN", 0: "NEUTRAL", 1: "UP"}.get(cls, str(cls))
                    print(f"  {label:>8}: {vc[cls]:5.1f}%")
                print(f"\n  Active (UP+DOWN): {vc.get(1, 0) + vc.get(-1, 0):.1f}%")

        # Auto-run evaluate_v2.py
        import subprocess
        subprocess.run(["python", "scripts/evaluate_v2.py",
                        "--predictions", "data/features/v5_predictions.parquet"], check=False)
