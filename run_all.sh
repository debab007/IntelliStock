#!/bin/bash
# IntelliStock v5 — Full Pipeline Runner
# Run from the project root: bash run_all.sh
# Requires WSL2 Ubuntu with Python 3.10+, CUDA, and all requirements_v2.txt installed.
set -e

echo "=== IntelliStock v5 Full Pipeline ==="
echo "Start: $(date)"

# Step 1: Triple-barrier labels
echo "[1/10] Building triple-barrier labels..."
python scripts/triple_barrier_labels.py --tickers all

# Step 2: News sentiment features
echo "[2/10] Building news sentiment features..."
python scripts/build_news_features.py --tickers all

# Step 3: BSE corporate event features
echo "[3/10] Building BSE event features..."
python scripts/build_bse_features.py --tickers all --throttle

# Step 4: Options features
echo "[4/10] Building options features..."
python scripts/build_options_features.py --tickers all

# Step 5: FII/DII flow features
echo "[5/10] Building FII/DII flow features..."
python scripts/build_fiidii_features.py

# Step 6: Merge all features into v5 sequences
echo "[6/10] Merging all features..."
python scripts/merge_features.py --tickers all

# Step 7: Train v5 ensemble (5 seeds × 50 epochs)
echo "[7/10] Training v5 ensemble..."
python scripts/train_v5.py --seeds 42 7 13 21 99 --folds 5

# Step 8: Meta-labeling
echo "[8/10] Training meta-labeler..."
python scripts/meta_labeling.py --horizon 22d

# Step 9: Backtest
echo "[9/10] Running backtest..."
python scripts/backtest_v2.py --horizon 5d 22d

# Step 10: Statistical evaluation
echo "[10/10] Running statistical evaluation..."
python scripts/evaluate_v2.py

# Ablation study notebook
echo "[BONUS] Executing ablation study notebook..."
jupyter nbconvert --to notebook --execute notebooks/ablation_study.ipynb \
    --output notebooks/ablation_study_executed.ipynb 2>/dev/null || true

echo ""
echo "=== Pipeline complete ==="
echo "Results in models/evaluation/"
echo "End: $(date)"
