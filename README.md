# Hybrid Meta-Learning Model for Ethereum Price Forecasting

A hybrid time-series forecasting pipeline that combines a **Supervised Self-Organizing Map (SuSi)** with a **simplified N-BEATS-inspired neural network** to predict daily Ethereum (ETH) closing prices, using a 3-day sliding window.

## Overview

Single-model forecasters tend to have uneven strengths: a SOM-based regressor (SuSi) captures certain patterns well, while a deep neural network (N-BEATS-style) captures others. This project explores whether combining the two — statically, and via a learned blending model — improves on either model alone, and separately measures how much headroom a smarter blending strategy could theoretically unlock.

## Data

- `ETH.csv`: daily Ethereum closing prices, ~2,322 records (Nov 2017 - Mar 2024).
- Preprocessed into a supervised learning format using a **3-day sliding window**: the previous 3 days' closing prices (`Target-3`, `Target-2`, `Target-1`) are used to predict the next day's price (`Target`).

## Models

1. **SuSi (SOM Regressor)** - a Supervised Self-Organizing Map, trained via the [`susi`](https://pypi.org/project/susi/) package.
2. **N-BEATS (simplified)** - a Keras `Sequential` neural network inspired by the N-BEATS architecture (stacked fully-connected blocks), trained directly on the windowed data.
3. **Static Hybrid** - a fixed-weight average of the SuSi and N-BEATS predictions.
4. **Meta-Learner (deployable)** - a small neural network trained to predict a per-sample blending weight (alpha) between SuSi and N-BEATS, learned entirely from training data. This is the model that could actually be used at prediction time, since it has no access to the true answer when making a prediction.
5. **Optimal Hybrid (theoretical upper bound, not deployable)** - a diagnostic analysis, *not a real model*, that computes the best possible per-sample blend by using each base model's true error on the test set (`nbeats_errors = np.abs(nbeats_preds - y_test)`) to assign weights after the fact. This answers "how good could a perfect blending strategy be?" rather than "how good is our model?" — it cannot be computed without already knowing the true price, so it is **not achievable in a real forecasting setting**. It's included here as an upper-bound reference, not as a claimed result.

## Results

| Model | MAE | RMSE | R² | Deployable? |
|---|---|---|---|---|
| SUSI (baseline) | 164.37 | 192.27 | 0.861 | Yes |
| N-BEATS (standalone) | 69.70 | 87.77 | 0.971 | Yes |
| Static Hybrid | 112.17 | 130.19 | 0.936 | Yes |
| **Meta-Learner** | **110.37** | **128.55** | **0.938** | **Yes** |
| "Optimal Hybrid" (oracle, uses true test labels) | 76.58 | 99.33 | 0.963 | **No - theoretical only** |

**Honest takeaways:**
- The deployable Meta-Learner reduces MAE by **~33%** vs. the standalone SuSi baseline (164.37 → 110.37), and improves R² from 0.861 to 0.938.
- **Standalone N-BEATS actually outperforms every hybrid/meta-learning approach** on every metric in this run, and was the single best-performing model on ~79% of test samples. The learned blending strategy does not clearly beat using N-BEATS alone here.
- The "Optimal Hybrid" number (R² = 0.963) is a theoretical ceiling computed using the ground-truth test labels to pick blending weights after the fact - it is a diagnostic upper bound, not a claim about a working model's real-world performance.

## Inference

```python
predict_next_price(last_3_days, model)
```

Takes the last 3 days of closing prices (e.g. `[1553, 1473, 1669]`) and returns a predicted next-day price using a trained hybrid model.

## Tech Stack

Python, pandas, NumPy, scikit-learn, TensorFlow/Keras, [`susi`](https://pypi.org/project/susi/), Matplotlib.

## Author

Built end-to-end by Santhosh Velayutham Venugopal, including data preprocessing, the SuSi and N-BEATS model implementations, the static and learned hybrid blending approaches, and the evaluation/error analysis.
