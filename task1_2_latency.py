import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from tabulate import tabulate

from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
from lightgbm import LGBMClassifier

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from data_loader_quickstart import load_clean_dataset

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")

OUTPUT_DIR    = SCRIPT_DIR
LATENCY_RUNS  = 500    
N_EST_RANGE   = list(range(50, 130, 10))   
LATENCY_TARGET_MS = 0.5  

print("=" * 70)
print("  TASK 1.2 – Tinh chỉnh n_estimators (LightGBM Latency)")
print("=" * 70)

X_raw, X_scaled, y, class_names, df = load_clean_dataset()

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\n  Train: {X_train.shape[0]} mẫu | Test: {X_test.shape[0]} mẫu | Features: {X_train.shape[1]}")

print(f"\n  Dải n_estimators: {N_EST_RANGE}")
print(f"  Số lần đo latency mỗi cấu hình: {LATENCY_RUNS}")
print(f"  Mục tiêu latency: < {LATENCY_TARGET_MS} ms/mẫu\n")

rng = np.random.RandomState(42)
sample_indices = rng.choice(X_test.shape[0], size=LATENCY_RUNS, replace=True)

records = []
for n_est in N_EST_RANGE:
    print(f"  ▶ n_estimators = {n_est} ...", end=" ")

    lgbm = LGBMClassifier(n_estimators=n_est, random_state=42,
                          verbosity=-1, n_jobs=-1)
    lgbm.fit(X_train, y_train)

    y_pred  = lgbm.predict(X_test)
    f1_m    = f1_score(y_test, y_pred, average="macro")

  
    latencies = []
    for idx in sample_indices:
        sample = X_test[idx: idx + 1]
        t0 = time.perf_counter()
        lgbm.predict(sample)
        latencies.append((time.perf_counter() - t0) * 1000)

    avg_ms = np.mean(latencies)
    p95_ms = np.percentile(latencies, 95)

    records.append({
        "n_estimators":     n_est,
        "F1-Macro":         f1_m,
        "Latency_avg_ms":   avg_ms,
        "Latency_p95_ms":   p95_ms,
        "Pass":             avg_ms < LATENCY_TARGET_MS,
    })
    print(f"F1-Macro={f1_m:.4f}  |  avg={avg_ms:.4f} ms  |  p95={p95_ms:.4f} ms")


print("\n" + "─" * 70)
print("BẢNG KẾT QUẢ TINH CHỈNH n_estimators")
print("─" * 70)
table_data = [
    {
        "n_estimators":      r["n_estimators"],
        "F1-Macro":          f"{r['F1-Macro']:.4f}",
        "Latency avg (ms)":  f"{r['Latency_avg_ms']:.4f}",
        "Latency p95 (ms)":  f"{r['Latency_p95_ms']:.4f}",
        f"Pass (<{LATENCY_TARGET_MS}ms)": "✔" if r["Pass"] else "✘",
    }
    for r in records
]
print(tabulate(table_data, headers="keys", tablefmt="pretty", stralign="center"))


valid = [r for r in records if r["Pass"]]
if valid:
    best = max(valid, key=lambda r: r["F1-Macro"])
    print(f"\n  ★ GIÁ TRỊ TỐI ƯU: n_estimators = {best['n_estimators']}")
    print(f"    F1-Macro = {best['F1-Macro']:.4f}  |  Latency = {best['Latency_avg_ms']:.4f} ms")
else:
    best = min(records, key=lambda r: r["Latency_avg_ms"])
    print(f"\n  ⚠  Không có cấu hình nào đạt latency < {LATENCY_TARGET_MS} ms trên máy này.")
    print(f"     Cấu hình latency thấp nhất → n_estimators = {best['n_estimators']}")
    print(f"     F1-Macro = {best['F1-Macro']:.4f}  |  Latency = {best['Latency_avg_ms']:.4f} ms")


n_vals    = [r["n_estimators"]   for r in records]
f1_vals   = [r["F1-Macro"]       for r in records]
avg_vals  = [r["Latency_avg_ms"] for r in records]
p95_vals  = [r["Latency_p95_ms"] for r in records]

fig, ax1 = plt.subplots(figsize=(11, 6))
fig.suptitle(
    "Task 1.2 – LightGBM: n_estimators vs F1-Macro & Latency",
    fontsize=13, fontweight="bold"
)

color_f1  = "#2196F3"
color_avg = "#E53935"
color_p95 = "#FF8F00"


ax1.plot(n_vals, f1_vals, marker="o", color=color_f1,
         linewidth=2, markersize=7, label="F1-Macro")
ax1.set_xlabel("n_estimators", fontsize=12)
ax1.set_ylabel("F1-Macro", color=color_f1, fontsize=12)
ax1.tick_params(axis="y", labelcolor=color_f1)
ax1.set_ylim(min(f1_vals) - 0.005, max(f1_vals) + 0.005)
ax1.set_xticks(n_vals)

for x_, y_ in zip(n_vals, f1_vals):
    ax1.annotate(f"{y_:.4f}", xy=(x_, y_),
                 xytext=(0, 8), textcoords="offset points",
                 ha="center", fontsize=8, color=color_f1)


ax2 = ax1.twinx()
ax2.plot(n_vals, avg_vals, marker="s", color=color_avg, linewidth=2,
         markersize=7, linestyle="--", label="Latency avg (ms)")
ax2.plot(n_vals, p95_vals, marker="^", color=color_p95, linewidth=2,
         markersize=7, linestyle=":",  label="Latency p95 (ms)")

ax2.axhline(y=LATENCY_TARGET_MS, color="gray", linestyle="-.", linewidth=1.5,
            label=f"Target < {LATENCY_TARGET_MS} ms")

ax2.set_ylabel("Latency (ms)", color=color_avg, fontsize=12)
ax2.tick_params(axis="y", labelcolor=color_avg)

ax1.axvline(x=best["n_estimators"], color="purple", linestyle=":",
            linewidth=1.5, alpha=0.7)
ax1.annotate(f"Best: n={best['n_estimators']}",
             xy=(best["n_estimators"], min(f1_vals) - 0.003),
             xytext=(5, 5), textcoords="offset points",
             color="purple", fontsize=9, fontweight="bold")


lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2,
           loc="upper left", fontsize=9, framealpha=0.85)

ax1.grid(axis="both", linestyle="--", alpha=0.4)
plt.tight_layout()

chart_path = os.path.join(OUTPUT_DIR, "task1_2_latency_chart.png")
plt.savefig(chart_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"\n  📊 Biểu đồ đã lưu: {chart_path}")
