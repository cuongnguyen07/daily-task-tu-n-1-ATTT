
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")           # Render sang file, không cần GUI
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from tabulate import tabulate

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report

from lightgbm import LGBMClassifier
from xgboost import XGBClassifier


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from data_loader_quickstart import load_clean_dataset

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")

OUTPUT_DIR = SCRIPT_DIR  


print("=" * 70)
print("  TASK 1.1 – Baseline: DecisionTree / LightGBM / XGBoost")
print("=" * 70)

X_raw, X_scaled, y, class_names, df = load_clean_dataset()

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\n  Train: {X_train.shape[0]} mẫu | Test: {X_test.shape[0]} mẫu | Features: {X_train.shape[1]}")


models = {
    "Decision\nTree": DecisionTreeClassifier(random_state=42),
    "LightGBM": LGBMClassifier(
        n_estimators=100, random_state=42, verbosity=-1, n_jobs=-1
    ),
    "XGBoost": XGBClassifier(
        n_estimators=100, random_state=42,
        eval_metric="mlogloss", verbosity=0, n_jobs=-1,
    ),
}

results = []
for name, model in models.items():
    label = name.replace("\n", " ")
    print(f"\n  ▶ Đang huấn luyện {label} ...")
    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    train_time = time.perf_counter() - t0

    y_pred = model.predict(X_test)
    acc       = accuracy_score(y_test, y_pred)
    f1_macro  = f1_score(y_test, y_pred, average="macro")
    f1_weighted = f1_score(y_test, y_pred, average="weighted")

    results.append({
        "Mô hình":                 label,
        "Accuracy":                acc,
        "F1-Macro":                f1_macro,
        "F1-Weighted":             f1_weighted,
        "Thời gian huấn luyện (s)": train_time,
    })
    print(f"    ✔ Acc={acc:.4f}  F1-Macro={f1_macro:.4f}  "
          f"F1-Weighted={f1_weighted:.4f}  Time={train_time:.2f}s")


print("\n" + "─" * 70)
print("  BẢNG SO SÁNH BASELINE")
print("─" * 70)
table_data = [
    {
        "Mô hình":      r["Mô hình"],
        "Accuracy":     f"{r['Accuracy']:.4f}",
        "F1-Macro":     f"{r['F1-Macro']:.4f}",
        "F1-Weighted":  f"{r['F1-Weighted']:.4f}",
        "Time (s)":     f"{r['Thời gian huấn luyện (s)']:.2f}",
    }
    for r in results
]
print(tabulate(table_data, headers="keys", tablefmt="pretty", stralign="center"))

model_names  = [r["Mô hình"].replace("\n", "\n") for r in results]
labels_short = ["Decision\nTree", "LightGBM", "XGBoost"]  # nhãn trục x

acc_vals  = [r["Accuracy"]    for r in results]
fm_vals   = [r["F1-Macro"]    for r in results]
fw_vals   = [r["F1-Weighted"] for r in results]
time_vals = [r["Thời gian huấn luyện (s)"] for r in results]

x      = np.arange(len(results))
width  = 0.25
colors = ["#4C72B0", "#55A868", "#C44E52"]

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle("Task 1.1 – So sánh 3 mô hình Baseline (CIC IoT 2023)",
             fontsize=14, fontweight="bold", y=1.01)


ax1 = axes[0]
b1 = ax1.bar(x - width, acc_vals,  width, label="Accuracy",    color=colors[0], alpha=0.85)
b2 = ax1.bar(x,          fm_vals,  width, label="F1-Macro",    color=colors[1], alpha=0.85)
b3 = ax1.bar(x + width,  fw_vals,  width, label="F1-Weighted", color=colors[2], alpha=0.85)


for bars in (b1, b2, b3):
    for bar in bars:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.001,
                 f"{h:.4f}", ha="center", va="bottom", fontsize=8)

ax1.set_ylim(0.88, 1.00)
ax1.set_xlabel("Mô hình", fontsize=11)
ax1.set_ylabel("Điểm số", fontsize=11)
ax1.set_title("Accuracy & F1-scores", fontsize=12)
ax1.set_xticks(x)
ax1.set_xticklabels(labels_short, fontsize=10)
ax1.legend(fontsize=9)
ax1.grid(axis="y", linestyle="--", alpha=0.5)


ax2 = axes[1]
bars2 = ax2.bar(x, time_vals, color=colors, alpha=0.85, width=0.45)
for bar, v in zip(bars2, time_vals):
    ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.05,
             f"{v:.2f}s", ha="center", va="bottom", fontsize=10, fontweight="bold")

ax2.set_xlabel("Mô hình", fontsize=11)
ax2.set_ylabel("Giây (s)", fontsize=11)
ax2.set_title("Thời gian huấn luyện", fontsize=12)
ax2.set_xticks(x)
ax2.set_xticklabels(labels_short, fontsize=10)
ax2.grid(axis="y", linestyle="--", alpha=0.5)

plt.tight_layout()
chart_path = os.path.join(OUTPUT_DIR, "task1_1_baseline_chart.png")
plt.savefig(chart_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"\n  📊 Biểu đồ đã lưu: {chart_path}")

print("\n" + "=" * 70)
print("  ✅ TASK 1.1 HOÀN THÀNH")
print("=" * 70)
