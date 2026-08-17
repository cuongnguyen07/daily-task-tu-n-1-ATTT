import os
import sys
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from tabulate import tabulate

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)
from lightgbm import LGBMClassifier

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from data_loader_quickstart import load_clean_dataset

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")

OUTPUT_DIR = SCRIPT_DIR

print("=" * 70)
print("  TASK 1.3 – Mất cân bằng dữ liệu: Default vs Balanced (LightGBM)")
print("=" * 70)

X_raw, X_scaled, y, class_names, df = load_clean_dataset()

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\n  Train: {X_train.shape[0]} mẫu | Test: {X_test.shape[0]} mẫu")


print("\n  📊 Phân bố nhãn trong tập Train:")
unique_cls, counts = np.unique(y_train, return_counts=True)
class_counts = {}
for cls_id, cnt in zip(unique_cls, counts):
    cname = class_names[cls_id]
    class_counts[cname] = cnt
    print(f"    {cname:20s}: {cnt:>6d} mẫu ({cnt / len(y_train) * 100:.2f}%)")

print("\n  ▶ Huấn luyện LightGBM (default) ...")
lgbm_def = LGBMClassifier(n_estimators=100, random_state=42,
                           verbosity=-1, n_jobs=-1)
lgbm_def.fit(X_train, y_train)
y_pred_def = lgbm_def.predict(X_test)

print("  ▶ Huấn luyện LightGBM (balanced) ...")
lgbm_bal = LGBMClassifier(n_estimators=100, class_weight="balanced",
                           random_state=42, verbosity=-1, n_jobs=-1)
lgbm_bal.fit(X_train, y_train)
y_pred_bal = lgbm_bal.predict(X_test)

print("\n" + "─" * 70)
print("  CLASSIFICATION REPORT – LightGBM DEFAULT")
print("─" * 70)
print(classification_report(y_test, y_pred_def,
                             target_names=class_names, digits=4))

print("─" * 70)
print("  CLASSIFICATION REPORT – LightGBM BALANCED")
print("─" * 70)
print(classification_report(y_test, y_pred_bal,
                             target_names=class_names, digits=4))


rep_def = classification_report(y_test, y_pred_def,
                                 target_names=class_names, output_dict=True)
rep_bal = classification_report(y_test, y_pred_bal,
                                 target_names=class_names, output_dict=True)

comparison = []
for cls in class_names:
    f1d = rep_def[cls]["f1-score"]
    f1b = rep_bal[cls]["f1-score"]
    d   = f1b - f1d
    comparison.append({
        "Lớp tấn công": cls,
        "F1 (default)":  f"{f1d:.4f}",
        "F1 (balanced)": f"{f1b:.4f}",
        "Δ F1":          f"{d:+.4f}",
        "Kết quả":       "✔" if d > 0.0001 else ("—" if abs(d) < 0.0001 else "✘"),
    })

for avg_type in ["macro avg", "weighted avg"]:
    f1d = rep_def[avg_type]["f1-score"]
    f1b = rep_bal[avg_type]["f1-score"]
    d   = f1b - f1d
    comparison.append({
        "Lớp tấn công": avg_type.upper(),
        "F1 (default)":  f"{f1d:.4f}",
        "F1 (balanced)": f"{f1b:.4f}",
        "Δ F1":          f"{d:+.4f}",
        "Kết quả":       "✔" if d > 0.0001 else ("—" if abs(d) < 0.0001 else "✘"),
    })

print("─" * 70)
print("  BẢNG SO SÁNH F1 TỪNG LỚP: Default vs Balanced")
print("─" * 70)
print(tabulate(comparison, headers="keys", tablefmt="pretty", stralign="center"))


cm_def = confusion_matrix(y_test, y_pred_def)
cm_bal = confusion_matrix(y_test, y_pred_bal)

fig = plt.figure(figsize=(20, 16))
fig.suptitle("Task 1.3 – LightGBM: Default vs Balanced (CIC IoT 2023)",
             fontsize=15, fontweight="bold", y=1.01)

gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.40, wspace=0.35)


ax_a = fig.add_subplot(gs[0, 0])
cls_labels = list(class_counts.keys())
cls_cnts   = list(class_counts.values())
colors_bar = sns.color_palette("Set2", len(cls_labels))
bars = ax_a.barh(cls_labels, cls_cnts, color=colors_bar, edgecolor="white", height=0.6)
for bar, cnt in zip(bars, cls_cnts):
    ax_a.text(bar.get_width() + 80, bar.get_y() + bar.get_height() / 2,
              f"{cnt:,}", va="center", fontsize=9)
ax_a.set_xlabel("Số mẫu", fontsize=11)
ax_a.set_title("A – Phân bố nhãn (Train set)", fontsize=12, fontweight="bold")
ax_a.invert_yaxis()
ax_a.grid(axis="x", linestyle="--", alpha=0.5)


ax_b = fig.add_subplot(gs[0, 1])
f1_defaults  = [rep_def[c]["f1-score"]  for c in class_names]
f1_balanceds = [rep_bal[c]["f1-score"]  for c in class_names]
x_b   = np.arange(len(class_names))
w_b   = 0.35
bd    = ax_b.bar(x_b - w_b / 2, f1_defaults,  w_b, label="Default",  color="#5B9BD5", alpha=0.85)
bb    = ax_b.bar(x_b + w_b / 2, f1_balanceds, w_b, label="Balanced", color="#ED7D31", alpha=0.85)

for bar, v in zip(bd, f1_defaults):
    ax_b.text(bar.get_x() + bar.get_width() / 2, v + 0.004,
              f"{v:.3f}", ha="center", va="bottom", fontsize=7.5, color="#5B9BD5")
for bar, v in zip(bb, f1_balanceds):
    ax_b.text(bar.get_x() + bar.get_width() / 2, v + 0.004,
              f"{v:.3f}", ha="center", va="bottom", fontsize=7.5, color="#ED7D31")

ax_b.set_ylim(0, 1.08)
ax_b.set_xticks(x_b)
ax_b.set_xticklabels(class_names, rotation=15, ha="right", fontsize=9)
ax_b.set_ylabel("F1-score", fontsize=11)
ax_b.set_title("B – F1-score từng lớp: Default vs Balanced", fontsize=12, fontweight="bold")
ax_b.legend(fontsize=10)
ax_b.grid(axis="y", linestyle="--", alpha=0.5)


def plot_cm(ax, cm, title):
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    sns.heatmap(
        cm_norm, annot=cm, fmt="d",
        xticklabels=class_names, yticklabels=class_names,
        ax=ax, cmap="Blues", linewidths=0.5,
        cbar_kws={"shrink": 0.75},
        annot_kws={"size": 9},
    )
    ax.set_xlabel("Dự đoán", fontsize=10)
    ax.set_ylabel("Thực tế",  fontsize=10)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xticklabels(class_names, rotation=30, ha="right", fontsize=9)
    ax.set_yticklabels(class_names, rotation=0,  fontsize=9)


ax_c = fig.add_subplot(gs[1, 0])
plot_cm(ax_c, cm_def, "C – Confusion Matrix (Default)")

ax_d = fig.add_subplot(gs[1, 1])
plot_cm(ax_d, cm_bal, "D – Confusion Matrix (Balanced)")

plt.tight_layout()
chart_path = os.path.join(OUTPUT_DIR, "task1_3_imbalance_chart.png")
plt.savefig(chart_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"\n  📊 Biểu đồ đã lưu: {chart_path}")

print("\n" + "─" * 70)
print("  NHẬN XÉT")
print("─" * 70)
acc_def = accuracy_score(y_test, y_pred_def)
acc_bal = accuracy_score(y_test, y_pred_bal)
f1m_def = f1_score(y_test, y_pred_def, average="macro")
f1m_bal = f1_score(y_test, y_pred_bal, average="macro")

print(f"  Accuracy : Default={acc_def:.4f}  Balanced={acc_bal:.4f}  "
      f"Δ={acc_bal - acc_def:+.4f}")
print(f"  F1-Macro : Default={f1m_def:.4f}  Balanced={f1m_bal:.4f}  "
      f"Δ={f1m_bal - f1m_def:+.4f}")

improved  = [c for c in class_names
             if rep_bal[c]["f1-score"] > rep_def[c]["f1-score"] + 0.001]
degraded  = [c for c in class_names
             if rep_bal[c]["f1-score"] < rep_def[c]["f1-score"] - 0.001]

if improved:
    print(f"\n  Lớp được cải thiện bởi balanced: {', '.join(improved)}")
if degraded:
    print(f"  Lớp bị suy giảm bởi balanced   : {', '.join(degraded)}")
if f1m_bal < f1m_def:
    print("\n  ⚠  Trên dataset này, mô hình DEFAULT cho F1-Macro tổng thể cao hơn.")
    print("     class_weight='balanced' tạo quá nhiều false positive cho lớp thiểu số.")

