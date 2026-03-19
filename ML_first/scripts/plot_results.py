# scripts/plot_results.py

import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULT_DIR = os.path.join(BASE_DIR, "results")

comparison_path = os.path.join(RESULT_DIR, "model_comparison.csv")
confusion_path = os.path.join(RESULT_DIR, "best_model_test_confusion.csv")

# ---------------------------
# 1. 모델 비교 그래프
# ---------------------------
df = pd.read_csv(comparison_path)

# filtered_rssi만 보기
df_filtered = df[df["dataset"] == "filtered_rssi"].copy()

# macro f1 기준 정렬
df_filtered = df_filtered.sort_values("f1_macro_mean", ascending=False)

plt.figure(figsize=(8, 5))
plt.bar(df_filtered["model"], df_filtered["f1_macro_mean"])
plt.title("Model Comparison on filtered_rssi (Macro F1)")
plt.ylabel("Macro F1")
plt.ylim(0, 1)
for i, v in enumerate(df_filtered["f1_macro_mean"]):
    plt.text(i, v + 0.01, f"{v:.4f}", ha="center")
plt.tight_layout()
plt.savefig(os.path.join(RESULT_DIR, "model_macro_f1.png"), dpi=200)
plt.close()

plt.figure(figsize=(8, 5))
plt.bar(df_filtered["model"], df_filtered["accuracy_mean"])
plt.title("Model Comparison on filtered_rssi (Accuracy)")
plt.ylabel("Accuracy")
plt.ylim(0, 1)
for i, v in enumerate(df_filtered["accuracy_mean"]):
    plt.text(i, v + 0.01, f"{v:.4f}", ha="center")
plt.tight_layout()
plt.savefig(os.path.join(RESULT_DIR, "model_accuracy.png"), dpi=200)
plt.close()

# ---------------------------
# 2. confusion matrix 히트맵
# ---------------------------
cm = pd.read_csv(confusion_path, index_col=0)

plt.figure(figsize=(6, 5))
plt.imshow(cm.values, interpolation="nearest", cmap="Blues")
plt.title("Confusion Matrix of Tuned SVC", fontsize=16)
plt.colorbar()

classes = cm.columns.tolist()
tick_marks = np.arange(len(classes))
plt.xticks(tick_marks, classes, rotation=20, fontsize=12)
plt.yticks(tick_marks, cm.index.tolist(), fontsize=12)

thresh = cm.values.max() / 2
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(
            j, i, str(cm.values[i, j]),
            ha="center", va="center",
            color="white" if cm.values[i, j] > thresh else "black"
        )

plt.ylabel("Actual", fontsize=14)
plt.xlabel("Predicted", fontsize=14)
plt.tight_layout()
plt.savefig(os.path.join(RESULT_DIR, "confusion_matrix_heatmap.png"), dpi=300)
plt.close()

print("저장 완료:")
print("- results/model_macro_f1.png")
print("- results/model_accuracy.png")
print("- results/confusion_matrix_heatmap.png")