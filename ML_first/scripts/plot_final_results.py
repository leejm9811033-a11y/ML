import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULT_DIR = os.path.join(BASE_DIR, "results")

comparison_path = os.path.join(RESULT_DIR, "model_comparison.csv")
confusion_path = os.path.join(RESULT_DIR, "best_model_test_confusion.csv")

df = pd.read_csv(comparison_path)
cm = pd.read_csv(confusion_path, index_col=0)

# 문자열 정리
df["dataset"] = df["dataset"].astype(str).str.replace(".csv", "", regex=False).str.strip()
df["model"] = df["model"].astype(str).str.strip()

# -----------------------------------
# 1) filtered_rssi 모델 비교
# -----------------------------------
df_filtered = df[df["dataset"] == "filtered_rssi"].copy()

# 중복 실험이 있으면 평균으로 묶기
df_filtered = (
    df_filtered.groupby("model", as_index=False)[["accuracy_mean", "f1_macro_mean"]]
    .mean()
    .sort_values("f1_macro_mean", ascending=False)
)

x = np.arange(len(df_filtered))
width = 0.35

plt.figure(figsize=(8, 5))
plt.bar(x - width/2, df_filtered["accuracy_mean"], width, label="Accuracy")
plt.bar(x + width/2, df_filtered["f1_macro_mean"], width, label="Macro F1")
plt.xticks(x, df_filtered["model"], rotation=20)
plt.ylim(0, 1)
plt.ylabel("Score")
plt.title("Model Comparison on filtered_rssi")
plt.legend()

for i, v in enumerate(df_filtered["accuracy_mean"]):
    plt.text(i - width/2, v + 0.01, f"{v:.3f}", ha="center", fontsize=9)
for i, v in enumerate(df_filtered["f1_macro_mean"]):
    plt.text(i + width/2, v + 0.01, f"{v:.3f}", ha="center", fontsize=9)

plt.tight_layout()
plt.savefig(os.path.join(RESULT_DIR, "filtered_model_comparison.png"), dpi=200)
plt.close()

# -----------------------------------
# 2) raw vs filtered 성능 비교
# -----------------------------------
base_models = ["logreg", "svc_rbf", "random_forest", "knn"]
df_base = df[df["model"].isin(base_models)].copy()

pivot_f1 = df_base.pivot_table(
    index="model",
    columns="dataset",
    values="f1_macro_mean",
    aggfunc="mean"
).copy()

# raw/filtered 둘 다 있는 모델만 사용
needed_cols = ["raw_rssi", "filtered_rssi"]
if all(col in pivot_f1.columns for col in needed_cols):
    pivot_f1 = pivot_f1[needed_cols].dropna()
else:
    raise ValueError(f"필요한 dataset 컬럼이 없습니다. 현재 컬럼: {list(pivot_f1.columns)}")

x = np.arange(len(pivot_f1))
width = 0.35

plt.figure(figsize=(8, 5))
plt.bar(x - width/2, pivot_f1["raw_rssi"], width, label="raw_rssi")
plt.bar(x + width/2, pivot_f1["filtered_rssi"], width, label="filtered_rssi")
plt.xticks(x, pivot_f1.index, rotation=20)
plt.ylim(0, 1)
plt.ylabel("Macro F1")
plt.title("Raw vs Filtered RSSI Comparison")
plt.legend()

for i, v in enumerate(pivot_f1["raw_rssi"]):
    plt.text(i - width/2, v + 0.01, f"{v:.3f}", ha="center", fontsize=9)
for i, v in enumerate(pivot_f1["filtered_rssi"]):
    plt.text(i + width/2, v + 0.01, f"{v:.3f}", ha="center", fontsize=9)

plt.tight_layout()
plt.savefig(os.path.join(RESULT_DIR, "raw_vs_filtered_macro_f1.png"), dpi=200)
plt.close()

# -----------------------------------
# 3) 클래스별 recall 시각화
# -----------------------------------
cm_values = cm.values
row_sums = cm_values.sum(axis=1, keepdims=True)
recalls = np.diag(cm_values) / row_sums.flatten()

plt.figure(figsize=(7, 5))
plt.bar(cm.index.tolist(), recalls)
plt.ylim(0, 1)
plt.ylabel("Recall")
plt.title("Class-wise Recall of Tuned SVC")

for i, v in enumerate(recalls):
    plt.text(i, v + 0.02, f"{v:.3f}", ha="center", fontsize=10)

plt.tight_layout()
plt.savefig(os.path.join(RESULT_DIR, "classwise_recall.png"), dpi=200)
plt.close()

# -----------------------------------
# 4) confusion matrix heatmap (report-style)
# -----------------------------------
plt.figure(figsize=(5.8, 4.8))
plt.imshow(cm.values, interpolation="nearest", cmap="Blues", aspect="equal")

cbar = plt.colorbar(fraction=0.046, pad=0.04)
cbar.ax.tick_params(labelsize=10)

classes = cm.columns.tolist()
tick_marks = np.arange(len(classes))

plt.xticks(tick_marks, classes, rotation=0, fontsize=11)
plt.yticks(tick_marks, cm.index.tolist(), fontsize=11)

thresh = cm.values.max() / 2.0
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(
            j, i, f"{cm.values[i, j]}",
            ha="center", va="center",
            color="white" if cm.values[i, j] > thresh else "black",
            fontsize=11
        )

plt.title("Confusion Matrix of Tuned SVC", fontsize=14)
plt.ylabel("Actual", fontsize=12)
plt.xlabel("Predicted", fontsize=12)

plt.tight_layout()
plt.savefig(
    os.path.join(RESULT_DIR, "confusion_matrix_heatmap.png"),
    dpi=300,
    bbox_inches="tight"
)
plt.close()

print("저장 완료:")
print("- results/filtered_model_comparison.png")
print("- results/raw_vs_filtered_macro_f1.png")
print("- results/classwise_recall.png")
print("- results/confusion_matrix_heatmap.png")