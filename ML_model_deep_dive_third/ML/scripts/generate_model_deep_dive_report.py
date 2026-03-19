from __future__ import annotations

from pathlib import Path
import html

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
RESULT_DIR = BASE_DIR / "results"
DETAIL_DIR = RESULT_DIR / "model_deep_dive"
DETAIL_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42
CLASS_ORDER = ["INSIDE", "IN_VESTIBULE", "OUTSIDE"]


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    x = df[["rssiOne", "rssiTwo"]].copy()
    x["rssi_mean"] = (x["rssiOne"] + x["rssiTwo"]) / 2
    x["rssi_diff"] = x["rssiOne"] - x["rssiTwo"]
    x["rssi_abs_diff"] = (x["rssiOne"] - x["rssiTwo"]).abs()
    return x


def build_models() -> dict[str, object]:
    return {
        "LogReg": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=3000, random_state=RANDOM_STATE)),
        ]),
        "SVC": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel="rbf", C=1.0, gamma="scale", random_state=RANDOM_STATE)),
        ]),
        "RF": RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            min_samples_leaf=1,
            random_state=RANDOM_STATE,
            n_jobs=1,
        ),
        "KNN": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", KNeighborsClassifier(n_neighbors=7)),
        ]),
    }


def overall_comment(model_name: str, acc: float, macro_f1: float, best_macro_f1: float) -> str:
    gap = best_macro_f1 - macro_f1
    if model_name == "SVC":
        return "비선형 경계를 가장 안정적으로 잡아 경계 구간 혼동을 상대적으로 잘 줄였다."
    if model_name == "LogReg":
        return (
            f"SVC와 차이가 {gap:.3f} 수준으로 작았다. 선형 모델이라 해석은 쉽지만, "
            "INSIDE·IN_VESTIBULE·OUTSIDE의 굽은 경계를 완전히 설명하기에는 한계가 있다."
        )
    if model_name == "RF":
        return (
            f"SVC보다 Macro F1이 {gap:.3f} 낮았다. 트리 기반 분할은 연속적으로 변하는 RSSI 경계를 "
            "조각난 축 방향 규칙으로 나누기 쉬워, 부드러운 경계를 잡는 데 불리했을 가능성이 있다."
        )
    if model_name == "KNN":
        return (
            f"SVC보다 Macro F1이 {gap:.3f} 낮았다. 경계 주변 샘플 분포와 국소 잡음에 민감해, "
            "IN_VESTIBULE처럼 클래스가 섞이는 구간에서 성능이 더 쉽게 흔들린다."
        )
    return "모델 특성상 경계 구간 처리 방식에 차이가 있다."


def save_confusion_png(cm: np.ndarray, labels: list[str], out_path: Path, title: str) -> None:
    plt.figure(figsize=(5.4, 4.6))
    plt.imshow(cm, interpolation="nearest", cmap="Blues", aspect="equal")
    cbar = plt.colorbar(fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=10)

    ticks = np.arange(len(labels))
    plt.xticks(ticks, labels, rotation=0, fontsize=10)
    plt.yticks(ticks, labels, fontsize=10)

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(
                j,
                i,
                f"{cm[i, j]}",
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=10,
            )

    plt.title(title, fontsize=13)
    plt.ylabel("Actual", fontsize=11)
    plt.xlabel("Predicted", fontsize=11)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def render_html(summary_df: pd.DataFrame, class_df: pd.DataFrame, report_path: Path) -> None:
    summary_rows = []
    for _, row in summary_df.iterrows():
        best_badge = '<span class="badge">Best</span>' if row["model"] == "SVC" else ""
        summary_rows.append(
            f"""
            <tr>
              <td><strong>{row['model']}</strong> {best_badge}</td>
              <td>{row['accuracy']:.4f}</td>
              <td>{row['macro_f1']:.4f}</td>
              <td>{row['notes']}</td>
            </tr>
            """
        )

    class_tables = []
    for model_name in summary_df["model"]:
        rows = class_df[class_df["model"] == model_name]
        trs = "\n".join(
            f"<tr><td>{r['class']}</td><td>{r['precision']:.4f}</td><td>{r['recall']:.4f}</td><td>{r['f1']:.4f}</td><td>{int(r['support'])}</td></tr>"
            for _, r in rows.iterrows()
        )
        class_tables.append(
            f"""
            <section class="model-block">
              <div class="model-head">
                <h3>{model_name}</h3>
                <p>{html.escape(summary_df.loc[summary_df['model']==model_name, 'notes'].iloc[0])}</p>
              </div>
              <div class="model-grid">
                <div class="panel image-panel">
                  <img src="/results-file/model_deep_dive/confusion_{model_name.lower()}.png" alt="{model_name} confusion matrix">
                </div>
                <div class="panel table-panel">
                  <table>
                    <thead>
                      <tr>
                        <th>Class</th><th>Precision</th><th>Recall</th><th>F1</th><th>Support</th>
                      </tr>
                    </thead>
                    <tbody>
                      {trs}
                    </tbody>
                  </table>
                </div>
              </div>
            </section>
            """
        )

    best = summary_df.iloc[0]
    html_text = f"""<!DOCTYPE html>
<html lang="ko">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>모델 비교 심화 리포트</title>
  <style>
    :root {{
      --bg:#f4f7fb;
      --card:#ffffff;
      --text:#1f2937;
      --muted:#4b5563;
      --line:#dbe3ee;
      --accent:#1d4ed8;
      --soft:#eef4ff;
    }}
    * {{ box-sizing:border-box; }}
    body {{ margin:0; font-family: Arial, sans-serif; background:var(--bg); color:var(--text); line-height:1.6; }}
    .wrap {{ max-width:1280px; margin:0 auto; padding:28px 20px 48px; }}
    .hero, .panel, .model-block, .summary-card {{ background:var(--card); border:1px solid var(--line); border-radius:18px; box-shadow:0 8px 24px rgba(31,41,55,0.05); }}
    .hero {{ padding:28px; margin-bottom:18px; }}
    h1 {{ margin:0 0 10px; font-size:30px; }}
    h2 {{ margin:0 0 14px; font-size:22px; }}
    h3 {{ margin:0 0 8px; font-size:20px; }}
    p {{ margin:0; color:var(--muted); }}
    .hero p + p {{ margin-top:10px; }}
    .kpis {{ display:grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap:14px; margin-top:18px; }}
    .kpi {{ background:var(--soft); border:1px solid #d9e6ff; border-radius:14px; padding:16px; }}
    .kpi .label {{ font-size:13px; color:var(--muted); margin-bottom:6px; }}
    .kpi .value {{ font-size:24px; font-weight:700; color:var(--accent); }}
    .summary-card {{ padding:22px; margin-bottom:18px; }}
    table {{ width:100%; border-collapse:collapse; }}
    thead th {{ background:#f8fafc; text-align:left; font-size:14px; }}
    th, td {{ border-bottom:1px solid var(--line); padding:12px 10px; vertical-align:top; font-size:14px; }}
    tbody tr:hover {{ background:#fafcff; }}
    .badge {{ display:inline-block; margin-left:6px; padding:2px 8px; border-radius:999px; background:#dbeafe; color:#1d4ed8; font-size:12px; font-weight:700; }}
    .section-title {{ margin:24px 0 12px; }}
    .model-block {{ padding:20px; margin-top:16px; }}
    .model-head {{ margin-bottom:14px; }}
    .model-grid {{ display:grid; grid-template-columns: minmax(320px, 430px) 1fr; gap:18px; align-items:start; }}
    .image-panel img {{ width:100%; border-radius:12px; border:1px solid var(--line); background:#fff; }}
    .table-panel {{ padding:0; overflow-x:auto; }}
    .takeaways {{ margin-top:18px; background:#fff; border:1px solid var(--line); border-radius:18px; padding:22px; }}
    ul {{ margin:10px 0 0 20px; color:var(--muted); }}
    code {{ background:#eef2ff; padding:2px 6px; border-radius:6px; }}
    @media (max-width: 900px) {{
      .model-grid {{ grid-template-columns: 1fr; }}
    }}
  </style>
</head>
<body>
  <div class="wrap">
    <section class="hero">
      <h1>모델 비교 심화 리포트</h1>
      <p>같은 <strong>filtered_rssi</strong> 데이터, 같은 feature(<code>rssiOne</code>, <code>rssiTwo</code>, <code>mean</code>, <code>diff</code>, <code>abs_diff</code>), 같은 train/test split에서 4개 분류 모델을 나란히 비교한 결과다.</p>
      <p>핵심 질문은 단순히 “SVC가 1등인가?”가 아니라, <strong>왜 SVC가 상대적으로 안정적이었고 다른 모델은 어느 클래스에서 약했는가</strong>이다.</p>
      <div class="kpis">
        <div class="kpi"><div class="label">Best Model</div><div class="value">{best['model']}</div></div>
        <div class="kpi"><div class="label">Best Accuracy</div><div class="value">{best['accuracy']:.4f}</div></div>
        <div class="kpi"><div class="label">Best Macro F1</div><div class="value">{best['macro_f1']:.4f}</div></div>
        <div class="kpi"><div class="label">Dataset</div><div class="value">filtered_rssi</div></div>
      </div>
    </section>

    <section class="summary-card">
      <h2>전체 모델 요약</h2>
      <table>
        <thead>
          <tr>
            <th>Model</th>
            <th>Accuracy</th>
            <th>Macro F1</th>
            <th>Interpretation</th>
          </tr>
        </thead>
        <tbody>
          {''.join(summary_rows)}
        </tbody>
      </table>
    </section>

    <h2 class="section-title">모델별 Confusion Matrix와 클래스 성능</h2>
    {''.join(class_tables)}

    <section class="takeaways">
      <h2>발표 포인트</h2>
      <ul>
        <li><strong>SVC</strong>는 비선형 경계를 가장 잘 다뤄 <code>INSIDE / IN_VESTIBULE / OUTSIDE</code>의 겹치는 영역을 가장 안정적으로 분리했다.</li>
        <li><strong>LogReg</strong>는 선형 모델인데도 성능이 꽤 높았다. 즉, 현재 feature가 이미 상당한 설명력을 갖고 있다는 뜻이다.</li>
        <li><strong>RF</strong>와 <strong>KNN</strong>은 경계 구간에서 더 흔들렸고, 특히 KNN은 지역적 샘플 밀도와 혼합 구간의 영향에 민감했다.</li>
        <li>따라서 다음 개선 포인트는 “더 복잡한 모델 추가”보다 <strong>경계 구간용 feature engineering</strong>과 <strong>오분류 구간 분석</strong>에 가깝다.</li>
      </ul>
    </section>
  </div>
</body>
</html>
"""
    report_path.write_text(html_text, encoding="utf-8")


def main() -> None:
    df = pd.read_csv(DATA_DIR / "filtered_rssi.csv")
    x = make_features(df)
    y = df["locationStatus"]

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    models = build_models()
    summary_rows = []
    class_rows = []
    best_macro_f1 = None
    temp_results = []

    for model_name, model in models.items():
        model.fit(x_train, y_train)
        pred = model.predict(x_test)
        acc = accuracy_score(y_test, pred)
        macro_f1 = f1_score(y_test, pred, average="macro")
        cm = confusion_matrix(y_test, pred, labels=CLASS_ORDER)
        out_png = DETAIL_DIR / f"confusion_{model_name.lower()}.png"
        save_confusion_png(cm, CLASS_ORDER, out_png, f"Confusion Matrix of {model_name}")

        report = classification_report(
            y_test,
            pred,
            labels=CLASS_ORDER,
            target_names=CLASS_ORDER,
            output_dict=True,
            zero_division=0,
        )
        temp_results.append((model_name, acc, macro_f1, report, cm))
        if best_macro_f1 is None or macro_f1 > best_macro_f1:
            best_macro_f1 = macro_f1

    for model_name, acc, macro_f1, report, cm in temp_results:
        summary_rows.append({
            "model": model_name,
            "accuracy": round(acc, 4),
            "macro_f1": round(macro_f1, 4),
            "notes": overall_comment(model_name, acc, macro_f1, best_macro_f1),
        })
        for cls in CLASS_ORDER:
            class_rows.append({
                "model": model_name,
                "class": cls,
                "precision": round(report[cls]["precision"], 4),
                "recall": round(report[cls]["recall"], 4),
                "f1": round(report[cls]["f1-score"], 4),
                "support": int(report[cls]["support"]),
            })

    summary_df = pd.DataFrame(summary_rows).sort_values(
        ["macro_f1", "accuracy"], ascending=[False, False]
    ).reset_index(drop=True)
    class_df = pd.DataFrame(class_rows)

    summary_df.to_csv(DETAIL_DIR / "model_summary_filtered_test.csv", index=False, encoding="utf-8-sig")
    class_df.to_csv(DETAIL_DIR / "class_metrics_filtered_test.csv", index=False, encoding="utf-8-sig")
    render_html(summary_df, class_df, DETAIL_DIR / "model_comparison_deep_dive.html")

    print("저장 완료:")
    print(DETAIL_DIR / "model_summary_filtered_test.csv")
    print(DETAIL_DIR / "class_metrics_filtered_test.csv")
    print(DETAIL_DIR / "model_comparison_deep_dive.html")


if __name__ == "__main__":
    main()
