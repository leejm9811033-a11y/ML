from pathlib import Path
import re

import pandas as pd
from flask import Flask, jsonify, redirect, render_template, send_from_directory, url_for
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler



app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RESULT_DIR = BASE_DIR / "results"


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    x = df[["rssiOne", "rssiTwo"]].copy()
    x["rssi_mean"] = (x["rssiOne"] + x["rssiTwo"]) / 2
    x["rssi_diff"] = x["rssiOne"] - x["rssiTwo"]
    x["rssi_abs_diff"] = (x["rssiOne"] - x["rssiTwo"]).abs()
    return x


def parse_best_metrics(summary_text: str) -> dict:
    def extract(pattern: str, default: str = "-") -> str:
        m = re.search(pattern, summary_text, re.MULTILINE)
        return m.group(1) if m else default

    params = extract(r"best_params:\s*(.+)")
    dataset = extract(r"dataset:\s*(.+)")
    cv_macro_f1 = extract(r"best_cv_macro_f1:\s*([0-9.]+)")
    accuracy = extract(r"accuracy\s+([0-9.]+)\s+\d+")
    macro_f1 = extract(r"macro avg\s+[0-9.]+\s+[0-9.]+\s+([0-9.]+)\s+\d+")

    return {
        "dataset": dataset.replace('.csv', ''),
        "best_params": params,
        "cv_macro_f1": cv_macro_f1,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "model_name": "Tuned SVC",
    }


@app.route("/")
def home():
    summary_path = RESULT_DIR / "best_model_summary.txt"
    summary_text = summary_path.read_text(encoding="utf-8") if summary_path.exists() else ""
    metrics = parse_best_metrics(summary_text) if summary_text else {
        "dataset": "-",
        "best_params": "-",
        "cv_macro_f1": "-",
        "accuracy": "-",
        "macro_f1": "-",
        "model_name": "Tuned SVC",
    }
    return render_template("index.html", metrics=metrics)


@app.route("/dashboard")
def dashboard():
    return redirect(url_for("static", filename="generated/ml_error_dashboard.html"))


@app.route("/animate")
def animate():
    return render_template("animate.html")


@app.route("/zone-graph")
def zone_graph():
    return render_template("zone_graph.html")


@app.route("/results-file/<path:filename>")
def results_file(filename):
    return send_from_directory(RESULT_DIR, filename)


@app.route("/results-overview")
def results_overview():
    summary_path = RESULT_DIR / "results_summary.txt"
    best_summary_path = RESULT_DIR / "best_model_summary.txt"
    summary_text = summary_path.read_text(encoding="utf-8") if summary_path.exists() else "요약 파일이 없습니다."
    best_summary = best_summary_path.read_text(encoding="utf-8") if best_summary_path.exists() else ""
    metrics = parse_best_metrics(best_summary) if best_summary else {
        "dataset": "-",
        "best_params": "-",
        "cv_macro_f1": "-",
        "accuracy": "-",
        "macro_f1": "-",
        "model_name": "Tuned SVC",
    }

    image_files = [
        "filtered_model_comparison.png",
        "raw_vs_filtered_macro_f1.png",
        "classwise_recall.png",
        "confusion_matrix_heatmap.png",
    ]

    image_titles = {
        "filtered_model_comparison.png": "Filtered RSSI 모델 비교",
        "raw_vs_filtered_macro_f1.png": "Raw vs Filtered Macro F1 비교",
        "classwise_recall.png": "클래스별 Recall",
        "confusion_matrix_heatmap.png": "Confusion Matrix",
    }

    image_captions = {
        "filtered_model_comparison.png": "filtered_rssi 기준에서 Accuracy와 Macro F1을 함께 비교한 그래프입니다.",
        "raw_vs_filtered_macro_f1.png": "같은 모델에서 raw_rssi와 filtered_rssi의 성능 차이를 확인하는 그래프입니다.",
        "classwise_recall.png": "최종 모델이 각 클래스를 얼마나 놓치지 않고 찾아내는지 보여줍니다.",
        "confusion_matrix_heatmap.png": "최종 모델의 실제값과 예측값 분포를 확인할 수 있는 혼동행렬입니다.",
    }

    return render_template(
        "results_overview.html",
        summary_text=summary_text,
        image_files=image_files,
        image_titles=image_titles,
        image_captions=image_captions,
        metrics=metrics,
    )


@app.route("/api/zone-summary")
def api_zone_summary():
    csv_path = RESULT_DIR / "filtered_rssi_zone_summary.csv"
    df = pd.read_csv(csv_path)
    df = df.fillna("")
    return jsonify(df.to_dict(orient="records"))


@app.route("/api/animate-data")
def api_animate_data():
    csv_path = DATA_DIR / "filtered_rssi.csv"
    df = pd.read_csv(csv_path)

    x = make_features(df)
    y = df["locationStatus"]

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=2000, random_state=42)),
    ])

    model.fit(x_train, y_train)

    pred = model.predict(x_test)
    proba = model.predict_proba(x_test)
    classes = list(model.named_steps["clf"].classes_)

    view_df = x_test[["rssiOne", "rssiTwo"]].copy().reset_index(drop=True)
    view_df["actual"] = y_test.reset_index(drop=True)
    view_df["pred"] = pd.Series(pred)

    if len(view_df) > 250:
        sampled_idx = view_df.sample(n=250, random_state=42).index.sort_values()
        view_df = view_df.loc[sampled_idx].reset_index(drop=True)
        proba = proba[sampled_idx]

    points = []
    for i, row in view_df.iterrows():
        prob_dict = {classes[j]: float(proba[i][j]) for j in range(len(classes))}
        points.append({
            "rssiOne": float(row["rssiOne"]),
            "rssiTwo": float(row["rssiTwo"]),
            "actual": row["actual"],
            "pred": row["pred"],
            "probabilities": prob_dict,
        })

    x_min = float(view_df["rssiOne"].min())
    x_max = float(view_df["rssiOne"].max())
    y_min = float(view_df["rssiTwo"].min())
    y_max = float(view_df["rssiTwo"].max())

    pad_x = max((x_max - x_min) * 0.08, 1.0)
    pad_y = max((y_max - y_min) * 0.08, 1.0)

    return jsonify({
        "x_min": x_min - pad_x,
        "x_max": x_max + pad_x,
        "y_min": y_min - pad_y,
        "y_max": y_max + pad_y,
        "points": points
    })

@app.route("/model-deep-dive")
def model_deep_dive():
    return send_from_directory(
        RESULT_DIR / "model_deep_dive",
        "model_comparison_deep_dive.html"
    )

@app.route("/model-deep-dive-assets/<path:filename>")
def model_deep_dive_assets(filename):
    return send_from_directory(RESULT_DIR / "model_deep_dive", filename)

if __name__ == "__main__":
    app.run(debug=True)
