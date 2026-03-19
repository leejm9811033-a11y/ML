from pathlib import Path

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


@app.route("/")
def home():
    return render_template("index.html")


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
    summary_path = RESULT_DIR / "best_model_summary.txt"
    summary_text = summary_path.read_text(encoding="utf-8") if summary_path.exists() else "요약 파일이 없습니다."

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

    return render_template(
        "results_overview.html",
        summary_text=summary_text,
        image_files=image_files,
        image_titles=image_titles,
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


if __name__ == "__main__":
    app.run(debug=True)