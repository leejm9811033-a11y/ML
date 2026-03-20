from pathlib import Path
import json
import pandas as pd
from flask import Flask, render_template

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
DATA_DIR = BASE_DIR / "data"

app = Flask(__name__)

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/map")
def map_view():
    json_path = RESULTS_DIR / "gnss_window_points_for_map.json"
    points = []
    if json_path.exists():
        with open(json_path, "r", encoding="utf-8") as f:
            points = json.load(f)
    return render_template("map.html", points=points)

@app.route("/model-compare")
def model_compare():
    csv_path = RESULTS_DIR / "model_comparison.csv"
    rows = []
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        rows = df.to_dict(orient="records")
    return render_template("model_compare.html", rows=rows)

@app.route("/session-summary")
def session_summary():
    csv_path = RESULTS_DIR / "quality_by_session_label.csv"
    rows = []
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        rows = df.to_dict(orient="records")
    return render_template("session_summary.html", rows=rows)

if __name__ == "__main__":
    app.run(debug=True)