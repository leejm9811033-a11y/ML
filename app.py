from pathlib import Path

import pandas as pd
from flask import Flask, render_template, jsonify
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

app = Flask(__name__)


def build_rssi_features(df):
    X = df[["rssiOne", "rssiTwo"]].copy()

    X["rssi_mean"] = (X["rssiOne"] + X["rssiTwo"]) / 2
    X["rssi_diff"] = X["rssiOne"] - X["rssiTwo"]
    X["rssi_abs_diff"] = (X["rssiOne"] - X["rssiTwo"]).abs()

    X["rssi_max"] = df[["rssiOne", "rssiTwo"]].max(axis=1)
    X["rssi_min"] = df[["rssiOne", "rssiTwo"]].min(axis=1)

    X["both_strong"] = ((X["rssiOne"] >= -75) & (X["rssiTwo"] >= -75)).astype(int)
    X["both_weak"] = ((X["rssiOne"] <= -90) & (X["rssiTwo"] <= -90)).astype(int)

    return X


def build_time_features(df: pd.DataFrame) -> pd.DataFrame:
    X = build_rssi_features(df)

    ts = pd.to_datetime(df["timestamp"], unit="ms")
    elapsed_sec = (df["timestamp"] - df["timestamp"].min()) / 1000.0

    X["elapsed_sec"] = elapsed_sec
    X["hour"] = ts.dt.hour
    X["minute"] = ts.dt.minute
    X["second"] = ts.dt.second

    return X


def load_dataset(data_path: Path):
    df = pd.read_csv(data_path)
    y = df["locationStatus"]
    return df, y


def evaluate_model(model, X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    labels = sorted(y.unique().tolist())
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    report = classification_report(y_test, y_pred, output_dict=True)

    return {
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "labels": labels,
        "confusion_matrix": cm.tolist(),
        "report": report
    }


def get_models():
    return {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, random_state=42))
        ]),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            max_depth=None
        )
    }


def run_experiments():
    datasets = {
        "raw_rssi": Path("data/raw_rssi.csv"),
        "filtered_rssi": Path("data/filtered_rssi.csv"),
    }

    feature_builders = {
        "rssi_engineered": build_rssi_features,
        "rssi_engineered_plus_time": build_time_features,
    }

    models = get_models()

    dashboard = {
        "dataset_info": {},
        "results": {}
    }

    for dataset_name, data_path in datasets.items():
        df, y = load_dataset(data_path)

        dashboard["dataset_info"][dataset_name] = {
            "rows": len(df),
            "class_distribution": df["locationStatus"].value_counts().to_dict(),
        }

        dashboard["results"][dataset_name] = {}

        for feature_name, feature_builder in feature_builders.items():
            X = feature_builder(df)

            dashboard["results"][dataset_name][feature_name] = {
                "feature_columns": X.columns.tolist(),
                "models": {}
            }

            for model_name, model in models.items():
                result = evaluate_model(model, X, y)
                dashboard["results"][dataset_name][feature_name]["models"][model_name] = result

    return dashboard


def get_animation_payload(sample_size=250):
    data_path = Path("data/filtered_rssi.csv")
    df = pd.read_csv(data_path)

    # 현재 주력 feature
    X = build_rssi_features(df)
    y = df["locationStatus"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=2000, random_state=42))
    ])

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    proba = model.predict_proba(X_test)
    classes = list(model.named_steps["clf"].classes_)

    test_df = X_test.copy().reset_index(drop=True)
    test_df["actual"] = y_test.reset_index(drop=True)
    test_df["pred"] = y_pred

    proba_df = pd.DataFrame(proba, columns=classes)
    merged = pd.concat([test_df, proba_df], axis=1)

    if sample_size > len(merged):
        sample_size = len(merged)

    merged = merged.sample(n=sample_size, random_state=42).reset_index(drop=True)

    points = []
    for _, row in merged.iterrows():
        points.append({
            "rssiOne": float(row["rssiOne"]),
            "rssiTwo": float(row["rssiTwo"]),
            "actual": row["actual"],
            "pred": row["pred"],
            "probabilities": {
                cls: round(float(row[cls]), 4) for cls in classes
            }
        })

    return {
        "classes": classes,
        "points": points,
        "x_min": float(merged["rssiOne"].min()) - 2,
        "x_max": float(merged["rssiOne"].max()) + 2,
        "y_min": float(merged["rssiTwo"].min()) - 2,
        "y_max": float(merged["rssiTwo"].max()) + 2
    }


@app.route("/animate")
def animate():
    return render_template("animate.html")


@app.route("/api/animate-data")
def animate_data():
    return jsonify(get_animation_payload())



@app.route("/")
def index():
    dashboard = run_experiments()
    return render_template("index.html", dashboard=dashboard)


if __name__ == "__main__":
    app.run(debug=True)