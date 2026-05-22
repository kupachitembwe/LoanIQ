import os
import io
import base64
import json
from typing import List, Tuple

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from flask import Flask, render_template, request, jsonify
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

app = Flask(__name__)

sns.set(style="darkgrid", palette="deep", font_scale=1.05)

# ── Data generation ──────────────────────────────────────────────────────────

def generate_synthetic_loan_data(n_samples: int = 1000, random_state: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)
    credit_score = rng.integers(300, 851, size=n_samples)
    employment_duration = rng.integers(0, 31, size=n_samples)
    monthly_income = np.round(rng.normal(6500, 2500, size=n_samples).clip(1200, 25000), 2)
    loan_amount = np.round(rng.normal(18000, 12000, size=n_samples).clip(1000, 75000), 2)
    loan_purpose = rng.choice(
        ["Home", "Auto", "Education", "Business", "Personal"],
        size=n_samples,
        p=[0.22, 0.18, 0.16, 0.14, 0.30],
    )
    base_interest = 0.22 - (credit_score - 300) / 2500 - employment_duration * 0.002
    purpose_adjustment = np.select(
        [loan_purpose == "Home", loan_purpose == "Auto", loan_purpose == "Education",
         loan_purpose == "Business", loan_purpose == "Personal"],
        [0.0, 0.01, 0.015, 0.02, 0.025],
        default=0.02,
    )
    standard_interest_rate = np.round(
        (base_interest + purpose_adjustment + rng.normal(0, 0.01, n_samples)).clip(0.03, 0.25), 4
    )
    loan_term = np.clip(
        np.round(12 + (loan_amount / 5000) + rng.normal(0, 4, n_samples)).astype(int), 12, 84
    )
    instalments_per_month = np.round(
        np.clip(1 + (loan_amount / (monthly_income * 10)) + rng.normal(0, 0.12, n_samples), 0.5, 6.0), 2
    )
    return pd.DataFrame({
        "credit_score": credit_score,
        "employment_duration": employment_duration,
        "monthly_income": monthly_income,
        "loan_amount": loan_amount,
        "loan_purpose": loan_purpose,
        "standard_interest_rate": standard_interest_rate,
        "loan_term": loan_term,
        "instalments_per_month": instalments_per_month,
    })


def clean_and_prepare_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, OrdinalEncoder]:
    df = df.copy()
    numeric_features = ["credit_score", "employment_duration", "monthly_income", "loan_amount"]
    categorical_feature = "loan_purpose"
    target_columns = ["standard_interest_rate", "loan_term", "instalments_per_month"]

    if "standard_interest_rate" not in df.columns and "interest_rate" in df.columns:
        df["standard_interest_rate"] = pd.to_numeric(df["interest_rate"], errors="coerce") / 100.0
    if "instalments_per_month" not in df.columns:
        df["instalments_per_month"] = 1.0
    if "employment_duration" not in df.columns:
        if "employment_status" in df.columns:
            mapping = {"Employed": 5, "Self-employed": 3, "Unemployed": 0, "Retired": 20, "Student": 0, "Other": 1}
            df["employment_duration"] = df["employment_status"].map(mapping).fillna(1).astype(int)
        else:
            df["employment_duration"] = np.random.randint(0, 11, size=len(df))

    if "loan_purpose" in df.columns:
        purpose_map = {
            "Car": "Auto", "car": "Auto", "Auto": "Auto",
            "Debt consolidation": "Personal", "Debt": "Personal", "Medical": "Personal",
            "Other": "Personal", "Personal": "Personal",
            "Home": "Home", "Business": "Business",
            "Education": "Education", "Student": "Education",
        }
        df["loan_purpose"] = df["loan_purpose"].map(lambda v: purpose_map.get(v, "Personal"))

    for col in numeric_features:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].median())

    if categorical_feature in df.columns and df[categorical_feature].isnull().any():
        df[categorical_feature] = df[categorical_feature].fillna("Personal")

    encoder = OrdinalEncoder(categories=[["Home", "Auto", "Education", "Business", "Personal"]])
    if categorical_feature in df.columns:
        df[[categorical_feature]] = encoder.fit_transform(df[[categorical_feature]])

    X = df[numeric_features + [categorical_feature]]
    y = df[target_columns]
    return X, y, encoder


def train_model(X, y):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)
    model = RandomForestRegressor(n_estimators=150, max_depth=10, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    return model, X_test, y_test, y_pred


def fig_to_b64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", transparent=True, dpi=130)
    buf.seek(0)
    b64 = base64.b64encode(buf.read()).decode()
    plt.close(fig)
    return b64


# ── Chart builders ────────────────────────────────────────────────────────────

ACCENT = "#00f5d4"
BG = "#0d1117"
GRID = "#1e2530"

def make_feature_importance_chart(model, feature_names):
    importance_df = pd.DataFrame({
        "feature": feature_names,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=True)

    fig, ax = plt.subplots(figsize=(7, 4), facecolor="none")
    colors = [ACCENT if i == len(importance_df) - 1 else "#334155" for i in range(len(importance_df))]
    bars = ax.barh(importance_df["feature"], importance_df["importance"], color=colors, height=0.55, edgecolor="none")
    ax.set_facecolor("none")
    ax.tick_params(colors="#94a3b8", labelsize=10)
    ax.xaxis.label.set_color("#94a3b8")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.xaxis.set_tick_params(length=0)
    ax.yaxis.set_tick_params(length=0)
    ax.set_xlabel("Importance Score", color="#94a3b8", fontsize=10)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    fig.tight_layout(pad=1.2)
    return fig_to_b64(fig)


def make_actual_vs_predicted_chart(y_test, y_pred):
    actual = y_test["standard_interest_rate"].values
    predicted = y_pred[:, y_test.columns.get_loc("standard_interest_rate")]

    fig, ax = plt.subplots(figsize=(6, 6), facecolor="none")
    ax.scatter(actual, predicted, alpha=0.55, s=18, color=ACCENT, edgecolors="none")
    lo, hi = min(actual.min(), predicted.min()), max(actual.max(), predicted.max())
    ax.plot([lo, hi], [lo, hi], "--", color="#f43f5e", linewidth=1.5, label="Perfect fit")
    ax.set_facecolor("none")
    ax.tick_params(colors="#94a3b8", labelsize=10)
    for spine in ax.spines.values():
        spine.set_color(GRID)
    ax.set_xlabel("Actual Interest Rate", color="#94a3b8", fontsize=10)
    ax.set_ylabel("Predicted Interest Rate", color="#94a3b8", fontsize=10)
    ax.legend(facecolor="#1e293b", edgecolor="none", labelcolor="#94a3b8", fontsize=9)
    ax.grid(color=GRID, linewidth=0.6)
    fig.tight_layout(pad=1.2)
    return fig_to_b64(fig)


def make_residuals_chart(y_test, y_pred):
    actual = y_test["standard_interest_rate"].values
    predicted = y_pred[:, y_test.columns.get_loc("standard_interest_rate")]
    residuals = actual - predicted

    fig, ax = plt.subplots(figsize=(7, 4), facecolor="none")
    ax.scatter(predicted, residuals, alpha=0.5, s=16, color="#818cf8", edgecolors="none")
    ax.axhline(0, color="#f43f5e", linestyle="--", linewidth=1.25)
    ax.set_facecolor("none")
    ax.tick_params(colors="#94a3b8", labelsize=10)
    for spine in ax.spines.values():
        spine.set_color(GRID)
    ax.set_xlabel("Predicted Interest Rate", color="#94a3b8", fontsize=10)
    ax.set_ylabel("Residuals", color="#94a3b8", fontsize=10)
    ax.grid(color=GRID, linewidth=0.6)
    fig.tight_layout(pad=1.2)
    return fig_to_b64(fig)


def make_purpose_distribution_chart(df_raw):
    counts = df_raw["loan_purpose"].value_counts()
    fig, ax = plt.subplots(figsize=(5, 5), facecolor="none")
    palette = [ACCENT, "#818cf8", "#f43f5e", "#fb923c", "#facc15"]
    wedges, texts, autotexts = ax.pie(
        counts.values,
        labels=counts.index,
        autopct="%1.1f%%",
        colors=palette[:len(counts)],
        startangle=140,
        pctdistance=0.78,
        wedgeprops=dict(edgecolor="#0d1117", linewidth=2),
    )
    for t in texts:
        t.set_color("#94a3b8")
        t.set_fontsize(10)
    for at in autotexts:
        at.set_color(BG)
        at.set_fontsize(9)
        at.set_fontweight("bold")
    ax.set_facecolor("none")
    fig.tight_layout()
    return fig_to_b64(fig)


def make_error_dropoff_matrix(y_test: pd.DataFrame, y_pred: np.ndarray) -> str:
    """Prediction Error Drop-off Matrix — shows how absolute error is distributed
    across 5 equal-width error buckets for each target variable."""
    from matplotlib.colors import LinearSegmentedColormap
    targets = y_test.columns.tolist()
    labels = ["Interest Rate", "Loan Term", "Instalments/Mo"]
    n_bins = 5
    matrix = np.zeros((len(targets), n_bins))
    bin_edges_all = []

    for i, col in enumerate(targets):
        errors = np.abs(y_test.iloc[:, i].values - y_pred[:, i])
        counts, edges = np.histogram(errors, bins=n_bins)
        matrix[i] = counts / counts.sum() * 100
        bin_edges_all.append(edges)

    ref_edges = bin_edges_all[0]
    col_labels = [f"{ref_edges[j]:.3f}–\n{ref_edges[j+1]:.3f}" for j in range(n_bins)]

    fig, ax = plt.subplots(figsize=(9, 4), facecolor="none")
    cmap = LinearSegmentedColormap.from_list("dropoff", ["#00f5d4", "#818cf8", "#f43f5e"], N=256)
    im = ax.imshow(matrix, aspect="auto", cmap=cmap, vmin=0, vmax=100)

    for r in range(len(targets)):
        for c in range(n_bins):
            val = matrix[r, c]
            text_color = "#080c12" if val > 50 else "#e2e8f0"
            ax.text(c, r, f"{val:.1f}%", ha="center", va="center",
                    fontsize=11, color=text_color, fontweight="bold",
                    fontfamily="monospace")

    ax.set_xticks(range(n_bins))
    ax.set_xticklabels(col_labels, fontsize=8, color="#94a3b8")
    ax.set_yticks(range(len(targets)))
    ax.set_yticklabels(labels, fontsize=10, color="#94a3b8")
    ax.set_xlabel("Absolute Error Bucket", color="#94a3b8", fontsize=10)
    ax.set_facecolor("none")
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)

    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.ax.tick_params(colors="#94a3b8", labelsize=8, length=0)
    cbar.set_label("% of samples", color="#94a3b8", fontsize=9)
    cbar.outline.set_visible(False)

    fig.tight_layout(pad=1.2)
    return fig_to_b64(fig)


# ── Routes ────────────────────────────────────────────────────────────────────

_cache = {}

def get_or_train():
    if "results" not in _cache:
        df = generate_synthetic_loan_data()
        X, y, encoder = clean_and_prepare_features(df)
        model, X_test, y_test, y_pred = train_model(X, y)
        _cache["df"] = df
        _cache["model"] = model
        _cache["X_test"] = X_test
        _cache["y_test"] = y_test
        _cache["y_pred"] = y_pred
        _cache["feature_names"] = X.columns.tolist()
        _cache["results"] = True
    return _cache


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/train", methods=["POST"])
def api_train():
    _cache.clear()
    data = get_or_train()
    y_test, y_pred = data["y_test"], data["y_pred"]

    metrics = {}
    for idx, col in enumerate(y_test.columns):
        metrics[col] = {
            "mae": round(mean_absolute_error(y_test.iloc[:, idx], y_pred[:, idx]), 4),
            "rmse": round(float(np.sqrt(mean_squared_error(y_test.iloc[:, idx], y_pred[:, idx]))), 4),
            "r2": round(r2_score(y_test.iloc[:, idx], y_pred[:, idx]), 4),
        }

    summary = {
        "n_samples": len(data["df"]),
        "n_features": len(data["feature_names"]),
        "test_size": len(y_test),
    }
    return jsonify({"metrics": metrics, "summary": summary})


@app.route("/api/charts", methods=["GET"])
def api_charts():
    data = get_or_train()
    charts = {
        "feature_importance": make_feature_importance_chart(data["model"], data["feature_names"]),
        "actual_vs_predicted": make_actual_vs_predicted_chart(data["y_test"], data["y_pred"]),
        "residuals": make_residuals_chart(data["y_test"], data["y_pred"]),
        "purpose_dist": make_purpose_distribution_chart(data["df"]),
        "error_dropoff": make_error_dropoff_matrix(data["y_test"], data["y_pred"]),
    }
    return jsonify(charts)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    data = get_or_train()
    payload = request.json
    purpose_map = {"Home": 0, "Auto": 1, "Education": 2, "Business": 3, "Personal": 4}
    row = np.array([[
        float(payload["credit_score"]),
        float(payload["employment_duration"]),
        float(payload["monthly_income"]),
        float(payload["loan_amount"]),
        purpose_map.get(payload["loan_purpose"], 4),
    ]])
    pred = data["model"].predict(row)[0]
    return jsonify({
        "standard_interest_rate": round(float(pred[0]) * 100, 2),
        "loan_term": round(float(pred[1])),
        "instalments_per_month": round(float(pred[2]), 2),
    })


if __name__ == "__main__":
    app.run(debug=True)
