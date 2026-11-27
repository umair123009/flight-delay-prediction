"""
Explainable AI (XAI) Module using SHAP (SHapley Additive exPlanations).

Provides local per-flight attribution:
- Computes exact Shapley values for tree-based models (XGBoost, Random Forest, LightGBM)
- Generates intuitive waterfall and force attribution charts
- Explains why a specific flight was flagged as delayed or on-time
"""
import shap
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from typing import Dict, Any, List, Tuple


def get_tree_explainer(model: Any) -> shap.TreeExplainer:
    """Instantiate and return a TreeExplainer for the specified tree ensemble."""
    return shap.TreeExplainer(model)


def explain_flight_prediction(
    model: Any,
    X_single: pd.DataFrame,
    top_n: int = 7,
) -> Tuple[go.Figure, List[Dict[str, Any]]]:
    """
    Compute SHAP values for a single flight input and generate an interactive Plotly waterfall chart.
    """
    explainer = shap.TreeExplainer(model)
    shap_values = explainer(X_single)

    # Extract values for Class 1 (Delay >= 15 min)
    if len(shap_values.values.shape) == 3:
        # Multi-output (n_samples, n_features, n_classes)
        vals = shap_values.values[0, :, 1]
        base_val = shap_values.base_values[0, 1]
    else:
        # Binary log-odds / probability margin
        vals = shap_values.values[0]
        base_val = shap_values.base_values[0]

    feature_names = list(X_single.columns)

    # Sort by absolute SHAP contribution
    abs_indices = np.argsort(np.abs(vals))[::-1][:top_n]

    factors = []
    plot_labels = []
    plot_values = []

    for idx in abs_indices:
        raw_name = feature_names[idx]
        val = vals[idx]
        feature_val = X_single.iloc[0, idx]

        # Clean display label
        clean_name = (
            raw_name.replace("num__", "")
            .replace("cat__", "")
            .replace("_", " ")
            .title()
        )
        # Format display string
        if isinstance(feature_val, (int, float, np.integer, np.floating)):
            disp_label = f"{clean_name} ({feature_val:.1f})"
        else:
            disp_label = f"{clean_name}"

        factors.append({
            "feature": clean_name,
            "raw_feature": raw_name,
            "shap_value": round(float(val), 4),
            "feature_value": feature_val,
            "impact": "Increases Delay" if val > 0 else "Decreases Delay",
        })

        plot_labels.append(disp_label)
        plot_values.append(val)

    # Reverse for intuitive bottom-up display
    plot_labels = plot_labels[::-1]
    plot_values = plot_values[::-1]
    colors = ["#ef4444" if v > 0 else "#22c55e" for v in plot_values]

    fig = go.Figure(
        go.Bar(
            x=plot_values,
            y=plot_labels,
            orientation="h",
            marker=dict(color=colors, line=dict(color="#0f172a", width=0.5)),
            text=[f"{v:+.3f}" for v in plot_values],
            textposition="auto",
        )
    )

    fig.update_layout(
        title=dict(
            text="<b>SHAP Factor Attribution (Local Feature Impact)</b>",
            font=dict(size=16, color="#0b3954"),
        ),
        xaxis=dict(
            title="SHAP Value (Contribution to Delay Odds)",
            zeroline=True,
            zerolinecolor="#94a3b8",
            zerolinewidth=1.5,
        ),
        yaxis=dict(title="Influential Features"),
        height=320,
        margin=dict(l=10, r=20, t=45, b=25),
        plot_bgcolor="#f8fafc",
    )

    return fig, factors
