# Contributor: Rishu Rajesh / rishurajeshcs26
# Visualization module for Language Identification & Malayalam Script Profiler (Q10-Q12)

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import plotly.express as px


def plot_language_distribution(df, output_path):
    """
    Q10: Matplotlib horizontal bar chart across all 17 languages highlighting
    Malayalam in navy blue.
    """
    counts = df["Language"].value_counts().sort_values(ascending=True)
    colors = ["navy" if lang == "Malayalam" else "#94a3b8" for lang in counts.index]

    fig, ax = plt.subplots(figsize=(10, 7))
    bars = ax.barh(counts.index, counts.values, color=colors, edgecolor="#1e293b", linewidth=0.5)

    for bar, val in zip(bars, counts.values):
        ax.text(
            val + max(counts.values) * 0.01,
            bar.get_y() + bar.get_height() / 2,
            f"{val}",
            va="center",
            ha="left",
            fontsize=9,
            color="#0f172a",
        )

    ax.set_title("Q10: Dataset Distribution Across 17 Languages (Malayalam Highlighted)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Number of Valid Text Samples", fontsize=11)
    ax.set_ylabel("Language", fontsize=11)
    ax.set_xlim(0, max(counts.values) * 1.12)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def plot_confusion_heatmap(df, languages, output_path):
    """
    Q11a: Annotated 17x17 Seaborn confusion matrix heatmap comparing
    actual vs. predicted languages.
    """
    cm = pd.crosstab(df["Language"], df["Predicted_Language"])
    cm = cm.reindex(index=languages, columns=languages, fill_value=0)

    fig, ax = plt.subplots(figsize=(13, 10))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        linewidths=0.4,
        linecolor="#e2e8f0",
        cbar_kws={"label": "Sample Count"},
        ax=ax,
    )
    ax.set_title("Q11: 17x17 Language Identification Confusion Matrix", fontsize=14, fontweight="bold", pad=14)
    ax.set_xlabel("Predicted Language", fontsize=11)
    ax.set_ylabel("Actual Language", fontsize=11)
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def plot_script_violin(df, output_path):
    """
    Q11b: Seaborn violin plot of character length by Script Family with
    sns.despine().
    """
    order = (
        df.groupby("Script_Family")["Char_Length"]
        .median()
        .sort_values(ascending=False)
        .index.tolist()
    )

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.violinplot(
        data=df,
        x="Script_Family",
        y="Char_Length",
        order=order,
        hue="Script_Family",
        palette="Blues",
        legend=False,
        cut=0,
        inner="quartile",
        ax=ax,
    )
    sns.despine(ax=ax)

    ax.set_title("Q11: Character Length Distribution by Script Family", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Script Family", fontsize=11)
    ax.set_ylabel("Character Length", fontsize=11)
    plt.tight_layout()

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def build_interactive_dashboard(df, output_path):
    """
    Q12: Standalone interactive HTML dashboard using Plotly Express showing
    language-level confidence probabilities, accuracy, and script family distributions.
    """
    summary = (
        df.assign(Is_Correct=(df["Language"] == df["Predicted_Language"]).astype(float))
        .groupby(["Language", "Script_Family"], as_index=False)
        .agg(
            Sample_Count=("Text", "count"),
            Mean_Confidence=("Confidence_Score", "mean"),
            Accuracy_Pct=("Is_Correct", lambda s: round(float(s.mean()) * 100.0, 2)),
            Mean_Char_Length=("Char_Length", "mean"),
        )
        .sort_values("Mean_Confidence", ascending=False)
    )
    summary["Mean_Confidence"] = summary["Mean_Confidence"].round(4)
    summary["Mean_Char_Length"] = summary["Mean_Char_Length"].round(1)

    fig = px.bar(
        summary,
        x="Language",
        y="Mean_Confidence",
        color="Script_Family",
        text="Sample_Count",
        title="Project 11: Interactive Language Confidence & Script Family Dashboard",
        labels={
            "Mean_Confidence": "Mean Cosine Confidence Score",
            "Language": "Language (17 Classes)",
            "Script_Family": "Script Family",
        },
        hover_data={
            "Script_Family": True,
            "Sample_Count": True,
            "Mean_Confidence": ":.4f",
            "Accuracy_Pct": ":.2f",
            "Mean_Char_Length": ":.1f",
        },
        template="plotly_white",
    )

    fig.update_traces(textposition="outside")
    fig.update_layout(
        xaxis_tickangle=-35,
        yaxis_range=[0, min(1.05, float(summary["Mean_Confidence"].max()) * 1.25)],
        legend_title_text="Script Family",
        margin=dict(t=70, b=90, l=60, r=40),
    )

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.write_html(output_path, include_plotlyjs=True)
    return output_path


def generate_all_visuals(identifier, report_dir="reports"):
    """
    Generate all Q10-Q12 figures and the standalone interactive HTML dashboard.
    Returns a dictionary of generated artifact paths.
    """
    if identifier.data is None or "Predicted_Language" not in identifier.data.columns:
        raise ValueError("Run identifier.run_full_analysis() before generating visuals")
    if "Script_Family" not in identifier.data.columns:
        identifier.assign_script_family()

    figures_dir = os.path.join(report_dir, "figures")
    os.makedirs(figures_dir, exist_ok=True)

    bar_path = plot_language_distribution(
        identifier.data, os.path.join(figures_dir, "primary_envelope.png")
    )
    heatmap_path = plot_confusion_heatmap(
        identifier.data, identifier.languages, os.path.join(figures_dir, "correlation_heatmap.png")
    )
    violin_path = plot_script_violin(
        identifier.data, os.path.join(figures_dir, "distribution_regimes.png")
    )
    dashboard_path = build_interactive_dashboard(
        identifier.data, os.path.join(report_dir, "interactive_dashboard.html")
    )

    return {
        "language_bar_chart": bar_path,
        "confusion_heatmap": heatmap_path,
        "script_violin_plot": violin_path,
        "interactive_dashboard": dashboard_path,
    }
