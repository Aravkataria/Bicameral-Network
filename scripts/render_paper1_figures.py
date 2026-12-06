"""
================================================================================
Bicameral Networks: Publication-Grade Figure Generation Suite (SciencePlots)
================================================================================
Generates publication-quality 300-DPI vector PDF and PNG figures directly from
measured empirical outputs in `results/` using `scienceplots`:
  - fig2_lateralization_spectrum: Empirical delta across all 4 canonical pillars.
  - fig3_transformer_roc_calibration: Empirical ROC & reliability diagrams from
    actual validation predictions in `results/logs/pillar4_roc_calib_data.json`.
  - fig4_split_ratio_pareto: Empirical depth-split trade-off from
    `results/ablation_split_ratios.csv`.
================================================================================
"""

import os
import json
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import scienceplots  # noqa: F401
from sklearn.metrics import roc_curve

plt.style.use(["science", "no-latex"])
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 10.5,
    "axes.titlesize": 11.5,
    "xtick.labelsize": 9.2,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 8.5,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
})

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
FIG_DIR = os.path.join(PROJECT_ROOT, "paper", "figures")
os.makedirs(FIG_DIR, exist_ok=True)


def _save_fig(pdf_path: str, png_path: str) -> None:
    plt.savefig(pdf_path)
    tmp_png = png_path + ".tmp.png"
    plt.savefig(tmp_png)
    plt.close()
    for _ in range(5):
        try:
            os.replace(tmp_png, png_path)
            return
        except OSError:
            time.sleep(0.3)
    os.replace(tmp_png, png_path)


def render_figure_2_spectrum():
    with open(os.path.join(RESULTS_DIR, "benchmark_metrics.json"), "r", encoding="utf-8") as f:
        metrics = json.load(f)

    p1_csv = pd.read_csv(os.path.join(RESULTS_DIR, "pillar1_mlp_summary.csv"))
    p2_csv = pd.read_csv(os.path.join(RESULTS_DIR, "pillar2_cnn_summary.csv"))
    p3_csv = pd.read_csv(os.path.join(RESULTS_DIR, "pillar3_rnn_summary.csv"))
    p4 = metrics["pillar_4_transformer"]["baselines"]

    # Width-matched comparisons across Pillars 1-3; 15/15 split for Pillar 4
    p1_mono_mse = float(p1_csv.iloc[0]["Test_MSE"])
    p1_matched_mse = float(p1_csv.iloc[-1]["Test_MSE"])
    p1_mono_ece = float(p1_csv.iloc[0]["Audit_ECE"])
    p1_matched_ece = float(p1_csv.iloc[-1]["Audit_ECE"])
    p1_delta = -((p1_matched_mse - p1_mono_mse) / p1_mono_mse) * 100.0
    p1_ece_delta = ((p1_matched_ece - p1_mono_ece) / p1_mono_ece) * 100.0

    p2_mono_mse = float(p2_csv.iloc[0]["mse"])
    p2_matched_mse = float(p2_csv.iloc[-1]["mse"])
    p2_delta = ((p2_mono_mse - p2_matched_mse) / p2_mono_mse) * 100.0
    p2_psnr_delta = float(p2_csv.iloc[-1]["psnr_db"]) - float(p2_csv.iloc[0]["psnr_db"])

    p3_mono_mse = float(p3_csv.iloc[0]["forecast_mse"])
    p3_matched_mse = float(p3_csv.iloc[-1]["forecast_mse"])
    p3_delta = -((p3_matched_mse - p3_mono_mse) / p3_mono_mse) * 100.0
    p3_auroc_delta = float(p3_csv.iloc[-1]["audit_auroc"]) - float(p3_csv.iloc[0]["audit_auroc"])

    p4_mono = p4["Monolithic_Prompted_Self_Eval"]
    p4_bicam = p4["Bicameral_LM_Ours"]
    p4_acc_delta = float(p4_bicam["accuracy_pct"]) - float(p4_mono["accuracy_pct"])
    p4_auroc_delta = float(p4_bicam["auroc"]) - float(p4_mono["auroc"])

    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    x = np.arange(4)
    pillars = [
        "1. Dense MLP\n(California Housing)",
        "2. Spatial CNN\n(CIFAR-10 Vision)",
        "3. Sequential RNN\n(Lorenz ODE)",
        "4. Transformer\n(SmolLM-135M / SQuAD)",
    ]
    deltas = [p1_delta, p2_delta, p3_delta, p4_acc_delta]
    colors = ["#c0392b", "#e67e22", "#c0392b", "#1e8449"]

    bars = ax.bar(x, deltas, color=colors, width=0.48, edgecolor="#222222", linewidth=0.9, zorder=3)
    ax.axhline(0, color="#222222", linewidth=1.0, linestyle="--", zorder=4)

    annotations = [
        f"MSE {p1_delta:+.2f}%\n(ECE {p1_ece_delta:+.1f}%)",
        f"MSE -{p2_delta:.1f}%\n({p2_psnr_delta:+.2f} dB PSNR)",
        f"MSE {p3_delta:+.1f}%\n(AUROC {p3_auroc_delta:+.3f})",
        f"Acc {p4_acc_delta:+.1f}%\n(AUROC {p4_auroc_delta:+.3f})",
    ]

    for bar, delta, ann in zip(bars, deltas, annotations):
        offset = 1.1 if delta >= 0 else -1.1
        y_pos = bar.get_height() + offset
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            y_pos,
            ann,
            ha="center",
            va="bottom" if delta >= 0 else "top",
            fontsize=8.6,
            fontweight="bold",
            color="#111111",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(pillars)
    ax.set_ylabel("Empirical Gain over Monolithic (%)")
    ax.set_title("Empirical Lateralization Spectrum Across Four Architectures", pad=10, fontweight="bold")
    ax.set_ylim(-18.5, 29.0)
    ax.grid(axis="y", linestyle=":", alpha=0.55, zorder=0)
    ax.tick_params(axis="x", which="minor", bottom=False, top=False)

    plt.tight_layout()
    pdf_path = os.path.join(FIG_DIR, "fig2_lateralization_spectrum.pdf")
    png_path = os.path.join(FIG_DIR, "fig2_lateralization_spectrum.png")
    _save_fig(pdf_path, png_path)
    print(f"[OK] Rendered Figure 2: {pdf_path}")


def render_figure_3_roc_calibration():
    with open(os.path.join(RESULTS_DIR, "logs", "pillar4_roc_calib_data.json"), "r", encoding="utf-8") as f:
        preds = json.load(f)
    with open(os.path.join(RESULTS_DIR, "pillar4_transformer_summary.json"), "r", encoding="utf-8") as f:
        summary = json.load(f)["models"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.3))
    fig.subplots_adjust(wspace=0.26, bottom=0.24)

    style_map = [
        ("Bicameral-LM (Ours)", "#1e8449", "-", "o", 2.2),
        ("Dual-Model External Critic", "#1f618d", "--", "^", 1.8),
        ("Linear Probing (SAPLMA)", "#d35400", "-.", "d", 1.6),
        ("Monolithic Prompted Self-Eval", "#b03a2e", ":", "s", 1.7),
    ]

    legend_handles = []
    legend_labels = []

    for mname, color, ls, marker, lw in style_map:
        if mname not in preds:
            continue
        y_t = np.asarray(preds[mname]["y_true"], dtype=np.float64)
        y_p = np.asarray(preds[mname]["y_prob"], dtype=np.float64)
        auroc_val = summary[mname]["audit"]["auroc"]
        ece_val = summary[mname]["audit"]["ece"]

        fpr, tpr, _ = roc_curve(y_t, y_p)
        ax1.plot(fpr, tpr, color=color, linestyle=ls, linewidth=lw)

        bins = np.linspace(0.0, 1.0, 11)
        bin_confs, bin_accs = [], []
        for i in range(10):
            lo, hi = bins[i], bins[i + 1]
            mask = (y_p >= lo) & (y_p <= hi if i == 9 else y_p < hi)
            if mask.sum() > 0:
                bin_confs.append(float(y_p[mask].mean()))
                bin_accs.append(float(y_t[mask].mean()))
        h, = ax2.plot(
            bin_confs, bin_accs, marker=marker, markersize=5.0,
            color=color, linestyle=ls, linewidth=1.7,
        )
        legend_handles.append(h)
        legend_labels.append(f"{mname}  (AUROC={auroc_val:.3f}, ECE={ece_val:.3f})")

    ax1.plot([0, 1], [0, 1], color="#666666", linewidth=0.9, linestyle="--")
    ax1.set_xlim(-0.02, 1.02)
    ax1.set_ylim(-0.02, 1.03)
    ax1.set_xlabel("False Positive Rate (FPR)")
    ax1.set_ylabel("True Positive Rate (TPR)")
    ax1.set_title("(a) Empirical ROC Curves", fontweight="bold", pad=8)
    ax1.grid(True, linestyle=":", alpha=0.55)

    h_perf, = ax2.plot([0, 1], [0, 1], color="#222222", linewidth=1.0, linestyle="--")
    legend_handles.append(h_perf)
    legend_labels.append("Perfect Calibration (y = x)")

    ax2.set_xlim(-0.02, 1.03)
    ax2.set_ylim(-0.03, 1.05)
    ax2.set_xlabel("Mean Predicted Confidence")
    ax2.set_ylabel("Empirical Accuracy")
    ax2.set_title("(b) Empirical Reliability Diagram", fontweight="bold", pad=8)
    ax2.grid(True, linestyle=":", alpha=0.55)

    # Shared legend cleanly below both panels so zero curves/markers are occluded
    fig.legend(
        legend_handles,
        legend_labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=2,
        frameon=True,
        edgecolor="#cccccc",
        fontsize=8.3,
    )

    pdf_path = os.path.join(FIG_DIR, "fig3_transformer_roc_calibration.pdf")
    png_path = os.path.join(FIG_DIR, "fig3_transformer_roc_calibration.png")
    _save_fig(pdf_path, png_path)
    print(f"[OK] Rendered Figure 3: {pdf_path}")


def render_figure_4_split_pareto():
    df = pd.read_csv(os.path.join(RESULTS_DIR, "ablation_split_ratios.csv"))

    x = np.arange(len(df))
    ratios = [
        f"{r['ratio_name'].split()[0]}\n({int(r['chamber1_layers'])}/{int(r['chamber2_layers'])})"
        for _, r in df.iterrows()
    ]
    gen_ppl = df["generator_ppl"].tolist()
    audit_auroc = df["auditor_auroc"].tolist()

    fig, ax1 = plt.subplots(figsize=(7.6, 4.5))
    ax2 = ax1.twinx()

    color_ppl = "#b03a2e"
    color_auroc = "#1e8449"

    line1 = ax1.plot(
        x, gen_ppl, color=color_ppl, marker="o", linewidth=2.0, markersize=6.5,
        label="Chamber 1 Val Perplexity (Lower is Better)",
    )
    line2 = ax2.plot(
        x, audit_auroc, color=color_auroc, marker="s", linewidth=2.0, markersize=6.5,
        label="Chamber 2 Auditor AUROC (Higher is Better)",
    )

    ax1.set_yscale("log")
    ax1.set_ylim(300, 14000)
    ax2.set_ylim(0.45, 0.90)
    ax1.set_xticks(x)
    ax1.set_xticklabels(ratios)
    ax1.set_xlabel("Chamber 1 : Chamber 2 Depth Partition Ratio (Layers)")
    ax1.set_ylabel("Chamber 1 Val Perplexity (log scale)", color=color_ppl)
    ax2.set_ylabel("Chamber 2 Verification AUROC", color=color_auroc)
    ax1.tick_params(axis="y", labelcolor=color_ppl)
    ax2.tick_params(axis="y", labelcolor=color_auroc)
    ax1.tick_params(axis="x", which="minor", bottom=False, top=False)
    ax1.grid(True, linestyle=":", alpha=0.55)

    # Legend cleanly above axes so zero markers/lines are overlapped
    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax1.legend(
        lines, labels, loc="lower center", bbox_to_anchor=(0.5, 1.02),
        ncol=2, frameon=True, edgecolor="#cccccc", fontsize=8.3,
    )
    fig.suptitle(
        "Depth Split Trade-Off: Chamber 1 Fluency vs. Chamber 2 Auditing",
        fontsize=11.5, fontweight="bold", y=1.02,
    )

    plt.tight_layout()
    pdf_path = os.path.join(FIG_DIR, "fig4_split_ratio_pareto.pdf")
    png_path = os.path.join(FIG_DIR, "fig4_split_ratio_pareto.png")
    _save_fig(pdf_path, png_path)
    print(f"[OK] Rendered Figure 4: {pdf_path}")


def main():
    render_figure_2_spectrum()
    render_figure_3_roc_calibration()
    render_figure_4_split_pareto()
    print("[SUCCESS] Figures 2-4 rendered with SciencePlots at 300 DPI!")


if __name__ == "__main__":
    main()
