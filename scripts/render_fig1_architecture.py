"""
================================================================================
Render Figure 1: Bicameral Networks Architectural Schematic
================================================================================
Generates publication-quality 300-DPI schematic illustrating the Producer-Auditor
depth lateralization across the 4 canonical pillars.
================================================================================
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
FIG_DIR = os.path.join(PROJECT_ROOT, "paper", "figures")

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight"
})

def render_fig1():
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    ax.axis("off")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)

    # 1. Monolithic Left Box (The Problem)
    rect_mono_bg = patches.FancyBboxPatch((2, 10), 38, 80, boxstyle="round,pad=1.5", 
                                          facecolor="#fff5f5", edgecolor="#d9534f", linewidth=1.5, linestyle="--")
    ax.add_patch(rect_mono_bg)
    ax.text(21, 86, "MONOLITHIC MULTI-TASK NETWORK\n(Epistemic Echo Chamber)", ha="center", va="center", 
            fontsize=11, fontweight="bold", color="#721c24")

    # Monolithic trunk
    rect_mono_trunk = patches.FancyBboxPatch((10, 36), 22, 38, boxstyle="round,pad=1.0",
                                            facecolor="#f8d7da", edgecolor="#721c24", linewidth=1.2)
    ax.add_patch(rect_mono_trunk)
    ax.text(21, 55, "Shared Layers 1..L\n(Shared Parameters theta)\n\nSingle Backprop Trunk\nGrad Interference: <g1, g2> < 0", 
            ha="center", va="center", fontsize=9, color="#721c24")

    # Input x
    ax.annotate("Input x", xy=(21, 36), xytext=(21, 20),
                arrowprops=dict(facecolor="black", edgecolor="black", width=1.5, headwidth=6),
                ha="center", va="center", fontsize=10, fontweight="bold")

    # Outputs
    ax.annotate("Task 1: Producer\n(Draft y_hat)", xy=(15, 74), xytext=(12, 80),
                arrowprops=dict(facecolor="#28a745", edgecolor="black", width=1.2, headwidth=5),
                ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.annotate("Task 2: Auditor\n(Audit Score s)", xy=(27, 74), xytext=(30, 80),
                arrowprops=dict(facecolor="#d9534f", edgecolor="black", width=1.2, headwidth=5),
                ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    # 2. Bicameral Right Box (The Solution)
    rect_bicam_bg = patches.FancyBboxPatch((46, 10), 52, 80, boxstyle="round,pad=1.5", 
                                          facecolor="#f4fbf7", edgecolor="#28a745", linewidth=1.8)
    ax.add_patch(rect_bicam_bg)
    ax.text(72, 86, "BICAMERAL DEPTH LATERALIZATION\n(Functional Lateralization with Callosal Firewall)", 
            ha="center", va="center", fontsize=11, fontweight="bold", color="#155724")

    # Chamber 1 (Producer)
    rect_ch1 = patches.FancyBboxPatch((49, 32), 17, 38, boxstyle="round,pad=0.8",
                                      facecolor="#d4edda", edgecolor="#28a745", linewidth=1.4)
    ax.add_patch(rect_ch1)
    ax.text(57.5, 51, "CHAMBER 1\nSynthesis Trunk\n(Layers 1..L/2)\n\nRole: Producer\nDraft y_hat", 
            ha="center", va="center", fontsize=9, fontweight="bold", color="#155724")

    # Digital Corpus Callosum
    rect_callosum = patches.FancyBboxPatch((68.5, 30), 8.5, 42, boxstyle="round,pad=0.6",
                                          facecolor="#ffeeba", edgecolor="#856404", linewidth=1.4, linestyle=":")
    ax.add_patch(rect_callosum)
    ax.text(72.75, 51, "CORPUS\nCALLOSUM\n\nFIREWALL\n\nstop_grad\n\ngrad == 0", 
            ha="center", va="center", fontsize=7.5, fontweight="bold", color="#856404")

    # Chamber 2 (Auditor)
    rect_ch2 = patches.FancyBboxPatch((79.5, 32), 17, 38, boxstyle="round,pad=0.8",
                                      facecolor="#d1ecf1", edgecolor="#17a2b8", linewidth=1.4)
    ax.add_patch(rect_ch2)
    ax.text(88, 51, "CHAMBER 2\nAuditing Trunk\n(Layers L/2+1..L)\n\nRole: Auditor\nScore s in [0,1]", 
            ha="center", va="center", fontsize=9, fontweight="bold", color="#0c5460")

    # Flow arrows inside Bicameral
    ax.annotate("Input x", xy=(57.5, 32), xytext=(57.5, 18),
                arrowprops=dict(facecolor="black", edgecolor="black", width=1.5, headwidth=6),
                ha="center", va="center", fontsize=10, fontweight="bold")

    ax.annotate("", xy=(68.5, 51), xytext=(66, 51),
                arrowprops=dict(facecolor="#28a745", edgecolor="#28a745", width=2.0, headwidth=6))
    
    ax.annotate("", xy=(79.5, 51), xytext=(77, 51),
                arrowprops=dict(facecolor="#17a2b8", edgecolor="#17a2b8", width=2.0, headwidth=6))

    ax.annotate("Verified Output\nScore s(x, y_hat)", xy=(88, 70), xytext=(88, 78),
                arrowprops=dict(facecolor="#17a2b8", edgecolor="black", width=1.5, headwidth=6),
                ha="center", va="bottom", fontsize=9, fontweight="bold")

    # Legend / Pillars footer
    ax.text(50, 4, "Universal Canon: [1] Dense MLP (Numbers)  |  [2] Spatial CNN (Vision)  |  [3] Sequential RNN (Time-Series)  |  [4] Transformer (LLM)", 
            ha="center", va="center", fontsize=9, fontweight="bold", color="#333333", 
            bbox=dict(boxstyle="square,pad=0.4", facecolor="#f8f9fa", edgecolor="#cccccc"))

    plt.tight_layout()
    pdf_path = os.path.join(FIG_DIR, "fig1_4pillars_architecture.pdf")
    png_path = os.path.join(FIG_DIR, "fig1_4pillars_architecture.png")
    plt.savefig(pdf_path)
    plt.savefig(png_path)
    plt.close()
    print(f"[OK] Rendered Figure 1: {pdf_path}")

if __name__ == "__main__":
    render_fig1()
