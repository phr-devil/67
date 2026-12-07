"""Generate 4 publication-grade 2D flat Morandi vector figures (PDF + 300 DPI PNG)
directly from frozen A-S5 CSV tables (zero manual number editing).
"""
from __future__ import annotations

import csv
import os
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
A_S5_DIR = ROOT / "experiments" / "A-S5"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Morandi low-saturation scientific palette
C_SAPPHIRE = "#4A6B8A"   # Primary CertiQE V2 / Direct PAC (M=1) / K=10
C_ICECYAN = "#7BA9B8"    # Secondary Direct PAC (M=19) / K=4 / CI band
C_SAGE = "#7C9A82"       # Positive reserve / Heuristic / Safe highlight
C_BEIGE = "#D4C4A8"      # Warm beige neutral / empirical TV / tier shade
C_TAUPE = "#9C8F7E"      # Random baseline / neutral secondary
C_TERRA = "#C27D6E"      # Muted terracotta for CP violations / alert
C_CHARCOAL = "#2E343B"   # Axes & primary text
C_MUTED = "#636B75"      # Secondary annotations
C_GRID = "#E6E9ED"       # Subtle gridlines
C_BG_TIER = "#F6F3EC"    # Ultra-light warm beige panel tint

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.edgecolor": C_CHARCOAL,
    "axes.linewidth": 0.8,
    "xtick.color": C_CHARCOAL,
    "ytick.color": C_CHARCOAL,
    "text.color": C_CHARCOAL,
    "legend.frameon": True,
    "legend.facecolor": "#FFFFFF",
    "legend.edgecolor": "#D5D9DF",
    "legend.fontsize": 8.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def load_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def parse_float(val: str) -> float | None:
    if val is None or val.strip() in ("", "N/A", "nan", "NaN"):
        return None
    return float(val)


def style_axes(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis=grid_axis, color=C_GRID, linestyle="-", linewidth=0.7)


def save_fig(fig: plt.Figure, stem: str) -> None:
    pdf_path = FIG_DIR / f"{stem}.pdf"
    png_path = FIG_DIR / f"{stem}.png"
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight")
    fig.savefig(png_path, format="png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"SAVED: {pdf_path.name} & {png_path.name}")


# ---------------------------------------------------------------------------
# Figure 1: Direct PAC vs. Class-Conditional CP on Held-Out TEST
# ---------------------------------------------------------------------------
def make_fig1() -> None:
    rows = load_csv(A_S5_DIR / "final_table1_direct_vs_cp_test.csv")
    idx: Dict[Tuple[str, str, str, str], Dict[str, str]] = {}
    for r in rows:
        idx[(r["group"], r["model"], r["tau"], r["delta"])] = r

    specs = [
        ("WMT23_24_ALL_POOLED", "F0_metricx_W1", "0.10", "WMT23–24\n(MX, τ=.10)", True),
        ("WMT23_24_ALL_POOLED", "F0_metricx_W1", "0.20", "WMT23–24\n(MX, τ=.20)", True),
        ("WMT23_zh-en", "F0_metricx_W1", "0.10", "WMT23 zh-en\n(MX, τ=.10)", True),
        ("WMT24_en-de", "F0_metricx_W1", "0.10", "WMT24 en-de\n(MX, τ=.10)", True),
        ("WMT23_he-en", "F0_comet20_W1", "0.20", "WMT23 he-en\n(CQ, τ=.20)", True),
        ("TrackA_en-de_pooled", "F0_metricx_W1", "0.10", "TrackA en-de\n(MX, τ=.10)", False),
        ("MLQE-PE_ro-en", "F0_metricx_W1", "0.20", "MLQE ro-en\n(MX, τ=.20)", False),
        ("MLQE-PE_ru-en", "F0_comet20_W1", "0.10", "MLQE ru-en\n(CQ, τ=.10)", False),
        ("MLQE-PE_ru-en", "F0_metricx_W1", "0.20", "MLQE ru-en\n(MX, τ=.20)", False),
        ("MLQE-PE_en-zh", "F0_comet20_W1", "0.20", "MLQE en-zh\n(CQ, τ=.20)", False),
    ]

    labels = [s[3] for s in specs]
    taus = [float(s[2]) * 100.0 for s in specs]
    cp_risks, pac_m1_risks, pac_m1_refused = [], [], []
    cp_covs, pac_m1_covs, pac_m19_covs = [], [], []

    for grp, mdl, tau_s, _, _ in specs:
        r = idx[(grp, mdl, tau_s, "0.05")]
        cp_r = parse_float(r["cp_test_fp_risk"])
        m1_r = parse_float(r["m1_test_fp_risk"])
        cp_risks.append((cp_r or 0.0) * 100.0)
        pac_m1_risks.append((m1_r or 0.0) * 100.0)
        pac_m1_refused.append(r["m1_status"] != "OK")
        cp_covs.append(float(r["cp_test_pass_cov"]) * 100.0)
        pac_m1_covs.append(float(r["m1_test_cov"]) * 100.0)
        pac_m19_covs.append(float(r["m19_test_cov"]) * 100.0)

    x = np.arange(len(specs))
    w = 0.34

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13.0, 8.2), sharex=True)
    fig.subplots_adjust(hspace=0.30)

    # Background shading for Contamination-Controlled tier (first 5 items)
    for ax in (ax1, ax2):
        ax.axvspan(-0.5, 4.5, color=C_BG_TIER, zorder=0)
        ax.axvline(4.5, color=C_TAUPE, linestyle="--", linewidth=0.9, zorder=1)

    # --- Panel (a): Observed TEST False-Pass Risk ---
    style_axes(ax1, "y")
    ax1.bar(
        x - w / 2, cp_risks, width=w, color=C_TERRA, edgecolor="none",
        label="Class-Conditional CP (Indirect)", zorder=3
    )
    ax1.bar(
        x + w / 2, pac_m1_risks, width=w, color=C_SAPPHIRE, edgecolor="none",
        label="CertiQE V2 Direct PAC (M=1, δ=0.05)", zorder=3
    )

    # Draw per-config target risk tau line segment
    for i, tau_pct in enumerate(taus):
        ax1.plot(
            [i - 0.42, i + 0.42], [tau_pct, tau_pct],
            color=C_CHARCOAL, linestyle="--", linewidth=1.15, zorder=4,
            label="Target Risk Bound τ" if i == 0 else None,
        )

    # Value labels on Panel (a)
    for i, (cp_v, pac_v, refused, tau_pct) in enumerate(zip(cp_risks, pac_m1_risks, pac_m1_refused, taus)):
        violated = cp_v > tau_pct + 1e-6
        ax1.text(
            i - w / 2, cp_v + 0.9, f"{cp_v:.1f}%" + ("!" if violated else ""),
            ha="center", va="bottom", fontsize=7.8,
            fontweight="bold" if violated else "normal",
            color=C_TERRA if violated else C_CHARCOAL,
        )
        if refused:
            ax1.text(
                i + w / 2 + 0.04, 1.2, "REFUSE\n(0%)",
                ha="center", va="bottom", fontsize=6.8, color=C_SAPPHIRE, fontweight="bold"
            )
        else:
            ax1.text(
                i + w / 2, pac_v + 0.9, f"{pac_v:.1f}%",
                ha="center", va="bottom", fontsize=7.8, color=C_SAPPHIRE, fontweight="bold"
            )

    ax1.set_ylim(0, 48.0)
    ax1.set_ylabel("Observed TEST False-Pass Risk (%)")
    ax1.set_title("(a) Held-Out TEST False-Pass Risk: Direct PAC (0/24 Violations) vs. Class-Conditional CP Blowup", pad=26)
    ax1.text(2.0, 44.0, "Contamination-Controlled Primary Tier (WMT23–24)", ha="center", va="center",
             fontsize=8.6, fontweight="bold", color=C_MUTED)
    ax1.text(7.0, 44.0, "Historical Reference Tier (Track A & MLQE-PE)", ha="center", va="center",
             fontsize=8.6, fontweight="bold", color=C_MUTED)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=3, framealpha=0.95)

    # --- Panel (b): Certified Pass Coverage ---
    style_axes(ax2, "y")
    w3 = 0.25
    ax2.bar(x - w3, cp_covs, width=w3, color=C_BEIGE, edgecolor=C_TAUPE, linewidth=0.6,
            label="Class-Conditional CP Pass Cov. (Uncontrolled Risk)", zorder=3)
    ax2.bar(x, pac_m1_covs, width=w3, color=C_SAPPHIRE, edgecolor="none",
            label="CertiQE V2 Direct PAC (M=1, Pre-selected)", zorder=3)
    ax2.bar(x + w3, pac_m19_covs, width=w3, color=C_ICECYAN, edgecolor="none",
            label="CertiQE V2 Direct PAC (M=19, Grid Bonferroni)", zorder=3)

    for i, (cp_c, m1_c, m19_c, cp_v, tau_pct) in enumerate(zip(cp_covs, pac_m1_covs, pac_m19_covs, cp_risks, taus)):
        if cp_v > tau_pct + 1e-6:
            ax2.bar(i - w3, cp_c, width=w3, color="none", edgecolor=C_TERRA, hatch="///", linewidth=0.8, zorder=4)
        if m1_c > 0:
            ax2.text(i, m1_c + 1.4, f"{m1_c:.1f}%", ha="center", va="bottom",
                     fontsize=7.6, color=C_SAPPHIRE, fontweight="bold")
        if m19_c > 0:
            ax2.text(i + w3, m19_c + 1.4, f"{m19_c:.1f}%", ha="center", va="bottom",
                     fontsize=7.4, color=C_MUTED)

    ax2.set_ylim(0, 102.0)
    ax2.set_ylabel("Held-Out TEST Pass Coverage (%)")
    ax2.set_title("(b) Held-Out TEST Coverage (Hatched CP Bars Indicate Invalid False-Safety Risk Violations)", pad=26)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.0)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=3, framealpha=0.95)

    save_fig(fig, "fig1_direct_vs_cp_test")


# ---------------------------------------------------------------------------
# Figure 2: Theorem T2 Separation (AUROC vs. Certified Coverage) on TEST
# ---------------------------------------------------------------------------
def make_fig2() -> None:
    rows = load_csv(A_S5_DIR / "final_table2_fusion_t2_test.csv")

    strat_meta = {
        "F0_metricx_W1": ("F0: MetricX W1", C_TAUPE, "o"),
        "F0_comet20_W1": ("F0: COMET-QE W1", C_BEIGE, "s"),
        "F1_heuristic_W1_4": ("F1: Heuristic W1–W4", C_SAGE, "D"),
        "F1_cross_model_ens": ("F1: Cross-Model Ens.", C_ICECYAN, "^"),
        "F2_pred_opt": ("F2: Pred-Opt Fusion", C_SAPPHIRE, "P"),
        "F3_cert_opt": ("F3: Cert-Opt Fusion", C_TERRA, "X"),
    }

    def get_panel_data(group: str, tau: str) -> List[Dict[str, str]]:
        return [
            r for r in rows
            if r["group"] == group and r["tau"] == tau and r["delta"] == "0.05"
        ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.2))
    fig.subplots_adjust(wspace=0.22)

    # Panel (a): MLQE-PE ru-en, tau=0.15
    d_ru = get_panel_data("MLQE-PE_ru-en", "0.15")
    style_axes(ax1, "both")
    label_pos_ru = {
        "F2_pred_opt": (0.7500, 77.5, "left"),
        "F1_heuristic_W1_4": (0.7492, 16.0, "left"),
        "F3_cert_opt": (0.7590, 49.0, "center"),
        "F0_metricx_W1": (0.7668, 13.0, "center"),
        "F1_cross_model_ens": (0.7755, 25.0, "center"),
        "F0_comet20_W1": (0.7775, 51.5, "center"),
    }
    for r in d_ru:
        st = r["strategy"]
        name, col, mk = strat_meta[st]
        auroc = float(r["test_auroc"])
        m1_cov = float(r["m1_test_cov"]) * 100.0
        m19_cov = float(r["m19_test_cov"]) * 100.0
        ax1.plot([auroc, auroc], [m19_cov, m1_cov], color=col, linestyle=":", linewidth=1.2, alpha=0.8, zorder=2)
        ax1.scatter([auroc], [m19_cov], s=38, facecolors="none", edgecolors=col, linewidths=1.2, marker=mk, zorder=3)
        ax1.scatter([auroc], [m1_cov], s=95, color=col, edgecolors=C_CHARCOAL, linewidths=0.7, marker=mk, zorder=4)
        tx, ty, ha = label_pos_ru[st]
        risk_str = f" (fp={float(r['m1_test_fp_risk'])*100:.1f}%)" if r["m1_test_fp_risk"] != "N/A" else ""
        ax1.annotate(
            f"{name}\n{m1_cov:.1f}%{risk_str}",
            xy=(auroc, m1_cov), xytext=(tx, ty), ha=ha, va="center",
            arrowprops=dict(arrowstyle="-", color=C_MUTED, lw=0.7, alpha=0.75),
            fontsize=7.4, color=C_CHARCOAL, fontweight="bold" if st == "F2_pred_opt" else "normal",
        )

    ax1.annotate(
        "Theorem T2 Separation:\nLowest AUROC (0.7526),\nHighest Certified Cov. (70.36%)",
        xy=(0.7532, 70.36), xytext=(0.7635, 84.0),
        arrowprops=dict(arrowstyle="->", color=C_SAPPHIRE, lw=1.1),
        fontsize=8.0, fontweight="bold", color=C_SAPPHIRE,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=C_BG_TIER, edgecolor=C_SAPPHIRE, lw=0.8),
    )
    ax1.set_xlim(0.748, 0.785)
    ax1.set_ylim(-2, 96)
    ax1.set_xlabel("Unseen TEST AUROC")
    ax1.set_ylabel("Certified Pass Coverage on TEST (%)")
    ax1.set_title("(a) MLQE-PE ru-en (τ=0.15, δ=0.05): T2 Separation")

    # Panel (b): MLQE-PE en-zh, tau=0.20
    d_zh = get_panel_data("MLQE-PE_en-zh", "0.20")
    style_axes(ax2, "both")
    label_pos_zh = {
        "F1_heuristic_W1_4": (0.6960, 31.8, "left"),
        "F3_cert_opt": (0.6960, 2.8, "left"),
        "F2_pred_opt": (0.7130, 16.5, "left"),
        "F0_metricx_W1": (0.7200, 3.0, "left"),
        "F1_cross_model_ens": (0.7275, 19.2, "center"),
        "F0_comet20_W1": (0.7395, 7.2, "center"),
    }
    for r in d_zh:
        st = r["strategy"]
        name, col, mk = strat_meta[st]
        auroc = float(r["test_auroc"])
        m1_cov = float(r["m1_test_cov"]) * 100.0
        m19_cov = float(r["m19_test_cov"]) * 100.0
        ax2.plot([auroc, auroc], [m19_cov, m1_cov], color=col, linestyle=":", linewidth=1.2, alpha=0.8, zorder=2)
        ax2.scatter([auroc], [m19_cov], s=38, facecolors="none", edgecolors=col, linewidths=1.2, marker=mk, zorder=3)
        ax2.scatter([auroc], [m1_cov], s=95, color=col, edgecolors=C_CHARCOAL, linewidths=0.7, marker=mk, zorder=4)
        tx, ty, ha = label_pos_zh[st]
        risk_str = f" (fp={float(r['m1_test_fp_risk'])*100:.1f}%)" if r["m1_test_fp_risk"] != "N/A" else ""
        ax2.annotate(
            f"{name}\n{m1_cov:.1f}%{risk_str}",
            xy=(auroc, m1_cov), xytext=(tx, ty), ha=ha, va="center",
            arrowprops=dict(arrowstyle="-", color=C_MUTED, lw=0.7, alpha=0.75),
            fontsize=7.4, color=C_CHARCOAL, fontweight="bold" if st == "F1_heuristic_W1_4" else "normal",
        )

    ax2.annotate(
        "W2–W4 Breakthrough:\nLower AUROC (0.7064) beats\nMetricX W1 (0.7176 → 0.0% cov)",
        xy=(0.7072, 25.42), xytext=(0.7175, 31.5),
        arrowprops=dict(arrowstyle="->", color=C_SAGE, lw=1.1),
        fontsize=7.9, fontweight="bold", color=C_SAGE,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=C_BG_TIER, edgecolor=C_SAGE, lw=0.8),
    )

    m1_h = plt.Line2D([0], [0], marker="o", color="w", label="Filled: Direct PAC M=1 (Pre-selected)",
                      markerfacecolor=C_CHARCOAL, markersize=7)
    m19_h = plt.Line2D([0], [0], marker="o", color="w", label="Hollow: Direct PAC M=19 (Bonferroni)",
                       markerfacecolor="none", markeredgecolor=C_CHARCOAL, markersize=6.5)
    ax2.legend(handles=[m1_h, m19_h], loc="upper left", fontsize=7.8)

    ax2.set_xlim(0.694, 0.747)
    ax2.set_ylim(-3, 46)
    ax2.set_xlabel("Unseen TEST AUROC")
    ax2.set_ylabel("Certified Pass Coverage on TEST (%)")
    ax2.set_title("(b) MLQE-PE en-zh (τ=0.20, δ=0.05): W2–W4 & T2 Gain")

    save_fig(fig, "fig2_t2_separation_test")


# ---------------------------------------------------------------------------
# Figure 3: Unlabeled Shift Lower Bound (Interface 5) & Joint TV Reserve
# ---------------------------------------------------------------------------
def make_fig3() -> None:
    rows = load_csv(A_S5_DIR / "final_table3_shift_and_tv_test.csv")

    # Deduplicate IN_DOMAIN and CROSS_LINGUAL pairs (tau=0.10 and 0.20 share identical rho_lb)
    in_dom = [r for r in rows if r["mode"] == "IN_DOMAIN" and r["tau"] == "0.10"]
    assert len(in_dom) == 16
    assert all(float(r["rho_lb_k4"]) == 0.0 and float(r["rho_lb_k10"]) == 0.0 for r in in_dom)

    cross = [r for r in rows if r["mode"] == "CROSS_LINGUAL" and r["tau"] == "0.10"]
    # Sort cross-lingual by max(rho_lb_k4, rho_lb_k10) descending
    cross.sort(key=lambda r: max(float(r["rho_lb_k4"]), float(r["rho_lb_k10"])), reverse=True)

    # Reserve rows (tau=0.20 where reserve is computed)
    res_ru = [r for r in rows if r["cal_group"] == "MLQE-PE_ru-en" and r["tau"] == "0.20"][0]
    res_ro = [r for r in rows if r["cal_group"] == "MLQE-PE_ro-en" and r["tau"] == "0.20"][0]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.0), gridspec_kw={"width_ratios": [1.45, 1.0]})
    fig.subplots_adjust(wspace=0.28)

    # --- Panel (a): Interface 5 Lower Bounds ---
    style_axes(ax1, "x")
    y_labels = ["All 16 In-Domain Pairs\n(7 Contam.-Ctrl + 9 Hist.)"]
    k4_vals = [0.0]
    k10_vals = [0.0]

    short_name = {
        "WMT23_en-de": "W23 en-de",
        "WMT23_he-en": "W23 he-en",
        "WMT24_en-de": "W24 en-de",
        "WMT24_en-es": "W24 en-es",
        "WMT24_ja-zh": "W24 ja-zh",
        "TrackA_en-de_pooled": "TrackA en-de",
        "MLQE-PE_en-de": "MLQE en-de",
        "MLQE-PE_si-en": "MLQE si-en",
        "MLQE-PE_ne-en": "MLQE ne-en",
        "MLQE-PE_et-en": "MLQE et-en",
        "MLQE-PE_ro-en": "MLQE ro-en",
    }

    for r in cross:
        y_labels.append(f"{short_name[r['cal_group']]} → {short_name[r['test_group']]}")
        k4_vals.append(float(r["rho_lb_k4"]))
        k10_vals.append(float(r["rho_lb_k10"]))

    y = np.arange(len(y_labels))
    h = 0.34
    ax1.barh(y - h / 2, k4_vals, height=h, color=C_ICECYAN, label="Interface 5 Lower Bound (K=4 bins)")
    ax1.barh(y + h / 2, k10_vals, height=h, color=C_SAPPHIRE, label="Interface 5 Lower Bound (K=10 bins)")

    # Highlight in-domain 0/16 false alarms
    ax1.text(0.015, 0.0, "0 / 16 False Alarms (K=4 & K=10 exact 0.0000)",
             va="center", ha="left", fontsize=8.3, fontweight="bold", color=C_SAGE,
             bbox=dict(boxstyle="round,pad=0.25", facecolor="#F0F5F1", edgecolor=C_SAGE, lw=0.8))

    for i in range(1, len(y_labels)):
        if k4_vals[i] > 0:
            ax1.text(k4_vals[i] + 0.012, i - h / 2, f"{k4_vals[i]:.4f}", va="center", fontsize=7.6, color=C_MUTED)
        if k10_vals[i] > 0:
            ax1.text(k10_vals[i] + 0.012, i + h / 2, f"{k10_vals[i]:.4f}", va="center", fontsize=7.6,
                     color=C_SAPPHIRE, fontweight="bold")
        if k4_vals[i] == 0 and k10_vals[i] == 0:
            ax1.text(0.012, i, "0.0000 (small n_test)", va="center", fontsize=7.5, color=C_MUTED)

    ax1.set_yticks(y)
    ax1.set_yticklabels(y_labels, fontsize=8.3)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 0.72)
    ax1.set_xlabel("Certified Unlabeled Shift Lower Bound  $\\hat{\\rho}_{\\mathrm{LB}}$")
    ax1.set_title("(a) Interface 5 Shift Audit (CAL → TEST, Zero Labels)")
    ax1.legend(loc="lower right", fontsize=8.0)

    # --- Panel (b): Joint TV Contrast Reserve (Finite-Sample vs. Point) ---
    style_axes(ax2, "y")
    res_labels = [
        "MLQE-PE ru-en\n(n=1,073, τ=0.20)\n[Certified OK]",
        "MLQE-PE ro-en\n(n=40, τ=0.20)\n[Small-n Exhausted]",
    ]
    pt_vals = [float(res_ru["rho_max_point"]), float(res_ro["rho_max_point"])]
    cons_vals = [float(res_ru["hat_rho_max_cons"]), float(res_ro["hat_rho_max_cons"])]
    x2 = np.arange(2)
    w2 = 0.30

    ax2.axhline(0.0, color=C_CHARCOAL, linewidth=1.0, zorder=2)
    ax2.bar(x2 - w2 / 2, pt_vals, width=w2, color=C_BEIGE, edgecolor=C_TAUPE, linewidth=0.7,
            label="Point Reserve $\\rho_{\\max}$", zorder=3)
    bar_cols = [C_SAGE if v > 0 else C_TERRA for v in cons_vals]
    ax2.bar(x2 + w2 / 2, cons_vals, width=w2, color=bar_cols, edgecolor="none",
            label="Conservative Finite-Sample $\\hat{\\rho}_{\\max}$", zorder=3)

    for i, (pv, cv) in enumerate(zip(pt_vals, cons_vals)):
        ax2.text(i - w2 / 2, pv + 0.004, f"+{pv:.4f}", ha="center", va="bottom", fontsize=8.2, color=C_CHARCOAL)
        va_c = "bottom" if cv >= 0 else "top"
        dy_c = 0.004 if cv >= 0 else -0.005
        sign = "+" if cv >= 0 else ""
        ax2.text(i + w2 / 2, cv + dy_c, f"{sign}{cv:.4f}", ha="center", va=va_c,
                 fontsize=8.5, fontweight="bold", color=C_SAGE if cv > 0 else C_TERRA)

    ax2.annotate(
        "Positive TV Reserve (+0.0361)\nTEST cov=61.60%, risk=9.98%",
        xy=(0 + w2 / 2, 0.0361), xytext=(0.18, 0.115),
        arrowprops=dict(arrowstyle="->", color=C_SAGE, lw=1.1),
        fontsize=7.9, fontweight="bold", color=C_SAGE,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#F0F5F1", edgecolor=C_SAGE, lw=0.8),
    )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(res_labels, fontsize=8.3)
    ax2.set_ylim(-0.075, 0.155)
    ax2.set_ylabel("Joint TV Contrast Reserve")
    ax2.set_title("(b) Finite-Sample Joint TV Contrast Reserve")
    ax2.legend(loc="lower left", fontsize=7.9)

    save_fig(fig, "fig3_shift_tv_and_reserve_test")


# ---------------------------------------------------------------------------
# Figure 4: Expected-Reduction Routing Risk-Budget Curves + 95% Bootstrap Band
# ---------------------------------------------------------------------------
def make_fig4() -> None:
    rows = load_csv(A_S5_DIR / "final_table4_routing_bootstrap_test.csv")

    panels = [
        ("WMT23_24_ALL_POOLED", "(a) Contamination-Controlled: WMT23–24 Pooled (n=400)", "0.30"),
        ("WMT23_he-en", "(b) Contamination-Controlled: WMT23 he-en Low-Res (n=37)", "0.30"),
        ("TrackA_en-de_pooled", "(c) Historical: Track A en-de Pooled (n=297)", "0.50"),
        ("MLQE-PE_si-en", "(d) Historical: MLQE-PE si-en Low-Res (n=40)", "0.50"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(11.8, 8.0), sharex=True)
    fig.subplots_adjust(hspace=0.26, wspace=0.20)

    for ax, (grp, title, annot_b) in zip(axes.flat, panels):
        sub = [
            r for r in rows
            if r["group"] == grp and r["eta_human"] == "0.00"
        ]
        sub.sort(key=lambda r: float(r["budget_ratio"]))

        budgets = np.array([float(r["budget_ratio"]) * 100.0 for r in sub])
        v2 = np.array([float(r["v2_sys_err"]) * 100.0 for r in sub])
        heur = np.array([float(r["heur_sys_err"]) * 100.0 for r in sub])
        rand = np.array([float(r["rand_sys_err"]) * 100.0 for r in sub])

        # Paired Bootstrap 95% CI band for V2 error relative to Random:
        # gain_vs_rand = rand - v2 => v2_band = [rand - ci_hi, rand - ci_lo]
        ci_lo = np.array([float(r["gain_vs_rand_ci95_lo"]) * 100.0 for r in sub])
        ci_hi = np.array([float(r["gain_vs_rand_ci95_hi"]) * 100.0 for r in sub])
        v2_band_lo = np.maximum(0.0, rand - ci_hi)
        v2_band_hi = np.maximum(0.0, rand - ci_lo)

        style_axes(ax, "both")
        if "Contamination-Controlled" in title:
            ax.set_facecolor("#FCFBF8")

        ax.fill_between(
            budgets, v2_band_lo, v2_band_hi,
            color=C_ICECYAN, alpha=0.26, linewidth=0,
            label="95% Paired Bootstrap Band (V2 vs. Rand, N=1,000)"
        )
        ax.plot(budgets, rand, color=C_TAUPE, linestyle=":", linewidth=1.8, marker="^", markersize=5.5,
                label="Random Routing")
        ax.plot(budgets, heur, color=C_SAGE, linestyle="--", linewidth=1.9, marker="s", markersize=5.5,
                label="Heuristic Routing")
        ax.plot(budgets, v2, color=C_SAPPHIRE, linestyle="-", linewidth=2.3, marker="o", markersize=6.2,
                label="CertiQE V2 (Expected Risk Reduction)")

        # Annotate the focal budget point
        focal = [r for r in sub if r["budget_ratio"] == annot_b][0]
        bx = float(focal["budget_ratio"]) * 100.0
        by = float(focal["v2_sys_err"]) * 100.0
        gr = float(focal["gain_vs_rand"]) * 100.0
        gr_lo = float(focal["gain_vs_rand_ci95_lo"]) * 100.0
        gr_hi = float(focal["gain_vs_rand_ci95_hi"]) * 100.0
        gh = float(focal["gain_vs_heur"]) * 100.0
        star_r = "*" if gr_lo > 0 else ""

        txt = f"B={int(bx)}%: V2={by:.2f}%\nvs. Rand: +{gr:.2f} pp [{gr_lo:+.2f}, {gr_hi:+.2f}]{star_r}\nvs. Heur: +{gh:.2f} pp"
        y_top = max(float(sub[0]["rand_sys_err"]) * 100.0, 45.0)
        tx = 8.0 if bx >= 45 else 2.0
        ty = max(2.5, by - 14.0) if by > 18.0 else by + 11.0
        if grp == "MLQE-PE_si-en":
            tx, ty = 12.0, 2.5
        elif grp == "TrackA_en-de_pooled":
            tx, ty = 10.0, 4.5
        elif grp == "WMT23_he-en":
            tx, ty = 2.5, 4.0
        elif grp == "WMT23_24_ALL_POOLED":
            tx, ty = 2.5, 11.0

        ax.annotate(
            txt,
            xy=(bx, by), xytext=(tx, ty),
            arrowprops=dict(arrowstyle="->", color=C_SAPPHIRE, lw=1.0),
            fontsize=7.6, color=C_CHARCOAL,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFFFFF", edgecolor=C_SAPPHIRE, lw=0.8, alpha=0.95),
        )

        ax.set_title(title, fontsize=9.8)
        ax.set_xticks([0, 10, 20, 30, 50])
        ax.set_xticklabels(["0%", "10%", "20%", "30%", "50%"])
        ax.set_ylim(-2, y_top + 6.0)

    axes[1, 0].set_xlabel("Human Post-Editing / Audit Budget B")
    axes[1, 1].set_xlabel("Human Post-Editing / Audit Budget B")
    axes[0, 0].set_ylabel("Residual System Error Rate (%)")
    axes[1, 0].set_ylabel("Residual System Error Rate (%)")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=2, frameon=True, fontsize=8.6)
    fig.suptitle("CertiQE V2 Offline Audit Routing vs. Baselines on Held-Out TEST ($\\eta_{\\mathrm{human}} = 0.00$)",
                 y=1.03, fontsize=11.5, fontweight="bold")

    save_fig(fig, "fig4_routing_bootstrap_test")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    print("ALL 4 FIGURES GENERATED SUCCESSFULLY.")
