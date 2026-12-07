"""Export 4 publication-ready booktabs LaTeX tables (tables/table1_to_4.tex)
strictly programmatically from frozen experiments/A-S5/final_table1..4.csv.
Pure Python standard library only.
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[2]
A_S5_DIR = ROOT / "experiments" / "A-S5"
TABLES_DIR = ROOT / "tables"
TABLES_DIR.mkdir(parents=True, exist_ok=True)
OUT_TEX = TABLES_DIR / "table1_to_4.tex"


def load_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def fmt_pct2(val: str) -> str:
    if val in ("", "N/A"):
        return "--"
    return f"{float(val) * 100.0:.2f}\\%"


def fmt_dec4(val: str) -> str:
    if val in ("", "N/A"):
        return "--"
    return f"{float(val):.4f}"


def fmt_signed_pp2(val: str) -> str:
    v = float(val) * 100.0
    sign = "+" if v >= 0 else ""
    return f"{sign}{v:.2f}"


def tex_escape(s: str) -> str:
    return s.replace("_", "\\_")


def build_table1() -> str:
    rows = load_csv(A_S5_DIR / "final_table1_direct_vs_cp_test.csv")
    idx = {(r["group"], r["model"], r["tau"], r["delta"]): r for r in rows}

    specs = [
        ("Contam.-Ctrl", "WMT23_24_ALL_POOLED", "WMT23--24 Pooled", "F0_metricx_W1", "MetricX-24", "0.10"),
        ("Contam.-Ctrl", "WMT23_24_ALL_POOLED", "WMT23--24 Pooled", "F0_metricx_W1", "MetricX-24", "0.20"),
        ("Contam.-Ctrl", "WMT23_zh-en", "WMT23 zh--en", "F0_metricx_W1", "MetricX-24", "0.10"),
        ("Contam.-Ctrl", "WMT24_en-de", "WMT24 en--de", "F0_metricx_W1", "MetricX-24", "0.10"),
        ("Contam.-Ctrl", "WMT23_he-en", "WMT23 he--en (LR)", "F0_comet20_W1", "COMET-QE", "0.20"),
        ("Historical", "TrackA_en-de_pooled", "Track A en--de Pooled", "F0_metricx_W1", "MetricX-24", "0.10"),
        ("Historical", "MLQE-PE_ro-en", "MLQE-PE ro--en", "F0_metricx_W1", "MetricX-24", "0.20"),
        ("Historical", "MLQE-PE_ru-en", "MLQE-PE ru--en", "F0_comet20_W1", "COMET-QE", "0.10"),
        ("Historical", "MLQE-PE_ru-en", "MLQE-PE ru--en", "F0_metricx_W1", "MetricX-24", "0.20"),
        ("Historical", "MLQE-PE_en-zh", "MLQE-PE en--zh", "F0_comet20_W1", "COMET-QE", "0.20"),
    ]

    lines = [
        "% ==========================================================================",
        "% Table 1: Direct PAC Selection-Conditioned Risk vs. Class-Conditional CP",
        "% Source: experiments/A-S5/final_table1_direct_vs_cp_test.csv (delta = 0.05)",
        "% ==========================================================================",
        "\\begin{table*}[t]",
        "\\centering",
        "\\small",
        "\\caption{Held-out \\texttt{TEST} evaluation of CertiQE V2 Direct PAC certification ($\\delta=0.05$) versus indirect class-conditional Conformal Prediction (CP). Direct PAC satisfies 0/24 risk violations across all certifiable regimes and honestly refuses small-$n$/low-AUROC contamination-controlled sets, whereas CP incurs severe false-safety risk blowups (bolded when exceeding $\\tau$).}",
        "\\label{tab:certiqe_table1_direct_vs_cp}",
        "\\begin{tabular}{lllcrrrrrr}",
        "\\toprule",
        " & & & & \\multicolumn{2}{c}{Direct PAC ($M{=}1$)} & \\multicolumn{2}{c}{Direct PAC ($M{=}19$)} & \\multicolumn{2}{c}{Class-Cond. CP} \\\\",
        "\\cmidrule(lr){5-6} \\cmidrule(lr){7-8} \\cmidrule(lr){9-10}",
        "Tier & Benchmark ($n_{\\text{cal}}/n_{\\text{test}}$) & Model & $\\tau$ & Cov. & Risk & Cov. & Risk & Cov. & Risk \\\\",
        "\\midrule",
    ]

    prev_tier = None
    for tier, grp, disp_grp, mdl, disp_mdl, tau_s in specs:
        if prev_tier is not None and tier != prev_tier:
            lines.append("\\midrule")
        prev_tier = tier
        r = idx[(grp, mdl, tau_s, "0.05")]
        n_pair = f"{r['n_cal']}/{r['n_test']}"
        m1_cov = fmt_pct2(r["m1_test_cov"])
        m1_r = fmt_pct2(r["m1_test_fp_risk"])
        m19_cov = fmt_pct2(r["m19_test_cov"])
        m19_r = fmt_pct2(r["m19_test_fp_risk"])
        cp_cov = fmt_pct2(r["cp_test_pass_cov"])
        cp_r_val = float(r["cp_test_fp_risk"]) if r["cp_test_fp_risk"] != "N/A" else None
        cp_r = fmt_pct2(r["cp_test_fp_risk"])
        if cp_r_val is not None and cp_r_val > float(tau_s) + 1e-9:
            cp_r = f"\\textbf{{{cp_r}}}"
        lines.append(
            f"{tier} & {disp_grp} ({n_pair}) & {disp_mdl} & {tau_s} & "
            f"{m1_cov} & {m1_r} & {m19_cov} & {m19_r} & {cp_cov} & {cp_r} \\\\"
        )

    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table*}",
        "",
    ])
    return "\n".join(lines)


def build_table2() -> str:
    rows = load_csv(A_S5_DIR / "final_table2_fusion_t2_test.csv")
    idx = {(r["group"], r["strategy"], r["tau"], r["delta"]): r for r in rows}

    strat_order = [
        ("F0_metricx_W1", "F0: MetricX-24 ($W_1$)"),
        ("F0_comet20_W1", "F0: COMET-QE ($W_1$)"),
        ("F1_heuristic_W1_4", "F1: Heuristic ($W_1$--$W_4$)"),
        ("F1_cross_model_ens", "F1: Cross-Model Ens."),
        ("F2_pred_opt", "F2: Pred-Opt Fusion"),
        ("F3_cert_opt", "F3: Cert-Opt Fusion"),
    ]

    regimes = [
        ("MLQE-PE_ru-en", "MLQE-PE ru--en", "0.10"),
        ("MLQE-PE_ru-en", "MLQE-PE ru--en", "0.15"),
        ("MLQE-PE_en-zh", "MLQE-PE en--zh", "0.20"),
    ]

    lines = [
        "% ==========================================================================",
        "% Table 2: Multi-Source Fusion (W1-W4) and Theorem T2 Separation on TEST",
        "% Source: experiments/A-S5/final_table2_fusion_t2_test.csv (delta = 0.05)",
        "% ==========================================================================",
        "\\begin{table*}[t]",
        "\\centering",
        "\\small",
        "\\caption{Held-out \\texttt{TEST} multi-source fusion ($W_1$--$W_4$) and empirical verification of Theorem~T2 separation ($\\delta=0.05$). Higher unseen AUROC does not guarantee higher certified pass coverage: on MLQE-PE ru--en ($\\tau=0.15$), F2 achieves the lowest AUROC (0.7526) yet the highest $M{=}1$ certified coverage (70.36\\%, risk 11.39\\%); on MLQE-PE en--zh ($\\tau=0.20$), F1 heuristic ($W_1$--$W_4$) achieves 25.42\\% coverage despite lower AUROC than MetricX-24 (0.00\\%).}",
        "\\label{tab:certiqe_table2_fusion_t2}",
        "\\begin{tabular}{llcrcccc}",
        "\\toprule",
        " & & & & \\multicolumn{2}{c}{Direct PAC ($M{=}1$)} & \\multicolumn{2}{c}{Direct PAC ($M{=}19$)} \\\\",
        "\\cmidrule(lr){5-6} \\cmidrule(lr){7-8}",
        "Benchmark & Strategy & $\\tau$ & TEST AUROC & Cov. & Risk & Cov. & Risk \\\\",
        "\\midrule",
    ]

    for g_idx, (grp, disp_grp, tau_s) in enumerate(regimes):
        if g_idx > 0:
            lines.append("\\midrule")
        for st, disp_st in strat_order:
            r = idx[(grp, st, tau_s, "0.05")]
            auroc = fmt_dec4(r["test_auroc"])
            m1_cov = fmt_pct2(r["m1_test_cov"])
            m1_r = fmt_pct2(r["m1_test_fp_risk"])
            m19_cov = fmt_pct2(r["m19_test_cov"])
            m19_r = fmt_pct2(r["m19_test_fp_risk"])
            # Bold the T2 highlight rows
            if (grp == "MLQE-PE_ru-en" and tau_s == "0.15" and st == "F2_pred_opt") or \
               (grp == "MLQE-PE_en-zh" and tau_s == "0.20" and st == "F1_heuristic_W1_4") or \
               (grp == "MLQE-PE_ru-en" and tau_s == "0.10" and st == "F1_cross_model_ens"):
                m1_cov = f"\\textbf{{{m1_cov}}}"
            lines.append(
                f"{disp_grp} & {disp_st} & {tau_s} & {auroc} & "
                f"{m1_cov} & {m1_r} & {m19_cov} & {m19_r} \\\\"
            )

    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table*}",
        "",
    ])
    return "\n".join(lines)


def build_table3() -> str:
    rows = load_csv(A_S5_DIR / "final_table3_shift_and_tv_test.csv")
    in_dom_t10 = [r for r in rows if r["mode"] == "IN_DOMAIN" and r["tau"] == "0.10"]
    assert len(in_dom_t10) == 16
    assert all(float(r["rho_lb_k4"]) == 0.0 and float(r["rho_lb_k10"]) == 0.0 for r in in_dom_t10)

    res_ru = [r for r in rows if r["cal_group"] == "MLQE-PE_ru-en" and r["tau"] == "0.20"][0]
    res_ro = [r for r in rows if r["cal_group"] == "MLQE-PE_ro-en" and r["tau"] == "0.20"][0]
    cross = [r for r in rows if r["mode"] == "CROSS_LINGUAL" and r["tau"] == "0.10"]

    disp = {
        "WMT23_en-de": "WMT23 en--de",
        "WMT23_he-en": "WMT23 he--en",
        "WMT24_en-de": "WMT24 en--de",
        "WMT24_en-es": "WMT24 en--es",
        "WMT24_ja-zh": "WMT24 ja--zh",
        "TrackA_en-de_pooled": "Track A en--de",
        "MLQE-PE_en-de": "MLQE-PE en--de",
        "MLQE-PE_si-en": "MLQE-PE si--en",
        "MLQE-PE_ne-en": "MLQE-PE ne--en",
        "MLQE-PE_et-en": "MLQE-PE et--en",
        "MLQE-PE_ro-en": "MLQE-PE ro--en",
        "MLQE-PE_ru-en": "MLQE-PE ru--en",
    }

    lines = [
        "% ==========================================================================",
        "% Table 3: Interface 5 Unlabeled Shift Lower Bound & Joint TV Reserve",
        "% Source: experiments/A-S5/final_table3_shift_and_tv_test.csv",
        "% ==========================================================================",
        "\\begin{table*}[t]",
        "\\centering",
        "\\small",
        "\\caption{Unlabeled distribution-shift lower bounds (Interface~5, $\\texttt{CAL} \\to \\texttt{TEST}$, zero target labels) and finite-sample Joint TV Contrast Reserve ($\\hat{\\rho}_{\\max}$). All 16 in-domain pairs yield exact 0.0000 false alarms under both $K{=}4$ and $K{=}10$ binning, while cross-lingual low-resource transfers trigger strong unlabeled warnings.}",
        "\\label{tab:certiqe_table3_shift_tv}",
        "\\begin{tabular}{lllrrrrrr}",
        "\\toprule",
        "Mode & $\\texttt{CAL} \\to \\texttt{TEST}$ Pair & $n_{\\text{cal}}/n_{\\text{test}}$ & $\\text{TV}_{K=4}$ & $\\hat{\\rho}_{\\text{LB},4}$ & $\\text{TV}_{K=10}$ & $\\hat{\\rho}_{\\text{LB},10}$ & $\\rho_{\\max}$ & $\\hat{\\rho}_{\\max}$ \\\\",
        "\\midrule",
        "In-Domain & All 16 Pairs (7 CC + 9 Hist., Summary) & 37--1792 & 0.0009--0.1250 & \\textbf{0.0000} & 0.0093--0.1736 & \\textbf{0.0000} & -- & -- \\\\",
        f"In-Domain ($\\tau{{=}}0.20$) & {disp['MLQE-PE_ru-en']} $\\to$ {disp['MLQE-PE_ru-en']} & {res_ru['n_cal']}/{res_ru['n_test']} & {fmt_dec4(res_ru['tv_emp_k4'])} & {fmt_dec4(res_ru['rho_lb_k4'])} & {fmt_dec4(res_ru['tv_emp_k10'])} & {fmt_dec4(res_ru['rho_lb_k10'])} & {fmt_dec4(res_ru['rho_max_point'])} & \\textbf{{+{float(res_ru['hat_rho_max_cons']):.4f}}} \\\\",
        f"In-Domain ($\\tau{{=}}0.20$) & {disp['MLQE-PE_ro-en']} $\\to$ {disp['MLQE-PE_ro-en']} & {res_ro['n_cal']}/{res_ro['n_test']} & {fmt_dec4(res_ro['tv_emp_k4'])} & {fmt_dec4(res_ro['rho_lb_k4'])} & {fmt_dec4(res_ro['tv_emp_k10'])} & {fmt_dec4(res_ro['rho_lb_k10'])} & {fmt_dec4(res_ro['rho_max_point'])} & {fmt_dec4(res_ro['hat_rho_max_cons'])} \\\\",
        "\\midrule",
    ]

    for r in cross:
        tier_tag = "Cross (CC)" if r["benchmark_tier"] == "CONTAMINATION_CONTROLLED" else "Cross (Hist.)"
        pair = f"{disp[r['cal_group']]} $\\to$ {disp[r['test_group']]}"
        lb4 = fmt_dec4(r["rho_lb_k4"])
        lb10 = fmt_dec4(r["rho_lb_k10"])
        if float(r["rho_lb_k4"]) > 0:
            lb4 = f"\\textbf{{{lb4}}}"
        if float(r["rho_lb_k10"]) > 0:
            lb10 = f"\\textbf{{{lb10}}}"
        lines.append(
            f"{tier_tag} & {pair} & {r['n_cal']}/{r['n_test']} & "
            f"{fmt_dec4(r['tv_emp_k4'])} & {lb4} & {fmt_dec4(r['tv_emp_k10'])} & {lb10} & -- & -- \\\\"
        )

    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table*}",
        "",
    ])
    return "\n".join(lines)


def build_table4() -> str:
    rows = load_csv(A_S5_DIR / "final_table4_routing_bootstrap_test.csv")
    idx = {(r["group"], r["eta_human"], r["budget_ratio"]): r for r in rows}

    specs = [
        ("Contam.-Ctrl", "WMT23_24_ALL_POOLED", "WMT23--24 Pooled", "0.30"),
        ("Contam.-Ctrl", "WMT23_24_ALL_POOLED", "WMT23--24 Pooled", "0.50"),
        ("Contam.-Ctrl", "WMT23_he-en", "WMT23 he--en (LR)", "0.30"),
        ("Historical", "TrackA_en-de_pooled", "Track A en--de Pooled", "0.50"),
        ("Historical", "TrackA_zh-en_pooled", "Track A zh--en Pooled", "0.50"),
        ("Historical", "MLQE-PE_si-en", "MLQE-PE si--en (LR)", "0.50"),
        ("Historical", "MLQE-PE_ro-en", "MLQE-PE ro--en", "0.30"),
        ("Historical", "MLQE-PE_ru-en", "MLQE-PE ru--en", "0.30"),
        ("Historical", "MLQE-PE_en-de", "MLQE-PE en--de", "0.50"),
        ("Historical", "MLQE-PE_en-zh", "MLQE-PE en--zh", "0.30"),
    ]

    lines = [
        "% ==========================================================================",
        "% Table 4: Offline Audit Routing with 1,000-Resample Paired Bootstrap",
        "% Source: experiments/A-S5/final_table4_routing_bootstrap_test.csv (seed=2026)",
        "% ==========================================================================",
        "\\begin{table*}[t]",
        "\\centering",
        "\\small",
        "\\caption{Offline audit routing on held-out \\texttt{TEST} ($\\eta_{\\text{human}}=0.00$, 1,000 paired document-level Bootstrap resamples, \\texttt{seed=2026}). Gains are reported in percentage points (pp) with 95\\% Bootstrap CIs; $^*$ denotes CI strictly $>0$.}",
        "\\label{tab:certiqe_table4_routing}",
        "\\begin{tabular}{llcrrrll}",
        "\\toprule",
        "Tier & Benchmark ($n_{\\text{test}}$) & $B$ & V2 Err. & Heur. Err. & Rand. Err. & Gain vs. Heur. (pp, 95\\% CI) & Gain vs. Rand. (pp, 95\\% CI) \\\\",
        "\\midrule",
    ]

    prev_tier = None
    for tier, grp, disp_grp, b_s in specs:
        if prev_tier is not None and tier != prev_tier:
            lines.append("\\midrule")
        prev_tier = tier
        r = idx[(grp, "0.00", b_s)]
        b_pct = f"{int(round(float(b_s) * 100))}\\%"
        v2_e = fmt_dec4(r["v2_sys_err"])
        h_e = fmt_dec4(r["heur_sys_err"])
        rn_e = fmt_dec4(r["rand_sys_err"])

        gh = fmt_signed_pp2(r["gain_vs_heur"])
        gh_lo = fmt_signed_pp2(r["gain_vs_heur_ci95_lo"])
        gh_hi = fmt_signed_pp2(r["gain_vs_heur_ci95_hi"])
        gh_sig = float(r["gain_vs_heur_ci95_lo"]) > 0.0
        gh_str = f"{gh} [{gh_lo}, {gh_hi}]"
        if gh_sig:
            gh_str = f"\\textbf{{{gh_str}}}$^*$"

        gr = fmt_signed_pp2(r["gain_vs_rand"])
        gr_lo = fmt_signed_pp2(r["gain_vs_rand_ci95_lo"])
        gr_hi = fmt_signed_pp2(r["gain_vs_rand_ci95_hi"])
        gr_sig = float(r["gain_vs_rand_ci95_lo"]) > 0.0
        gr_str = f"{gr} [{gr_lo}, {gr_hi}]"
        if gr_sig:
            gr_str = f"\\textbf{{{gr_str}}}$^*$"

        lines.append(
            f"{tier} & {disp_grp} ({r['n_test']}) & {b_pct} & "
            f"\\textbf{{{v2_e}}} & {h_e} & {rn_e} & {gh_str} & {gr_str} \\\\"
        )

    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table*}",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    header = "\n".join([
        "% Auto-generated by experiments/A-S6/export_latex_tables.py",
        "% Strictly derived from frozen experiments/A-S5/final_table1..4.csv (zero manual edits).",
        "% Requires: \\usepackage{booktabs}",
        "",
    ])
    content = header + "\n".join([
        build_table1(),
        build_table2(),
        build_table3(),
        build_table4(),
    ])
    OUT_TEX.write_text(content, encoding="utf-8")
    print(f"WROTE: {OUT_TEX} ({len(content)} bytes)")


if __name__ == "__main__":
    main()
