#!/usr/bin/env python3
"""Figures for the cold, dew point and respiratory mortality analysis."""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

RES_P = os.path.join(os.environ.get("OUT_DIR", "results"), "w2_p4_04_master_results.json")
FIG_DIR = os.environ.get("FIG_DIR", "figures")
os.makedirs(FIG_DIR, exist_ok=True)

R = json.load(open(RES_P, encoding="utf-8"))

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.4,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

NAVY = "#1B365D"
TEAL = "#008080"
CRIMSON = "#B22222"
AMBER = "#D97706"
SLATE = "#475569"

p025 = R["sample"]["weather_summary"]["tmean_p025"]
p975 = R["sample"]["weather_summary"]["tmean_p975"]

# ============================================================================
# FIGURE 1: 4-Panel Cumulative 0-21d Exposure-Response Curves
# ============================================================================
fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.6))
panels = [
    ("pneu", "A. Pneumonia (J12–J18; N = 239,487)", NAVY, (0.88, 1.48)),
    ("clrd", "B. All Chronic Lower Respiratory (J40–J47; N = 70,421)", TEAL, (0.88, 1.72)),
    ("copd", "C. COPD (J44; N = 49,169)", AMBER, (0.88, 1.76)),
    ("asth", "D. Asthma (J45–J46; N = 12,203)", CRIMSON, (0.82, 2.38)),
]
for ax, (k, title, col, ylims) in zip(axes.flat, panels):
    d = R["dlnm_tmean"][k]
    x = np.array(d["curve"]["x"])
    rr = np.array(d["curve"]["rr"])
    lo = np.array(d["curve"]["lo"])
    hi = np.array(d["curve"]["hi"])
    ax.fill_between(x, lo, hi, color=col, alpha=0.17, linewidth=0)
    ax.plot(x, rr, color=col, lw=2.3)
    ax.axhline(1.0, color="#64748B", ls="--", lw=1.0)
    ax.axvline(d["mmt"], color="#334155", ls=":", lw=1.2)
    ax.axvline(p025, color="#2563EB", ls="-.", lw=0.9, alpha=0.65)
    ax.axvline(p975, color="#DC2626", ls="-.", lw=0.9, alpha=0.65)
    ax.set_title(title, pad=8)
    ax.set_xlabel("Daily Mean Ambient Temperature (°C)")
    ax.set_ylabel("Cumulative 0–21d Relative Risk (RR)")
    ax.set_ylim(*ylims)
    ax.grid(alpha=0.22, ls=":")
    box_txt = (
        f"MMT = {d['mmt']:.1f}°C | Cold AF = {d['af']['cold_total']['af_pct']:.1f}%\n"
        f"Cold (P2.5): RR {d['rr_cold']['rr']:.2f} ({d['rr_cold']['lo']:.2f}–{d['rr_cold']['hi']:.2f})\n"
        f"Heat (P97.5): RR {d['rr_heat']['rr']:.2f} ({d['rr_heat']['lo']:.2f}–{d['rr_heat']['hi']:.2f})"
    )
    ax.text(0.55, 0.96, box_txt, transform=ax.transAxes, ha="center", va="top", fontsize=8.3,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#CBD5E1", alpha=0.93))

plt.tight_layout(h_pad=2.2, w_pad=2.0)
plt.savefig(os.path.join(FIG_DIR, "Fig1_Respiratory_4Phenotype_DLNM_Curves.png"))
plt.close()

# ============================================================================
# FIGURE 2: (A) Dry-Cold Dew Point (Tdew) vs Tmean/Twb & (B) 0-21d Lag Kinetics
# ============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.2), gridspec_kw={"width_ratios": [1.12, 1.0]})

# Panel A: 3-Metric Cold Comparison (Tmean vs Twb vs Tdew Dry-Cold)
rows_a = [
    ("Asthma\n(J45–J46)", "asth"),
    ("All CLRD\n(J40–J47)", "clrd"),
    ("COPD\n(J44)", "copd"),
    ("Pneumonia\n(J12–J18)", "pneu"),
]
yp = np.arange(len(rows_a))[::-1]
for i, (lbl, k) in enumerate(rows_a):
    y0 = yp[i]
    tm = R["dlnm_tmean"][k]["rr_cold"]
    wb = R["dlnm_twb"][k]["rr_cold"]
    td = R["dlnm_tdew"][k]["rr_drycold"]
    ax1.errorbar(tm["rr"], y0 + 0.22, xerr=[[tm["rr"] - tm["lo"]], [tm["hi"] - tm["rr"]]],
                 fmt="o", color=NAVY, capsize=3.0, ms=5.5, lw=1.6, label="Ambient Temp (Tmean P2.5)" if i == 0 else None)
    ax1.errorbar(wb["rr"], y0, xerr=[[wb["rr"] - wb["lo"]], [wb["hi"] - wb["rr"]]],
                 fmt="s", color=TEAL, capsize=3.0, ms=5.2, lw=1.6, label="Wet-Bulb Temp (Twb P2.5)" if i == 0 else None)
    ax1.errorbar(td["rr"], y0 - 0.22, xerr=[[td["rr"] - td["lo"]], [td["hi"] - td["rr"]]],
                 fmt="D", color=CRIMSON, capsize=3.0, ms=5.5, lw=1.8, label="Dew point (Tdew P2.5)" if i == 0 else None)
    right_x = max(tm["hi"], wb["hi"], td["hi"]) + 0.04
    ax1.text(right_x, y0, f"{tm['rr']:.2f} / {td['rr']:.2f}", va="center", ha="left", fontsize=8.2, color="#1E293B")

ax1.axvline(1.0, color="#64748B", ls="--", lw=1.0)
ax1.set_yticks(yp)
ax1.set_yticklabels([r[0] for r in rows_a], fontsize=8.8)
ax1.set_xlim(0.92, 3.05)
ax1.set_xlabel("Cumulative 0–21d Relative Risk (95% CI)")
ax1.set_title("A. Cold estimates by temperature metric", pad=10, fontsize=9.8)
ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.0)
ax1.grid(axis="x", alpha=0.22, ls=":")

# Panel B: Lag-Response Curves for Extreme Cold (P2.5)
lag_specs = [
    ("asth", "Asthma (J45–J46) — Cold (P2.5)", CRIMSON, "-", 2.2),
    ("clrd", "All CLRD (J40–J47) — Cold (P2.5)", TEAL, "-", 2.2),
    ("copd", "COPD (J44) — Cold (P2.5)", AMBER, "--", 2.0),
    ("pneu", "Pneumonia (J12–J18) — Cold (P2.5)", NAVY, "-", 2.2),
]
ymin_l, ymax_l = 1.0, 1.0
for k, lbl, col, ls, lw in lag_specs:
    lg = R["dlnm_tmean"][k]["lag_cold"]
    xl, yl = np.array(lg["lag"]), np.array(lg["rr"])
    ymin_l = min(ymin_l, float(yl.min()))
    ymax_l = max(ymax_l, float(yl.max()))
    ax2.plot(xl, yl, color=col, ls=ls, lw=lw, label=lbl)
ax2.axhline(1.0, color="#64748B", ls=":", lw=1.0)
ax2.set_xlim(0, 21)
ax2.set_xticks([0, 3, 7, 14, 21])
ax2.set_ylim(max(0.92, ymin_l - 0.015), ymax_l + 0.025)
ax2.set_xlabel("Lag After Extreme Cold Exposure (Days)")
ax2.set_ylabel("Lag-Specific Relative Risk (RR per Day)")
ax2.set_title("B. Lag-specific estimates for cold", pad=10, fontsize=9.8)
ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.2)
ax2.grid(alpha=0.22, ls=":")

plt.tight_layout(w_pad=2.3)
plt.savefig(os.path.join(FIG_DIR, "Fig2_DewPoint_DryCold_and_LagKinetics.png"))
plt.close()

# ============================================================================
# FIGURE 3: 3-Era Pandemic Regime Shift (Pre-COVID vs COVID vs Post-COVID)
# ============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.4))

eras = [
    ("era_pre",  "Pre-pandemic\n(2014–2019)", NAVY, "o"),
    ("era_cov",  "Pandemic\n(2020–2022)", TEAL, "s"),
    ("era_post", "Post-pandemic\n(2023–2024)", CRIMSON, "D"),
]
phenos_e = [("pneu", "Pneumonia\n(J12–J18)"), ("clrd", "All CLRD\n(J40–J47)"), ("copd", "COPD\n(J44)"), ("asth", "Asthma\n(J45–J46)")]

# Panel A: Cold Mortality Collapse & Rebound
x_base = np.arange(len(phenos_e))
offsets = [-0.24, 0.0, 0.24]
for (ek, elbl, col, mk), off in zip(eras, offsets):
    rrs = [R["era_shift"][pk][ek]["rr_cold"]["rr"] for pk, _ in phenos_e]
    los = [R["era_shift"][pk][ek]["rr_cold"]["lo"] for pk, _ in phenos_e]
    his = [R["era_shift"][pk][ek]["rr_cold"]["hi"] for pk, _ in phenos_e]
    ax1.errorbar(x_base + off, rrs, yerr=[[r - l for r, l in zip(rrs, los)], [h - r for r, h in zip(rrs, his)]],
                 fmt=mk, color=col, capsize=3.5, ms=6.5, lw=1.8, label=elbl.replace("\n", " "))
    for xb, r_v, h_v in zip(x_base + off, rrs, his):
        ax1.text(xb, h_v + 0.07, f"{r_v:.2f}", ha="center", va="bottom", fontsize=7.6, color=col, fontweight="bold")

ax1.axhline(1.0, color="#64748B", ls="--", lw=1.0)
ax1.set_xticks(x_base)
ax1.set_xticklabels([p[1] for p in phenos_e], fontsize=8.8)
ax1.set_ylim(0.55, 4.68)
ax1.set_ylabel("Cumulative 0–21d Extreme Cold RR (P2.5, 95% CI)")
ax1.set_title("A. Cold estimates by calendar period", pad=10, fontsize=9.8)
ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.1)
ax1.grid(axis="y", alpha=0.22, ls=":")

# Panel B: Clinical Effect Modification (Cold Tmean vs Dry-Cold Tdew)
sub_rows = [
    ("CLRD: Age <75y (Tdew)",       "clrd_lt75",   "tdew_drycold", CRIMSON),
    ("CLRD: Age >=75y (Tdew)",      "clrd_ge75",   "tdew_drycold", CRIMSON),
    ("CLRD: Out-of-Hospital (Tdew)","clrd_ooh",    "tdew_drycold", NAVY),
    ("CLRD: In-Hospital (Tdew)",    "clrd_hosp",   "tdew_drycold", NAVY),
    ("CLRD: Female (Tdew)",         "clrd_fem",    "tdew_drycold", TEAL),
    ("CLRD: Male (Tdew)",           "clrd_male",   "tdew_drycold", TEAL),
    ("Pneumonia: Out-of-Hospital (Tdew)",    "pneu_ooh",    "tdew_drycold", AMBER),
    ("Pneumonia: In-Hospital (Tdew)",        "pneu_hosp",   "tdew_drycold", AMBER),
    ("Pneumonia: Age <75y (Tmean Cold)",     "pneu_lt75",   "tmean_cold",   NAVY),
    ("Pneumonia: Age >=75y (Tmean Cold)",    "pneu_ge75",   "tmean_cold",   NAVY),
]
y_sr = np.arange(len(sub_rows))[::-1]
for yi, (lbl, sk, fld, col) in zip(y_sr, sub_rows):
    d = R["subgroups"][sk][fld]
    ax2.errorbar(d["rr"], yi, xerr=[[d["rr"] - d["lo"]], [d["hi"] - d["rr"]]],
                 fmt="o", color=col, capsize=3.0, ms=5.6, lw=1.6)
    ax2.text(1.03, yi, f"{d['rr']:.2f} ({d['lo']:.2f}–{d['hi']:.2f})",
             transform=ax2.get_yaxis_transform(), va="center", ha="left", fontsize=8.0, color="#1E293B")
ax2.axvline(1.0, color="#64748B", ls="--", lw=1.0)
ax2.axhline(3.5, color="#CBD5E1", ls="-", lw=0.9)
ax2.set_yticks(y_sr)
ax2.set_yticklabels([r[0] for r in sub_rows], fontsize=8.3)
ax2.set_xscale("log")
ax2.set_xlim(0.75, 3.60)
ax2.set_xticks([0.8, 1.0, 1.25, 1.5, 2.0, 3.0])
ax2.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
ax2.xaxis.set_minor_formatter(mticker.NullFormatter())
ax2.set_xlabel("Cumulative 0–21d Relative Risk (Log Scale, 95% CI)")
ax2.set_title("B. Subgroup estimates", pad=10, fontsize=9.8)
ax2.grid(axis="x", alpha=0.22, ls=":")

plt.tight_layout(w_pad=2.5)
fig.subplots_adjust(right=0.87)
plt.savefig(os.path.join(FIG_DIR, "Fig3_COVIDRegimeShift_and_SubgroupModifiers.png"))
plt.close()

# ============================================================================
# FIGURE 4: 17-Province DerSimonian-Laird Meta-Analysis Forest Plots
# ============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 6.4))
for ax, mkey, title, col in [
    (ax1, "pneu_cold_tmean",   "A. Pneumonia — Extreme Cold (Tmean P2.5)", NAVY),
    (ax2, "clrd_drycold_tdew", "B. All CLRD — Low dew point (Tdew P2.5)", CRIMSON),
]:
    m = R["meta_17prov"][mkey]
    provs = sorted(m["provinces"], key=lambda r: r["rr"], reverse=True)
    yp = np.arange(len(provs))[::-1] + 1.4
    for y0, pr in zip(yp, provs):
        ax.errorbar(pr["rr"], y0, xerr=[[pr["rr"] - pr["lo"]], [pr["hi"] - pr["rr"]]],
                    fmt="o", color=col, capsize=2.8, ms=4.8, lw=1.3, alpha=0.86)
    ax.errorbar(m["pooled_rr"], 0.0, xerr=[[m["pooled_rr"] - m["lo"]], [m["hi"] - m["pooled_rr"]]],
                fmt="D", color="#0F172A", capsize=4.0, ms=7.2, lw=2.2)
    ax.text(m["hi"] * 1.06, 0.0, f"{m['pooled_rr']:.3f} ({m['lo']:.3f}–{m['hi']:.3f})",
            va="center", ha="left", fontsize=8.3, fontweight="bold", color="#0F172A")
    ax.axhline(0.75, color="#CBD5E1", ls="-", lw=0.9)
    ax.axvline(1.0, color="#64748B", ls="--", lw=1.0)
    ax.axvline(m["pooled_rr"], color="#0F172A", ls=":", lw=1.0, alpha=0.75)
    ax.set_yticks(list(yp) + [0.0])
    ax.set_yticklabels([f"{pr['prov']} (n={pr['n']:,})" for pr in provs] + ["Pooled DL-RE"], fontsize=8.1)
    ax.set_xscale("log")
    ax.set_xlim(0.45, 4.20)
    ax.set_xticks([0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0])
    ax.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax.set_xlabel("Province-Specific 0–21d Relative Risk (Log Scale, 95% CI)")
    ax.set_title(f"{title}\n(k = {m['k']} provinces | Pooled RR = {m['pooled_rr']:.3f} | I² = {m['i2']:.1f}%, p_het = {m['p_het']:.3f})", pad=10, fontsize=9.8)
    ax.grid(axis="x", alpha=0.22, ls=":")

plt.tight_layout(w_pad=2.2)
plt.savefig(os.path.join(FIG_DIR, "Fig4_17Province_MetaAnalysis_Forest.png"))
plt.close()
print("[OK] Generated all 4 300-DPI Figures in", FIG_DIR)
