#!/usr/bin/env python3
"""Time-stratified case-crossover DLNM: air, dew-point and wet-bulb temperature and respiratory mortality."""
import os, sys, json, warnings
import numpy as np
import pandas as pd
from scipy.stats import norm

warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p4_dlnm_tscc_core import (
    SIDO_NAMES, build_crossbasis_panel, fit_conditional_poisson_tscc,
    eval_dlnm_cumulative, eval_dlnm_lag_slice, calc_attributable_fraction_mc,
    dersimonian_laird_meta, calc_evalue_rr
)

MORT_P = os.environ["MDIS_MORTALITY_PARQUET"]
WEATH_P = os.environ["WEATHER_PANEL_PARQUET"]
OUT_DIR = os.environ.get("OUT_DIR", "results")
os.makedirs(OUT_DIR, exist_ok=True)

# 1. Load weather & compute exact Magnus-Tetens Dew Point (Tdew)
w = pd.read_parquet(WEATH_P)
w = w[(w["year"] >= 2014) & (w["year"] <= 2024)].sort_values(["sido", "date"]).reset_index(drop=True)
w["stratum_id"] = pd.factorize(list(zip(w["sido"], w["year"], w["month"], w["dow"])))[0]

# Compute Tdew from tmean & rh (Magnus-Tetens formula, a=17.625, b=243.04)
if "tdew" not in w.columns:
    rh_c = np.clip(w["rh"].values, 1.0, 100.0)
    gamma = np.log(rh_c / 100.0) + (17.625 * w["tmean"].values) / (243.04 + w["tmean"].values)
    w["tdew"] = (243.04 * gamma) / (17.625 - gamma)

p05_tdew = w.groupby("sido")["tdew"].transform(lambda s: np.percentile(s, 5))
p95_dtr = w.groupby("sido")["dtr"].transform(lambda s: np.percentile(s, 95))
w["dry_cold"] = (w["tdew"] <= p05_tdew).astype(float)
w["cold_spell"] = (w["cs_p05_2d"] == 1).astype(float)
w["temp_plunge5"] = (w["tmean_change24"] <= -5.0).astype(float)
w["high_dtr"] = (w["dtr"] >= p95_dtr).astype(float)
w["comp_hw_tn"] = ((w["hw_p95_2d"] == 1) & (w["tropical_night"] == 1)).astype(float)
for sh in ["dry_cold", "cold_spell", "temp_plunge5", "high_dtr", "comp_hw_tn"]:
    w[f"{sh}_02"] = w.groupby("sido")[sh].transform(lambda s: s.rolling(3, min_periods=1).max())

# Era flags on weather panel
w["era_pre"] = (w["year"] <= 2019)
w["era_cov"] = (w["year"] >= 2020) & (w["year"] <= 2022)
w["era_post"] = (w["year"] >= 2023)

# 2. Load 2014-2024 Respiratory deaths (Pneumonia J12-J18 & CLRD J40-J47)
cols_m = ["연도", "사망연월일", "사망자주소행정구역시도코드", "사망원인1코드", "사망장소코드", "교육정도코드", "성별코드", "사망각세연령(결측값999포함)"]
m = pd.read_parquet(MORT_P, columns=cols_m)
m["yr"] = pd.to_numeric(m["연도"], errors="coerce")
m = m[(m["yr"] >= 2014) & (m["yr"] <= 2024)].copy()
c1 = m["사망원인1코드"].astype(str).str.strip().str.upper()

m["sub_pneu"] = c1.str.match(r"^J1[2-8]")
m["sub_clrd"] = c1.str.match(r"^J4[0-7]")
m["sub_copd"] = c1.str.match(r"^J44")
m["sub_asth"] = c1.str.match(r"^J4[56]")
m = m[m["sub_pneu"] | m["sub_clrd"]].copy()

m["sido"] = pd.to_numeric(m["사망자주소행정구역시도코드"], errors="coerce")
m = m[m["sido"].isin(SIDO_NAMES.keys())].copy()
m["sido"] = m["sido"].astype(int)
m["date_int"] = pd.to_numeric(m["사망연월일"].astype(str).str.slice(0, 8), errors="coerce")
m = m[m["date_int"].notna()].copy()
m["date_int"] = m["date_int"].astype(int)
m["age"] = pd.to_numeric(m["사망각세연령(결측값999포함)"], errors="coerce")
m.loc[m["age"] >= 999, "age"] = np.nan
m["old75"] = m["age"] >= 75
m["female"] = pd.to_numeric(m["성별코드"], errors="coerce") == 2
plc = pd.to_numeric(m["사망장소코드"], errors="coerce")
m["ooh"] = (plc != 2) & plc.notna()
edu = pd.to_numeric(m["교육정도코드"], errors="coerce")
m["edu_low"] = edu.isin([1, 2, 3])
m["edu_high"] = edu.isin([4, 6, 7])

print(f"=== LINKED RESPIRATORY DEATHS (2014-2024): N={len(m):,} ===")
pheno_meta = [
    ("sub_pneu", "pneu", "Pneumonia (J12–J18)"),
    ("sub_clrd", "clrd", "All Chronic Lower Respiratory (J40–J47)"),
    ("sub_copd", "copd", "COPD (J44)"),
    ("sub_asth", "asth", "Asthma (J45–J46)"),
]
desc = {}
for col, key, nm in pheno_meta:
    sub = m[m[col]]
    ed_den = int(sub["edu_low"].sum() + sub["edu_high"].sum())
    d = {
        "label": nm, "n_linked": int(len(sub)),
        "mean_age": float(sub["age"].mean()), "sd_age": float(sub["age"].std()),
        "pct_age75": float(sub["old75"].mean() * 100),
        "pct_female": float(sub["female"].mean() * 100),
        "pct_ooh": float(sub["ooh"].mean() * 100),
        "pct_edu_low": float((sub["edu_low"].sum() / ed_den) * 100) if ed_den > 0 else np.nan,
        "n_pre": int((sub["yr"] <= 2019).sum()),
        "n_cov": int(((sub["yr"] >= 2020) & (sub["yr"] <= 2022)).sum()),
        "n_post": int((sub["yr"] >= 2023).sum()),
    }
    desc[key] = d
    print(f"  {nm:40s}: N={d['n_linked']:>7,} | Age={d['mean_age']:.1f} | Fem={d['pct_female']:.1f}% | OOH={d['pct_ooh']:.1f}% | Pre/Cov/Post={d['n_pre']:,}/{d['n_cov']:,}/{d['n_post']:,}")

def agg_count(mask, col_name):
    c = m[mask].groupby(["sido", "date_int"]).size().rename(col_name)
    return w.merge(c, on=["sido", "date_int"], how="left")[col_name].fillna(0.0).values

y_map = {
    "pneu": agg_count(m["sub_pneu"], "y_pneu"),
    "clrd": agg_count(m["sub_clrd"], "y_clrd"),
    "copd": agg_count(m["sub_copd"], "y_copd"),
    "asth": agg_count(m["sub_asth"], "y_asth"),
    "pneu_ooh": agg_count(m["sub_pneu"] & m["ooh"], "y_pooh"),
    "pneu_hosp": agg_count(m["sub_pneu"] & (~m["ooh"]), "y_phosp"),
    "pneu_lt75": agg_count(m["sub_pneu"] & (~m["old75"]), "y_plt75"),
    "pneu_ge75": agg_count(m["sub_pneu"] & m["old75"], "y_pge75"),
    "pneu_fem": agg_count(m["sub_pneu"] & m["female"], "y_pfem"),
    "pneu_male": agg_count(m["sub_pneu"] & (~m["female"]), "y_pmale"),
    "pneu_edulow": agg_count(m["sub_pneu"] & m["edu_low"], "y_pelow"),
    "pneu_eduhigh": agg_count(m["sub_pneu"] & m["edu_high"], "y_pehi"),
    "clrd_ooh": agg_count(m["sub_clrd"] & m["ooh"], "y_cooh"),
    "clrd_hosp": agg_count(m["sub_clrd"] & (~m["ooh"]), "y_chosp"),
    "clrd_lt75": agg_count(m["sub_clrd"] & (~m["old75"]), "y_clt75"),
    "clrd_ge75": agg_count(m["sub_clrd"] & m["old75"], "y_cge75"),
    "clrd_fem": agg_count(m["sub_clrd"] & m["female"], "y_cfem"),
    "clrd_male": agg_count(m["sub_clrd"] & (~m["female"]), "y_cmale"),
    "clrd_edulow": agg_count(m["sub_clrd"] & m["edu_low"], "y_celow"),
    "clrd_eduhigh": agg_count(m["sub_clrd"] & m["edu_high"], "y_cehi"),
}

# 3. Build Cross-Basis Matrices (0-21d lag) for Tmean, Tdew (dry-cold), and Twb
MAX_LAG = 21
lag_knots = [1.0, 4.0, 10.0]

t_knots = np.percentile(w["tmean"].values, [10, 50, 90]).tolist()
t_bknots = [float(np.percentile(w["tmean"].values, 0.5)), float(np.percentile(w["tmean"].values, 99.5))]
CB_t, valid_t, B_lag_t = build_crossbasis_panel(w, "tmean", MAX_LAG, t_knots, t_bknots, lag_knots)
t_grid = np.linspace(np.percentile(w["tmean"].values, 1), np.percentile(w["tmean"].values, 99), 80)
p025_t, p975_t = [float(v) for v in np.percentile(w["tmean"].values, [2.5, 97.5])]

td_knots = np.percentile(w["tdew"].values, [10, 50, 90]).tolist()
td_bknots = [float(np.percentile(w["tdew"].values, 0.5)), float(np.percentile(w["tdew"].values, 99.5))]
CB_td, valid_td, B_lag_td = build_crossbasis_panel(w, "tdew", MAX_LAG, td_knots, td_bknots, lag_knots)
td_grid = np.linspace(np.percentile(w["tdew"].values, 1), np.percentile(w["tdew"].values, 99), 80)
p025_td, p975_td = [float(v) for v in np.percentile(w["tdew"].values, [2.5, 97.5])]

twb_knots = np.percentile(w["twb"].values, [10, 50, 90]).tolist()
twb_bknots = [float(np.percentile(w["twb"].values, 0.5)), float(np.percentile(w["twb"].values, 99.5))]
CB_twb, valid_twb, B_lag_twb = build_crossbasis_panel(w, "twb", MAX_LAG, twb_knots, twb_bknots, lag_knots)
twb_grid = np.linspace(np.percentile(w["twb"].values, 1), np.percentile(w["twb"].values, 99), 80)
p025_twb, p975_twb = [float(v) for v in np.percentile(w["twb"].values, [2.5, 97.5])]

strata_v = w.loc[valid_t, "stratum_id"].values
tmean_v = w.loc[valid_t, "tmean"].values
CB_t_v = CB_t[valid_t]
CB_td_v = CB_td[valid_td]
CB_twb_v = CB_twb[valid_twb]

# 4. Primary 0-21d TSCC-DLNM (Tmean, Tdew, Twb)
dlnm_tmean, dlnm_tdew, dlnm_twb = {}, {}, {}
print("\n=== PRIMARY 0-21d TSCC-DLNM RESULTS (Tmean / Tdew / Twb) ===")
for key in ["pneu", "clrd", "copd", "asth"]:
    yv = y_map[key][valid_t]
    fit = fit_conditional_poisson_tscc(yv, CB_t_v, strata_v, quasi=True)
    cum = eval_dlnm_cumulative(fit["beta"], fit["vcov_quasi"], t_grid, t_knots, t_bknots, B_lag_t, cen_val=None)
    mmt = float(cum["cen"])
    pt = eval_dlnm_cumulative(fit["beta"], fit["vcov_quasi"], np.array([p025_t, p975_t]), t_knots, t_bknots, B_lag_t, cen_val=mmt)
    lag_cold = eval_dlnm_lag_slice(fit["beta"], fit["vcov_quasi"], p025_t, mmt, t_knots, t_bknots, B_lag_t)
    lag_heat = eval_dlnm_lag_slice(fit["beta"], fit["vcov_quasi"], p975_t, mmt, t_knots, t_bknots, B_lag_t)
    af = calc_attributable_fraction_mc(yv, tmean_v, fit["beta"], fit["vcov_quasi"], mmt, t_knots, t_bknots, B_lag_t, n_sim=600, seed=42)
    ev_c, ev_c_lo = calc_evalue_rr(float(pt["rr"][0]), float(pt["lo"][0]))
    ev_h, ev_h_lo = calc_evalue_rr(float(pt["rr"][1]), float(pt["lo"][1]))
    dlnm_tmean[key] = {
        "n_events": int(fit["n_events"]), "phi": float(fit["phi"]), "mmt": mmt,
        "rr_cold": {"rr": float(pt["rr"][0]), "lo": float(pt["lo"][0]), "hi": float(pt["hi"][0]), "e_val": ev_c, "e_val_ci": ev_c_lo},
        "rr_heat": {"rr": float(pt["rr"][1]), "lo": float(pt["lo"][1]), "hi": float(pt["hi"][1]), "e_val": ev_h, "e_val_ci": ev_h_lo},
        "curve": {"x": cum["x"].tolist(), "rr": cum["rr"].tolist(), "lo": cum["lo"].tolist(), "hi": cum["hi"].tolist()},
        "lag_cold": {"lag": lag_cold["lag"].tolist(), "rr": lag_cold["rr"].tolist(), "lo": lag_cold["lo"].tolist(), "hi": lag_cold["hi"].tolist()},
        "lag_heat": {"lag": lag_heat["lag"].tolist(), "rr": lag_heat["rr"].tolist(), "lo": lag_heat["lo"].tolist(), "hi": lag_heat["hi"].tolist()},
        "af": af,
    }
    print(f"  [Tmean {key:5s}] N={fit['n_events']:>7,} | MMT={mmt:4.1f}C | Cold={pt['rr'][0]:.3f} ({pt['lo'][0]:.3f}-{pt['hi'][0]:.3f}) | Heat={pt['rr'][1]:.3f} ({pt['lo'][1]:.3f}-{pt['hi'][1]:.3f}) | ColdAF={af['cold_total']['af_pct']:5.2f}% HeatAF={af['heat_total']['af_pct']:5.2f}%")

    # Dew-Point Temperature (Tdew: Dry-Cold Airway Stress)
    fit_d = fit_conditional_poisson_tscc(yv, CB_td_v, strata_v, quasi=True)
    cum_d = eval_dlnm_cumulative(fit_d["beta"], fit_d["vcov_quasi"], td_grid, td_knots, td_bknots, B_lag_td, cen_val=None)
    pt_d = eval_dlnm_cumulative(fit_d["beta"], fit_d["vcov_quasi"], np.array([p025_td, p975_td]), td_knots, td_bknots, B_lag_td, cen_val=cum_d["cen"])
    dlnm_tdew[key] = {
        "mmt_tdew": float(cum_d["cen"]),
        "rr_drycold": {"rr": float(pt_d["rr"][0]), "lo": float(pt_d["lo"][0]), "hi": float(pt_d["hi"][0])},
        "rr_humid": {"rr": float(pt_d["rr"][1]), "lo": float(pt_d["lo"][1]), "hi": float(pt_d["hi"][1])},
    }
    print(f"  [Tdew  {key:5s}] MMT={cum_d['cen']:4.1f}C | DryCold={pt_d['rr'][0]:.3f} ({pt_d['lo'][0]:.3f}-{pt_d['hi'][0]:.3f}) | Humid={pt_d['rr'][1]:.3f} ({pt_d['lo'][1]:.3f}-{pt_d['hi'][1]:.3f})")

    # Wet-Bulb Temperature (Twb)
    fit_w = fit_conditional_poisson_tscc(yv, CB_twb_v, strata_v, quasi=True)
    cum_w = eval_dlnm_cumulative(fit_w["beta"], fit_w["vcov_quasi"], twb_grid, twb_knots, twb_bknots, B_lag_twb, cen_val=None)
    pt_w = eval_dlnm_cumulative(fit_w["beta"], fit_w["vcov_quasi"], np.array([p025_twb, p975_twb]), twb_knots, twb_bknots, B_lag_twb, cen_val=cum_w["cen"])
    dlnm_twb[key] = {
        "mmt_twb": float(cum_w["cen"]),
        "rr_cold": {"rr": float(pt_w["rr"][0]), "lo": float(pt_w["lo"][0]), "hi": float(pt_w["hi"][0])},
        "rr_heat": {"rr": float(pt_w["rr"][1]), "lo": float(pt_w["lo"][1]), "hi": float(pt_w["hi"][1])},
    }
    print(f"  [Twb   {key:5s}] MMT={cum_w['cen']:4.1f}C | Cold={pt_w['rr'][0]:.3f} ({pt_w['lo'][0]:.3f}-{pt_w['hi'][0]:.3f}) | Heat={pt_w['rr'][1]:.3f} ({pt_w['lo'][1]:.3f}-{pt_w['hi'][1]:.3f})")

# 5. 3-Era Pandemic Regime Shift (Pre-COVID 2014-2019 vs COVID 2020-2022 vs Post-COVID 2023-2024)
era_res = {}
print("\n=== 3-ERA PANDEMIC THERMAL REGIME SHIFT (PRE-COVID / COVID / POST-COVID) ===")
for key in ["pneu", "clrd", "copd", "asth"]:
    era_res[key] = {}
    mmt_p = dlnm_tmean[key]["mmt"]
    for era_col, era_lbl in [("era_pre", "Pre-COVID (2014–2019)"), ("era_cov", "COVID Era (2020–2022)"), ("era_post", "Post-COVID (2023–2024)")]:
        em = valid_t & w[era_col].values
        ye = y_map[key][em]
        fe = fit_conditional_poisson_tscc(ye, CB_t[em], w.loc[em, "stratum_id"].values, quasi=True)
        pte = eval_dlnm_cumulative(fe["beta"], fe["vcov_quasi"], np.array([p025_t, p975_t]), t_knots, t_bknots, B_lag_t, cen_val=mmt_p)
        era_res[key][era_col] = {
            "label": era_lbl, "n_events": int(fe["n_events"]),
            "rr_cold": {"rr": float(pte["rr"][0]), "lo": float(pte["lo"][0]), "hi": float(pte["hi"][0])},
            "rr_heat": {"rr": float(pte["rr"][1]), "lo": float(pte["lo"][1]), "hi": float(pte["hi"][1])},
        }
        print(f"  [{key:5s} {era_lbl:22s}] N={fe['n_events']:>7,} | Cold={pte['rr'][0]:.3f} ({pte['lo'][0]:.3f}-{pte['hi'][0]:.3f}) | Heat={pte['rr'][1]:.3f} ({pte['lo'][1]:.3f}-{pte['hi'][1]:.3f})")

# 6. Acute 3-Day Meteorological Shocks
shocks = ["dry_cold", "cold_spell", "temp_plunge5", "high_dtr", "comp_hw_tn"]
shock_res = {}
print("\n=== ACUTE 3-DAY (LAG 0-2) METEOROLOGICAL SHOCKS ===")
for key in ["pneu", "clrd", "copd", "asth"]:
    shock_res[key] = {}
    yv = y_map[key][valid_t]
    for sh in shocks:
        X_sh = w.loc[valid_t, [f"{sh}_02"]].values
        f_sh = fit_conditional_poisson_tscc(yv, X_sh, strata_v, quasi=True)
        b = float(f_sh["beta"][0]); se = float(f_sh["se"][0])
        rr = float(np.exp(b)); lo = float(np.exp(b - 1.96*se)); hi = float(np.exp(b + 1.96*se))
        p = float(2 * (1 - norm.cdf(abs(b / se)))) if se > 0 else 1.0
        shock_res[key][sh] = {"rr": rr, "lo": lo, "hi": hi, "p": p}
    print(f"  [{key:5s}] DryCold={shock_res[key]['dry_cold']['rr']:.3f}(p={shock_res[key]['dry_cold']['p']:.3g}) | ColdSp={shock_res[key]['cold_spell']['rr']:.3f}(p={shock_res[key]['cold_spell']['p']:.3g}) | Plunge-5C={shock_res[key]['temp_plunge5']['rr']:.3f}(p={shock_res[key]['temp_plunge5']['p']:.3g}) | HighDTR={shock_res[key]['high_dtr']['rr']:.3f}(p={shock_res[key]['high_dtr']['p']:.3g}) | CompHW+TN={shock_res[key]['comp_hw_tn']['rr']:.3f}(p={shock_res[key]['comp_hw_tn']['p']:.3g})")

# 7. Clinical Effect Modification (Care Setting, Age, Sex, Education)
strata_defs = [
    ("pneu_ooh", "pneu", "Pneumonia: Out-of-Hospital"),
    ("pneu_hosp", "pneu", "Pneumonia: In-Hospital"),
    ("pneu_lt75", "pneu", "Pneumonia: Age <75 Years"),
    ("pneu_ge75", "pneu", "Pneumonia: Age >=75 Years"),
    ("pneu_fem", "pneu", "Pneumonia: Female"),
    ("pneu_male", "pneu", "Pneumonia: Male"),
    ("pneu_edulow", "pneu", "Pneumonia: Lower Education (<=Middle)"),
    ("pneu_eduhigh", "pneu", "Pneumonia: Higher Education (>=High School)"),
    ("clrd_ooh", "clrd", "CLRD: Out-of-Hospital"),
    ("clrd_hosp", "clrd", "CLRD: In-Hospital"),
    ("clrd_lt75", "clrd", "CLRD: Age <75 Years"),
    ("clrd_ge75", "clrd", "CLRD: Age >=75 Years"),
    ("clrd_fem", "clrd", "CLRD: Female"),
    ("clrd_male", "clrd", "CLRD: Male"),
    ("clrd_edulow", "clrd", "CLRD: Lower Education (<=Middle)"),
    ("clrd_eduhigh", "clrd", "CLRD: Higher Education (>=High School)"),
]
sub_res = {}
print("\n=== CLINICAL EFFECT MODIFICATION (Tmean & Tdew) ===")
for sk, parent, lbl in strata_defs:
    yv = y_map[sk][valid_t]
    mmt_t = dlnm_tmean[parent]["mmt"]
    mmt_d = dlnm_tdew[parent]["mmt_tdew"]
    ft = fit_conditional_poisson_tscc(yv, CB_t_v, strata_v, quasi=True)
    ptt = eval_dlnm_cumulative(ft["beta"], ft["vcov_quasi"], np.array([p025_t, p975_t]), t_knots, t_bknots, B_lag_t, cen_val=mmt_t)
    fd = fit_conditional_poisson_tscc(yv, CB_td_v, strata_v, quasi=True)
    ptd = eval_dlnm_cumulative(fd["beta"], fd["vcov_quasi"], np.array([p025_td, p975_td]), td_knots, td_bknots, B_lag_td, cen_val=mmt_d)
    sub_res[sk] = {
        "label": lbl, "parent": parent, "n_events": int(ft["n_events"]),
        "tmean_cold": {"rr": float(ptt["rr"][0]), "lo": float(ptt["lo"][0]), "hi": float(ptt["hi"][0])},
        "tmean_heat": {"rr": float(ptt["rr"][1]), "lo": float(ptt["lo"][1]), "hi": float(ptt["hi"][1])},
        "tdew_drycold": {"rr": float(ptd["rr"][0]), "lo": float(ptd["lo"][0]), "hi": float(ptd["hi"][0])},
    }
    print(f"  {lbl:44s} (N={ft['n_events']:>7,}) | Cold={ptt['rr'][0]:.3f} ({ptt['lo'][0]:.3f}-{ptt['hi'][0]:.3f}) | Heat={ptt['rr'][1]:.3f} ({ptt['lo'][1]:.3f}-{ptt['hi'][1]:.3f}) | DryCold={ptd['rr'][0]:.3f}")

# 8. 17-Province DerSimonian-Laird Meta-Analysis
meta_res = {}
print("\n=== 17-PROVINCE DERSIMONIAN-LAIRD META-ANALYSIS ===")
for target_k, exp_type, metric in [
    ("pneu", "cold", "tmean"), ("pneu", "heat", "tmean"), ("pneu", "drycold", "tdew"),
    ("clrd", "cold", "tmean"), ("clrd", "heat", "tmean"), ("clrd", "drycold", "tdew"),
    ("copd", "cold", "tmean"),
]:
    ests, ses, prov_list = [], [], []
    if metric == "tdew":
        cb, vm, kn, bkn, blag = CB_td, valid_td, td_knots, td_bknots, B_lag_td
        mmt = dlnm_tdew[target_k]["mmt_tdew"]
        x_eval = p025_td
    else:
        cb, vm, kn, bkn, blag = CB_t, valid_t, t_knots, t_bknots, B_lag_t
        mmt = dlnm_tmean[target_k]["mmt"]
        x_eval = p025_t if exp_type == "cold" else p975_t
    for sid, pname in sorted(SIDO_NAMES.items()):
        mask_p = (w["sido"].values == sid) & vm
        yp = y_map[target_k][mask_p]
        if yp.sum() < 200: continue
        fp = fit_conditional_poisson_tscc(yp, cb[mask_p], w.loc[mask_p, "stratum_id"].values, quasi=True)
        ptp = eval_dlnm_cumulative(fp["beta"], fp["vcov_quasi"], np.array([x_eval]), kn, bkn, blag, cen_val=mmt)
        lr = float(ptp["log_rr"][0]); se = float(ptp["se"][0])
        if np.isfinite(lr) and np.isfinite(se) and se < 0.85:
            ests.append(lr); ses.append(se)
            prov_list.append({"sido": sid, "prov": pname, "n": int(yp.sum()), "rr": float(np.exp(lr)), "lo": float(np.exp(lr - 1.96*se)), "hi": float(np.exp(lr + 1.96*se))})
    dl = dersimonian_laird_meta(ests, ses)
    mkey = f"{target_k}_{exp_type}_{metric}"
    meta_res[mkey] = {
        "pooled_rr": float(np.exp(dl["pooled"])), "lo": float(np.exp(dl["lo"])), "hi": float(np.exp(dl["hi"])),
        "i2": float(dl["i2"]), "tau2": float(dl["tau2"]), "p_het": float(dl["p_het"]), "k": int(dl["k"]),
        "provinces": prov_list,
    }
    print(f"  [META {mkey:20s}] k={dl['k']:2d} | Pooled RR={np.exp(dl['pooled']):.3f} ({np.exp(dl['lo']):.3f}-{np.exp(dl['hi']):.3f}) | I2={dl['i2']:.1f}% | p_het={dl['p_het']:.3f}")

# 9. Save Master JSON
master = {
    "sample": {
        "years": "2014-2024", "n_provinces": 17, "n_prov_days": int(len(w)),
        "total_linked": int(len(m)),
        "weather_summary": {
            "tmean_mean": float(w["tmean"].mean()), "tmean_sd": float(w["tmean"].std()),
            "tmean_p025": p025_t, "tmean_p975": p975_t,
            "tdew_mean": float(w["tdew"].mean()), "tdew_sd": float(w["tdew"].std()),
            "tdew_p025": p025_td, "tdew_p975": p975_td,
            "twb_p025": p025_twb, "twb_p975": p975_twb,
        },
        "descriptives": desc,
    },
    "dlnm_tmean": dlnm_tmean,
    "dlnm_tdew": dlnm_tdew,
    "dlnm_twb": dlnm_twb,
    "era_shift": era_res,
    "shocks": shock_res,
    "subgroups": sub_res,
    "meta_17prov": meta_res,
}
out_p = os.path.join(OUT_DIR, "w2_p4_04_master_results.json")
with open(out_p, "w", encoding="utf-8") as f:
    json.dump(master, f, ensure_ascii=False, indent=2)
print(f"\n[DONE] Saved {out_p}!")
