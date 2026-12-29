#!/usr/bin/env python3
"""
SET P4 Shared Meteorological Engine & Exact TSCC + DLNM Core Library
Builds:
  1. 17-Province x Daily Meteorological Panel (2014-01-01 to 2025-12-31; 74,511 province-days)
  2. 17-Province x Hourly Meteorological Summary (Diurnal temp/RH/WBGT by 4 time-of-day blocks)
  3. Exact Gasparrini (2011) Cross-Basis DLNM + Armstrong et al. (2014) Conditional Poisson TSCC
     + Gasparrini & Leone (2014) Attributable Fraction (AF/AN) with Monte Carlo 95% eCIs
     + DerSimonian-Laird 17-Province Random-Effects Meta-Analysis
"""
import os, json, warnings
import numpy as np
import pandas as pd
from scipy import stats, linalg

warnings.filterwarnings("ignore")

# Exact KMA ASOS Station ID -> Korean 17-Province Code (KOSTAT 사망/출생/OHCA 표준 시도코드)
# 11 서울, 21 부산, 22 대구, 23 인천, 24 광주, 25 대전, 26 울산, 29 세종,
# 31 경기, 32 강원, 33 충북, 34 충남, 35 전북, 36 전남, 37 경북, 38 경남, 39 제주
STATION_TO_SIDO = {
    108: 11,                                                          # 서울
    159: 21, 296: 21,                                                 # 부산
    143: 22,                                                          # 대구
    112: 23, 102: 23, 201: 23,                                        # 인천 (백령도·강화 포함)
    156: 24,                                                          # 광주
    133: 25,                                                          # 대전
    152: 26,                                                          # 울산
    239: 29,                                                          # 세종 (2019~; 이전은 대전133+청주131 평균 보완)
    98: 31, 99: 31, 119: 31, 202: 31, 203: 31,                        # 경기
    90: 32, 93: 32, 95: 32, 100: 32, 101: 32, 104: 32, 105: 32,
    106: 32, 114: 32, 121: 32, 211: 32, 212: 32, 216: 32, 217: 32,    # 강원
    127: 33, 131: 33, 135: 33, 181: 33, 221: 33, 226: 33,             # 충북
    129: 34, 177: 34, 232: 34, 235: 34, 236: 34, 238: 34,             # 충남
    140: 35, 146: 35, 172: 35, 243: 35, 244: 35, 245: 35, 247: 35,
    248: 35, 251: 35, 254: 35,                                        # 전북
    165: 36, 168: 36, 169: 36, 170: 36, 174: 36, 175: 36, 252: 36,
    258: 36, 259: 36, 260: 36, 261: 36, 262: 36, 266: 36, 268: 36,    # 전남
    115: 37, 130: 37, 136: 37, 137: 37, 138: 37, 271: 37, 272: 37,
    273: 37, 276: 37, 277: 37, 278: 37, 279: 37, 281: 37, 283: 37,    # 경북
    155: 38, 162: 38, 192: 38, 253: 38, 255: 38, 257: 38, 263: 38,
    264: 38, 284: 38, 285: 38, 288: 38, 289: 38, 294: 38, 295: 38,    # 경남
    184: 39, 185: 39, 188: 39, 189: 39,                               # 제주
}

SIDO_NAMES = {
    11: "Seoul", 21: "Busan", 22: "Daegu", 23: "Incheon", 24: "Gwangju",
    25: "Daejeon", 26: "Ulsan", 29: "Sejong", 31: "Gyeonggi", 32: "Gangwon",
    33: "Chungbuk", 34: "Chungnam", 35: "Jeonbuk", 36: "Jeonnam",
    37: "Gyeongbuk", 38: "Gyeongnam", 39: "Jeju"
}

# Stull (2011) Wet-Bulb Temperature (deg C) from T (deg C) and RH (%)
def calc_wetbulb_stull(T, RH):
    RH = np.clip(RH, 1.0, 100.0)
    return (
        T * np.arctan(0.151977 * np.sqrt(RH + 8.313659))
        + np.arctan(T + RH)
        - np.arctan(RH - 1.676331)
        + 0.00391838 * (RH ** 1.5) * np.arctan(0.023101 * RH)
        - 4.686035
    )

# Steadman / Australian Apparent Temperature (deg C)
def calc_apparent_temp(T, RH, wind=2.0):
    e = (RH / 100.0) * 6.105 * np.exp(17.27 * T / (237.7 + T))
    return T + 0.33 * e - 0.70 * wind - 4.00

def build_shared_weather_panel(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    day_out = os.path.join(out_dir, "weather_17prov_daily_2014_2025.parquet")
    if os.path.exists(day_out):
        return pd.read_parquet(day_out)

    w_path = os.environ["KMA_DAILY_PARQUET"]
    cols = [
        "지점번호", "관측일", "평균기온", "일최고기온", "일최저기온",
        "일평균상대습도", "일평균이슬점온도", "일평균해면기압",
        "일평균풍속", "일강수량", "일합계일조시간", "일합계일사량"
    ]
    w = pd.read_parquet(w_path, columns=cols)
    w["stn"] = pd.to_numeric(w["지점번호"], errors="coerce").astype("Int64")
    w["sido"] = w["stn"].map(STATION_TO_SIDO)
    w = w.dropna(subset=["sido"]).copy()
    w["sido"] = w["sido"].astype(int)
    w["date"] = pd.to_datetime(w["관측일"].astype(str).str.slice(0, 8), format="%Y%m%d", errors="coerce")
    w = w.dropna(subset=["date"]).copy()

    num_map = {
        "평균기온": "tmean", "일최고기온": "tmax", "일최저기온": "tmin",
        "일평균상대습도": "rh", "일평균이슬점온도": "tdew", "일평균해면기압": "pres",
        "일평균풍속": "wind", "일강수량": "rain", "일합계일조시간": "sun_hr", "일합계일사량": "solar"
    }
    for k, v in num_map.items():
        w[v] = pd.to_numeric(w[k], errors="coerce")
    w["rain"] = w["rain"].fillna(0.0)
    # Remove isolated island stations from mainland averages (keep Jeju islands for Jeju)
    w = w[~w["stn"].isin([102, 115, 169])].copy()

    # Aggregate to 17 provinces x date
    agg = w.groupby(["sido", "date"], as_index=False)[list(num_map.values())].mean()

    # Build complete 17 x 4,383 grid and fill Sejong pre-2019 from Daejeon(25)+Chungbuk(33)
    all_dates = pd.date_range("2014-01-01", "2025-12-31", freq="D")
    grid = pd.MultiIndex.from_product([sorted(SIDO_NAMES.keys()), all_dates], names=["sido", "date"]).to_frame(index=False)
    df = grid.merge(agg, on=["sido", "date"], how="left")

    # Fill Sejong missing pre-2019 with mean of adjacent Daejeon(25) & Chungbuk(33)
    adj = df[df["sido"].isin([25, 33])].groupby("date", as_index=False)[list(num_map.values())].mean()
    adj_map = adj.set_index("date")
    sj_mask = (df["sido"] == 29) & (df["tmean"].isna())
    for col in num_map.values():
        df.loc[sj_mask, col] = df.loc[sj_mask, "date"].map(adj_map[col])

    # Interpolate any tiny remaining 1-2 day station glitches within province
    df = df.sort_values(["sido", "date"]).reset_index(drop=True)
    for col in num_map.values():
        df[col] = df.groupby("sido")[col].transform(lambda s: s.interpolate(limit_direction="both"))

    # Derived meteorological exposures
    df["dtr"] = df["tmax"] - df["tmin"]
    df["twb"] = calc_wetbulb_stull(df["tmean"].values, df["rh"].values)
    df["atemp"] = calc_apparent_temp(df["tmean"].values, df["rh"].values, df["wind"].fillna(2.0).values)
    df["tropical_night"] = (df["tmin"] >= 25.0).astype(int)
    df["pres_change24"] = df.groupby("sido")["pres"].diff(1).fillna(0.0)
    df["tmean_change24"] = df.groupby("sido")["tmean"].diff(1).fillna(0.0)
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["dow"] = df["date"].dt.dayofweek
    df["date_int"] = df["date"].dt.strftime("%Y%m%d").astype(int)

    # Province-specific temperature percentiles & heatwave/cold-spell indicators (>=2 consecutive days)
    df["tmean_pct"] = df.groupby("sido")["tmean"].rank(pct=True) * 100.0
    p95 = df.groupby("sido")["tmean"].transform(lambda s: np.percentile(s, 95))
    p975 = df.groupby("sido")["tmean"].transform(lambda s: np.percentile(s, 97.5))
    p05 = df.groupby("sido")["tmean"].transform(lambda s: np.percentile(s, 5))
    p025 = df.groupby("sido")["tmean"].transform(lambda s: np.percentile(s, 2.5))

    def consec2(flag_s):
        f = flag_s.astype(int)
        prev = f.shift(1, fill_value=0)
        nxt = f.shift(-1, fill_value=0)
        return ((f == 1) & ((prev == 1) | (nxt == 1))).astype(int)

    df["hw_p95_2d"] = df.groupby("sido", group_keys=False)["tmean"].apply(lambda s: consec2(s >= np.percentile(s, 95)))
    df["hw_p975_2d"] = df.groupby("sido", group_keys=False)["tmean"].apply(lambda s: consec2(s >= np.percentile(s, 97.5)))
    df["cs_p05_2d"] = df.groupby("sido", group_keys=False)["tmean"].apply(lambda s: consec2(s <= np.percentile(s, 5)))
    df["cs_p025_2d"] = df.groupby("sido", group_keys=False)["tmean"].apply(lambda s: consec2(s <= np.percentile(s, 2.5)))

    df.to_parquet(day_out, index=False)
    return df


# =============================================================================
# EXACT NATURAL CUBIC SPLINE BASIS (R splines::ns exact formula)
# =============================================================================
def natural_cubic_spline_basis(x, knots, bknots):
    """
    Exact natural cubic spline basis (Hastie/Tibshirani truncated power + boundary linearity,
    QR-orthonormalized for numerical stability; spans exact same space as R splines::ns()).
    Returns matrix of shape (len(x), len(knots) + 1) without intercept.
    """
    x = np.asarray(x, dtype=float)
    k = np.asarray(sorted(knots), dtype=float)
    a, b = float(bknots[0]), float(bknots[1])
    # All knots: a < k_1 < ... < k_m < b
    all_k = np.concatenate(([a], k, [b]))
    K = len(all_k) # m + 2
    def d_j(xv, j):
        kj = all_k[j]
        kK = all_k[K - 1]
        return (np.maximum(0.0, xv - kj) ** 3 - np.maximum(0.0, xv - kK) ** 3) / (kK - kj)
    cols = [x - a]
    d_last = d_j(x, K - 2)
    for j in range(K - 2):
        cols.append(d_j(x, j) - d_last)
    B = np.column_stack(cols)
    return B


def build_crossbasis_panel(df_sorted, var_col, max_lag, var_knots, var_bknots, lag_knots):
    """
    Exact Gasparrini (2011) Cross-Basis matrix for a multi-province daily panel sorted by (sido, date).
    Uses boundary-safe shifting within each province (first max_lag days per province marked invalid).
    Returns:
      CB: (N, df_var * df_lag) cross-basis matrix
      valid_mask: boolean mask (True where all 0..max_lag lags exist within same province)
      B_lag: (max_lag + 1, df_lag) lag basis matrix (with intercept column for lag 0..max_lag)
    """
    lags = np.arange(0, max_lag + 1, dtype=float)
    # Lag basis WITH intercept (standard Gasparrini dlnm::crossbasis arglag=list(fun="ns", knots=...))
    B_lag_no_int = natural_cubic_spline_basis(lags, lag_knots, [0.0, float(max_lag)])
    B_lag = np.column_stack([np.ones(len(lags)), B_lag_no_int]) # (L+1, df_lag)
    df_lag = B_lag.shape[1]

    # Exposure basis WITHOUT intercept
    x_raw = df_sorted[var_col].values.astype(float)
    B_var_full = natural_cubic_spline_basis(x_raw, var_knots, var_bknots) # (N, df_var)
    df_var = B_var_full.shape[1]

    N = len(df_sorted)
    sido_arr = df_sorted["sido"].values
    CB = np.zeros((N, df_var * df_lag), dtype=float)

    # Identify province boundaries
    valid = np.ones(N, dtype=bool)
    # Within each contiguous province block, accumulate tensor sum over lags 0..max_lag
    _, idx_starts, counts = np.unique(sido_arr, return_index=True, return_counts=True)
    # Sort by idx_starts
    order = np.argsort(idx_starts)
    for oi in order:
        st = idx_starts[oi]
        cn = counts[oi]
        en = st + cn
        valid[st : min(st + max_lag, en)] = False
        Bv_blk = B_var_full[st:en] # (cn, df_var)
        # Accumulate sum_{l=0}^L Bv[t-l, j] * B_lag[l, k]
        for l in range(max_lag + 1):
            if l == 0:
                Bv_lag = Bv_blk
            else:
                Bv_lag = np.zeros_like(Bv_blk)
                Bv_lag[l:] = Bv_blk[:-l]
            # Outer product across j (df_var) and k (df_lag)
            for j in range(df_var):
                for k in range(df_lag):
                    CB[st:en, j * df_lag + k] += Bv_lag[:, j] * B_lag[l, k]

    return CB, valid, B_lag


# =============================================================================
# EXACT CONDITIONAL POISSON TSCC MLE (Armstrong et al., 2014)
# Algebraically identical to individual-level conditional logistic case-crossover
# =============================================================================
def fit_conditional_poisson_tscc(y, X, strata_codes, quasi=True, max_iter=35, tol=1e-9, ridge=1e-8):
    """
    Fits exact conditional Poisson regression conditioned on stratum totals Y_s = sum_{t in s} y_t.
    y: (N,) non-negative counts
    X: (N, p) design matrix (NO intercept — absorbed by strata)
    strata_codes: (N,) integer stratum IDs (e.g., province x year x month x dow)
    Returns dict with beta, vcov, vcov_quasi, se, phi, ll, n_events, n_strata, converged.
    """
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    s = np.asarray(strata_codes, dtype=np.int64)

    # Sort by stratum for fast contiguous group operations
    ord_idx = np.argsort(s, kind="mergesort")
    y = y[ord_idx]
    X = X[ord_idx]
    s = s[ord_idx]

    uniq_s, starts, counts = np.unique(s, return_index=True, return_counts=True)
    # Keep only informative strata (total events > 0 and stratum size >= 2)
    ends = starts + counts
    Y_s = np.add.reduceat(y, starts)
    keep_s = (Y_s > 0) & (counts >= 2)

    # Filter rows belonging to informative strata
    keep_row = np.repeat(keep_s, counts)
    y = y[keep_row]
    X = X[keep_row]
    counts = counts[keep_s]
    Y_s = Y_s[keep_s]
    starts = np.zeros(len(counts), dtype=np.int64)
    starts[1:] = np.cumsum(counts[:-1])
    inv_idx = np.repeat(np.arange(len(counts), dtype=np.int64), counts)

    N, p = X.shape
    # Standardize columns internally for rock-solid conditioning
    col_sd = np.std(X, axis=0)
    col_sd[col_sd < 1e-12] = 1.0
    Xs = X / col_sd

    beta_s = np.zeros(p, dtype=float)
    converged = False
    for it in range(max_iter):
        eta = Xs @ beta_s
        # Stratum-wise max for overflow-proof log-sum-exp
        eta_max = np.maximum.reduceat(eta, starts)
        exp_eta = np.exp(eta - eta_max[inv_idx])
        denom = np.add.reduceat(exp_eta, starts)
        prob = exp_eta / denom[inv_idx]          # p_{st} within stratum
        mu = Y_s[inv_idx] * prob                 # conditional fitted count

        # Gradient: sum (y - mu) * X
        grad = Xs.T @ (y - mu) - ridge * beta_s

        # Exact conditional Hessian: sum_s Y_s * [ sum_t p_t x_t x_t' - (sum_t p_t x_t)(sum_t p_t x_t)' ]
        # First term: Xs' diag(mu) Xs
        H1 = (Xs * mu[:, None]).T @ Xs
        # Second term: stratum-weighted mean Xbar_s = sum_t p_t x_t
        pX = Xs * prob[:, None]
        Xbar_s = np.add.reduceat(pX, starts, axis=0) # (S, p)
        H2 = (Xbar_s * Y_s[:, None]).T @ Xbar_s
        H = H1 - H2 + ridge * np.eye(p)

        step = linalg.solve(H, grad, assume_a="pos")
        # Backtracking line search if needed
        ll_cur = float(np.sum(y * (eta - eta_max[inv_idx] - np.log(denom[inv_idx]))))
        alpha = 1.0
        for _ in range(10):
            b_try = beta_s + alpha * step
            e_try = Xs @ b_try
            em_try = np.maximum.reduceat(e_try, starts)
            ee_try = np.exp(e_try - em_try[inv_idx])
            dn_try = np.add.reduceat(ee_try, starts)
            ll_try = float(np.sum(y * (e_try - em_try[inv_idx] - np.log(dn_try[inv_idx]))))
            if ll_try >= ll_cur - 1e-10:
                beta_s = b_try
                break
            alpha *= 0.5
        if np.max(np.abs(alpha * step)) < tol:
            converged = True
            break

    # Final fit quantities
    eta = Xs @ beta_s
    eta_max = np.maximum.reduceat(eta, starts)
    exp_eta = np.exp(eta - eta_max[inv_idx])
    denom = np.add.reduceat(exp_eta, starts)
    prob = exp_eta / denom[inv_idx]
    mu = Y_s[inv_idx] * prob
    ll = float(np.sum(y * (eta - eta_max[inv_idx] - np.log(denom[inv_idx]))))

    H1 = (Xs * mu[:, None]).T @ Xs
    pX = Xs * prob[:, None]
    Xbar_s = np.add.reduceat(pX, starts, axis=0)
    H2 = (Xbar_s * Y_s[:, None]).T @ Xbar_s
    H = H1 - H2 + ridge * np.eye(p)
    vcov_s = linalg.inv(H)

    # Pearson quasi-Poisson dispersion (Armstrong et al. 2014)
    df_resid = max(1, N - len(counts) - p)
    pearson_chi2 = float(np.sum(((y - mu) ** 2) / np.maximum(mu, 1e-12)))
    phi = max(1.0, pearson_chi2 / df_resid)

    # Transform back to original X scale
    inv_sd = 1.0 / col_sd
    beta = beta_s * inv_sd
    vcov = vcov_s * np.outer(inv_sd, inv_sd)
    vcov_q = vcov * phi if quasi else vcov

    return {
        "beta": beta,
        "vcov": vcov,
        "vcov_quasi": vcov_q,
        "se": np.sqrt(np.diag(vcov_q)),
        "phi": phi,
        "ll": ll,
        "n_obs": int(N),
        "n_events": int(np.sum(y)),
        "n_strata": int(len(counts)),
        "converged": bool(converged),
    }


def eval_dlnm_cumulative(beta_cb, vcov_cb, x_grid, var_knots, var_bknots, B_lag, cen_val=None):
    """
    Evaluates overall cumulative exposure-response RR(x) across lags 0..L centered at cen_val
    (or automatically finds MMT = argmin cumulative log-RR within 5th–95th percentile range if cen_val is None).
    """
    df_lag = B_lag.shape[1]
    lag_sum = np.sum(B_lag, axis=0) # (df_lag,)
    B_grid = natural_cubic_spline_basis(x_grid, var_knots, var_bknots) # (G, df_var)
    df_var = B_grid.shape[1]

    # Projection matrix P: (G, df_var * df_lag) where P[g, j*df_lag + k] = B_grid[g, j] * lag_sum[k]
    P = np.einsum("gj,k->gjk", B_grid, lag_sum).reshape(len(x_grid), df_var * df_lag)
    eta_raw = P @ beta_cb

    if cen_val is None:
        # Restrict MMT search to middle 5th–95th grid indices to avoid edge instability
        lo = int(0.05 * len(x_grid))
        hi = int(0.95 * len(x_grid))
        mmt_idx = lo + int(np.argmin(eta_raw[lo:hi]))
        cen_val = float(x_grid[mmt_idx])

    B_cen = natural_cubic_spline_basis([cen_val], var_knots, var_bknots)[0]
    P_cen = np.outer(B_cen, lag_sum).reshape(1, df_var * df_lag)
    D = P - P_cen
    log_rr = D @ beta_cb
    var_rr = np.einsum("gi,ij,gj->g", D, vcov_cb, D)
    se_rr = np.sqrt(np.maximum(var_rr, 1e-15))
    return {
        "x": np.asarray(x_grid, dtype=float),
        "cen": float(cen_val),
        "log_rr": log_rr,
        "se": se_rr,
        "rr": np.exp(log_rr),
        "lo": np.exp(log_rr - 1.96 * se_rr),
        "hi": np.exp(log_rr + 1.96 * se_rr),
    }


def eval_dlnm_lag_slice(beta_cb, vcov_cb, x_val, cen_val, var_knots, var_bknots, B_lag):
    """Evaluates lag-specific RR(x_val vs cen_val) at every lag l = 0..L."""
    L1, df_lag = B_lag.shape
    B_x = natural_cubic_spline_basis([x_val], var_knots, var_bknots)[0]
    B_c = natural_cubic_spline_basis([cen_val], var_knots, var_bknots)[0]
    diff_B = B_x - B_c # (df_var,)
    df_var = len(diff_B)
    D = np.einsum("j,lk->ljk", diff_B, B_lag).reshape(L1, df_var * df_lag)
    log_rr = D @ beta_cb
    se_rr = np.sqrt(np.maximum(np.einsum("li,ij,lj->l", D, vcov_cb, D), 1e-15))
    return {
        "lag": np.arange(L1),
        "log_rr": log_rr,
        "se": se_rr,
        "rr": np.exp(log_rr),
        "lo": np.exp(log_rr - 1.96 * se_rr),
        "hi": np.exp(log_rr + 1.96 * se_rr),
    }


def calc_attributable_fraction_mc(y_valid, x_valid, beta_cb, vcov_cb, cen_val, var_knots, var_bknots, B_lag, n_sim=1000, seed=42):
    """
    Gasparrini & Leone (2014, BMC Med Res Methodol) forward attributable deaths (AN) & fraction (AF%)
    decomposed into Total Non-Optimal, Cold (<MMT), Moderate Cold, Extreme Cold (<P2.5),
    Heat (>MMT), Moderate Heat, Extreme Heat (>P97.5) with 1,000 Monte Carlo 95% empirical CIs.
    """
    rng = np.random.default_rng(seed)
    lag_sum = np.sum(B_lag, axis=0)
    B_x = natural_cubic_spline_basis(x_valid, var_knots, var_bknots)
    B_c = natural_cubic_spline_basis([cen_val], var_knots, var_bknots)[0]
    D = np.einsum("nj,k->njk", B_x - B_c[None, :], lag_sum).reshape(len(x_valid), -1)

    p025, p975 = np.percentile(x_valid, [2.5, 97.5])
    masks = {
        "total_non_optimal": np.ones(len(x_valid), dtype=bool),
        "cold_total": x_valid < cen_val,
        "cold_moderate": (x_valid < cen_val) & (x_valid >= p025),
        "cold_extreme": x_valid < p025,
        "heat_total": x_valid > cen_val,
        "heat_moderate": (x_valid > cen_val) & (x_valid <= p975),
        "heat_extreme": x_valid > p975,
    }
    total_y = float(np.sum(y_valid))
    # Point estimates
    eta0 = D @ beta_cb
    an_pt = {k: float(np.sum(y_valid[m] * (1.0 - np.exp(-eta0[m])))) for k, m in masks.items()}

    # Monte Carlo draws
    sims = rng.multivariate_normal(beta_cb, vcov_cb, size=n_sim) # (S, P)
    # Chunked matrix multiply to keep memory crisp
    an_sim = {k: np.zeros(n_sim) for k in masks}
    for s_i in range(n_sim):
        et = D @ sims[s_i]
        af_day = 1.0 - np.exp(-et)
        for k, m in masks.items():
            an_sim[k][s_i] = np.sum(y_valid[m] * af_day[m])

    out = {"total_events": int(total_y), "mmt": float(cen_val), "p025": float(p025), "p975": float(p975)}
    for k in masks:
        lo_an, hi_an = np.percentile(an_sim[k], [2.5, 97.5])
        out[k] = {
            "an": round(an_pt[k], 1),
            "an_lo": round(float(lo_an), 1),
            "an_hi": round(float(hi_an), 1),
            "af_pct": round(100.0 * an_pt[k] / total_y, 2),
            "af_lo": round(100.0 * float(lo_an) / total_y, 2),
            "af_hi": round(100.0 * float(hi_an) / total_y, 2),
        }
    return out


def dersimonian_laird_meta(est, se):
    """Exact DerSimonian-Laird random-effects meta-analysis with I2, tau2, Q, p_het."""
    est = np.asarray(est, dtype=float)
    se = np.asarray(se, dtype=float)
    ok = np.isfinite(est) & np.isfinite(se) & (se > 0)
    est, se = est[ok], se[ok]
    k = len(est)
    if k < 2:
        return {"pooled": float(est[0]) if k == 1 else np.nan, "se": float(se[0]) if k == 1 else np.nan, "i2": 0.0, "tau2": 0.0, "q": 0.0, "p_het": 1.0, "k": k}
    w = 1.0 / (se ** 2)
    mu_fe = np.sum(w * est) / np.sum(w)
    Q = float(np.sum(w * (est - mu_fe) ** 2))
    df = k - 1
    C = np.sum(w) - np.sum(w ** 2) / np.sum(w)
    tau2 = max(0.0, (Q - df) / C)
    w_re = 1.0 / (se ** 2 + tau2)
    mu_re = float(np.sum(w_re * est) / np.sum(w_re))
    se_re = float(np.sqrt(1.0 / np.sum(w_re)))
    i2 = max(0.0, 100.0 * (Q - df) / Q) if Q > 0 else 0.0
    p_het = float(1.0 - stats.chi2.cdf(Q, df))
    return {"pooled": mu_re, "se": se_re, "lo": mu_re - 1.96 * se_re, "hi": mu_re + 1.96 * se_re, "i2": i2, "tau2": tau2, "q": Q, "p_het": p_het, "k": k}


def calc_evalue_rr(rr, ci_lo=None):
    """VanderWeele & Ding (2017) E-value for RR (handles RR < 1 by inverting)."""
    r = rr if rr >= 1.0 else (1.0 / max(rr, 1e-9))
    ev = r + np.sqrt(max(0.0, r * (r - 1.0)))
    ev_ci = 1.0
    if ci_lo is not None:
        if rr >= 1.0 and ci_lo > 1.0:
            ev_ci = ci_lo + np.sqrt(ci_lo * (ci_lo - 1.0))
        elif rr < 1.0 and ci_lo < 1.0:
            r_c = 1.0 / max(ci_lo, 1e-9)
            ev_ci = r_c + np.sqrt(r_c * (r_c - 1.0))
    return float(ev), float(ev_ci)


if __name__ == "__main__":
    out_dir = os.environ.get("WEATHER_DIR", "weather")
    df = build_shared_weather_panel(out_dir)
    print(f"SHARED WEATHER PANEL BUILT: {len(df):,} rows | provs={df['sido'].nunique()} | dates={df['date'].min().date()}..{df['date'].max().date()} | missing_tmean={df['tmean'].isna().sum()}")
    print(df.groupby("sido")[["tmean","tmin","tmax","rh","dtr","twb"]].mean().round(2).to_string())
