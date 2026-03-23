

import os
import numpy as np
import pandas as pd
import statsmodels.api as sm

BASE = r"C:\Users\39320\Desktop\unibo\Tesi"
INP  = os.path.join(BASE, "03_data_work", "output", "mega_panel.csv")

OUTDIR = os.path.join(BASE, "03_data_work", "output", "point32")
os.makedirs(OUTDIR, exist_ok=True)

TAG = "MEGA_PANEL_PAPERCONTROLS_POINT32"

OUTCSV = os.path.join(OUTDIR, f"point32_twfe_baseline_{TAG}.csv")
OUTTXT = os.path.join(OUTDIR, f"point32_twfe_baseline_{TAG}.txt")

def twoway_demean(s: pd.Series, entity: pd.Series, time: pd.Series) -> pd.Series:
    """Within transform for two-way FE (entity + time)."""
    overall = s.mean()
    ent_m = s.groupby(entity).transform("mean")
    tim_m = s.groupby(time).transform("mean")
    return s - ent_m - tim_m + overall

def run_twfe(df: pd.DataFrame, y: str, X: list, entity="iso3_sic", time="year", cluster="iso3_sic"):
    """OLS on within-transformed variables with cluster-robust SE."""
    
    use = df[[y, entity, time] + X].dropna().copy()

    y_dm = twoway_demean(use[y], use[entity], use[time])
    X_dm = pd.concat([twoway_demean(use[x], use[entity], use[time]) for x in X], axis=1)
    X_dm.columns = X

    res = sm.OLS(y_dm, X_dm).fit(cov_type="cluster", cov_kwds={"groups": use[cluster]})
    return res, use


df = pd.read_csv(INP)
df["year"] = df["year"].astype(int)


DVs = ["Ln1p_Pat", "Ln1p_Cite_orbis_zeroimp", "Ln1p_Nfirm"]

X = [
    "Lib_t3",
    "VA_share_l1",
    "lnGDPpc_l1",
    "VGDP_t",
    "HumCap_l1",
    "TradeOpen_l1",
    "Gov_l1",
    "intensity_l1",
]

required = ["iso3_sic", "year"] + DVs + X
missing = [c for c in required if c not in df.columns]
if missing:
    raise ValueError(f"Missing columns in mega_panel for point 3.2: {missing}")


rows = []
log_lines = []

log_lines.append(f"TAG: {TAG}")
log_lines.append(f"INPUT: {INP}")
log_lines.append(f"Rows (raw): {len(df)} | clusters iso3×sic: {df['iso3_sic'].nunique()}")
log_lines.append(f"TradeOpen sanity (t-1): mean={df['TradeOpen_l1'].mean():.4f}, median={df['TradeOpen_l1'].median():.4f}")
log_lines.append(f"Gov sanity (t-1): mean={df['Gov_l1'].mean():.4f}, median={df['Gov_l1'].median():.4f}")
log_lines.append("")

for dv in DVs:
    res, used = run_twfe(df, dv, X)

    
    row = {
        "depvar": dv,
        "N": int(res.nobs),
        "R2_within": float(res.rsquared),
        "b_Lib_t3": float(res.params.get("Lib_t3", np.nan)),
        "se_Lib_t3": float(res.bse.get("Lib_t3", np.nan)),
        "p_Lib_t3": float(res.pvalues.get("Lib_t3", np.nan)),
    }
    for c in X[1:]:
        row[f"b_{c}"]  = float(res.params.get(c, np.nan))
        row[f"se_{c}"] = float(res.bse.get(c, np.nan))
        row[f"p_{c}"]  = float(res.pvalues.get(c, np.nan))

    rows.append(row)

    
    log_lines.append("=" * 100)
    log_lines.append(f"TWFE baseline | DV={dv} | Estimation rows={len(used)} | clusters={used['iso3_sic'].nunique()}")
    log_lines.append(res.summary().as_text())
    log_lines.append("")

out = pd.DataFrame(rows)
out.to_csv(OUTCSV, index=False)

with open(OUTTXT, "w", encoding="utf-8") as f:
    f.write("\n".join(log_lines))


print("Saved:")
print(" -", OUTCSV)
print(" -", OUTTXT)
print("Estimation sample rows (min across DVs may differ):", out["N"].min())

print("Key coeff (Lib_t3) by DV:")
for _, r in out.iterrows():
    print(f"  {r['depvar']}: b={r['b_Lib_t3']:.4f}, se={r['se_Lib_t3']:.4f}, p={r['p_Lib_t3']:.4g}")
