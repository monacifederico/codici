
import os
import numpy as np
import pandas as pd
import statsmodels.api as sm
from math import sqrt

BASE = r"C:\Users\39320\Desktop\unibo\Tesi"
INP  = os.path.join(BASE, "03_data_work", "output", "mega_panel.csv")

OUTDIR = os.path.join(BASE, "03_data_work", "output", "point33")
os.makedirs(OUTDIR, exist_ok=True)

TAG = "MEGA_PANEL_PAPERCONTROLS_POINT33"

OUTCSV = os.path.join(OUTDIR, f"point33_table4_{TAG}_CENTERED.csv")
OUTTXT = os.path.join(OUTDIR, f"point33_table4_{TAG}_CENTERED.txt")
OUTMAG = os.path.join(OUTDIR, f"point33_table4_magnitude_{TAG}_CENTERED.csv")


def twoway_demean(s: pd.Series, entity: pd.Series, time: pd.Series) -> pd.Series:
    overall = s.mean()
    ent_m = s.groupby(entity).transform("mean")
    tim_m = s.groupby(time).transform("mean")
    return s - ent_m - tim_m + overall

def run_twfe(df: pd.DataFrame, y: str, X: list, entity="iso3_sic", time="year", cluster="iso3_sic"):
    use = df[[y, entity, time] + X].dropna().copy()

    y_dm = twoway_demean(use[y], use[entity], use[time])
    X_dm = pd.concat([twoway_demean(use[x], use[entity], use[time]) for x in X], axis=1)
    X_dm.columns = X

    res = sm.OLS(y_dm, X_dm).fit(cov_type="cluster", cov_kwds={"groups": use[cluster]})
    return res, use

def sigstars(p):
    if p < 0.01: return "***"
    if p < 0.05: return "**"
    if p < 0.10: return "*"
    return ""

df = pd.read_csv(INP)
df["year"] = df["year"].astype(int)

# DVs (paper)
DVs = [
    ("Patents", "Ln1p_Pat"),
    ("Citations", "Ln1p_Cite_orbis_zeroimp"),
    ("Firms", "Ln1p_Nfirm"),
]

controls = [
    "VA_share_l1",
    "lnGDPpc_l1",
    "VGDP_t",
    "HumCap_l1",
    "TradeOpen_l1",
    "Gov_l1",
]

need = ["iso3_sic", "year", "Lib_t3", "intensity_l1"] + controls + [c for _, c in DVs]
missing = [c for c in need if c not in df.columns]
if missing:
    raise ValueError(f"Missing columns in mega_panel for point 3.3: {missing}")

df["intensity_l1"] = pd.to_numeric(df["intensity_l1"], errors="coerce")
I_mean = df["intensity_l1"].mean(skipna=True)
df["intensity_c"] = df["intensity_l1"] - I_mean

df["LibXIntensity_c"] = df["Lib_t3"] * df["intensity_c"]

for x in controls:
    df[f"{x}XIntensity_c"] = pd.to_numeric(df[x], errors="coerce") * df["intensity_c"]

X_A = ["Lib_t3", "LibXIntensity_c"] + controls + ["intensity_c"]

X_B = X_A + [f"{x}XIntensity_c" for x in controls]

rows = []
txt = []

txt.append(f"TAG: {TAG}")
txt.append(f"INPUT: {INP}")
txt.append(f"Rows (raw): {len(df)} | clusters iso3×sic: {df['iso3_sic'].nunique()}")
txt.append(f"TradeOpen sanity (t-1): mean={df['TradeOpen_l1'].mean():.4f}, median={df['TradeOpen_l1'].median():.4f}")
txt.append(f"Gov sanity (t-1): mean={df['Gov_l1'].mean():.4f}, median={df['Gov_l1'].median():.4f}")
txt.append(f"Mean Intensity (for centering): {I_mean:.4f}")
txt.append("")

for label, y in DVs:
    resA, useA = run_twfe(df, y, X_A)
    bA = float(resA.params["LibXIntensity_c"])
    seA = float(resA.bse["LibXIntensity_c"])
    pA = float(resA.pvalues["LibXIntensity_c"])

    rows.append({
        "DV": label,
        "Spec": "Panel A (baseline)",
        "N": int(resA.nobs),
        "b_Lib": float(resA.params["Lib_t3"]),
        "se_Lib": float(resA.bse["Lib_t3"]),
        "p_Lib": float(resA.pvalues["Lib_t3"]),
        "b_LibXIntensity": bA,
        "se_LibXIntensity": seA,
        "p_LibXIntensity": pA,
        "stars_LibXIntensity": sigstars(pA),
        "R2_within": float(resA.rsquared),
    })

    txt.append("="*110)
    txt.append(f"Panel A | DV={label} ({y}) | N={int(resA.nobs)} | clusters={useA['iso3_sic'].nunique()}")
    txt.append(f"  Lib×Intensity_c: b={bA:.4f}, se={seA:.4f}, p={pA:.4g} {sigstars(pA)}")
    txt.append(resA.summary().as_text())
    txt.append("")

   
    resB, useB = run_twfe(df, y, X_B)
    bB = float(resB.params["LibXIntensity_c"])
    seB = float(resB.bse["LibXIntensity_c"])
    pB = float(resB.pvalues["LibXIntensity_c"])

    rows.append({
        "DV": label,
        "Spec": "Panel B (controls×Intensity)",
        "N": int(resB.nobs),
        "b_Lib": float(resB.params["Lib_t3"]),
        "se_Lib": float(resB.bse["Lib_t3"]),
        "p_Lib": float(resB.pvalues["Lib_t3"]),
        "b_LibXIntensity": bB,
        "se_LibXIntensity": seB,
        "p_LibXIntensity": pB,
        "stars_LibXIntensity": sigstars(pB),
        "R2_within": float(resB.rsquared),
    })

    txt.append("="*110)
    txt.append(f"Panel B | DV={label} ({y}) | N={int(resB.nobs)} | clusters={useB['iso3_sic'].nunique()}")
    txt.append(f"  Lib×Intensity_c: b={bB:.4f}, se={seB:.4f}, p={pB:.4g} {sigstars(pB)}")
    txt.append(resB.summary().as_text())
    txt.append("")

out = pd.DataFrame(rows)
out.to_csv(OUTCSV, index=False)

with open(OUTTXT, "w", encoding="utf-8") as f:
    f.write("\n".join(txt))

I = df["intensity_l1"].dropna()
delta_I = float(I.quantile(0.75) - I.quantile(0.25))

mag_rows = []
for label, y in DVs:
    r = out[(out["DV"] == label) & (out["Spec"] == "Panel A (baseline)")].iloc[0]
    beta = float(r["b_LibXIntensity"])

    log_change = beta * delta_I
    pct_impact = np.exp(log_change) - 1

    mag_rows.append({
        "DV": label,
        "Beta_LibXIntensity": beta,
        "Delta_Intensity_Q75_Q25": delta_I,
        "Log_Change": log_change,
        "Pct_Impact": pct_impact,
    })

mag = pd.DataFrame(mag_rows)
mag.to_csv(OUTMAG, index=False)

print("DONE.")
print("Saved:", OUTCSV)
print("Saved:", OUTTXT)
print("Saved:", OUTMAG)
print(f"TradeOpen sanity: mean={df['TradeOpen_l1'].mean():.4f}, median={df['TradeOpen_l1'].median():.4f}")
print(f"Centering: mean intensity = {I_mean:.4f} | Delta Intensity (Q75-Q25) = {delta_I:.4f}")

for label, y in DVs:
    rA = out[(out["DV"]==label) & (out["Spec"]=="Panel A (baseline)")].iloc[0]
    rB = out[(out["DV"]==label) & (out["Spec"]=="Panel B (controls×Intensity)")].iloc[0]
    print(f"\n{label}:")
    print(f"  Panel A: Lib×I b={rA['b_LibXIntensity']:.4f} (p={rA['p_LibXIntensity']:.4g}) {rA['stars_LibXIntensity']}")
    print(f"  Panel B: Lib×I b={rB['b_LibXIntensity']:.4f} (p={rB['p_LibXIntensity']:.4g}) {rB['stars_LibXIntensity']}")
