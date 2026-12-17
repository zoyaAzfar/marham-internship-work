import datetime as dt
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

DATA = Path("data")
OUT = Path("figures")
OUT.mkdir(exist_ok=True)
YEARS = list(range(2022, 2027))


def nth_weekday(year, month, weekday, n):
    d = dt.date(year, month, 1)
    d += dt.timedelta(days=(weekday - d.weekday()) % 7)
    return d + dt.timedelta(weeks=n - 1)


# same dates as the lift script (verify against WHO before publishing)
DATES = {
    "cancer": lambda y: dt.date(y, 2, 4),
    "kidney": lambda y: nth_weekday(y, 3, 3, 2),
    "tb": lambda y: dt.date(y, 3, 24),
    "asthma": lambda y: nth_weekday(y, 5, 1, 1),
    "thalassemia": lambda y: dt.date(y, 5, 8),
    "hypertension": lambda y: dt.date(y, 5, 17),
    "tobacco": lambda y: dt.date(y, 5, 31),
    "hepatitis": lambda y: dt.date(y, 7, 28),
    "breastfeeding": lambda y: dt.date(y, 8, 4),
    "contraception": lambda y: dt.date(y, 9, 26),
    "rabies": lambda y: dt.date(y, 9, 28),
    "heart": lambda y: dt.date(y, 9, 29),
    "mental": lambda y: dt.date(y, 10, 10),
    "polio": lambda y: dt.date(y, 10, 24),
    "diabetes": lambda y: dt.date(y, 11, 14),
}
LABEL = {
    "cancer": "Cancer (4 Feb)", "kidney": "Kidney (Mar)", "tb": "TB (24 Mar)",
    "asthma": "Asthma (May)", "thalassemia": "Thalassaemia (8 May)",
    "hypertension": "Hypertension (17 May)", "tobacco": "No Tobacco (31 May)",
    "hepatitis": "Hepatitis (28 Jul)", "breastfeeding": "Breastfeeding (1-7 Aug)",
    "contraception": "Contraception (26 Sep)", "rabies": "Rabies (28 Sep)",
    "heart": "Heart (29 Sep)", "mental": "Mental Health (10 Oct)",
    "polio": "Polio (24 Oct)", "diabetes": "Diabetes (14 Nov)",
}


def load_csv(path):
    """Reads our cached files and manual Trends downloads (which have title rows)."""
    lines = Path(path).read_text(encoding="utf-8-sig").splitlines()
    start = next(i for i, l in enumerate(lines)
                 if l.lower().startswith(("week", "date", "day", "month", "time")))
    df = pd.read_csv(path, skiprows=start, encoding="utf-8-sig")
    df.columns = ["date", "value"] + list(df.columns[2:])
    df["date"] = pd.to_datetime(df["date"])
    df["value"] = pd.to_numeric(df["value"].replace("<1", 0), errors="coerce")
    df = df[["date", "value"]].dropna().sort_values("date").reset_index(drop=True)
    return df.iloc[:-1]  # drop the final, incomplete week

res = pd.read_csv("lift_by_year.csv")
# Tobacco has too little volume (missing years and a zero): treat as insufficient data
res.loc[res["day"] == "tobacco", ["lift", "percentile"]] = np.nan

# ---------- Figure 1: heatmap of percentile, with lift written in each cell ----------
pct = res.pivot(index="day", columns="year", values="percentile")
lift = res.pivot(index="day", columns="year", values="lift")
order = pct.mean(axis=1).sort_values(ascending=False, na_position="last").index
pct, lift = pct.loc[order], lift.loc[order]

fig, ax = plt.subplots(figsize=(7.5, 6))
cmap = plt.get_cmap("YlOrRd").copy()
cmap.set_bad("#dddddd")
im = ax.imshow(np.ma.masked_invalid(pct.values), cmap=cmap, vmin=0, vmax=100, aspect="auto")
ax.set_xticks(range(len(YEARS)), YEARS)
ax.set_yticks(range(len(order)), [LABEL[d] for d in order])
for i in range(pct.shape[0]):
    for j in range(pct.shape[1]):
        v, p = lift.values[i, j], pct.values[i, j]
        txt = "n/a" if np.isnan(v) else f"{v:.2f}"
        ax.text(j, i, txt, ha="center", va="center", fontsize=8,
                color="white" if (not np.isnan(p) and p > 75) else "black")
cb = fig.colorbar(im, ax=ax)
cb.set_label("Percentile of awareness-day week among all weeks")
ax.set_title("Search interest around health days, Pakistan (Google Trends)\n"
             "colour = percentile, number = lift vs baseline", fontsize=10)
fig.tight_layout()
fig.savefig(OUT / "fig1_heatmap.png", dpi=200)
plt.close(fig)

# ---------- Figure 2: lift per year, one row per day ----------
fig, ax = plt.subplots(figsize=(7.5, 6))
for i, d in enumerate(order):
    vals = lift.loc[d].dropna()
    ax.scatter(vals.values, [i] * len(vals), s=35, color="#1f77b4", zorder=3)
    if len(vals):
        ax.plot([vals.min(), vals.max()], [i, i], color="#bbbbbb", zorder=2)
ax.axvline(1.0, color="black", lw=0.8)
ax.axvline(1.2, color="red", lw=0.8, ls="--")
ax.set_yticks(range(len(order)), [LABEL[d] for d in order])
ax.invert_yaxis()
ax.set_xlabel("Lift (window week / baseline). 1.0 = no change, dashed = 1.2 threshold")
ax.set_title("Lift in each year (2022-2026); each dot is one year", fontsize=10)
ax.set_xscale("log")
ax.set_xticks([0.5, 1, 1.2, 2, 5], ["0.5", "1", "1.2", "2", "5"])
fig.tight_layout()
fig.savefig(OUT / "fig2_lift_by_year.png", dpi=200)
plt.close(fig)

# ---------- Figure 3: weekly series for the strongest days, day marked ----------
TOP = ["mental", "thalassemia", "hypertension", "diabetes", "breastfeeding", "hepatitis"]
fig, axes = plt.subplots(2, 3, figsize=(11, 6), sharey=False)
for ax, name in zip(axes.flat, TOP):
    path = DATA / f"trends_{name}_PK_5y.csv"
    if not path.exists():
        ax.set_title(f"{LABEL[name]} - file missing")
        continue
    df = load_csv(path)
    ax.plot(df["date"], df["value"], lw=0.9, color="#333333")
    for y in YEARS:
        d = pd.Timestamp(DATES[name](y))
        if df["date"].min() <= d <= df["date"].max():
            ax.axvline(d, color="red", lw=0.9, ls="--", alpha=0.8)
    ax.set_title(LABEL[name], fontsize=9)
    ax.tick_params(labelsize=7)
fig.suptitle("Weekly search interest (0-100, relative to each series' own peak); "
             "red dashed lines = awareness day", fontsize=10)
fig.tight_layout()
fig.savefig(OUT / "fig3_weekly_series.png", dpi=200)
plt.close(fig)

print("Saved figures to", OUT.resolve())
