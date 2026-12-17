# pip install pytrends pandas
import time, random, datetime as dt
from pathlib import Path
import pandas as pd
from pytrends.request import TrendReq

DATA = Path("data"); DATA.mkdir(exist_ok=True)

def nth_weekday(year, month, weekday, n):
    d = dt.date(year, month, 1)
    d += dt.timedelta(days=(weekday - d.weekday()) % 7)
    return d + dt.timedelta(weeks=n - 1)

# name: (search term, function(year) -> date)
DAYS = {
    "cancer":       ("cancer",         lambda y: dt.date(y, 2, 4)),
    "kidney":       ("kidney disease", lambda y: nth_weekday(y, 3, 3, 2)),  # 2nd Thu Mar
    "tb":           ("tuberculosis",   lambda y: dt.date(y, 3, 24)),
    "asthma":       ("asthma",         lambda y: nth_weekday(y, 5, 1, 1)),  # 1st Tue May
    "thalassemia":  ("thalassemia",    lambda y: dt.date(y, 5, 8)),
    "hypertension": ("hypertension",   lambda y: dt.date(y, 5, 17)),
    "tobacco":      ("quit smoking",   lambda y: dt.date(y, 5, 31)),
    "hepatitis":    ("hepatitis",      lambda y: dt.date(y, 7, 28)),
    "breastfeeding":("breastfeeding",  lambda y: dt.date(y, 8, 4)),         # mid-week
    "contraception":("birth control",  lambda y: dt.date(y, 9, 26)),
    "rabies":       ("rabies",         lambda y: dt.date(y, 9, 28)),
    "heart":        ("heart attack",   lambda y: dt.date(y, 9, 29)),
    "mental":       ("mental health",  lambda y: dt.date(y, 10, 10)),
    "polio":        ("polio",          lambda y: dt.date(y, 10, 24)),
    "diabetes":     ("diabetes",       lambda y: dt.date(y, 11, 14)),
}
YEARS = range(2022, 2027)

def load_csv(path):
    # works for both our cached files and manual Trends downloads
    df = pd.read_csv(path, skiprows=lambda i: i in (0, 1) and "Category" in open(path).readline())
    df.columns = ["date", "value"] + list(df.columns[2:])
    df["date"] = pd.to_datetime(df["date"])
    df["value"] = pd.to_numeric(df["value"].replace("<1", 0), errors="coerce")
    return df[["date", "value"]].dropna().reset_index(drop=True)

def fetch(name, term, tries=4):
    path = DATA / f"trends_{name}_PK_5y.csv"
    if path.exists():
        return load_csv(path)
    pt = TrendReq(hl="en-US", tz=300)
    for k in range(tries):
        try:
            pt.build_payload([term], cat=45, timeframe="today 5-y", geo="PK")
            df = pt.interest_over_time().reset_index()
            df = df.rename(columns={term: "value"})[["date", "value"]]
            df.to_csv(path, index=False)
            time.sleep(random.uniform(15, 30))
            return df
        except Exception as e:
            wait = 60 * (k + 1)
            print(f"{name}: {e} - waiting {wait}s")
            time.sleep(wait)
    print(f"{name}: FAILED - download CSV manually to {path}")
    return None

def lifts(df, date_fn):
    # drop the final, incomplete week
    df = df.sort_values("date").iloc[:-1].reset_index(drop=True)
    base = df["value"].shift(2).rolling(4).mean()
    df["lift"] = df["value"] / base.where(base >= 5)
    out = []
    for y in YEARS:
        d = pd.Timestamp(date_fn(y))
        idx = df.index[(df["date"] <= d) & (df["date"] > d - pd.Timedelta(days=7))]
        if len(idx) == 0 or pd.isna(df.loc[idx[0], "lift"]):
            out.append((y, None, None, None)); continue
        i = idx[0]
        l = df.loc[i, "lift"]
        pct = (df["lift"].dropna() < l).mean() * 100
        prev = df.loc[i - 1, "lift"] if i > 0 else None
        out.append((y, round(l, 2), round(pct),
                    None if prev is None or pd.isna(prev) else round(prev, 2)))
    return out

rows = []
for name, (term, fn) in DAYS.items():
    df = fetch(name, term)
    if df is None:
        continue
    for y, l, pct, prev in lifts(df, fn):
        rows.append({"day": name, "year": y, "lift": l,
                     "percentile": pct, "lift_week_before": prev})

res = pd.DataFrame(rows)
summary = res.groupby("day").agg(
    mean_lift=("lift", "mean"),
    median_lift=("lift", "median"),
    years_above_1_2=("lift", lambda s: (s > 1.2).sum()),
    years_pct_90=("percentile", lambda s: (s >= 90).sum()),
    mean_percentile=("percentile", "mean"),
    years_with_data=("lift", "count"),
    lift_week_before=("lift_week_before", "mean"),
).round(2).sort_values("mean_lift", ascending=False)

res.to_csv("lift_by_year.csv", index=False)
summary.to_csv("lift_summary.csv")
print(summary)
