# %%
import csv, json, re, sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

pd.set_option("display.width", 200, "display.max_columns", 30, "display.max_colwidth", 90)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})

DATA, RESULTS, CACHE = Path("data"), Path("results"), Path("cache")
FIGS = RESULTS / "figs"; FIGS.mkdir(parents=True, exist_ok=True)
LANGS = ["english", "roman_urdu", "urdu_script", "mixed"]
MIN_CELL = 5          # same small-cell rule as the pipeline

# Reuse the cleaning / translation functions from the topic-model script (no heavy imports happen on import).
sys.path.insert(0, ".")
try:
    import topic_modelling as tm
except ImportError:
    import topic_model as tm          # the name used in the script's own docstring


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return pd.DataFrame([json.loads(l) for l in f if l.strip()])


def exists(*paths):
    missing = [str(p) for p in paths if not Path(p).exists()]
    if missing:
        print("Skipping: missing", ", ".join(missing))
    return not missing


def savefig(name):
    plt.tight_layout(); plt.savefig(FIGS / f"{name}.png", bbox_inches="tight"); plt.show()


# %% [markdown]
# ## 1. Load the tagged questions and get an overview

# %%
df = read_jsonl(DATA / "questions_tagged.jsonl")
df["title"], df["text"] = df["title"].fillna(""), df["text"].fillna("")
df["date_dt"] = pd.to_datetime(df["date"], errors="coerce", utc=True)
df["title_len"] = df["title"].str.len()
df["text_len"] = df["text"].str.len()
df["words"] = (df["title"] + " " + df["text"]).str.split().str.len()

print(f"{len(df)} questions, {df['speciality'].nunique()} specialities")
print(f"No parsable date: {df['date_dt'].isna().sum()}   Empty text: {(df['text_len'] == 0).sum()}   "
      f"Empty title: {(df['title_len'] == 0).sum()}")
print(f"Duplicate ids: {df['id'].duplicated().sum()}   Duplicate title+text: {df.duplicated(['title', 'text']).sum()}")
df.head(3)[["id", "speciality", "date", "lang", "title", "text"]]            # PRIVATE (raw text)

# %% [markdown]
# ## 2. Specialities and languages

# %%
spec_counts = df["speciality"].value_counts()
lang_counts = df["lang"].value_counts().reindex(LANGS).fillna(0).astype(int)
display_tbl = pd.DataFrame({"n": lang_counts, "%": (100 * lang_counts / len(df)).round(1)})
print(display_tbl)

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
spec_counts.sort_values().plot.barh(ax=ax[0], color="#2b5d8a"); ax[0].set_title("Questions per speciality")
lang_counts.plot.bar(ax=ax[1], color="#8a2b3d", rot=0); ax[1].set_title("Questions per language")
savefig("01_speciality_language")

# %%
# Language mix inside each speciality (rows sum to 100%)
mix = pd.crosstab(df["speciality"], df["lang"], normalize="index").reindex(columns=LANGS, fill_value=0) * 100
mix = mix.sort_values("english")
mix.plot.barh(stacked=True, figsize=(9, 5), colormap="viridis")
plt.xlabel("% of speciality"); plt.title("Language mix by speciality"); plt.legend(loc="upper left", bbox_to_anchor=(1, 1))
savefig("02_language_by_speciality")
mix.round(1)

# %% [markdown]
# ## 3. How trustworthy is the language tagger?
# Low-confidence = fewer than 3 marker words. `ru_share` is the share of Roman Urdu words among marker words.

# %%
print("Low-confidence share by language:")
print(df.groupby("lang")["low_conf"].agg(["mean", "sum", "size"]).round(3))

latin = df[df["urdu_share"] < 0.1]
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
latin["ru_share"].plot.hist(bins=40, ax=ax[0], color="#555")
for x in (0.25, 0.75):
    ax[0].axvline(x, color="red", ls="--")
ax[0].set_title("Roman-Urdu share (Latin-script questions)\nred = thresholds 0.25 / 0.75"); ax[0].set_xlabel("ru_share")
df["urdu_share"].plot.hist(bins=40, ax=ax[1], color="#555", log=True)
ax[1].set_title("Urdu-script share of letters (log y)"); ax[1].set_xlabel("urdu_share")
savefig("03_tagger_diagnostics")

# Is a lot of the "mixed" class just borderline cases near a threshold?
border = latin[(latin["ru_share"].between(0.15, 0.35)) | (latin["ru_share"].between(0.65, 0.85))]
print(f"{len(border)} Latin-script questions ({100 * len(border) / len(latin):.1f}%) sit within 0.10 of a threshold")

# %% [markdown]
# ## 4. Length, and how often the title *is* the question
# On Marham the body is often filler ("answer this"), so the pipeline uses the title alone when it is long enough.

# %%
df["raw_len"] = [len(tm.build_raw(t, x, tm.TITLE_MIN_LEN)) for t, x in zip(df["title"], df["text"])]
df["title_only"] = [len(tm.TITLE_PREFIX.sub("", tm.clean_raw(t))) >= tm.TITLE_MIN_LEN for t in df["title"]]
print(f"Title used alone for {df['title_only'].mean():.1%} of questions")
print(df.groupby("lang")["title_only"].mean().round(2).rename("title_only share"))

fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
df["words"].clip(upper=200).plot.hist(bins=50, ax=ax[0], color="#2b5d8a")
ax[0].set_title("Words per question (clipped at 200)")
df.boxplot(column="words", by="lang", ax=ax[1], showfliers=False, grid=False)
ax[1].set_title("Words by language"); plt.suptitle("")
savefig("04_length")
df.groupby("lang")["words"].describe()[["count", "mean", "50%", "min", "max"]].round(1)

# %%
# Most common (lowercased) bodies: finds filler such as "answer this" that carries no content
body_filler = df["text"].str.lower().str.strip().value_counts().head(15)
print(body_filler)                                                           # PRIVATE-ish: raw text, but generic

# %% [markdown]
# ## 5. Time coverage

# %%
df["month"] = df["date_dt"].dt.strftime("%Y-%m")
monthly = df.groupby("month").size()
print(f"Date range: {df['date_dt'].min()}  to  {df['date_dt'].max()}")
monthly.plot(figsize=(11, 3.5), marker="o", ms=3, color="#2b5d8a"); plt.title("Questions per month in the sample")
savefig("05_monthly_counts")

# Because sampling was stratified by speciality (not time), check that no speciality sits in a very different period
df.groupby("speciality")["date_dt"].agg(["min", "median", "max"]).sort_values("median")

# %% [markdown]
# ## 6. De-identification checks (counts only)
# `marham.py` redacts emails, URLs, CNIC, phones, long numbers, @handles and "my name is ...".

# %%
PLACE = re.compile(r"\[[A-Z]+\]")
ph = Counter(p for t in (df["title"] + " " + df["text"]) for p in PLACE.findall(t))
print("Placeholders:", dict(ph))

BAD = re.compile(r"(?i)\b(i am|i'm)\s+\[NAME\]")     # same pattern as refetch_prep.py
n_bad = (df["title"] + " " + df["text"]).map(lambda t: bool(BAD.search(t))).sum()
print(f"Old-bug pattern 'I am/I'm [NAME]' remaining: {n_bad}  (should be 0 after the re-fetch)")

if CACHE.exists():
    n_cache = len(list(CACHE.glob("*.json")))
    print(f"cache/: {n_cache} records vs {len(df)} in questions_tagged.jsonl "
          f"(a gap means fetched after the last `tag` run, or some were dropped)")

# Capitalised words after "dr"/"doctor"/"sir"/"mam": possible leaked names (frequency only, no context)
leak = Counter(m.group(2).lower() for t in df["title"] + " " + df["text"]
               for m in re.finditer(r"\b(dr\.?|doctor|sir|madam|mam)\s+([A-Z][a-z]{2,})", t))
print("\nWords following Dr/Sir/Mam (check for personal names, if any look like names, extend PATTERNS):")
print(leak.most_common(25))

# %% [markdown]
# ## 7. Translation coverage (Roman Urdu -> English dictionary)
# Frequent tokens that are still Roman Urdu are candidates for `RU_EN` / `RU_DROP` in `topic_modelling.py`.

# %%
dfl = tm.load(tm.TITLE_MIN_LEN, translate_on=True)
stop = set(tm.build_stop())
tok = Counter(t for s in dfl["emb_text"] for t in tm.normalise(s).split() if t not in stop)
print(f"{len(tok)} distinct tokens. Top 120:")
items = tok.most_common(120)
for i in range(0, len(items), 6):
    print("  ".join(f"{w}({n})" for w, n in items[i:i + 6]))

# %%
# Share of Roman-Urdu-tagged questions where translation changed more than a quarter of the words
def changed_share(raw, tr):
    a, b = raw.lower().split(), tr.lower().split()
    return 1 - len(set(a) & set(b)) / max(len(set(a)), 1)

dfl["changed"] = [changed_share(r, t) for r, t in zip(dfl["raw"], dfl["emb_text"])]
print(dfl.groupby("lang")["changed"].describe()[["count", "mean", "50%"]].round(2))

# %% [markdown]
# ## 8. BERTopic results
# Uses `data/topics.jsonl` and `data/topic_info.csv` from `python topic_modelling.py run`.
# Topic ids are only valid for one run, so check the `THEMES` mapping still matches.

# %%
if exists(DATA / "topics.jsonl", DATA / "topic_info.csv"):
    tj = read_jsonl(DATA / "topics.jsonl")
    info = pd.read_csv(DATA / "topic_info.csv")
    n_topics = (info["topic"] != -1).sum()
    print(f"{len(tj)} questions, {n_topics} topics")
    print(f"Outliers before reduction: {(tj['topic_raw'] == -1).mean():.1%}   after: {(tj['topic'] == -1).mean():.1%}")
    missing = sorted(set(tj["topic"]) - set(tm.THEMES) - {-1})
    print("Topics not in THEMES:", missing or "none")
    sizes = tj["topic"].value_counts().sort_index()
    sizes.plot.bar(figsize=(11, 3.5), color="#2b5d8a"); plt.title("Questions per topic"); plt.xlabel("topic id")
    savefig("06_topic_sizes")
    info[["topic", "count", "share_reassigned_outliers", "keywords"]]

# %%
# Language artefact check: topics that are mostly one language, and force-assigned outliers (junk drawers)
if exists(DATA / "topic_info.csv"):
    lc = [f"share_{l}" for l in LANGS]
    t = info[info["topic"] != -1].set_index("topic")
    t[lc].plot.bar(stacked=True, figsize=(11, 4), colormap="viridis")
    plt.axhline(0.9, color="red", ls="--", lw=0.8); plt.title("Language mix per topic"); plt.ylabel("share")
    plt.legend(loc="upper left", bbox_to_anchor=(1, 1))
    savefig("07_topic_language_mix")
    print("Topics >90% one language:", t.index[t[lc].max(axis=1) > 0.9].tolist())
    print("Topics >50% reassigned outliers:", t.index[t["share_reassigned_outliers"] > 0.5].tolist())

# %%
# Do the three keyword views (c-TF-IDF / KeyBERT / MMR) agree? Print them side by side for the biggest topics.
if exists(DATA / "topic_info.csv"):
    for _, r in info[info["topic"] != -1].sort_values("count", ascending=False).head(8).iterrows():
        print(f"\nTopic {int(r['topic'])}  n={int(r['count'])}  theme: {tm.THEMES.get(int(r['topic']), '-')}")
        print("  c-TF-IDF:", r["keywords"]); print("  KeyBERT :", r["keybert"]); print("  MMR     :", r["mmr"])

# %% [markdown]
# ## 9. Themes (hand-merged topics)
# Needs `python topic_modelling.py themes` to have been run (writes `data/topics_themes.jsonl`).

# %%
if exists(DATA / "topics_themes.jsonl"):
    th = read_jsonl(DATA / "topics_themes.jsonl")
    th_counts = th["theme"].value_counts()
    print(th_counts.to_string())
    th_counts.sort_values().plot.barh(figsize=(8, 5), color="#8a2b3d"); plt.title("Questions per theme")
    savefig("08_theme_sizes")

# %%
# Which specialities ask about which themes? (row = speciality, % of its questions)
if exists(DATA / "topics_themes.jsonl"):
    ct = pd.crosstab(th["speciality"], th["theme"], normalize="index") * 100
    fig, ax = plt.subplots(figsize=(11, 6))
    im = ax.imshow(ct.values, cmap="Blues", aspect="auto")
    ax.set_xticks(range(ct.shape[1])); ax.set_xticklabels(ct.columns, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(ct.shape[0])); ax.set_yticklabels(ct.index, fontsize=8)
    for i in range(ct.shape[0]):
        for j in range(ct.shape[1]):
            if ct.values[i, j] >= 5:
                ax.text(j, i, f"{ct.values[i, j]:.0f}", ha="center", va="center", fontsize=7)
    plt.colorbar(im, label="% of speciality"); ax.set_title("Theme share within each speciality")
    savefig("09_speciality_by_theme")

    # Sanity check: the theme a speciality should own (e.g. dentistry -> dental) should dominate its row
    print(ct.idxmax(axis=1).rename("top theme").to_frame().join(ct.max(axis=1).round(0).rename("%")))

# %%
# Does language change WHAT people ask about? (row = theme, share of each language)
if exists(DATA / "topics_themes.jsonl"):
    lt = pd.crosstab(th["theme"], th["lang"], normalize="index").reindex(columns=LANGS, fill_value=0).round(2)
    print(lt.to_string())
    # Chi-square test of independence, if scipy is available
    try:
        from scipy.stats import chi2_contingency
        raw_ct = pd.crosstab(th["theme"], th["lang"]).reindex(columns=LANGS, fill_value=0)
        chi2, p, dof, _ = chi2_contingency(raw_ct.loc[:, raw_ct.sum() > 0])
        n = raw_ct.values.sum(); k = min(raw_ct.shape) - 1
        print(f"\nchi2={chi2:.1f}, dof={dof}, p={p:.2g}, Cramer's V={np.sqrt(chi2 / (n * k)):.3f}")
    except ImportError:
        print("pip install scipy for the chi-square test")

# %%
# Themes over time (monthly share). Thin months are noisy, so require >= 30 questions per month.
if exists(DATA / "topics_themes.jsonl"):
    th["month"] = pd.to_datetime(th["date"], errors="coerce", utc=True).dt.strftime("%Y-%m")
    mm = pd.crosstab(th["month"], th["theme"])
    mm = mm[mm.sum(axis=1) >= 30]
    if len(mm) >= 3:
        (mm.div(mm.sum(axis=1), axis=0) * 100).plot.area(figsize=(11, 4.5), colormap="tab20")
        plt.ylabel("% of month"); plt.title("Theme share by month (months with >= 30 questions)")
        plt.legend(loc="upper left", bbox_to_anchor=(1, 1), fontsize=7)
        savefig("10_theme_over_time")
    else:
        print("Fewer than 3 months with >= 30 questions; time trends not meaningful with this sample.")

# %% [markdown]
# ## 10. BERTopic vs the k-means baseline and topic quality

# %%
if exists(DATA / "topics.jsonl"):
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
    m = tj["topic"] != -1
    print(f"Agreement BERTopic vs k-means: NMI {normalized_mutual_info_score(tj.loc[m, 'topic'], tj.loc[m, 'kmeans']):.3f}  "
          f"ARI {adjusted_rand_score(tj.loc[m, 'topic'], tj.loc[m, 'kmeans']):.3f}")

if exists(RESULTS / "topic_quality.csv"):
    q = pd.read_csv(RESULTS / "topic_quality.csv")
    print(q.groupby("method")["npmi"].agg(["count", "mean", "median"]).round(3))
    q.boxplot(column="npmi", by="method", grid=False, figsize=(5, 4)); plt.suptitle(""); plt.title("NPMI per topic")
    savefig("11_npmi")
    q[q["method"] == "BERTopic"].sort_values("npmi")[["topic", "size", "theme", "npmi", "words"]].head(8)

# %% [markdown]
# ## 11. PRIVATE: read example questions per topic
# Prints raw text from `data/topic_examples_PRIVATE.csv`. Used to judge whether a topic label fits.

# %%
def show_examples(topic, n=5):
    p = DATA / "topic_examples_PRIVATE.csv"
    if not exists(p):
        return
    ex = pd.read_csv(p, encoding="utf-8-sig")
    sub = ex[ex["topic"] == topic].head(n)
    print(f"Topic {topic}: {tm.THEMES.get(topic, '-')}")
    for _, r in sub.iterrows():
        print("  -", str(r["text"])[:220])

# show_examples(0)
# for t in tm.NOISE_TOPICS: show_examples(t)       # are the noise topics really noise?

# %% [markdown]
# ## 12. Validation against hand codes (and a second coder)
# Needs `data/coding_labels_PRIVATE.csv` with the `code` column filled in.

# %%
CODES = DATA / "coding_labels_PRIVATE.csv"
if exists(CODES, DATA / "topics.jsonl"):
    from sklearn.metrics import homogeneity_completeness_v_measure
    gold = pd.read_csv(CODES, encoding="utf-8-sig", dtype=str)
    gold = gold[gold["code"].fillna("").str.strip() != ""][["id", "code"]]
    base = read_jsonl(DATA / "topics_themes.jsonl") if (DATA / "topics_themes.jsonl").exists() else tj.copy()
    if "theme" not in base:
        base["theme"] = base["topic"].map(tm.THEMES).fillna("Unassigned (outlier)")
    v = base.merge(gold, on="id")
    print(f"{len(v)} hand-coded questions, {v['code'].nunique()} codes")
    for col in ["theme", "topic", "kmeans"]:
        d = v[~v[col].isin([-1, "Unassigned (outlier)"])]
        h, c, vm = homogeneity_completeness_v_measure(d["code"], d[col])
        print(f"{col:6s} n={len(d):3d} NMI {normalized_mutual_info_score(d['code'], d[col]):.3f} "
              f"ARI {adjusted_rand_score(d['code'], d[col]):.3f} homog {h:.2f} compl {c:.2f}")
    print("\nCodes (rows) x theme (cols):")
    print(pd.crosstab(v["code"], v["theme"]).to_string())
    print("\nWhat do i code the noise-topic questions as?")
    print(v[v["topic"].isin(tm.NOISE_TOPICS)]["code"].value_counts().to_string())

# %%
# Language tagger vs hand labels (language.py checkset / evaluate)
LC = DATA / "lang_checkset.csv"
if exists(LC):
    hl = pd.read_csv(LC, encoding="utf-8-sig", dtype=str).dropna(subset=["hand_label"])
    hl = hl[hl["hand_label"].str.strip() != ""]
    hl = hl.merge(df[["id", "lang"]], on="id")
    print(f"{len(hl)} hand-labelled; rule accuracy {(hl['hand_label'].str.strip() == hl['lang']).mean():.3f}")
    print(pd.crosstab(hl["hand_label"].str.strip(), hl["lang"]).reindex(index=LANGS, columns=LANGS, fill_value=0))

# %% [markdown]
# ## 13. Scratch space

# %%
if exists(DATA / "topics_themes.jsonl"):
    th = th.merge(df[["id", "words"]], on="id", how="left")
    th.groupby("theme")["words"].agg(["size", "median"]).sort_values("size", ascending=False)
