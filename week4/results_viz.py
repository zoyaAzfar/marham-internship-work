def cmd_agg(a):
    f = DATA / "topics_themes.jsonl"
    if not f.exists():
        raise SystemExit("Run `topic_modelling.py themes` first (writes data/topics_themes.jsonl).")
    df = pd.read_json(f, lines=True)

    df["theme"] = df["theme"].replace({"Unclassified (Roman Urdu filler)": "Unresolved", "Unassigned (outlier)": "Unassigned outliers"})

    by_spec = df.groupby(["theme", "speciality"]).size().reset_index(name="n")
    by_spec = by_spec[by_spec["n"] >= MIN_CELL]
    by_spec.to_csv(RESULTS / "theme_speciality_public.csv", index=False)

    by_lang = df.groupby(["theme", "lang"]).size().reset_index(name="n")
    by_lang = by_lang[by_lang["n"] >= MIN_CELL]
    by_lang.to_csv(RESULTS / "theme_language_public.csv", index=False)

    print(f"Saved results/theme_speciality_public.csv ({len(by_spec)} rows) and "
          f"results/theme_language_public.csv ({len(by_lang)} rows), cells < {MIN_CELL} dropped")


from scipy.stats import chi2_contingency

def _rx(parts):  # whole-word match; (?<!\w)/(?!\w) also works for Urdu script
    return re.compile(r"(?<!\w)(?:" + "|".join(parts) + r")(?!\w)", re.I)

ACCESS_CUES = {
    "cost": _rx([r"cost", r"price", r"prices", r"fees?", r"charges", r"afford\w*", r"expensive", r"cheap\w*",
                 r"kharch\w*", r"sast[aie]", r"mehng[aie]", r"paise", r"qeemat",
                 r"kitn[aie]\s+(?:fees?|paise|cost)", r"فیس", r"خرچ\w*", r"قیمت"]),
    "self_medication": _rx([r"without\s+prescription", r"self[\s-]?medicat\w*", r"taking\s+antibiotics?",
                 r"stopped\s+taking", r"can\s+i\s+take", r"should\s+i\s+take", r"already\s+taking",
                 r"over\s+the\s+counter", r"without\s+(?:seeing|consulting)",
                 r"bina\s+(?:prescription|doctor)", r"(?:dawa|dawai)\s+le\s+sak\w+"]),
    "information_seeking": _rx([r"which\s+(?:doctor|specialist|hospital)", r"where\s+(?:should\s+i|can\s+i)",
                 r"recommend\s+a", r"good\s+doctor", r"best\s+doctor", r"near\s+me",
                 r"(?:kon\s?sa|kaun\s?sa|kis)\s+(?:doctor|dr|specialist|hospital)",
                 r"kahan\s+(?:dikha\w*|jana)", r"ach+h?a\s+doctor"]),
}

def cmd_access(a):
    df = load(a.title_min_len, translate_on=False, body_words=a.body_words)
    tfile = DATA / "topics_themes.jsonl"
    t = pd.read_json(tfile if tfile.exists() else DATA / "topics.jsonl", lines=True)
    df["id"], t["id"] = df["id"].astype(str), t["id"].astype(str)
    df = df.drop(columns=["lang"], errors="ignore")
    cols = [c for c in ["id", "topic", "theme", "lang"] if c in t.columns]
    df = df.merge(t[cols], on="id")
    if "theme" not in df.columns:
        df["theme"] = df["topic"].map(THEMES).fillna("Unassigned (outlier)")

    cues = list(ACCESS_CUES)
    for cue, rx in ACCESS_CUES.items():
        df[cue] = df["raw"].str.contains(rx)

    def suppress(tab):  # hide 1..MIN_CELL-1, keep true zeros
        tab = tab.astype("float")
        for c in cues:
            tab.loc[(tab[c] > 0) & (tab[c] < MIN_CELL), c] = np.nan
        return tab

    by_theme = df.groupby("theme")[cues].sum()
    by_theme["n_questions"] = df.groupby("theme").size()
    print(by_theme.to_string())
    suppress(by_theme).to_csv(RESULTS / "access_gap_aggregate_public.csv")

    by_lang = df.groupby("lang")[cues].sum()          # the "Table [X]" the feedback asks for
    by_lang["n_questions"] = df.groupby("lang").size()
    for c in cues:
        by_lang[f"{c}_per100"] = (100 * by_lang[c] / by_lang["n_questions"]).round(1)
    print(by_lang.to_string())
    suppress(by_lang).to_csv(RESULTS / "access_gap_by_language_public.csv")

    # examples for your own check (local only)
    with open(DATA / "access_examples_PRIVATE.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(["cue", "lang", "theme", "id", "text"])
        for cue in cues:
            hit = df[df[cue]]
            for _, r in hit.sample(n=min(10, len(hit)), random_state=SEED).iterrows():
                w.writerow([cue, r.get("lang"), r["theme"], r["id"], r["raw"]])


# ------------------------------------------------------------------ charts (minimal matplotlib, Week 3)
def _clean_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(length=0)
    ax.grid(axis="x", color="#e6e6e6", linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)


def chart_theme_sizes():
    import matplotlib.pyplot as plt
    df = pd.read_json(DATA / "topics_themes.jsonl", lines=True)
    sizes = df["theme"].value_counts().sort_values()
    print("Total in Figure 1:", sizes.sum(), "(should equal Table 1: 2,984)")
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.barh(sizes.index, sizes.values, color="#4d4d4d", height=0.6, zorder=3)
    for y, v in enumerate(sizes.values):
        ax.text(v + sizes.max() * 0.01, y, f"{v}", va="center", fontsize=8)
    ax.set_xlabel("Questions"); _clean_ax(ax); fig.tight_layout()
    fig.savefig(RESULTS / "fig_theme_sizes.png", dpi=200)


def chart_language_by_theme():
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker
    df = pd.read_csv(RESULTS / "theme_language_public.csv")
    ct = df.groupby(["theme", "lang"])["n"].sum().unstack(fill_value=0)
    ct = ct.loc[ct.sum(axis=1).sort_values().index]
    ct = ct.div(ct.sum(axis=1), axis=0)
    shades = ["#1a1a1a", "#666666", "#a6a6a6", "#d9d9d9"]
    fig, ax = plt.subplots(figsize=(6.5, 5))
    left = np.zeros(len(ct))
    for col, shade in zip(ct.columns, shades):
        ax.barh(ct.index, ct[col], left=left, color=shade, height=0.6, label=col, zorder=3)
        left += ct[col].values
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=len(ct.columns), frameon=False, fontsize=8)
    _clean_ax(ax)
    fig.tight_layout()
    fig.savefig(RESULTS / "fig_language_by_theme.png", dpi=200)
    print(f"Saved {RESULTS / 'fig_language_by_theme.png'}")


def chart_theme_by_speciality():
    import matplotlib.pyplot as plt
    df = pd.read_csv(RESULTS / "theme_speciality_public.csv")
    ct = df.groupby(["speciality", "theme"])["n"].sum().unstack(fill_value=0)
    fig, ax = plt.subplots(figsize=(9, 6))
    im = ax.imshow(ct.values, cmap="Greys", aspect="auto")
    ax.set_xticks(range(len(ct.columns))); ax.set_xticklabels(ct.columns, rotation=45, ha="right", fontsize=7)
    ax.set_yticks(range(len(ct.index))); ax.set_yticklabels(ct.index, fontsize=8)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.colorbar(im, ax=ax, shrink=0.6, label="Questions")
    fig.tight_layout()
    fig.savefig(RESULTS / "fig_theme_by_speciality.png", dpi=200)
    print(f"Saved {RESULTS / 'fig_theme_by_speciality.png'}")

def chart_access_gap():
    import matplotlib.pyplot as plt
    df = pd.read_csv(RESULTS / "access_gap_aggregate_public.csv", index_col=0)
    cues = [c for c in df.columns if c != "n_questions"]
    d = df.loc[~df.index.str.startswith(("Unassigned", "Unresolved", "Unclassified"))]
    d = d.loc[d[cues].fillna(0).sum(axis=1).sort_values().index]
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(d[cues].fillna(0).values, cmap="Greys", vmin=0, vmax=max(10, np.nanmax(d[cues].values)), aspect="auto")
    ax.set_xticks(range(len(cues))); ax.set_xticklabels([c.replace("_", "\n") for c in cues], fontsize=8)
    ax.set_yticks(range(len(d))); ax.set_yticklabels(d.index, fontsize=8)
    for i in range(len(d)):
        for j, c in enumerate(cues):
            v = d.iloc[i][c]
            ax.text(j, i, "<5" if pd.isna(v) else int(v), ha="center", va="center", fontsize=8,
                    color="white" if (not pd.isna(v) and v > 20) else "black")
    for s in ax.spines.values(): s.set_visible(False)
    ax.tick_params(length=0); fig.tight_layout()
    fig.savefig(RESULTS / "fig_access_gap.png", dpi=200)

def cmd_langtest(a):
    df = pd.read_json(DATA / "topics_themes.jsonl", lines=True)
    df = df[~df["theme"].str.startswith(("Unresolved", "Unclassified", "Unassigned"))]
    df["non_en"] = df["lang"] != "english"
    share = df.groupby("theme")["non_en"].agg(["sum", "size", "mean"]).sort_values("mean")
    print((share.assign(mean=share["mean"] * 100)).round(1))   # first row = the [MIN]% / [theme]
    ct = pd.crosstab(df["theme"], df["non_en"])
    chi2, p, dof, exp = chi2_contingency(ct)
    v = np.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1)))
    print(f"chi2({dof}) = {chi2:.1f}, p = {p:.3g}, Cramer's V = {v:.2f}")

def cmd_charts(a):
    chart_theme_sizes()
    chart_language_by_theme()
    chart_theme_by_speciality()
    chart_access_gap()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("agg")
    p.set_defaults(fn=cmd_agg)

    p = sub.add_parser("langtest"); p.set_defaults(fn=cmd_langtest)
    p = sub.add_parser("access")
    p.add_argument("--title-min-len", type=int, default=TITLE_MIN_LEN)
    p.add_argument("--body-words", type=int, default=0)
    p.set_defaults(fn=cmd_access)

    p = sub.add_parser("charts")
    p.set_defaults(fn=cmd_charts)

    a = ap.parse_args(); a.fn(a)
