# Marham Forum Study Code

Code for Study 1 (patient-question topics on the Marham Forum). It collects a stratified sample
of public forum questions, de-identifies them, tags their language, finds topics with BERTopic,
and builds the Week 3 results (speciality/language breakdowns, access-gap tagging, figures).
Also includes the two small deliverables (YouTube content-gap check, health-awareness-day trends).

## Files

| File | Purpose |
|---|---|
| `marham.py` | Reads the public sitemap, draws a stratified sample, fetches the questions slowly, de-identifies them |
| `refetch_prep.py` | One-off repair: removes records damaged by an old name-redaction rule so fetch downloads them again |
| `language.py` | Tags each question as English / Roman Urdu / Urdu script / mixed, and checks the tags against hand labels |
| `topic_modelling.py` | Roman Urdu to English word translation, BERTopic, k-means baseline, themes, validation |
| `results_viz.py` | Week 3 results: coarser public aggregates (theme x speciality, theme x language), access-gap keyword tagging, matplotlib figures |
| `marham_exploration.py` | Optional notebook-style file (`# %%` cells) for looking at all the results |
| `youtube.py` | Small deliverable: ranks the largest topics by how poorly YouTube covers them (YouTube Data API v3) |
| `trends.py` | Small deliverable: health-awareness-day calendar, checked against Google Trends search lift (Pakistan) |

## Setup

Python 3.9 or newer. Install:

```
pip install requests beautifulsoup4 lxml                                         # marham.py
pip install bertopic sentence-transformers umap-learn hdbscan scikit-learn pandas # topic_modelling.py
pip install matplotlib scipy                                                     # results_viz.py, exploration file
pip install requests pandas                                                      # youtube.py
pip install pytrends pandas                                                      # trends.py
```

`language.py` and `refetch_prep.py` need nothing extra. Run everything from the project folder; the
scripts create `data/`, `cache/` and `results/` there.

`youtube.py` needs a YouTube Data API v3 key, read from the environment — never hardcode a key in
the file, even a placeholder, since it's easy to forget to swap out before committing:

```
export YT_API_KEY="your-key-here"       # Windows: setx YT_API_KEY "your-key-here"
```

**File names:** the docstrings inside the scripts refer to `tag_language.py` and `topic_model.py`.
Either save the files under those names or use the file names above in the commands below (this
README uses the names above).

## Order to run

### 1. Collect (`marham.py`)

```
python marham.py inspect              # reads robots.txt + sitemap, prints URL patterns -> data/all_urls.txt
python marham.py sample               # stratified sample -> data/sample_urls.csv
python marham.py fetch --approved     # slow fetch -> data/questions.jsonl
```

Before `fetch`, check `SPECIALITY_SEGMENT` and the `SELECTORS` at the top of `marham.py` against a
real question page. `--approved` is a deliberate safety switch: only use it after the supervisor has
approved the sample size in writing. Fetching is slow by design (one request at a time, nothing
fetched twice, no URLs with `?`). Interrupted runs resume, because anything already in `cache/` is
skipped. Only the title, question text, speciality and date are kept, after de-identification.
Replies and user names are not stored.

### 2. Repair damaged records (`refetch_prep.py`, only if needed)

```
python refetch_prep.py                # dry run: counts affected records
python refetch_prep.py --apply        # backs up questions.jsonl, removes them
python marham.py fetch --approved     # downloads only the removed ones again
```

### 3. Tag language (`language.py`)

```
python language.py tag                          # -> data/questions_tagged.jsonl
python language.py checkset --n 100             # random file to hand-label -> data/lang_checkset.csv
python language.py evaluate                     # compares rules with your hand labels
```

Fill the `hand_label` column with `english`, `roman_urdu`, `urdu_script` or `mixed`. Extra options:
`checkset --urdu` (questions containing Urdu script), `evaluate --second file.csv` (agreement with a
second person). Thresholds are at the top of the script.

### 4. Topic modelling (`topic_modelling.py`)

```
python topic_modelling.py vocab                 # most frequent tokens: find Roman Urdu words still untranslated
python topic_modelling.py run                   # embeddings + BERTopic + baseline
python topic_modelling.py run --min-topic-size 25 --nr-topics 30 --title-min-len 20
python topic_modelling.py noise                 # untranslated words inside the noise topics
python topic_modelling.py themes                # merge topics into hand-made themes
python topic_modelling.py describe              # counts by speciality / language / length
python topic_modelling.py metrics               # topic coherence and diversity vs the baseline -> results/topic_quality.csv
python topic_modelling.py sample --n 200        # sheet of questions for you to hand-code
python topic_modelling.py validate --file data/coding_labels_PRIVATE.csv
python topic_modelling.py second --file data/coding_labels_PRIVATE.csv   # blind sheet for a second coder
python topic_modelling.py agree --file <yours.csv> --file2 <second.csv>  # inter-coder kappa
python topic_modelling.py sensitivity --file data/coding_labels_PRIVATE.csv --min-sizes 15 25 40   # -> results/sensitivity.csv
```

Typical loop: `vocab`, extend the dictionary (`RU_EN`, `RU_DROP`, `NORM_GROUPS`), `run`, `noise`,
repeat, then `themes`.

The first `run` downloads the embedding model and takes a while; embeddings are cached in `data/`
and rebuilt automatically when the text or dictionary changes. Topic ids only mean something for one
run. After re-running, update the `THEMES` and `NOISE_TOPICS` mappings from the new
`data/topic_info.csv`.

### 5. Results: speciality/language breakdown, access gaps, figures (`results_viz.py`)

```
python results_viz.py agg        # theme x speciality, theme x lang -> results/theme_speciality_public.csv,
                                  # results/theme_language_public.csv (each summed over the OTHER dims, not
                                  # all three at once -- that over-fragments the data and drops most of it
                                  # under the cell-suppression rule)
python results_viz.py access     # cost / self-medication / information-seeking keyword cues + stigma-by-theme
                                  # -> results/access_gap_aggregate_public.csv
                                  # (data/access_examples_PRIVATE.csv: a few matched examples per cue, local only)
python results_viz.py charts     # -> results/fig_theme_sizes.png, fig_language_by_theme.png,
                                  # fig_theme_by_speciality.png, fig_access_gap.png
```

Run `agg` and `access` before `charts`. Needs `data/topics_themes.jsonl` from `topic_modelling.py themes`.

### 6. Explore (`marham_exploration.py`)

Open it in VS Code or Spyder and run cell by cell. It only reads the files above.

## Small deliverables

### YouTube content-gap check (`youtube.py`)

```
export YT_API_KEY="your-key-here"
python youtube.py        # -> video_gaps_ranked.csv
```

Ranks the largest forum topics by how poorly YouTube covers them: few strong (high-view, recent)
videos relative to how many forum questions fall in that topic. Each search costs 100 quota units;
results are cached in `yt_cache/`, so re-running is free. Report the `STRONG_VIEWS` / `RECENT_YEARS`
thresholds in your note, since they were fixed before looking at results.

### Health-awareness-day calendar (`trends.py`)

```
pip install pytrends
python trends.py        # -> lift_by_year.csv, lift_summary.csv
```

For each WHO/international health day relevant to Pakistan, checks whether Google Trends search
interest "lifts" above its recent baseline in the week of that day, 2022–2026. Caches each term's
5-year series in `data/trends_<name>_PK_5y.csv`; if a fetch keeps failing, download that CSV
manually from Trends and drop it in the same path.

## Output

| Path | Contents | Share publicly? |
|---|---|---|
| `data/questions.jsonl`, `questions_tagged.jsonl`, `cache/` | De-identified question text | No |
| `data/*_PRIVATE.csv`, `data/lang_checkset*.csv` | Raw text for hand coding / reading | No |
| `data/topics.jsonl`, `topic_info.csv` | Topic ids and keywords, no text | Keywords only, check first |
| `results/theme_speciality_public.csv`, `theme_language_public.csv` | Theme x speciality and theme x language counts, each summed over the other dims | Yes |
| `results/access_gap_aggregate_public.csv` | Access-gap cue counts/shares by theme, cells < 5 dropped | Yes |
| `results/descriptives_public.csv` | Speciality x language counts and median length, cells < 5 dropped | Yes |
| `results/sensitivity.csv` | Cluster-size / translation sensitivity results (counts and scores only) | Yes |
| `results/topic_quality.csv` | NPMI coherence and diversity per topic (topic words only, no question text) | Yes |
| `results/roman_urdu_dictionary.csv` | Spelling-variant groups, translations, dropped filler (words only) | Yes |
| `results/fig_*.png` | Figures for the paper | Yes |
| `video_gaps_ranked.csv`, `lift_by_year.csv`, `lift_summary.csv` | Small-deliverable outputs (public YouTube/Trends data only) | Yes |
| ~~`results/theme_aggregate_public.csv`, `topic_aggregate_public.csv`~~ | Superseded — grouped by theme x speciality x lang x month all at once, so cell suppression drops 45–100% of each theme's true count | **No — don't publish these** |

Add `data/` and `cache/` to `.gitignore` before the first commit.

## Methods

- Long titles (20 or more characters, after removing the "Talk to ... on" prefix) are used alone as
  the question, because the body is often filler such as "answer this". Shorter titles are joined
  with the body.
- Roman Urdu is translated word by word to English before embedding (dictionary-based), so questions
  group by meaning and not by language. The original text is kept for hand coding.
- De-identification is regex-based and only catches explicit patterns (emails, links, phone/CNIC
  numbers, handles, "my name is ..."). It cannot catch every name, so do the manual spot check.
- Topics are compared with a TF-IDF + k-means baseline, a hand-coded sample, and (where possible) a
  second coder.
- Access-gap cues (cost, self-medication, information-seeking) are whole-word keyword matches on the
  raw text, checked by hand against matched examples before reporting; stigma is read off theme
  membership, not keywords. These are cues for manual review, not a validated classifier.
- Public aggregates group by only the dimensions a given breakdown needs (e.g. theme x speciality on
  its own), not every dimension at once — grouping too finely before applying the `n >= 5` cell
  suppression rule drops far more data than the privacy rule requires.

## Rules

Public sitemap and the question pages it lists only; no URLs containing `?`; one request at a time,
at least 3 seconds apart; nothing fetched twice; stop and tell the supervisor on a 403 or 429 response.
