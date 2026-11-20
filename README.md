# Marham Forum Study Code

Code for Study 1 (patient-question topics on the Marham Forum). It collects a stratified sample of public forum questions, de-identifies them, tags their language, and finds topics with BERTopic.

## Files

| File | Purpose |
|---|---|
| `marham.py` | Reads the public sitemap, draws a stratified sample, fetches the questions slowly, de-identifies them |
| `refetch_prep.py` | One-off repair: removes records damaged by an old name-redaction rule so `fetch` downloads them again |
| `language.py` | Tags each question as English / Roman Urdu / Urdu script / mixed, and checks the tags against hand labels |
| `topic_modelling.py` | Roman Urdu to English word translation, BERTopic, k-means baseline, themes, validation |
| `marham_exploration.py` | Optional notebook-style file (`# %%` cells) for looking at all the results |

## Setup

Python 3.9 or newer. Install:

```
pip install requests beautifulsoup4 lxml                                   # marham.py
pip install bertopic sentence-transformers umap-learn hdbscan scikit-learn pandas   # topic_modelling.py
pip install matplotlib scipy                                               # exploration file only
```

`language.py` and `refetch_prep.py` need nothing extra. Run everything from the project folder; the scripts create `data/`, `cache/` and `results/` there.

**File names:** the docstrings inside the scripts refer to `tag_language.py` and `topic_model.py`. Either save the files under those names or use the file names above in the commands below (this README uses the names above).

## Order to run

**1. Collect (`marham.py`)**
```
python marham.py inspect              # reads robots.txt + sitemap, prints URL patterns -> data/all_urls.txt
python marham.py sample               # stratified sample -> data/sample_urls.csv
python marham.py fetch --approved     # slow fetch -> data/questions.jsonl
```
- Before `fetch`, check `SPECIALITY_SEGMENT` and the `SELECTORS` at the top of `marham.py` against a real question page.
- `--approved` is a deliberate safety switch: only use it after the supervisor has approved the sample size in writing.
- Fetching is slow by design (one request at a time, nothing fetched twice, no URLs with `?`). Interrupted runs resume, because anything already in `cache/` is skipped.
- Only the title, question text, speciality and date are kept, after de-identification. Replies and user names are not stored.

**2. Repair damaged records (`refetch_prep.py`, only if needed)**
```
python refetch_prep.py                # dry run: counts affected records
python refetch_prep.py --apply        # backs up questions.jsonl, removes them
python marham.py fetch --approved     # downloads only the removed ones again
```

**3. Tag language (`language.py`)**
```
python language.py tag                          # -> data/questions_tagged.jsonl
python language.py checkset --n 100             # random file to hand-label -> data/lang_checkset.csv
python language.py evaluate                     # compares rules with your hand labels
```
Fill the `hand_label` column with `english`, `roman_urdu`, `urdu_script` or `mixed`. Extra options: `checkset --urdu` (questions containing Urdu script), `evaluate --second file.csv` (agreement with a second person). Thresholds are at the top of the script.

**4. Topic modelling (`topic_modelling.py`)**
```
python topic_modelling.py vocab                 # most frequent tokens: find Roman Urdu words still untranslated
python topic_modelling.py run                   # embeddings + BERTopic + baseline
python topic_modelling.py run --min-topic-size 25 --nr-topics 30 --title-min-len 20
python topic_modelling.py noise                 # untranslated words inside the noise topics
python topic_modelling.py themes                # merge topics into hand-made themes
python topic_modelling.py describe              # counts by speciality / language / length
python topic_modelling.py metrics               # topic coherence and diversity vs the baseline
python topic_modelling.py sample --n 200        # sheet of questions for you to hand-code
python topic_modelling.py validate --file data/coding_labels_PRIVATE.csv
python topic_modelling.py second --file data/coding_labels_PRIVATE.csv   # blind sheet for a second coder
python topic_modelling.py agree --file <yours.csv> --file2 <second.csv>  # inter-coder kappa
```
Typical loop: `vocab`, extend the dictionary (`RU_EN`, `RU_DROP`, `NORM_GROUPS`), `run`, `noise`, repeat, then `themes`.

- The first `run` downloads the embedding model and takes a while; embeddings are cached in `data/` and rebuilt automatically when the text or dictionary changes.
- Topic ids only mean something for one run. After re-running, update the `THEMES` and `NOISE_TOPICS` mappings from the new `data/topic_info.csv`.

**5. Explore (`marham_exploration.py`)**
Open it in VS Code or Spyder and run cell by cell. It only reads the files above.

## Output
| Path | Contents | Share publicly? |
|---|---|---|
| `data/questions.jsonl`, `questions_tagged.jsonl`, `cache/` | De-identified question text | No |
| `data/*_PRIVATE.csv`, `data/lang_checkset*.csv` | Raw text for hand coding / reading | No |
| `data/topics.jsonl`, `topic_info.csv` | Topic ids and keywords, no text | Keywords only, check first |
| `results/*_public.csv` | Counts with cells under 5 removed | Yes |

Add `data/` and `cache/` to `.gitignore` before the first commit.

## Methods  

- Long titles (20 or more characters, after removing the "Talk to ... on" prefix) are used alone as the question, because the body is often filler such as "answer this". Shorter titles are joined with the body.
- Roman Urdu is translated word by word to English before embedding (dictionary-based), so questions group by meaning and not by language. The original text is kept for hand coding.
- De-identification is regex-based and only catches explicit patterns (emails, links, phone/CNIC numbers, handles, "my name is ..."). It cannot catch every name, so do the manual spot check.
- Topics are compared with a TF-IDF + k-means baseline, a hand-coded sample, and (where possible) a second coder.

## Rules

Public sitemap and the question pages it lists only; no URLs containing `?`; one request at a time, at least 3 seconds apart; nothing fetched twice; stop and tell the supervisor on a 403 or 429 response.
