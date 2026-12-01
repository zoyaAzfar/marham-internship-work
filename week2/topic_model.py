import argparse, csv, hashlib, json, re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

DATA, RESULTS = Path("data"), Path("results")
DATA.mkdir(exist_ok=True); RESULTS.mkdir(exist_ok=True)
IN_FILE = DATA / "questions_tagged.jsonl"
SEED = 42
MIN_CELL = 5         
TITLE_MIN_LEN = 20   

TITLE_PREFIX = re.compile(r"^\s*talk to .{2,60}? on\s+", re.I)


NORM_GROUPS = {
    "nahi": "nahin nhi nai nahe nahee ni nh",
    "bohat": "bohot bahut bht bhut bahot bohut boht bhot",
    "hai": "hy hay",
    "hain": "hn hen hein",
    "mujhe": "mujhay mujhy mjhe",
    "kar": "kr",
    "karna": "krna",
    "chahiye": "chahye chahiyea",
    "sakta": "skta",
    "sakti": "skti",
    "batayen": "bataen batain bataiye bataye btaye btayen btao batao",
    "dawai": "dawa dawayi dawaiyan",
    "ilaj": "ilaaj",
    "bukhar": "bukhaar",
    "takleef": "taklif tkleef",
    "dard": "dardh drd",
    "kamzori": "kamzoori",
    "bacha": "bachay bachey bacchay bacche bachon bachi",
    "peshab": "pesab",
    "shadi": "shaadi",
    "zyada": "ziada zada jyada zyadah ziyada ziyadah",
    "theek": "thik tik thk",
    "masla": "masle maslay masaail",
    "tabiyat": "tabiat",
    "bimari": "bemari",
    "aankh": "ankh aankhon ankhon",
    "kaan": "kan",
    "problem": "problm prblm prob",
    "saans": "sans",
    "saal": "sal sall",
    "baad": "bd",
    "pehle": "phly pehly",
    "wajah": "waja wja",
    "daant": "dant",
    "baal": "bal balon baalon",
}
NORM = {v: k for k, vs in NORM_GROUPS.items() for v in vs.split()}


RU_EN = {
    # degree / negation
    "bohat": "very", "zyada": "too much", "nahi": "not", "kam": "less",
    # symptoms
    "dard": "pain", "bukhar": "fever", "khansi": "cough", "kamzori": "weakness",
    "ulti": "vomiting", "dast": "diarrhea", "qabz": "constipation", "chakkar": "dizziness",
    "saans": "breath", "khoon": "blood", "pasina": "sweating", "ghabrahat": "anxiety",
    "neend": "sleep", "bhook": "appetite", "sujan": "swelling", "kharish": "itching",
    "jalan": "burning", "zakham": "wound", "gas": "gas", "tension": "stress",
    "peshab": "urine", "pait": "stomach", "pet": "stomach",
    # body parts
    "baal": "hair", "jild": "skin", "aankh": "eye", "daant": "tooth", "kaan": "ear",
    "naak": "nose", "gala": "throat", "sar": "head", "dil": "heart", "seena": "chest",
    "kamar": "back", "pair": "foot", "hath": "hand", "tang": "leg", "gurda": "kidney",
    "jigar": "liver", "muh": "mouth", "zubaan": "tongue", "gardan": "neck",
    # women's / family health
    "mahwari": "period", "haiz": "period", "hamal": "pregnancy", "shadi": "marriage",
    "bacha": "child", "biwi": "wife", "shohar": "husband", "beti": "daughter", "beta": "son",
    # medical process
    "dawai": "medicine", "ilaj": "treatment", "takleef": "problem", "masla": "problem",
    "bimari": "disease", "tabiyat": "condition", "theek": "fine", "sahi": "correct",
    "operation": "surgery", "mahine": "month", "saal": "year", "din": "day", "hafte": "week",
    "saal": "year", "waqt": "time", "baad": "after", "pehle": "before", "wajah": "reason",
    "pani": "water", "jhad": "fall", "jhar": "fall", "khana": "food", "kharab": "bad", "dar": "fear", "kaam": "work",
    # English synonyms / plurals -> one form
    "periods": "period", "pregnant": "pregnancy", "eyes": "eye", "teeth": "tooth",
    "medicines": "medicine", "medication": "medicine", "baby": "child", "kids": "child",
    "children": "child", "kid": "child", "tablets": "tablet",
}

RU_DROP = set("""hai hain ho hoga hogi hua hui hue tha thi thay raha rahi rahe rha rhi rhe
ka ki ke ko se sy say mein mai ne ya hi aur lekin magar phir fir yeh ye woh wo isko usko iska uska
tou toh bhi bhe kya kia kiya koi kuch kch abhi jab tak mera meri mere hum aap ap apka apki apke
wala wali wale kar karta karti karte lagta lagti lagi laga hoti hota hote mujhe hun hu
ha ma sa tu pe pr py par na ky ny jo jis kis kisi liye sath mn mene mjy mjhy mujy muje mujhy mery
jata jati jaata gya gaya gai gay gayi ga ja rehta rehti rehte ata ati ana aa hona hon hoon howa
bilkul kafi aksar har dono bar han aik ek phr jb kabi kbhi kbi kabhi sb tk agr lakin lgta krta krwaya kaha pata si bi ta th thy dain rhy rhay
bta bata btao batao batayen bataen batain bataiye bataye btaye btayen dijiye chahiye chahye
kru karu kro karo kijiye karen kay kai sab mare hogya hogaya hogayi hogai
alikum assalam assalamualaikum salam walikum aoa slam men
gy di apna apni apne krwana krwani karwana karwani krna krni dena deni lena leni ho gy""".split())


EN_DROP = {"post", "comment", "asked", "questions", "attached"}

URDU_FIX = str.maketrans({"ي": "ی", "ك": "ک", "ە": "ہ", "ۃ": "ہ", "ہ": "ہ", "ۂ": "ہ"})
URDU_DIACRITICS = re.compile(r"[\u064B-\u065F\u0670]")
PLACEHOLDER = re.compile(r"\[[A-Z]+\]")
TOKEN = re.compile(r"[a-z\u0600-\u06FF]{2,}")
LATIN_WORD = re.compile(r"[A-Za-z]+")
STRETCH = re.compile(r"(.)\1{2,}")

_RU_STOP = """
hai hain ho hoga hogi hoge hogaya hogayi hua hui hue tha thi thay raha rahi rahe rha rhi rhe
ka ki ke ko se sy say mein mai main me aur or ya ne hi lekin magar phir fir yeh ye yah woh wo is us isko usko iska uska
tou toh agar warna kyunke kyunki bhi bhe kya kia kiya koi kuch kch ab abhi jab tak
mera meri mere mujhe hum ham aap ap apka apki apke wala wali wale
kar karna karen karein kare karta karti karte sakta sakti sakte lag lagta lagti laga lagi
hoti hota hote ni
chahiye chahti chahta kaise kyun kab kahan kitna kitne kitni kon kaun
salam assalam alaikum assalamualaikum aoa slam shukriya shukria jazakallah mehrbani
sir madam mam sahab doctor dr dear hello plz pls please thanks thank kindly
batayen bata btao dijiye dein den dena guide help suggest advice
ہے میں سے بھی اور کے کی کا کو ہیں تھا تھی نہیں پر یہ وہ
ha ma sa tu pe pr py par na ky ny jo jis post comment asked questions question attached
bta btao alikum hogya kru kay sab mare men problm مجھے ہو گیا ہوں ہوا
"""
_EN_STOP_EXTRA = """
doctor dr sir madam mam hello dear please plz thanks thank kindly suggest advice help
want like know need get got going gone also just really im ive dont cant doesnt didnt
fine correct start started ur ve gy di apna krwana tell ask said did does don having thing plzz ok patient doctors nd th rd st
quite both every after before reason work time year
"""


def build_stop():
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    raw = set(_RU_STOP.split()) | set(_EN_STOP_EXTRA.split()) | set(ENGLISH_STOP_WORDS)
    return sorted(raw | {NORM.get(w, w) for w in raw})


def clean_raw(text):
    return re.sub(r"\s+", " ", PLACEHOLDER.sub(" ", text or "")).strip()


def translate(text):
    def sub(m):
        w = m.group(0)
        low = STRETCH.sub(r"\1", w.lower())     
        k = NORM.get(low, low)
        if k in RU_EN:
            return RU_EN[k]
        if k in RU_DROP or k in EN_DROP or low in RU_DROP:
            return ""
        return k if k != w.lower() else w         
    return re.sub(r"\s+", " ", LATIN_WORD.sub(sub, text or "")).strip()


def normalise(text, concepts=False):
    """For topic words / baseline: lowercase, unify Urdu letters, collapse stretched letters, map variants."""
    text = PLACEHOLDER.sub(" ", text or "").lower()
    text = URDU_DIACRITICS.sub("", text).translate(URDU_FIX)
    out = []
    for t in TOKEN.findall(text):
        t = STRETCH.sub(r"\1", t)                      
        t = NORM.get(t, t)
        out.append(t)
    return " ".join(out)


def build_raw(title, text, title_min_len, body_words=0):
    title, text = TITLE_PREFIX.sub("", clean_raw(title)), clean_raw(text)
    if body_words > 0:
        return clean_raw(f"{title} . {' '.join(text.split()[:body_words])}")
    if len(title) >= title_min_len:
        return title
    return clean_raw(f"{title} . {text}")


def load(title_min_len=TITLE_MIN_LEN, translate_on=False, body_words=0):
    df = pd.read_json(IN_FILE, lines=True)
    df["raw"] = [build_raw(t, x, title_min_len, body_words)
                 for t, x in zip(df["title"].fillna(""), df["text"].fillna(""))]
    df = df[df["raw"].str.len() >= 10].reset_index(drop=True)      # drop empty / placeholder-only
    df["emb_text"] = [translate(t) for t in df["raw"]] if translate_on else df["raw"]
    if body_words > 0:
        print(f"{len(df)} questions; text = title + first {body_words} body words; "
              f"translation {'ON' if translate_on else 'OFF'}")
    else:
        n_title = int((df["title"].fillna("").map(lambda t: len(TITLE_PREFIX.sub("", clean_raw(t)))) >= title_min_len).sum())
        print(f"{len(df)} questions; {n_title} use the title only (title >= {title_min_len} chars); "
              f"translation {'ON' if translate_on else 'OFF'}")
    return df


def get_embeddings(df, model_name, prefix):
    from sentence_transformers import SentenceTransformer
    slug = re.sub(r"\W+", "_", model_name)
    key = hashlib.md5((prefix + "\n" + "\n".join(df["id"].astype(str) + "|" + df["emb_text"])).encode("utf-8")).hexdigest()
    f_emb = DATA / f"emb_{slug}_{key[:10]}.npy"
    model = SentenceTransformer(model_name)
    if f_emb.exists():
        return np.load(f_emb), model
    emb = model.encode([prefix + t for t in df["emb_text"]], batch_size=64, show_progress_bar=True,
                       normalize_embeddings=True)
    np.save(f_emb, emb)
    return emb, model

def cmd_vocab(a):
    df = load(a.title_min_len, not a.no_translate, a.body_words)
    stop = set(build_stop())
    c = Counter(t for s in df["emb_text"] for t in normalise(s).split() if t not in stop)
    print(f"{len(c)} distinct tokens after translation/normalisation/stopwords. Top {a.top}:")
    print("Look for (1) Roman Urdu content words still untranslated -> add to RU_EN, "
          "(2) spelling variants -> NORM_GROUPS, (3) filler -> RU_DROP / stopwords.\n")
    items = c.most_common(a.top)
    for i in range(0, len(items), 6):
        print("  ".join(f"{w}({n})" for w, n in items[i:i + 6]))


def cmd_run(a):
    from bertopic import BERTopic
    from bertopic.representation import KeyBERTInspired, MaximalMarginalRelevance
    from bertopic.vectorizers import ClassTfidfTransformer
    from hdbscan import HDBSCAN
    from scipy.sparse import hstack
    from sklearn.cluster import KMeans
    from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
    from umap import UMAP

    df = load(a.title_min_len, not a.no_translate, a.body_words)
    docs_norm = [normalise(t) for t in df["emb_text"]]
    emb, st_model = get_embeddings(df, a.model, a.prefix)
    print(f"{len(df)} questions, embeddings {emb.shape}")

    vec = CountVectorizer(token_pattern=r"[a-z\u0600-\u06FF]{2,}", stop_words=build_stop(),
                          ngram_range=(1, 2), min_df=5, max_df=0.5)
    ctfidf = ClassTfidfTransformer(reduce_frequent_words=True)
    rep = {"KeyBERT": KeyBERTInspired(top_n_words=10),
           "MMR": MaximalMarginalRelevance(diversity=a.diversity, top_n_words=10)}
    tm = BERTopic(
        embedding_model=st_model,
        umap_model=UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine", random_state=SEED),
        hdbscan_model=HDBSCAN(min_cluster_size=a.min_topic_size, min_samples=5, metric="euclidean",
                              cluster_selection_method="eom", prediction_data=True),
        vectorizer_model=vec, ctfidf_model=ctfidf, representation_model=rep,
        nr_topics=a.nr_topics, top_n_words=10, calculate_probabilities=False, verbose=True)
    topics_raw, _ = tm.fit_transform(docs_norm, emb)
    n_out = sum(t == -1 for t in topics_raw)
    print(f"\nRaw: {len(set(topics_raw)) - (1 if n_out else 0)} topics, outliers {n_out} ({100 * n_out / len(df):.0f}%)")

    topics = topics_raw
    if n_out and not a.keep_outliers:
        topics = tm.reduce_outliers(docs_norm, topics_raw, strategy="embeddings", embeddings=emb,
                                    threshold=a.outlier_threshold)
        tm.update_topics(docs_norm, topics=topics, vectorizer_model=vec, ctfidf_model=ctfidf,
                         representation_model=rep)
        print(f"After outlier reduction: {sum(t == -1 for t in topics)} still unassigned")
    df["topic_raw"], df["topic"] = topics_raw, topics
    
    k = len([t for t in set(topics) if t != -1])
    w_vec = TfidfVectorizer(token_pattern=r"[a-z\u0600-\u06FF]{2,}", stop_words=build_stop(),
                            ngram_range=(1, 2), min_df=5, max_df=0.5, sublinear_tf=True)
    c_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=5, max_df=0.5,
                            sublinear_tf=True, max_features=60000)
    Xw, Xc = w_vec.fit_transform(docs_norm), c_vec.fit_transform(docs_norm)
    df["kmeans"] = KMeans(k, n_init=10, random_state=SEED).fit_predict(hstack([Xw, Xc]).tocsr())
    terms = np.array(w_vec.get_feature_names_out())
    print(f"\nBaseline k-means (k={k}) top words:")
    for c in range(k):
        m = np.asarray(Xw[(df["kmeans"] == c).values].mean(axis=0)).ravel()
        print(f"  km{c:02d} n={int((df['kmeans'] == c).sum()):4d}  " + ", ".join(terms[m.argsort()[::-1][:8]]))
    mask = df["topic"] != -1
    print(f"\nAgreement BERTopic vs k-means: NMI {normalized_mutual_info_score(df.loc[mask, 'topic'], df.loc[mask, 'kmeans']):.3f}  "
          f"ARI {adjusted_rand_score(df.loc[mask, 'topic'], df.loc[mask, 'kmeans']):.3f}")
    
    info = tm.get_topic_info()
    langs = pd.crosstab(df["topic"], df["lang"], normalize="index").round(2)
    reassigned = ((df["topic_raw"] == -1) & (df["topic"] != -1)).groupby(df["topic"]).mean().round(2)
    rows = []
    for _, r in info.iterrows():
        t = r["Topic"]
        rows.append({"topic": t, "count": r["Count"], "share_reassigned_outliers": reassigned.get(t, 0),
                     "keywords": ", ".join(w for w, _ in tm.get_topic(t)[:8]) if t != -1 else "",
                     "keybert": ", ".join(r["KeyBERT"][:8]) if "KeyBERT" in r else "",
                     "mmr": ", ".join(r["MMR"][:8]) if "MMR" in r else "",
                     **{f"share_{l}": (langs.loc[t, l] if t in langs.index and l in langs.columns else 0)
                        for l in ["english", "roman_urdu", "urdu_script", "mixed"]}})
    tinfo = pd.DataFrame(rows)
    tinfo.to_csv(DATA / "topic_info.csv", index=False, encoding="utf-8-sig")
    lang_cols = ["share_english", "share_roman_urdu", "share_urdu_script", "share_mixed"]
    skew = tinfo[(tinfo["topic"] != -1) & (tinfo[lang_cols].max(axis=1) > 0.9)]
    print(f"\n{len(skew)} of {k} topics are >90% one language (check: language artefact or real pattern?)")
    ru = tinfo[(tinfo["topic"] != -1) & ((tinfo["share_roman_urdu"] + tinfo["share_mixed"]) > 0.7)]
    if len(ru):
        print(f"WARNING: topics {ru['topic'].tolist()} are >70% Roman Urdu/mixed: likely still a language "
              f"artefact. Run `vocab` and extend RU_EN / RU_DROP.")
    junk = tinfo[(tinfo["topic"] != -1) & (tinfo["share_reassigned_outliers"] > 0.5)]
    if len(junk):
        print(f"WARNING: topics {junk['topic'].tolist()} are >50% outliers that were force-assigned "
              f"(junk drawers). Try --keep-outliers or a higher --outlier-threshold (e.g. 0.3).")
    print(tinfo[["topic", "count", "share_reassigned_outliers", "keywords"]].head(30).to_string(index=False))

    with open(DATA / "topic_examples_PRIVATE.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(["topic", "id", "text", "translated"])
        for t in sorted(set(topics)):
            idx = np.where(df["topic"].values == t)[0]
            cen = emb[idx].mean(axis=0)
            for i in idx[np.argsort(-(emb[idx] @ cen))[:5]]:
                w.writerow([t, df.loc[i, "id"], df.loc[i, "raw"], df.loc[i, "emb_text"]])

    keep = ["id", "speciality", "date", "lang", "topic_raw", "topic", "kmeans"]
    df[keep].to_json(DATA / "topics.jsonl", orient="records", lines=True, force_ascii=False, date_format="iso")
    df["month"] = pd.to_datetime(df["date"], errors="coerce", utc=True).dt.strftime("%Y-%m").fillna("unknown")
    agg = df.groupby(["topic", "speciality", "lang", "month"]).size().reset_index(name="n")
    agg[agg["n"] >= MIN_CELL].to_csv(RESULTS / "topic_aggregate_public.csv", index=False)
    tm.save(str(DATA / "bertopic_model"), serialization="safetensors", save_ctfidf=True,
            save_embedding_model=a.model)
    print(f"\nSaved data/topics.jsonl, data/topic_info.csv, data/topic_examples_PRIVATE.csv, "
          f"results/topic_aggregate_public.csv (cells < {MIN_CELL} dropped)")


def cmd_sample(a): 
    out = Path(a.out)
    if out.exists() and not a.force:
        raise SystemExit(f"{out} already exists and may contain your labels. Use --force to overwrite.")
    df = load(a.title_min_len, body_words=a.body_words)
    if a.exclude:                       # fresh sample: skip questions already coded in another sheet
        with open(a.exclude, encoding="utf-8-sig", newline="") as f:
            seen = {r["id"].strip() for r in csv.DictReader(f)}
        df = df[~df["id"].astype(str).isin(seen)]
        print(f"Excluding {len(seen)} ids from {a.exclude}; {len(df)} questions left to sample from")
    s = df.sample(n=min(a.n, len(df)), random_state=a.seed)
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(["id", "text", "code"])
        for _, r in s.iterrows():
            w.writerow([r["id"], r["raw"], ""])
    print(f"Wrote {len(s)} questions to {out}. Fill in the 'code' column (one code per row). "
          f"Contains raw text: keep it local, never commit it.")


def cmd_noise(a): 
    df = load(a.title_min_len, not a.no_translate, a.body_words)
    t = pd.read_json(DATA / "topics.jsonl", lines=True)[["id", "topic"]]
    df["id"], t["id"] = df["id"].astype(str), t["id"].astype(str)
    df = df.merge(t, on="id")
    d = df[df["topic"].isin(NOISE_TOPICS)]
    stop = set(build_stop())
    c = Counter(w for s_ in d["emb_text"] for w in normalise(s_).split() if w not in stop)
    # words that are common in the noise topics but rare elsewhere are the ones to translate
    rest = Counter(w for s_ in df[~df["topic"].isin(NOISE_TOPICS)]["emb_text"] for w in normalise(s_).split())
    n_d, n_r = max(len(d), 1), max(len(df) - len(d), 1)
    print(f"{len(d)} questions in noise topics {sorted(NOISE_TOPICS)}. Top {a.top} words, most over-represented first")
    print("(count in noise topics | per-100-questions ratio vs the rest). Words with a high ratio are the filler to add.\n")
    scored = sorted(((w, n, (n / n_d) / ((rest.get(w, 0) + 1) / n_r)) for w, n in c.items() if n >= 4),
                    key=lambda x: -x[2])[:a.top]
    for i in range(0, len(scored), 5):
        print("  ".join(f"{w}({n}|x{r:.0f})" for w, n, r in scored[i:i + 5]))
    print("\nMost frequent overall in noise topics:")
    items = c.most_common(a.top)
    for i in range(0, len(items), 6):
        print("  ".join(f"{w}({n})" for w, n in items[i:i + 6]))


def cmd_validate(a):
    from sklearn.metrics import (adjusted_rand_score, homogeneity_completeness_v_measure,
                                 normalized_mutual_info_score)
    with open(a.file, encoding="utf-8-sig", errors="replace", newline="") as f:
        gold = {r["id"].strip(): r[a.col].strip() for r in csv.DictReader(f) if (r.get(a.col) or "").strip()}
    f_in = DATA / "topics_themes.jsonl"   
    df = pd.read_json(f_in if f_in.exists() else DATA / "topics.jsonl", lines=True)
    df["id"] = df["id"].astype(str)      
    df = df[df["id"].isin(gold)].copy()
    df["gold"] = df["id"].map(gold)
    if "theme" not in df.columns:      
        df["theme"] = df["topic"].map(THEMES).fillna("Unassigned (outlier)")
    print(f"{len(df)} hand-coded questions, {df['gold'].nunique()} codes")
    for name in [c for c in ["theme", "topic", "kmeans"] if c in df.columns]:
        d = df[~df[name].isin([-1, "Unassigned (outlier)"])]
        h, c, v = homogeneity_completeness_v_measure(d["gold"], d[name])
        print(f"{name:8s} n={len(d):3d}  NMI {normalized_mutual_info_score(d['gold'], d[name]):.3f}  "
              f"ARI {adjusted_rand_score(d['gold'], d[name]):.3f}  homog {h:.2f}  compl {c:.2f}")
    skip = {NOISE, "Unassigned (outlier)"}
    d = df[df["gold"].isin((set(THEMES.values()) - {NOISE})) & ~df["theme"].isin(skip)]
    if len(d):
        print(f"\nTheme accuracy (your code == theme; noise/outlier questions excluded): "
              f"{(d['gold'] == d['theme']).mean():.2f} on n={len(d)}")
        print(d.assign(same=d["gold"] == d["theme"]).groupby("theme")["same"].agg(["mean", "size"])
              .rename(columns={"mean": "agreement", "size": "n"}).round(2).to_string())
    is_theme_code = df["gold"].isin((set(THEMES.values()) - {NOISE}))        
    unresolved = df["theme"].isin(skip)                          
    match = df["gold"] == df["theme"]
    n_all, n_code = len(df), int(is_theme_code.sum())
    n_res = int((is_theme_code & ~unresolved).sum())
    k_res = int((match & is_theme_code & ~unresolved).sum())
    k_all = k_res        
    print("\n--- Theme-level agreement, both ways (exact counts) ---")
    print(f"Hand-coded questions: {n_all}; with one of the 12 theme codes: {n_code}; "
          f"unclassifiable / other code: {n_all - n_code}")
    print(f"Questions the model left unresolved (noise topics or outliers): {int((unresolved & is_theme_code).sum())} of {n_code} "
          f"({100 * (unresolved & is_theme_code).sum() / max(n_code, 1):.1f}%)")
    print(f"(a) Resolved questions only:                       {k_res} of {n_res} = {100 * k_res / max(n_res, 1):.1f}%")
    print(f"(b) Unresolved counted as misses (theme-coded Qs): {k_all} of {n_code} = {100 * k_all / max(n_code, 1):.1f}%")
    print(f"(c) As (b), unclassifiable also counted as misses: {k_all} of {n_all} = {100 * k_all / max(n_all, 1):.1f}%")
    if "topic_raw" in df.columns:
        r = df[is_theme_code & ~unresolved].copy()
        r["reassigned"] = (r["topic_raw"] == -1) & (r["topic"] != -1)
        r["same"] = r["gold"] == r["theme"]
        grp = r.groupby("reassigned")["same"].agg(["sum", "size"])
        print("\nReassigned outliers vs the rest (resolved, theme-coded questions only):")
        for flag, name in [(True, "reassigned outliers"), (False, "assigned directly by HDBSCAN")]:
            if flag in grp.index:
                x, n = int(grp.loc[flag, "sum"]), int(grp.loc[flag, "size"])
                print(f"  {name:30s} {x} of {n} = {100 * x / max(n, 1):.1f}%")
        if True in grp.index and False in grp.index:
            try:
                from scipy.stats import fisher_exact
                tbl = [[int(grp.loc[f, "sum"]), int(grp.loc[f, "size"] - grp.loc[f, "sum"])] for f in (True, False)]
                print(f"  Fisher exact p = {fisher_exact(tbl)[1]:.3f}  (small n: read as a rough check, not proof)")
            except Exception as e:
                print(f"  (Fisher test skipped: {e})")
    g = df[df["topic"].isin(NOISE_TOPICS)]
    if len(g):
        print(f"\nYour codes for noise topics {sorted(NOISE_TOPICS)} (n={len(g)}). "
              f"If >60% sit on one code, relabel them; otherwise keep them as noise:")
        print(g["gold"].value_counts().to_string())
    key = "theme" if "theme" in df.columns else "topic"
    print(f"\nCode x {key} (rows = your codes):")
    print(pd.crosstab(df["gold"], df[key]).to_string())


def _count_pct(counts):
    raw = counts.values / counts.values.sum() * 1000
    tenths = np.floor(raw).astype(int)
    tenths[np.argsort(-(raw - tenths))[:1000 - tenths.sum()]] += 1
    return pd.DataFrame({"n": counts.values, "pct": tenths / 10}, index=counts.index)


def cmd_describe(a):
    df = load(a.title_min_len, body_words=a.body_words)
    df["words"] = df["raw"].str.split().str.len()
    print("\nQuestions by speciality:\n" + df["speciality"].value_counts().to_string())
    lang = _count_pct(df["lang"].value_counts())
    print("\nQuestions by language (exact counts; percentages rounded so they total 100.0):\n" + lang.to_string())
    print(f"Total: {int(lang['n'].sum())} questions, {lang['pct'].sum():.1f}%")
    print("\nLanguage share within speciality:\n" + pd.crosstab(df["speciality"], df["lang"], normalize="index").round(2).to_string())
    print("\nLength in words (analysed text) by language:\n" +
          df.groupby("lang")["words"].describe()[["count", "mean", "50%", "min", "max"]].round(1).to_string())
    out = df.groupby(["speciality", "lang"]).agg(n=("id", "size"), median_words=("words", "median")).reset_index()
    out[out["n"] >= MIN_CELL].to_csv(RESULTS / "descriptives_public.csv", index=False)
    print(f"\nSaved results/descriptives_public.csv (cells < {MIN_CELL} dropped)")


def _npmi(words, inv, n_docs):
    sc = []
    for i in range(len(words)):
        for j in range(i + 1, len(words)):
            pi, pj = len(inv[words[i]]) / n_docs, len(inv[words[j]]) / n_docs
            pij = len(inv[words[i]] & inv[words[j]]) / n_docs
            if pij == 0:
                sc.append(-1.0)
            elif pij >= 1:
                sc.append(1.0)
            else:
                sc.append(float(np.log(pij / (pi * pj)) / -np.log(pij)))
    return float(np.mean(sc)) if sc else float("nan")


def cmd_metrics(a):
    from sklearn.feature_extraction.text import TfidfVectorizer
    df = load(a.title_min_len, not a.no_translate, a.body_words)
    tj = pd.read_json(DATA / "topics.jsonl", lines=True)
    df["id"], tj["id"] = df["id"].astype(str), tj["id"].astype(str)
    n0 = len(df)
    df = df.merge(tj[["id", "topic", "kmeans"]], on="id", how="inner").reset_index(drop=True)
    if len(df) != n0:
        print(f"WARNING: {n0 - len(df)} questions in the data are not in topics.jsonl (different run?)")
    docs = [normalise(t) for t in df["emb_text"]]
    inv = {}
    for i, d in enumerate(docs):
        for w in set(d.split()):
            inv.setdefault(w, set()).add(i)
    N = len(docs)

    info = pd.read_csv(DATA / "topic_info.csv")
    rows = []
    for _, r in info[info["topic"] != -1].iterrows():
        words = []
        for kw in str(r["keywords"]).split(","):
            for w in kw.split():
                if w in inv and w not in words:
                    words.append(w)
        words = words[:a.top]
        rows.append({"method": "BERTopic", "topic": int(r["topic"]), "size": int(r["count"]),
                     "theme": THEMES.get(int(r["topic"]), ""), "words": ", ".join(words), "npmi": _npmi(words, inv, N)})

    vec = TfidfVectorizer(token_pattern=r"[a-z\u0600-\u06FF]{2,}", stop_words=build_stop(),
                          min_df=5, max_df=0.5, sublinear_tf=True)
    X = vec.fit_transform(docs)
    terms = np.array(vec.get_feature_names_out())
    for c in sorted(df["kmeans"].unique()):
        m = np.asarray(X[(df["kmeans"] == c).values].mean(axis=0)).ravel()
        words = [w for w in terms[m.argsort()[::-1][:a.top]] if w in inv]
        rows.append({"method": "k-means", "topic": int(c), "size": int((df["kmeans"] == c).sum()),
                     "theme": "", "words": ", ".join(words), "npmi": _npmi(words, inv, N)})
    q = pd.DataFrame(rows)
    q.to_csv(RESULTS / "topic_quality.csv", index=False, encoding="utf-8-sig")

    def diversity(sub):
        allw = [w for ws in sub["words"] for w in ws.split(", ") if w]
        return len(set(allw)) / len(allw) if allw else float("nan")

    print(f"\nTop {a.top} words per topic; NPMI = mean over word pairs, range -1..1 (higher = words co-occur more).")
    print("Diversity = share of unique words across all topics' top words (1.0 = no word repeated).\n")
    b = q[q["method"] == "BERTopic"]
    b_clean = b[~b["topic"].isin(NOISE_TOPICS)]
    k = q[q["method"] == "k-means"]
    print(f"{'':32s}{'topics':>7s}{'NPMI':>8s}{'diversity':>11s}")
    for name, sub in [("BERTopic (all)", b), (f"BERTopic (excl. noise {sorted(NOISE_TOPICS)})", b_clean),
                      ("k-means baseline", k)]:
        print(f"{name:32s}{len(sub):7d}{sub['npmi'].mean():8.3f}{diversity(sub):11.2f}")
    print("\nBERTopic NPMI by topic, lowest first (candidates to merge, relabel or drop):")
    print(b.sort_values("npmi")[["topic", "size", "theme", "npmi", "words"]].round(3).head(10).to_string(index=False))
    print("\nSaved results/topic_quality.csv (topic words only, no question text).")


def cmd_second(a):
    out = Path(a.out)
    if out.exists() and not a.force:
        raise SystemExit(f"{out} already exists. Use --force to overwrite.")
    with open(a.file, encoding="utf-8-sig", errors="replace", newline="") as f:
        rows = [r for r in csv.DictReader(f) if (r.get(a.col) or "").strip()]
    rng = np.random.default_rng(a.seed)
    pick = rng.choice(len(rows), size=min(a.n, len(rows)), replace=False)
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(["id", "text", "code"])
        for i in sorted(pick):
            w.writerow([rows[i]["id"], rows[i]["text"], ""])
    print(f"Wrote {len(pick)} questions to {out} (your codes are NOT in it). Give it to your second coder with the "
          f"same code list. Contains raw text: keep it local.")


def cmd_agree(a):
    from sklearn.metrics import cohen_kappa_score
    def read(path):
        with open(path, encoding="utf-8-sig", errors="replace", newline="") as f:
            return {r["id"].strip(): r[a.col].strip() for r in csv.DictReader(f) if (r.get(a.col) or "").strip()}
    c1, c2 = read(a.file), read(a.file2)
    ids = sorted(set(c1) & set(c2))
    x, y = [c1[i] for i in ids], [c2[i] for i in ids]
    print(f"{len(ids)} questions coded by both")
    print(f"Raw agreement: {np.mean([p == q for p, q in zip(x, y)]):.2f}")
    print(f"Cohen's kappa: {cohen_kappa_score(x, y):.2f}   (0.6-0.8 substantial, >0.8 almost perfect)")
    print("\nMost common disagreements (you -> second coder):")
    print(pd.Series([f"{p}  ->  {q}" for p, q in zip(x, y) if p != q]).value_counts().head(8).to_string())


def _read_gold(path, col):
    with open(path, encoding="utf-8-sig", errors="replace", newline="") as f:
        return {r["id"].strip(): r[col].strip() for r in csv.DictReader(f) if (r.get(col) or "").strip()}


def cmd_sensitivity(a):
    from bertopic import BERTopic
    from bertopic.vectorizers import ClassTfidfTransformer
    from hdbscan import HDBSCAN
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.metrics import (adjusted_rand_score, homogeneity_completeness_v_measure,
                                 normalized_mutual_info_score)
    from umap import UMAP

    gold = _read_gold(a.file, a.col)
    df = load(a.title_min_len, not a.no_translate, a.body_words)
    df["id"] = df["id"].astype(str)
    df["gold"] = df["id"].map(gold)
    docs_norm = [normalise(t) for t in df["emb_text"]]
    emb, st_model = get_embeddings(df, a.model, a.prefix)
    print(f"{int(df['gold'].notna().sum())} of your hand-coded questions are in this text version")

    rows = []
    for size in a.min_sizes:
        vec = CountVectorizer(token_pattern=r"[a-z\u0600-\u06FF]{2,}", stop_words=build_stop(),
                              ngram_range=(1, 2), min_df=5, max_df=0.5)
        tm = BERTopic(
            embedding_model=st_model,
            umap_model=UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine", random_state=SEED),
            hdbscan_model=HDBSCAN(min_cluster_size=size, min_samples=5, metric="euclidean",
                                  cluster_selection_method="eom", prediction_data=True),
            vectorizer_model=vec, ctfidf_model=ClassTfidfTransformer(reduce_frequent_words=True),
            nr_topics=a.nr_topics, top_n_words=10, calculate_probabilities=False, verbose=False)
        raw, _ = tm.fit_transform(docs_norm, emb)
        raw = np.array(raw)
        final = raw
        if (raw == -1).any() and not a.keep_outliers:
            final = np.array(tm.reduce_outliers(docs_norm, raw, strategy="embeddings", embeddings=emb,
                                                threshold=a.outlier_threshold))
        d = df.assign(topic=final)
        sizes = d[d["topic"] != -1]["topic"].value_counts()
        big = sizes.index[0]
        big_lang = d[d["topic"] == big]["lang"].isin(["roman_urdu", "mixed"]).mean()
        c = d[d["gold"].notna() & (d["topic"] != -1)]
        h, comp, _ = homogeneity_completeness_v_measure(c["gold"], c["topic"])
        purity = c.groupby("topic")["gold"].agg(lambda g: g.value_counts().iloc[0]).sum() / len(c)
        row = {"translate": not a.no_translate, "body_words": a.body_words, "title_min_len": a.title_min_len,
               "min_cluster_size": size, "nr_topics_arg": a.nr_topics,
               "n_topics": len(sizes), "outliers_before_reassign": int((raw == -1).sum()),
               "outlier_share_pct": round(100 * (raw == -1).mean(), 1),
               "still_unassigned": int((final == -1).sum()),
               "largest_topic_pct": round(100 * sizes.iloc[0] / len(df), 1),
               "largest_topic_roman_or_mixed_pct": round(100 * big_lang, 0),
               "n_hand_coded_used": len(c),
               "NMI": round(normalized_mutual_info_score(c["gold"], c["topic"]), 3),
               "ARI": round(adjusted_rand_score(c["gold"], c["topic"]), 3),
               "homogeneity": round(h, 2), "completeness": round(comp, 2),
               "purity": round(purity, 3)}
        rows.append(row)
        print(f"\nmin_cluster_size={size}: {row['n_topics']} topics, {row['outlier_share_pct']}% outliers, "
              f"NMI {row['NMI']}, ARI {row['ARI']}, purity {row['purity']}")
        if a.show_topics:
            for t in sizes.index[:40]:
                print(f"   topic {t:3d} n={int(sizes[t]):4d}  " + ", ".join(w for w, _ in tm.get_topic(t)[:6]))
    out = pd.DataFrame(rows)
    f_out = RESULTS / "sensitivity.csv"
    out.to_csv(f_out, mode="a", header=not f_out.exists(), index=False)
    print("\n" + out.drop(columns=["title_min_len", "nr_topics_arg"]).to_string(index=False))
    print(f"\nAppended to {f_out}. NOTE: purity rises automatically with more topics, so read it with NMI/ARI. "
          f"To compare with your main run, pass the same --nr-topics / --outlier-threshold you used there.")


def cmd_dictionary(a):
    """Save the Roman Urdu dictionary (spelling variants, translations, filler) for the repo.
    Contains words only, no question text, so it is safe to commit."""
    rows = [{"type": "spelling_variant", "from": v, "to": k} for k, vs in NORM_GROUPS.items() for v in vs.split()]
    ru_words = {k: v for k, v in RU_EN.items()}
    rows += [{"type": "translation", "from": k, "to": v} for k, v in ru_words.items()]
    rows += [{"type": "dropped_filler_roman_urdu", "from": w, "to": ""} for w in sorted(RU_DROP)]
    rows += [{"type": "dropped_boilerplate_english", "from": w, "to": ""} for w in sorted(EN_DROP)]
    out = RESULTS / "roman_urdu_dictionary.csv"
    pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
    t = pd.DataFrame(rows)["type"].value_counts()
    print(f"Saved {out}\n{t.to_string()}")
    print(f"Spelling-variant GROUPS (canonical forms): {len(NORM_GROUPS)}   |   translation entries (RU_EN dict keys): {len(RU_EN)}")
    print("Check these against the numbers in your Methods (35 groups / 90 words). RU_EN also contains English->English "
          "merges (eyes->eye etc.), so the Roman Urdu-only count is lower than len(RU_EN).")

NOISE = "Unclassified (Roman Urdu filler)"
NOISE_TOPICS = {7, 9}
THEMES = {
    0: "Heart and chest",
    1: "Eye",
    2: "Dental and mouth", 27: "Dental and mouth",
    3: "Skin and hair", 15: "Skin and hair",
    4: "Digestive and anorectal", 25: "Digestive and anorectal", 28: "Digestive and anorectal",
    5: "Mental health and neurological", 13: "Mental health and neurological",
    6: "Diabetes, endocrine and nutrition", 14: "Diabetes, endocrine and nutrition", 23: "Diabetes, endocrine and nutrition",
    8: "Limbs, pain and circulation",
    10: "Reproductive and sexual health", 19: "Reproductive and sexual health", 20: "Reproductive and sexual health",
    21: "Urology and kidney", 22: "Urology and kidney", 24: "Urology and kidney",
    11: "ENT and respiratory infection", 17: "ENT and respiratory infection", 18: "ENT and respiratory infection",
    12: "Generic (specialist, tests, other)", 16: "Generic (specialist, tests, other)", 26: "Generic (specialist, tests, other)",
    7: NOISE, 9: NOISE,
}


def cmd_themes(a):
    df = pd.read_json(DATA / "topics.jsonl", lines=True)
    df["theme"] = df["topic"].map(THEMES).fillna("Unassigned (outlier)")
    missing = sorted(set(df["topic"]) - set(THEMES) - {-1})
    if missing:
        print(f"WARNING: topics {missing} are not in THEMES (ids from a different run?)")
    print(df["theme"].value_counts().to_string())
    print()
    print(pd.crosstab(df["theme"], df["lang"], normalize="index").round(2).to_string())
    df.to_json(DATA / "topics_themes.jsonl", orient="records", lines=True, force_ascii=False, date_format="iso")
    df["month"] = pd.to_datetime(df["date"], errors="coerce", utc=True).dt.strftime("%Y-%m").fillna("unknown")
    agg = df.groupby(["theme", "speciality", "lang", "month"]).size().reset_index(name="n")
    agg[agg["n"] >= MIN_CELL].to_csv(RESULTS / "theme_aggregate_public.csv", index=False)
    print(f"\nSaved data/topics_themes.jsonl and results/theme_aggregate_public.csv (cells < {MIN_CELL} dropped)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    title_help = ("titles with at least this many characters are used alone as the question "
                  "(body is often filler); shorter titles are joined with the body")
    tr_help = "do NOT translate Roman Urdu to English before embedding (old behaviour)"
    body_help = ("if > 0: always use title + the first N words of the body (overrides --title-min-len); "
                 "0 = original rule (long title alone)")

    p = sub.add_parser("vocab"); p.add_argument("--top", type=int, default=300)
    p.add_argument("--title-min-len", type=int, default=TITLE_MIN_LEN, help=title_help); p.add_argument("--body-words", type=int, default=0, help=body_help)
    p.add_argument("--no-translate", action="store_true", help=tr_help)
    p.set_defaults(fn=cmd_vocab)

    p = sub.add_parser("run")
    p.add_argument("--model", default="paraphrase-multilingual-MiniLM-L12-v2")
    p.add_argument("--prefix", default="", help='use "query: " for multilingual-e5 models')
    p.add_argument("--min-topic-size", type=int, default=20)
    p.add_argument("--nr-topics", type=int, default=None, help="merge down to this many topics")
    p.add_argument("--diversity", type=float, default=0.4, help="MMR diversity 0-1")
    p.add_argument("--outlier-threshold", type=float, default=0.0)
    p.add_argument("--keep-outliers", action="store_true")
    p.add_argument("--title-min-len", type=int, default=TITLE_MIN_LEN, help=title_help); p.add_argument("--body-words", type=int, default=0, help=body_help)
    p.add_argument("--no-translate", action="store_true", help=tr_help)
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("sample")
    p.add_argument("--n", type=int, default=200, help="how many questions to label")
    p.add_argument("--out", default=str(DATA / "coding_labels_PRIVATE.csv"))
    p.add_argument("--force", action="store_true", help="overwrite an existing sheet (destroys your labels!)")
    p.add_argument("--title-min-len", type=int, default=TITLE_MIN_LEN, help=title_help); p.add_argument("--body-words", type=int, default=0, help=body_help)
    p.add_argument("--exclude", default=None, help="CSV with an id column; those questions are not sampled again")
    p.add_argument("--seed", type=int, default=SEED)
    p.set_defaults(fn=cmd_sample)

    p = sub.add_parser("noise"); p.add_argument("--top", type=int, default=150)
    p.add_argument("--title-min-len", type=int, default=TITLE_MIN_LEN, help=title_help); p.add_argument("--body-words", type=int, default=0, help=body_help)
    p.add_argument("--no-translate", action="store_true", help=tr_help)
    p.set_defaults(fn=cmd_noise)

    p = sub.add_parser("describe"); p.add_argument("--title-min-len", type=int, default=TITLE_MIN_LEN, help=title_help); p.add_argument("--body-words", type=int, default=0, help=body_help)
    p.set_defaults(fn=cmd_describe)

    p = sub.add_parser("metrics"); p.add_argument("--top", type=int, default=10, help="top words per topic")
    p.add_argument("--title-min-len", type=int, default=TITLE_MIN_LEN, help=title_help); p.add_argument("--body-words", type=int, default=0, help=body_help)
    p.add_argument("--no-translate", action="store_true", help=tr_help)
    p.set_defaults(fn=cmd_metrics)

    p = sub.add_parser("second"); p.add_argument("--file", required=True, help="your coded sheet")
    p.add_argument("--n", type=int, default=50); p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--col", default="code"); p.add_argument("--force", action="store_true")
    p.add_argument("--out", default=str(DATA / "second_coder_PRIVATE.csv"))
    p.set_defaults(fn=cmd_second)

    p = sub.add_parser("agree"); p.add_argument("--file", required=True, help="your coded sheet")
    p.add_argument("--file2", required=True, help="second coder's sheet"); p.add_argument("--col", default="code")
    p.set_defaults(fn=cmd_agree)

    p = sub.add_parser("sensitivity"); p.add_argument("--file", required=True, help="your coded sheet (id, text, code)")
    p.add_argument("--col", default="code")
    p.add_argument("--min-sizes", type=int, nargs="+", default=[15, 25, 40], help="min cluster sizes to try")
    p.add_argument("--model", default="paraphrase-multilingual-MiniLM-L12-v2")
    p.add_argument("--prefix", default="")
    p.add_argument("--nr-topics", type=int, default=None, help="leave empty so the number of topics reflects the setting")
    p.add_argument("--outlier-threshold", type=float, default=0.3, help="0.3 = value reported in the methods")
    p.add_argument("--keep-outliers", action="store_true")
    p.add_argument("--show-topics", action="store_true", help="print top words of each topic, to judge whether weak topics split")
    p.add_argument("--title-min-len", type=int, default=TITLE_MIN_LEN, help=title_help)
    p.add_argument("--body-words", type=int, default=0, help=body_help)
    p.add_argument("--no-translate", action="store_true", help=tr_help)
    p.set_defaults(fn=cmd_sensitivity)

    p = sub.add_parser("dictionary"); p.set_defaults(fn=cmd_dictionary)

    p = sub.add_parser("themes"); p.set_defaults(fn=cmd_themes)

    p = sub.add_parser("validate"); p.add_argument("--file", required=True)
    p.add_argument("--col", default="code", help="column with your coding-scheme label")
    p.set_defaults(fn=cmd_validate)

    a = ap.parse_args(); a.fn(a)
