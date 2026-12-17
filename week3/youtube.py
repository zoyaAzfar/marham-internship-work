
import os, json, hashlib, datetime as dt
from pathlib import Path
import requests
import pandas as pd

KEY = "XXXXX" #   api key  
CACHE = Path("yt_cache")
CACHE.mkdir(exist_ok=True)

STRONG_VIEWS = 10_000     
RECENT_YEARS = 3           
TOP_N = 50                
TOPICS = {
    "Heart and chest": {
        "n": 252,
        "keywords": [
            "heart", "chest", "heartbeat", "heart rate", "chest pain",
            "breathing", "cardiac", "attack", "palpitations",
            "دل", "سینہ", "دھڑکن"
        ],
        "queries": [
            ("en", "chest pain and heart disease symptoms"),
            ("ur", "دل کی بیماری اور سینے میں درد"),
            ("ur", "dil ki dharkan tez hona")
        ]
    },

    "Eye health and vision": {
        "n": 222,
        "keywords": [
            "eye", "eyes", "vision", "eyesight", "weak eyesight",
            "laser", "red eye", "eye drops", "blindness",
            "آنکھ", "نظر", "بینائی"
        ],
        "queries": [
            ("en", "eye problems eyesight treatment"),
            ("ur", "آنکھوں کی بیماریوں کا علاج"),
            ("ur", "nazar kamzor hone ka ilaj")
        ]
    },

    "Dental and mouth": {
        "n": 225,
        "keywords": [
            "tooth", "teeth", "dental", "dentist", "toothache",
            "bleeding gums", "gum disease", "jaw", "mouth",
            "bad breath", "oral health", "دانت", "مسوڑھے", "منہ"
        ],
        "queries": [
            ("en", "dental problems tooth pain and oral health"),
            ("ur", "دانتوں اور مسوڑھوں کی بیماریوں کا علاج"),
            ("ur", "dant dard aur masooron se khoon")
        ]
    },

    "Skin and hair": {
        "n": 224,
        "keywords": [
            "skin", "hair", "hair loss", "hair fall", "acne",
            "pimples", "dark spots", "pigmentation", "itching",
            "rash", "cream", "facial hair", "alopecia",
            "جلد", "بال", "مہاسے", "خارش"
        ],
        "queries": [
            ("en", "skin diseases acne hair loss treatment"),
            ("ur", "جلد اور بالوں کی بیماریوں کا علاج"),
            ("ur", "baal girne aur jild ke masail ka ilaj")
        ]
    },

    "Digestive and anorectal": {
        "n": 264,
        "keywords": [
            "stomach", "abdomen", "abdominal pain", "gas", "ibs",
            "digestion", "constipation", "diarrhea", "vomiting",
            "piles", "hemorrhoids", "anus", "rectal bleeding",
            "stool", "acidity", "bloating", "معدہ", "گیس",
            "قبض", "بواسیر"
        ],
        "queries": [
            ("en", "digestive problems stomach pain IBS piles treatment"),
            ("ur", "معدے آنتوں اور بواسیر کے مسائل کا علاج"),
            ("ur", "gas qabz bawaseer ka ilaj")
        ]
    },

    "Mental health and neurological": {
        "n": 241,
        "keywords": [
            "mental health", "depression", "anxiety", "stress",
            "headache", "migraine", "sleep", "insomnia",
            "brain", "neurological", "nervous system",
            "panic attack", "disorder", "دماغ", "ذہنی دباؤ",
            "ڈپریشن", "بے چینی"
        ],
        "queries": [
            ("en", "mental health depression anxiety neurological disorders"),
            ("ur", "ذہنی صحت ڈپریشن اور بے چینی کا علاج"),
            ("ur", "depression anxiety stress ka ilaj")
        ]
    },

    "Diabetes, endocrine and nutrition": {
        "n": 243,
        "keywords": [
            "diabetes", "diabetic", "blood sugar", "sugar",
            "glucose", "insulin", "thyroid", "tsh",
            "hormones", "pcos", "vitamin", "calcium",
            "nutrition", "weight", "fasting sugar",
            "ذیابیطس", "شوگر", "تھائیرائیڈ", "وٹامن"
        ],
        "queries": [
            ("en", "diabetes blood sugar thyroid hormones nutrition"),
            ("ur", "ذیابیطس شوگر تھائیرائیڈ اور ہارمونز کا علاج"),
            ("ur", "sugar ki bimari ka ilaj"),
            ("ur", "thyroid aur hormonal masail")
        ]
    },

    "Limbs, pain and circulation": {
        "n": 106,
        "keywords": [
            "leg pain", "foot pain", "feet", "hands", "limbs",
            "burning feet", "numbness", "tingling", "circulation",
            "cold feet", "wound", "swelling", "joint pain",
            "ٹانگ", "پاؤں", "ہاتھ", "درد"
        ],
        "queries": [
            ("en", "leg foot hand pain numbness circulation problems"),
            ("ur", "ٹانگوں ہاتھوں اور پاؤں کے درد کا علاج"),
            ("ur", "paon mein jalan aur sunn pan ka ilaj")
        ]
    },

    "Reproductive and sexual health": {
        "n": 267,
        "keywords": [
            "pregnancy", "period", "menstruation", "menstrual cycle",
            "fertility", "trying to conceive", "delivery",
            "sexual health", "erectile dysfunction", "erection",
            "ejaculation", "semen", "sperm", "sperm count",
            "penis", "pcos", "discharge", "infertility",
            "جنسی صحت", "حمل", "ماہواری", "اولاد", "مردانہ کمزوری"
        ],
        "queries": [
            ("en", "reproductive health pregnancy fertility sexual health"),
            ("ur", "حمل ماہواری اور تولیدی صحت کے مسائل"),
            ("ur", "mardana kamzori aur jinsi sehat"),
            ("ur", "hamal aur periods ke masail")
        ]
    },

    "ENT and respiratory": {
        "n": 207,
        "keywords": [
            "ear", "nose", "throat", "ent", "cough", "cold",
            "flu", "fever", "sore throat", "sinus",
            "nasal blockage", "allergy", "mucus", "phlegm",
            "smell", "tonsils", "infection", "کان", "ناک",
            "گلا", "کھانسی", "بخار"
        ],
        "queries": [
            ("en", "ear nose throat respiratory infection treatment"),
            ("ur", "کان ناک گلے اور سانس کی بیماریوں کا علاج"),
            ("ur", "khansi zukam gala dard ka ilaj"),
            ("ur", "naak band aur sinus ka ilaj")
        ]
    },

    "Urology and kidney": {
        "n": 151,
        "keywords": [
            "kidney", "kidney stones", "urinary", "urine",
            "urination", "bladder", "stone", "renal",
            "varicocele", "scrotum", "prostate",
            "urinary infection", "uti", "liver",
            "گردہ", "پیشاب", "پتھری", "مثانہ"
        ],
        "queries": [
            ("en", "kidney stones urinary problems urology treatment"),
            ("ur", "گردے پیشاب اور پتھری کے مسائل کا علاج"),
            ("ur", "gurday ki pathri aur peshab ke masail")
        ]
    },

    "General and diagnostic health": {
        "n": 219,
        "keywords": [
            "medical test", "diagnosis", "ultrasound", "cbc",
            "blood test", "scan", "medical report", "infection",
            "disease", "inflammation", "hernia", "surgeon",
            "consultation", "covid", "health checkup",
            "medical specialist", "تشخیص", "ٹیسٹ", "رپورٹ"
        ],
        "queries": [
            ("en", "medical diagnosis health tests medical reports explained"),
            ("ur", "میڈیکل ٹیسٹ اور بیماریوں کی تشخیص"),
            ("ur", "medical reports aur tests ki tafseer")
        ]
    }
}


def api(endpoint, **params):
    params["key"] = KEY
    tag = hashlib.md5((endpoint + json.dumps(params, sort_keys=True)).encode()).hexdigest()
    f = CACHE / f"{tag}.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    r = requests.get(f"https://www.googleapis.com/youtube/v3/{endpoint}", params=params, timeout=30)
    r.raise_for_status()
    f.write_text(r.text, encoding="utf-8")
    return r.json()


def search_ids(query, lang):
    d = api("search", part="id", q=query, type="video", regionCode="PK",
            relevanceLanguage="en" if lang == "en" else "ur", maxResults=TOP_N)
    return [i["id"]["videoId"] for i in d.get("items", [])]


def video_details(ids):
    rows = []
    for k in range(0, len(ids), 50):
        d = api("videos", part="snippet,statistics", id=",".join(ids[k:k + 50]))
        for v in d.get("items", []):
            rows.append({
                "id": v["id"],
                "title": v["snippet"]["title"],
                "text": (v["snippet"]["title"] + " " + v["snippet"].get("description", "")).lower(),
                "published": pd.to_datetime(v["snippet"]["publishedAt"]),
                "views": int(v["statistics"].get("viewCount", 0)),
            })
    return pd.DataFrame(rows)


cutoff = pd.Timestamp.now(tz="UTC") - pd.DateOffset(years=RECENT_YEARS)
out = []
for topic, cfg in TOPICS.items():
    found = {"en": set(), "ur": set()}
    for lang, q in cfg["queries"]:
        found[lang].update(search_ids(q, lang))
    ids = sorted(found["en"] | found["ur"])
    df = video_details(ids)
    if df.empty:
        out.append({"topic": topic, "n_questions": cfg["n"], "strong_total": 0})
        continue
    kws = [k.lower() for k in cfg["keywords"]]
    df["relevant"] = df["text"].apply(lambda t: any(k in t for k in kws))
    df["strong"] = df["relevant"] & (df["views"] >= STRONG_VIEWS) & (df["published"] >= cutoff)
    strong_ids = set(df.loc[df["strong"], "id"])
    rel = df[df["relevant"]]
    out.append({
        "topic": topic,
        "n_questions": cfg["n"],
        "videos_checked": len(df),
        "relevant": int(df["relevant"].sum()),
        "strong_total": len(strong_ids),
        "strong_english": len(strong_ids & found["en"]),
        "strong_urdu": len(strong_ids & found["ur"]),
        "median_views_relevant": int(rel["views"].median()) if len(rel) else 0,
        "pct_relevant_recent": round((rel["published"] >= cutoff).mean() * 100) if len(rel) else 0,
    })

res = pd.DataFrame(out)
# Gap score: many patient questions but few strong videos = big gap
res["gap_score"] = (res["n_questions"] / (1 + res["strong_total"])).round(1)
res = res.sort_values("gap_score", ascending=False).reset_index(drop=True)
res.index += 1
res.to_csv("video_gaps_ranked.csv", index_label="rank")
print(res.to_string())
