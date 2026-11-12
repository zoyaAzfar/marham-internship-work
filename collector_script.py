"""
Install:  pip install requests beautifulsoup4 lxml
"""
import argparse, csv, gzip, hashlib, json, random, re, time
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup

# ---------------- settings you will edit ----------------
BASE = "https://www.marham.pk"
SITEMAP_URL = BASE + "/sitemap_forum.xml"
USER_AGENT = "StudentResearchBot/1.0 (academic study; contact: zoe.azfar@gmail.com)"
DELAY_SECONDS = 3.0          # never lower than 3
PER_SPECIALITY = 230         # ~ 13 specialities x 230 = ~3,000 (agree with supervisor)
N_SPECIALITIES = 13          # 12-15 allowed
SEED = 42                    # fixed so your sample is reproducible

# !! Fill these in after `inspect` and after viewing one question page in your browser
# (right-click > Inspect). Position of the speciality in the URL path, 0 = first segment:
SPECIALITY_SEGMENT = 1
# CSS selectors for the question page. Placeholders -- you MUST check them:
SELECTORS = {
    "title": "h1",
    "text": "div.question-text",       # <- placeholder, find the real one
    "date": "time",                    # <- placeholder
}
# Merge near-duplicate URL slugs into analysis groups (slugs come from `inspect`).
# Anything not listed here is ignored ("other"). Edit freely.
SPECIALITY_GROUPS = {
    "gynecology":        ["gynecologist", "gynecology"],
    "general-medicine":  ["general-physician", "general-practitioner"],
    "dermatology":       ["dermatologist", "dermatologist-cosmetologist", "dermatologist-cosmotologist"],
    "gastroenterology":  ["gastroenterologist", "gastroenterology"],
    "dentistry":         ["dentist", "dentistry"],
    "ent":               ["ent-specialist", "ent", "ent-surgeon"],
    "eye":               ["eye-specialist", "eye", "eye-surgeon"],
    "andrology":         ["andrologist"],
    "endocrinology-diabetes": ["endocrinologist", "diabetologist", "diabetes-counsellor"],
    "internal-medicine": ["internal-medicine"],
    "cardiology":        ["cardiologist", "cardiology"],
    "general-surgery":   ["general-surgeon"],
    "mental-health":     ["psychiatrist", "psychologist", "child-psychologist", "counselor",
                          "clinical-psychologist", "child-and-adolescent-psychiatrist"],
}
SLUG_TO_GROUP = {slug: g for g, slugs in SPECIALITY_GROUPS.items() for slug in slugs}

# --------------------------------------------------------

DATA, CACHE = Path("data"), Path("cache")
DATA.mkdir(exist_ok=True); CACHE.mkdir(exist_ok=True)
session = requests.Session()
session.headers["User-Agent"] = USER_AGENT
_last_request = 0.0


def polite_get(url):
    """One request at a time, >= DELAY_SECONDS apart."""
    global _last_request
    wait = DELAY_SECONDS - (time.time() - _last_request)
    if wait > 0:
        time.sleep(wait)
    r = session.get(url, timeout=30)
    _last_request = time.time()
    if r.status_code in (403, 429):
        raise SystemExit(f"Server said {r.status_code} - STOP and tell your supervisor.")
    r.raise_for_status()
    return r


class Robots:
    """Minimal robots.txt reader that understands * wildcards (longest matching rule wins)."""
    def __init__(self, text):
        self.rules = []
        agents, seen_rule = [], False
        for raw in text.splitlines():
            line = raw.split("#")[0].strip()
            if ":" not in line:
                continue
            key, val = [x.strip() for x in line.split(":", 1)]
            key = key.lower()
            if key == "user-agent":
                if seen_rule:
                    agents, seen_rule = [], False
                agents.append(val.lower())
            elif key in ("allow", "disallow"):
                seen_rule = True
                if "*" in agents and val:
                    rx = re.compile("^" + re.escape(val).replace(r"\*", ".*").replace(r"\$", "$"))
                    self.rules.append((key == "allow", rx, len(val)))

    def can_fetch(self, _ua, url):
        u = urlparse(url)
        target = u.path + ("?" + u.query if u.query else "")
        hits = [(n, allow) for allow, rx, n in self.rules if rx.match(target)]
        return True if not hits else max(hits)[1]

    def crawl_delay(self, _ua):
        return None


def robots():
    return Robots(polite_get(BASE + "/robots.txt").text)


def read_sitemap(url, out, rp):
    """Walk a sitemap (or sitemap index, gz allowed) and collect page URLs."""
    if not rp.can_fetch(USER_AGENT, url):
        print("robots.txt disallows:", url); return
    r = polite_get(url)
    content = gzip.decompress(r.content) if url.endswith(".gz") else r.content
    root = ET.fromstring(content)
    locs = [e.text.strip() for e in root.iter() if e.tag.endswith("loc") and e.text]
    if root.tag.endswith("sitemapindex"):
        for sm in locs:
            if "forum" in sm:               # skip unrelated sitemaps
                read_sitemap(sm, out, rp)
    else:
        out.extend(locs)


def all_question_urls():
    rp = robots()
    urls = []
    read_sitemap(SITEMAP_URL, urls, rp)
    urls = sorted({u for u in urls if "?" not in u and "/forum" in u and rp.can_fetch(USER_AGENT, u)})
    return urls, rp

def slug_of(url):
    parts = [p for p in urlparse(url).path.split("/") if p]
    return parts[SPECIALITY_SEGMENT] if len(parts) > SPECIALITY_SEGMENT else "unknown"


def speciality_of(url):
    return SLUG_TO_GROUP.get(slug_of(url), "other")


# ---------- step 1 ----------
def cmd_inspect(_):
    urls, rp = all_question_urls()
    print(f"{len(urls)} candidate question URLs. robots.txt crawl-delay:", rp.crawl_delay(USER_AGENT))
    print("First 10 URLs:"); [print("  ", u) for u in urls[:10]]
    counts = defaultdict(int)
    for u in urls:
        counts[slug_of(u)] += 1
    print("\nSpeciality counts (check SPECIALITY_SEGMENT is right):")
    for k, v in sorted(counts.items(), key=lambda x: -x[1]):
        print(f"  {k:35s} {v}")
    (DATA / "all_urls.txt").write_text("\n".join(urls))


# ---------- step 2 ----------
def cmd_sample(_):
    urls = (DATA / "all_urls.txt").read_text().split("\n") if (DATA / "all_urls.txt").exists() \
        else all_question_urls()[0]
    by_group = defaultdict(list)
    for u in urls:
        g = speciality_of(u)
        if g != "other":
            by_group[g].append(u)
    rng = random.Random(SEED)
    rows = []
    for g in SPECIALITY_GROUPS:
        pool = by_group[g]
        n = min(PER_SPECIALITY, len(pool))
        rows += [(g, u) for u in rng.sample(pool, n)]
        print(f"  {g:26s} pool={len(pool):6d}  sampled={n}")
    rng.shuffle(rows)
    with open(DATA / "sample_urls.csv", "w", newline="") as f:
        csv.writer(f).writerows([("speciality", "url")] + rows)
    print(f"\nSampled {len(rows)} URLs from {len(SPECIALITY_GROUPS)} groups")
    print(f"Estimated fetch time: {len(rows) * DELAY_SECONDS / 3600:.1f} hours")


# ---------- de-identification (runs BEFORE anything is saved) ----------
PATTERNS = [
    (r"[\w.+-]+@[\w-]+\.[\w.-]+", "[EMAIL]"),
    (r"https?://\S+|www\.\S+", "[URL]"),
    (r"\b\d{5}-?\d{7}-?\d\b", "[CNIC]"),
    (r"(\+?92|0)[\s-]?\(?\d{2,4}\)?[\s-]?\d{3}[\s-]?\d{3,4}\b", "[PHONE]"),
    (r"\b\d{9,}\b", "[NUMBER]"),
    (r"@\w+", "[HANDLE]"),
    (r"(?i)\b(my name is|i am|i'm|mera naam|mera nam|meri naam)\s+[A-Z][\w]+(\s+[A-Z][\w]+)?", r"\1 [NAME]"),
]


def deidentify(text):
    for pat, repl in PATTERNS:
        text = re.sub(pat, repl, text)
    return re.sub(r"\s+", " ", text).strip()
# Regex cannot catch every name. Do the 100-question manual spot check from Week 1.


# ---------- step 3 ----------
def parse_question(html):
    soup = BeautifulSoup(html, "lxml")
    pick = lambda sel: (soup.select_one(sel).get_text(" ", strip=True)
                        if soup.select_one(sel) else "")
    date_el = soup.select_one(SELECTORS["date"])
    date = (date_el.get("datetime") or date_el.get_text(strip=True)) if date_el else ""
    return pick(SELECTORS["title"]), pick(SELECTORS["text"]), date


def cmd_fetch(args):
    if not args.approved:
        raise SystemExit("Add --approved only AFTER your supervisor approves the sample size in writing.")
    rp = robots()
    out_path = DATA / "questions.jsonl"
    with open(DATA / "sample_urls.csv") as f:
        rows = list(csv.DictReader(f))
    for i, row in enumerate(rows, 1):
        url, spec = row["url"], row["speciality"]
        key = hashlib.sha1(url.encode()).hexdigest()[:16]
        cache_file = CACHE / f"{key}.json"
        if cache_file.exists():
            continue                                   # never fetch twice
        if "?" in url or not rp.can_fetch(USER_AGENT, url):
            print("skip:", url); continue
        title, text, date = parse_question(polite_get(url).text)
        if not title and not text:
            print("empty parse (check SELECTORS):", url); continue
        rec = {"id": key, "speciality": spec, "date": date,
               "title": deidentify(title), "text": deidentify(text)}
        # only the de-identified record is cached; raw HTML (replies, user names) is never stored
        cache_file.write_text(json.dumps(rec, ensure_ascii=False))
        with open(out_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if i % 50 == 0:
            print(f"{i}/{len(rows)} done")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("inspect").set_defaults(fn=cmd_inspect)
    sub.add_parser("sample").set_defaults(fn=cmd_sample)
    p = sub.add_parser("fetch"); p.add_argument("--approved", action="store_true"); p.set_defaults(fn=cmd_fetch)
    a = ap.parse_args(); a.fn(a)
