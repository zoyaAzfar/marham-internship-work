"""
Language tagging for the Marham questions (English / Roman Urdu / Urdu script).

  python tag_language.py tag                 # tag everything -> data/questions_tagged.jsonl
  python tag_language.py checkset --n 100    # random hand-check file -> data/lang_checkset.csv
  python tag_language.py checkset --n 30 --urdu   # extra check file of questions containing Urdu script
  python tag_language.py evaluate            # compare rules with your hand labels
  python tag_language.py evaluate --second data/lang_checkset_2.csv   # 2nd person agreement
  python tag_language.py evaluate --file data/lang_checkset_urdu.csv  # check the Urdu-script file

Input: data/questions.jsonl (from marham.py).  No extra pip installs needed.
Keep data/ out of your public GitHub repo.
"""
import argparse, csv, json, random, re
from collections import Counter, defaultdict
from pathlib import Path

DATA = Path("data")
IN_FILE, OUT_FILE = DATA / "questions.jsonl", DATA / "questions_tagged.jsonl"
CHECK_FILE = DATA / "lang_checkset.csv"
LABELS = ["english", "roman_urdu", "urdu_script"]

# ---------------- thresholds (tune after the hand-check) ----------------
URDU_SCRIPT_MIN = 0.50   # >= 50% of letters in Urdu/Arabic script -> urdu_script
RU_MIN_SHARE = 0.25      # Latin text: Roman-Urdu words / (Roman-Urdu + English marker words) above this -> roman_urdu
MIN_MARKERS = 3          # fewer marker words than this = low confidence
# -------------------------------------------------------------------------

# Roman Urdu function words and common health words (unambiguous ones only).
# Ambiguous words such as "me", "to", "so", "is", "or", "main", "do", "per" are left out on purpose.
RU = set("""
hai hain hy hn han haan hun hoon hu tha thi thay thae ho hoga hogi hoge hogaya hogayi hua hui hue hota hoti hote
raha rahi rahe rha rhi rhe rahay rehta rehti
mujhe mujhay mujhy mjhe mera meri mere mairy meray hamara hamari hamare humara humari
aap ap apka apki apke aapka aapki aapke aap ka ki ke ko se mein mai maine mene hum ham tum tumhara
nahi nahin nhi nai nahe kya kia kiya kyun kyu kion kyon kaise kese kaisay kab kahan kidhar kitna kitne kitni
koi kuch kch kuchh bohat bohot bahut bht bhut bahot bhi bhe aur aor lekin magar phir fir
wala wali wale walay walon yeh ye yah woh wo isko usko iska uska inka unka isse usse isme usme
tou toh agar warna kyunke kyunki kiunke kyunk
abhi ajkal jab jub tak sath saath pehle pehly pahle baad bad
kar karna karni karne karen karein krein kren krna krni karta karti karte kr krta krti kia karwana
chahiye chahye chahti chahta chahtay chahtey sakta sakti sakte skta skti skte sakta
batayen bataen batain batain bataiye bataye bta btaye btayen btao batao dijiye dijye dein den dena
lag lagta lagti laga lagi lagay lagtay lage
kaun kon konsa konsi konsy kaunsi
theek thik tik acha accha achi achay achey
zyada zada jyada zyadah kam kaafi kafi bilkul zaroor zarur zaruri shayad sirf
mushkil masla masle maslay masaail takleef takleef tabiyat tabiat bimari bemari
dard dardh bukhar bukhaar pait pet pehlu jism khoon peshab pesab kamzori kamzoori
dawai dawa dawaiyan dawayi ilaj ilaaj khansi zukam gala jild chehra chehre daant dant
aankh ankh aankhon kaan naak dil sar sir_ bal balon baal
mahwari haiz maheena mahine mahina mahinay saal sal hafta hafte hafty din dinon raat
shadi shaadi bacha bachi bachay bachon bacchay bacche beti beta betay shohar shauhar biwi
khana khane khanay pani doodh chai
salam assalam assalamualaikum aoa slam shukriya shukria jazakallah mehrbani meherbani
jaldi sahi ghalat ziada bohat
mujhse tumse unse usse usey isey inhe unhe unhein
rakhna rakhein diya diye dia di liya liye lia
""".split())
RU.discard("sir_")

# Unambiguous English function/common words.
EN = set("""
the a an and of on at for with my i have has had been am are was were not can could should would will does did
what which when how why since after before this that these those it its she they we you your from but if also
any some there about because very much too yes please thanks thank hello dear
pain years year old age month months days weeks week taking take taken medicine medicines medication
treatment suggest advice problem problems doctor symptoms suffering feel feeling
""".split())

URDU_RANGES = [(0x0600, 0x06FF), (0x0750, 0x077F), (0x08A0, 0x08FF), (0xFB50, 0xFDFF), (0xFE70, 0xFEFF)]
PLACEHOLDER = re.compile(r"\[[A-Z]+\]")   # [PHONE], [NAME] ... left by de-identification


def is_urdu_char(ch):
    o = ord(ch)
    return any(a <= o <= b for a, b in URDU_RANGES)


def tag_text(text):
    text = PLACEHOLDER.sub(" ", text)
    urdu = sum(is_urdu_char(c) for c in text)
    latin = sum(("a" <= c.lower() <= "z") for c in text)
    total = urdu + latin
    info = {"urdu_share": round(urdu / total, 3) if total else 0.0,
            "ru_share": 0.0, "ru_markers": 0, "en_markers": 0}
    if total == 0:
        return "english", {**info, "low_conf": True}          # numbers / emoji only
    if urdu / total >= URDU_SCRIPT_MIN:
        return "urdu_script", {**info, "low_conf": False}
    tokens = re.findall(r"[a-z]+", text.lower())
    ru = sum(t in RU for t in tokens)
    en = sum(t in EN for t in tokens)
    info.update(ru_markers=ru, en_markers=en)
    if ru + en == 0:
        return "english", {**info, "low_conf": True}
    ru_share = ru / (ru + en)
    info["ru_share"] = round(ru_share, 3)       # kept so "how mixed" can be analysed as a number
    label = "roman_urdu" if ru_share > RU_MIN_SHARE else "english"
    return label, {**info, "low_conf": (ru + en) < MIN_MARKERS}


def read_rows(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def cmd_tag(_):
    rows = read_rows(IN_FILE)
    with open(OUT_FILE, "w", encoding="utf-8") as f:
        for r in rows:
            label, info = tag_text((r["title"] or "") + " . " + (r["text"] or ""))
            f.write(json.dumps({**r, "lang": label, **info}, ensure_ascii=False) + "\n")
            r["lang"] = label
    overall = Counter(r["lang"] for r in rows)
    print(f"Tagged {len(rows)} questions -> {OUT_FILE}\n")
    for k in LABELS:
        print(f"  {k:12s} {overall[k]:5d}  ({100 * overall[k] / len(rows):.1f}%)")
    by = defaultdict(Counter)
    for r in rows:
        by[r["speciality"]][r["lang"]] += 1
    print("\nBy speciality (% of that speciality):")
    print(f"  {'':26s}" + "".join(f"{k[:10]:>12s}" for k in LABELS))
    for s, c in sorted(by.items()):
        n = sum(c.values())
        print(f"  {s:26s}" + "".join(f"{100 * c[k] / n:11.0f}%" for k in LABELS))


def cmd_checkset(args):
    rows = read_rows(IN_FILE)
    out_file = CHECK_FILE
    if args.urdu:                                  # only questions containing Urdu script
        rows = [r for r in rows if tag_text((r["title"] or "") + " . " + (r["text"] or ""))[1]["urdu_share"] > 0]
        out_file = DATA / "lang_checkset_urdu.csv"
        print(f"{len(rows)} questions contain Urdu script in the whole dataset")
    rng = random.Random(7)
    pick = rng.sample(rows, min(args.n, len(rows)))
    with open(out_file, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "title", "text", "hand_label"])
        for r in pick:                       # rule label is NOT shown, to avoid biasing you
            w.writerow([r["id"], r["title"], r["text"], ""])
    print(f"Wrote {len(pick)} questions to {out_file}")
    print("Fill the hand_label column with one of:", ", ".join(LABELS))


def kappa(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum((ca[k] / n) * (cb[k] / n) for k in set(a) | set(b))
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def read_csv(path):
    """Read a CSV even if Excel/Numbers re-saved it (BOM or non-UTF-8 bytes)."""
    with open(path, encoding="utf-8-sig", errors="replace", newline="") as f:
        return list(csv.DictReader(f))


def cmd_evaluate(args):
    questions = {r["id"]: r for r in read_rows(IN_FILE)}      # use the ORIGINAL text, not the CSV's
    rows = [r for r in read_csv(args.file or CHECK_FILE) if (r.get("hand_label") or "").strip()]
    missing = [r["id"] for r in rows if r["id"] not in questions]
    if missing:
        print(f"WARNING: {len(missing)} ids not found (Excel may have changed them): {missing[:3]}")
    rows = [r for r in rows if r["id"] in questions]
    bad = [r["hand_label"] for r in rows if r["hand_label"].strip() not in LABELS]
    if bad:
        raise SystemExit(f"Unknown labels: {set(bad)}. Use only {LABELS}")
    gold = [r["hand_label"].strip() for r in rows]
    pred = [tag_text(questions[r["id"]]["title"] + " . " + questions[r["id"]]["text"])[0] for r in rows]
    print(f"{len(rows)} hand-labelled questions")
    print(f"Accuracy: {sum(g == p for g, p in zip(gold, pred)) / len(rows):.3f}   "
          f"Cohen's kappa (rules vs you): {kappa(gold, pred):.3f}\n")
    print(f"{'':14s}" + "".join(f"{k[:10]:>12s}" for k in LABELS) + "   <- rules say")
    for g in LABELS:
        print(f"{g:14s}" + "".join(f"{sum(a == g and b == p for a, b in zip(gold, pred)):12d}" for p in LABELS))
    print("(rows = your label)\n")
    for k in LABELS:
        tp = sum(g == k and p == k for g, p in zip(gold, pred))
        prec = tp / max(1, sum(p == k for p in pred)); rec = tp / max(1, sum(g == k for g in gold))
        print(f"{k:12s} precision {prec:.2f}  recall {rec:.2f}  (n={sum(g == k for g in gold)})")
    wrong = [(r["id"], g, p) for r, g, p in zip(rows, gold, pred) if g != p]
    print(f"\nDisagreements ({len(wrong)}): id | you | rules")
    for w in wrong[:30]:
        print("  ", *w)
    if args.second:
        s2 = {r["id"]: r["hand_label"].strip() for r in read_csv(args.second)
              if (r.get("hand_label") or "").strip()}
        pairs = [(g, s2[r["id"]]) for r, g in zip(rows, gold) if r["id"] in s2]
        a, b = [p[0] for p in pairs], [p[1] for p in pairs]
        print(f"\nSecond labeller: {len(pairs)} questions, agreement "
              f"{sum(x == y for x, y in zip(a, b)) / len(pairs):.3f}, Cohen's kappa {kappa(a, b):.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("tag").set_defaults(fn=cmd_tag)
    p = sub.add_parser("checkset"); p.add_argument("--n", type=int, default=100); p.add_argument("--urdu", action="store_true"); p.set_defaults(fn=cmd_checkset)
    p = sub.add_parser("evaluate"); p.add_argument("--second"); p.add_argument("--file"); p.set_defaults(fn=cmd_evaluate)
    a = ap.parse_args(); a.fn(a)