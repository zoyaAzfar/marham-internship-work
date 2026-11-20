"""
this prepares the re-fetch of questions damaged by the old "I am / I'm" name filter.

"""
import argparse, json, re, shutil
from pathlib import Path

DATA, CACHE = Path("data"), Path("cache")

BAD = re.compile(r"(?i)\b(i am|i'm)\s+\[NAME\]")

ap = argparse.ArgumentParser()
ap.add_argument("--apply", action="store_true")
args = ap.parse_args()

bad_ids, bad_files = set(), []
for f in CACHE.glob("*.json"):
    rec = json.loads(f.read_text(encoding="utf-8"))
    if BAD.search((rec.get("title") or "") + " " + (rec.get("text") or "")):
        bad_ids.add(rec["id"]); bad_files.append(f)

total = len(list(CACHE.glob("*.json")))
print(f"{len(bad_ids)} of {total} cached questions were damaged by the old name rule")
print(f"Estimated re-fetch time at 3 s/request: {len(bad_ids) * 3 / 60:.0f} minutes")

if not args.apply:
    print("Dry run only. Add --apply to remove them so `fetch` downloads them again.")
else:
    q = DATA / "questions.jsonl"
    shutil.copy(q, DATA / "questions.jsonl.bak")
    kept = [l for l in q.read_text(encoding="utf-8").splitlines()
            if l.strip() and json.loads(l)["id"] not in bad_ids]
    q.write_text("\n".join(kept) + "\n", encoding="utf-8")
    for f in bad_files:
        f.unlink()
    print(f"Removed {len(bad_ids)} records (backup: data/questions.jsonl.bak). Now run: "
          f"python marham.py fetch --approved")
