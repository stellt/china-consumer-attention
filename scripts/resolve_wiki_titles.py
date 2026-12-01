"""Look up en/zh Wikipedia titles for every name in the universe via Wikidata.

    python scripts/resolve_wiki_titles.py          # writes config/wiki_candidates.yaml

Review the candidates (QID, titles), fix any wrong match, then copy them into
the `wiki:` block of config/attention_sources.yaml.
"""
import sys
import time
from pathlib import Path

import requests
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from attnfactor.data.wiki_titles import resolve  # noqa: E402

universe = yaml.safe_load((ROOT / "config" / "universe.yaml").read_text())
session = requests.Session()
out = {}
for n in universe["names"]:
    qid, titles = resolve(n["name"], session)
    out[n["ticker"]] = {"name": n["name"], "qid": qid, **titles}
    print(f'{n["ticker"]:10s} {n["name"]:24s} {qid} {titles}')
    time.sleep(0.5)
(ROOT / "config" / "wiki_candidates.yaml").write_text(yaml.safe_dump(out, allow_unicode=True, sort_keys=False))
