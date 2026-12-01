"""Fetch GDELT news counts for every name into data/raw/gdelt/ (resumable).

Used by the "Fetch GDELT news counts" GitHub Actions workflow, so the pull
runs from GitHub's network when a local IP is throttled. Names already cached
are skipped; a name that is still rate-limited is left for the next run.
"""
import logging
import sys
import time
from pathlib import Path

import pandas as pd
import requests
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from attnfactor.data import gdelt  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
cfg = yaml.safe_load((ROOT / "config" / "universe.yaml").read_text())
queries = yaml.safe_load((ROOT / "config" / "attention_sources.yaml").read_text())["gdelt"]
out = ROOT / "data" / "raw" / "gdelt"
out.mkdir(parents=True, exist_ok=True)
end = pd.Timestamp.today().strftime("%Y-%m-%d")
session = requests.Session()
done, failed = 0, []
budget_s = float(sys.argv[1]) * 60 if len(sys.argv) > 1 else float("inf")  # stop cleanly before CI timeout
t0 = time.time()
for ticker, q in queries.items():
    if time.time() - t0 > budget_s:
        logging.warning("time budget used; stopping (re-run to resume)")
        break
    path = out / f"gdelt_{ticker}.csv"
    if path.exists():
        done += 1
        continue
    try:
        df = gdelt.fetch_query(q, cfg["sample"]["start"], end, session)
    except (RuntimeError, requests.RequestException) as e:
        # Throttled or connection dropped: stop at once rather than keep knocking.
        logging.warning("%s: %s; stopping this run", ticker, e)
        failed.append(ticker)
        break
    if not df.empty:
        df.to_csv(path, index=False)
        done += 1
        logging.info("cached %s (%d rows)", ticker, len(df))
    else:
        logging.warning("%s: no coverage for %r", ticker, q)
print(f"cached {done}/{len(queries)} names; stopped at: {failed}")
