"""Find each company's English and Chinese Wikipedia articles via Wikidata.

Article titles are easy to get wrong by hand (redirects, disambiguation
pages, traditional vs simplified Chinese). This module searches Wikidata for
the company name, keeps candidates whose description looks like a company,
and reads the enwiki / zhwiki sitelinks. ``scripts/resolve_wiki_titles.py``
writes the result to ``config/attention_sources.yaml`` for a human to review;
nothing is used until it has been checked.
"""
from __future__ import annotations

import requests

WIKIDATA = "https://www.wikidata.org/w/api.php"
USER_AGENT = "attnfactor/0.1 (academic research)"
COMPANY_WORDS = ("company", "brand", "chain", "manufacturer", "retailer", "enterprise",
                 "corporation", "group", "business", "公司", "企业", "品牌")


def looks_like_company(description: str | None) -> bool:
    d = (description or "").lower()
    return any(w in d for w in COMPANY_WORDS)


def pick_candidate(search_results: list[dict]) -> str | None:
    """First search hit whose description reads like a company; else None."""
    for hit in search_results:
        if looks_like_company(hit.get("description")):
            return hit["id"]
    return None


def sitelinks_to_titles(entity: dict) -> dict[str, list[str]]:
    links = entity.get("sitelinks", {})
    out = {}
    for lang in ("en", "zh"):
        title = links.get(f"{lang}wiki", {}).get("title")
        if title:
            out[lang] = [title.replace(" ", "_")]
    return out


def resolve(name: str, session: requests.Session | None = None) -> tuple[str | None, dict[str, list[str]]]:
    s = session or requests.Session()
    h = {"User-Agent": USER_AGENT}
    r = s.get(WIKIDATA, params={"action": "wbsearchentities", "search": name, "language": "en",
                                "type": "item", "limit": 7, "format": "json"}, headers=h, timeout=30)
    r.raise_for_status()
    qid = pick_candidate(r.json().get("search", []))
    if qid is None:
        return None, {}
    r = s.get(WIKIDATA, params={"action": "wbgetentities", "ids": qid, "props": "sitelinks",
                                "sitefilter": "enwiki|zhwiki", "format": "json"}, headers=h, timeout=30)
    r.raise_for_status()
    return qid, sitelinks_to_titles(r.json()["entities"][qid])
