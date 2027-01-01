"""Deterministic daily news fetcher with real full article text and disk caching.

Sources (zero API key required, strict published_date == news_date filtering):
1. The Guardian section RSS feeds + full article HTML body extraction (clean URLs,
   zero paywall, strong cricket/football/film/music/business/tech/science coverage).
2. BBC News / Sport RSS feeds + article paragraph extraction.
3. Google News RSS fallback split across sub-queries (prevents single-topic dominance).
"""

from __future__ import annotations

import argparse
import html
import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote_plus

import feedparser
import requests
from bs4 import BeautifulSoup

from src.config import NEWS_CACHE_DIR, VALID_TOPICS, ensure_dirs

USER_AGENT = "python-requests/2.32.0"
REQUEST_TIMEOUT = 15
# Safety ceiling only (preserves complete accessible Guardian/BBC articles without arbitrary truncation).
MAX_BODY_CHARS = 25000

GUARDIAN_FEEDS: dict[str, list[str]] = {
    "sports": [
        "https://www.theguardian.com/sport/cricket/rss",
        "https://www.theguardian.com/football/rss",
        "https://www.theguardian.com/sport/rss",
    ],
    "entertainment": [
        "https://www.theguardian.com/film/rss",
        "https://www.theguardian.com/music/rss",
        "https://www.theguardian.com/tv-and-radio/rss",
        "https://www.theguardian.com/culture/rss",
    ],
    "current_affairs": [
        "https://www.theguardian.com/world/rss",
        "https://www.theguardian.com/politics/rss",
        "https://www.theguardian.com/business/rss",
        "https://www.theguardian.com/technology/rss",
    ],
    "other": [
        "https://www.theguardian.com/science/rss",
        "https://www.theguardian.com/environment/rss",
        "https://www.theguardian.com/lifeandstyle/rss",
    ],
}

BBC_FEEDS: dict[str, list[str]] = {
    "sports": [
        "https://feeds.bbci.co.uk/sport/cricket/rss.xml",
        "https://feeds.bbci.co.uk/sport/football/rss.xml",
        "https://feeds.bbci.co.uk/sport/rss.xml",
    ],
    "entertainment": [
        "https://feeds.bbci.co.uk/news/entertainment_and_arts/rss.xml",
    ],
    "current_affairs": [
        "https://feeds.bbci.co.uk/news/world/rss.xml",
        "https://feeds.bbci.co.uk/news/business/rss.xml",
        "https://feeds.bbci.co.uk/news/technology/rss.xml",
    ],
    "other": [
        "https://feeds.bbci.co.uk/news/science_and_environment/rss.xml",
    ],
}

# Diverse sub-queries so fallback doesn't drown in one niche story.
RSS_FALLBACK_QUERIES: dict[str, list[str]] = {
    "sports": ["cricket match", "football premier league", "tennis OR badminton"],
    "entertainment": ["movie release OR box office", "music album OR singer", "actor OR celebrity"],
    "current_affairs": ["AI technology OR startup", "economy OR central bank", "election OR parliament"],
    "other": ["space mission OR astronomy", "wildlife OR climate discovery", "archaeology OR science"],
}

SKIP_TITLE_SUBSTRINGS = (
    "cryptic crossword",
    "quick crossword",
    "sudoku",
    "wordwheel",
    "guardian quiz",
    "sports quiz",
    "corrections and clarifications",
    "letters:",
    "live:",
    "as it happened",
    "– live",
    "podcast:",
)


def _strip_html(raw: str) -> str:
    if not raw:
        return ""
    text = BeautifulSoup(raw, "lxml").get_text(separator=" ", strip=True)
    return re.sub(r"\s+", " ", html.unescape(text)).strip()


def _should_skip_title(title: str) -> bool:
    low = title.lower()
    return any(s in low for s in SKIP_TITLE_SUBSTRINGS)


def _dedupe_articles(articles: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen_urls: set[str] = set()
    seen_titles: set[str] = set()
    out: list[dict[str, Any]] = []
    for art in articles:
        url = art["url"].split("?at_medium=")[0].strip()
        title_key = re.sub(r"\W+", "", art["title"].lower())
        if not url or url in seen_urls or title_key in seen_titles:
            continue
        seen_urls.add(url)
        seen_titles.add(title_key)
        art["url"] = url
        out.append(art)
    return out


def _fetch_rss_entries(
    feed_url: str,
    news_date: str,
    topic: str,
    provider: str,
) -> list[dict[str, Any]]:
    resp = requests.get(feed_url, timeout=REQUEST_TIMEOUT, headers={"User-Agent": USER_AGENT})
    resp.raise_for_status()
    parsed = feedparser.parse(resp.content)

    out: list[dict[str, Any]] = []
    for entry in parsed.entries:
        pub_raw = entry.get("published") or entry.get("updated") or ""
        if not pub_raw:
            continue
        try:
            pub_dt = parsedate_to_datetime(pub_raw).astimezone(timezone.utc)
        except Exception:
            continue
        if pub_dt.strftime("%Y-%m-%d") != news_date:
            continue
        title = _strip_html(entry.get("title", ""))
        link = str(entry.get("link", "")).strip()
        summary = _strip_html(entry.get("summary", ""))
        if not title or not link.startswith("http") or _should_skip_title(title):
            continue
        out.append(
            {
                "id": "",
                "title": title,
                "url": link,
                "published_date": news_date,
                "topic": topic,
                "section": feed_url.split("/")[-2] if "/" in feed_url else topic,
                "summary": summary,
                "body": summary,
                "has_full_text": False,
                "provider": provider,
            }
        )
    return out


def _extract_full_body(art: dict[str, Any]) -> dict[str, Any]:
    """Fetch clean article body text from Guardian/BBC HTML pages."""
    provider = art.get("provider", "")
    if provider not in ("guardian_rss", "bbc_rss"):
        return art
    try:
        resp = requests.get(
            art["url"],
            timeout=REQUEST_TIMEOUT,
            headers={"User-Agent": USER_AGENT},
        )
        if resp.status_code != 200:
            return art
        soup = BeautifulSoup(resp.content, "lxml")

        paragraphs: list[str] = []
        if provider == "guardian_rss":
            container = soup.select_one('[data-gu-name="body"]') or soup.find("article")
            if container:
                paragraphs = [
                    p.get_text(" ", strip=True)
                    for p in container.find_all("p")
                ]
        elif provider == "bbc_rss":
            container = soup.find("article") or soup.find("main")
            if container:
                paragraphs = [
                    p.get_text(" ", strip=True)
                    for p in container.select('[data-component="text-block"] p') or container.find_all("p")
                ]

        clean_paras = [re.sub(r"\s+", " ", p).strip() for p in paragraphs if len(p.strip()) >= 40]
        body = " ".join(clean_paras).strip()
        if len(body) > MAX_BODY_CHARS:
            body = body[:MAX_BODY_CHARS].rsplit(" ", 1)[0] + "..."
        if len(body) >= 250:
            art["body"] = body
            art["has_full_text"] = True
    except Exception:
        pass
    return art


def _fetch_google_news_fallback(
    news_date: str,
    topic: str,
    needed: int,
) -> list[dict[str, Any]]:
    dt = datetime.strptime(news_date, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    prev_day = (dt - timedelta(days=1)).strftime("%Y-%m-%d")
    next_day = (dt + timedelta(days=1)).strftime("%Y-%m-%d")
    out: list[dict[str, Any]] = []
    per_q = max(2, (needed // len(RSS_FALLBACK_QUERIES[topic])) + 2)

    for qcore in RSS_FALLBACK_QUERIES[topic]:
        query = f"({qcore}) after:{prev_day} before:{next_day}"
        url = f"https://news.google.com/rss/search?q={quote_plus(query)}&hl=en-IN&gl=IN&ceid=IN:en"
        try:
            resp = requests.get(url, timeout=REQUEST_TIMEOUT, headers={"User-Agent": USER_AGENT})
            resp.raise_for_status()
            parsed = feedparser.parse(resp.content)
        except Exception:
            continue
        added = 0
        for entry in parsed.entries:
            if added >= per_q:
                break
            pub_raw = entry.get("published", "")
            if not pub_raw:
                continue
            try:
                pub_dt = parsedate_to_datetime(pub_raw).astimezone(timezone.utc)
            except Exception:
                continue
            if pub_dt.strftime("%Y-%m-%d") != news_date:
                continue
            raw_title = _strip_html(entry.get("title", ""))
            title = re.sub(r"\s+-\s+[^-]+$", "", raw_title).strip() or raw_title
            link = str(entry.get("link", "")).strip()
            summary = _strip_html(entry.get("summary", ""))
            if not title or not link.startswith("http") or _should_skip_title(title):
                continue
            out.append(
                {
                    "id": "",
                    "title": title,
                    "url": link,
                    "published_date": news_date,
                    "topic": topic,
                    "section": topic,
                    "summary": summary,
                    "body": summary,
                    "has_full_text": False,
                    "provider": "google_news_rss",
                }
            )
            added += 1
    return out


def fetch_news_for_date(
    news_date: str,
    per_topic: int = 8,
    use_cache: bool = True,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Fetch and cache balanced full-text daily news published strictly on news_date."""
    datetime.strptime(news_date, "%Y-%m-%d")
    ensure_dirs()
    cache_path: Path = NEWS_CACHE_DIR / f"{news_date}.json"

    if use_cache and not force_refresh and cache_path.exists():
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        if data.get("news_date") == news_date and data.get("articles"):
            return data

    all_articles: list[dict[str, Any]] = []
    errors: list[str] = []

    for topic in VALID_TOPICS:
        topic_articles: list[dict[str, Any]] = []
        # 1. Guardian RSS feeds
        for feed_url in GUARDIAN_FEEDS[topic]:
            try:
                topic_articles.extend(_fetch_rss_entries(feed_url, news_date, topic, "guardian_rss"))
            except Exception as exc:
                errors.append(f"guardian_rss/{topic}/{feed_url}: {exc}")

        # 2. BBC RSS feeds (especially helpful for recent dates)
        for feed_url in BBC_FEEDS[topic]:
            try:
                topic_articles.extend(_fetch_rss_entries(feed_url, news_date, topic, "bbc_rss"))
            except Exception as exc:
                errors.append(f"bbc_rss/{topic}/{feed_url}: {exc}")

        topic_articles = _dedupe_articles(topic_articles)

        # Diversify across sections before picking top candidates for full-text fetch.
        picked: list[dict[str, Any]] = []
        by_section: dict[str, list[dict[str, Any]]] = {}
        for a in topic_articles:
            by_section.setdefault(a.get("section", topic), []).append(a)
        while len(picked) < min(len(topic_articles), per_topic + 2):
            progressed = False
            for sec in sorted(by_section.keys()):
                if by_section[sec]:
                    picked.append(by_section[sec].pop(0))
                    progressed = True
                    if len(picked) >= per_topic + 2:
                        break
            if not progressed:
                break

        # Fetch full article bodies concurrently for Guardian/BBC articles.
        if picked:
            with ThreadPoolExecutor(max_workers=6) as ex:
                futures = [ex.submit(_extract_full_body, a) for a in picked]
                enriched = [f.result() for f in as_completed(futures)]
            picked = enriched

        # 3. Fallback to diversified Google News RSS if still short.
        if len(picked) < per_topic:
            fb = _fetch_google_news_fallback(news_date, topic, per_topic - len(picked))
            picked.extend(fb)
            picked = _dedupe_articles(picked)

        # Prefer full-text articles with richest body content.
        picked.sort(key=lambda a: (not a.get("has_full_text", False), -len(a.get("body", ""))))
        all_articles.extend(picked[:per_topic])

    all_articles = _dedupe_articles(all_articles)
    for idx, art in enumerate(all_articles, start=1):
        art["id"] = f"A{idx:02d}"

    counts = {t: sum(1 for a in all_articles if a["topic"] == t) for t in VALID_TOPICS}
    full_text_counts = {
        t: sum(1 for a in all_articles if a["topic"] == t and a.get("has_full_text"))
        for t in VALID_TOPICS
    }
    bundle = {
        "news_date": news_date,
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "counts_by_topic": counts,
        "full_text_by_topic": full_text_counts,
        "total_articles": len(all_articles),
        "errors": errors,
        "articles": all_articles,
    }

    if len(all_articles) == 0:
        raise RuntimeError(f"No news articles retrieved for {news_date}. Errors: {errors}")

    tmp_path = cache_path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(bundle, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_path.replace(cache_path)
    return bundle


def format_news_for_creator(bundle: dict[str, Any], max_body_chars: int = 2500) -> str:
    """Render full news bundle for the creator agent."""
    lines = [f"NEWS DATE: {bundle['news_date']}", ""]
    for art in bundle["articles"]:
        body = (art.get("body") or art.get("summary") or "").strip()
        if max_body_chars and len(body) > max_body_chars:
            body = body[:max_body_chars].rsplit(" ", 1)[0] + "..."
        availability = "full_article" if art.get("has_full_text") else "summary_only"
        lines.extend(
            [
                f"[{art['id']}] topic={art['topic']} | published_date={art['published_date']} | section={art.get('section', '')} | text={availability}",
                f"Title: {art['title']}",
                f"URL: {art['url']}",
                f"Body: {body}",
                "",
            ]
        )
    return "\n".join(lines)


def format_news_for_persona(
    bundle: dict[str, Any],
    full_article_topics: tuple[str, ...],
    max_body_chars: int | None = None,
) -> str:
    """Render news bundle respecting strict persona visibility rules.

    - Specialty topics with extracted full text: complete accessible article body + headline.
    - Specialty topics where full article text could not be fetched: placed in a separate
      'summary only' section (never mislabeled as full articles).
    - All other topics (including 'other'): strictly headline ONLY.
    No URLs or article IDs are exposed so clues can't be trivially matched by ID.
    """
    full_lines = ["=== FULL ARTICLES (your areas of interest) ==="]
    unavailable_lines = [
        "=== SUMMARY ONLY (your areas of interest; full article text unavailable) ==="
    ]
    headline_lines = ["=== HEADLINES ONLY (other sections you skimmed) ==="]

    has_unavailable = False
    for art in bundle["articles"]:
        if art["topic"] in full_article_topics:
            body = (art.get("body") or art.get("summary") or "").strip()
            if max_body_chars is not None and len(body) > max_body_chars:
                body = body[:max_body_chars].rsplit(" ", 1)[0] + "..."
            if art.get("has_full_text"):
                full_lines.extend(
                    [
                        f"- [{art['topic']}] {art['title']}",
                        f"  {body}",
                        "",
                    ]
                )
            else:
                has_unavailable = True
                unavailable_lines.extend(
                    [
                        f"- [{art['topic']}] {art['title']}",
                        f"  Summary: {art.get('summary') or body}",
                        "",
                    ]
                )
        else:
            headline_lines.append(f"- [{art['topic']}] {art['title']}")

    sections = full_lines
    if has_unavailable:
        sections = sections + [""] + unavailable_lines
    return "\n".join(sections + [""] + headline_lines)


def _fetch_rss_all_entries(
    feed_url: str,
    topic: str,
    provider: str,
) -> list[dict[str, Any]]:
    resp = requests.get(feed_url, timeout=10, headers={"User-Agent": USER_AGENT})
    resp.raise_for_status()
    parsed = feedparser.parse(resp.content)

    out: list[dict[str, Any]] = []
    for entry in parsed.entries:
        pub_raw = entry.get("published") or entry.get("updated") or ""
        if not pub_raw:
            continue
        try:
            pub_dt = parsedate_to_datetime(pub_raw).astimezone(timezone.utc)
        except Exception:
            continue
        pub_date = pub_dt.strftime("%Y-%m-%d")
        title = _strip_html(entry.get("title", ""))
        link = str(entry.get("link", "")).strip()
        summary = _strip_html(entry.get("summary", ""))
        if not title or not link.startswith("http") or _should_skip_title(title):
            continue
        out.append(
            {
                "id": "",
                "title": title,
                "url": link,
                "published_date": pub_date,
                "topic": topic,
                "section": feed_url.split("/")[-2] if "/" in feed_url else topic,
                "summary": summary,
                "body": summary,
                "has_full_text": False,
                "provider": provider,
            }
        )
    return out


def prefetch_dates(
    dates: list[str],
    per_topic: int = 8,
    force_refresh: bool = False,
) -> list[dict[str, Any]]:
    """Fetch each Guardian/BBC RSS feed ONCE concurrently and populate caches for all dates."""
    ensure_dirs()
    target_dates = [d for d in dates]
    to_build = []
    for d in target_dates:
        datetime.strptime(d, "%Y-%m-%d")
        cpath = NEWS_CACHE_DIR / f"{d}.json"
        if force_refresh or not cpath.exists():
            to_build.append(d)

    if not to_build:
        return [fetch_news_for_date(d, per_topic=per_topic) for d in target_dates]

    # 1. Fetch all RSS feeds once in parallel.
    feed_jobs: list[tuple[str, str, str]] = []
    for topic in VALID_TOPICS:
        for u in GUARDIAN_FEEDS[topic]:
            feed_jobs.append((u, topic, "guardian_rss"))
        for u in BBC_FEEDS[topic]:
            feed_jobs.append((u, topic, "bbc_rss"))

    buckets: dict[tuple[str, str], list[dict[str, Any]]] = {}
    errors: list[str] = []
    target_set = set(to_build)

    with ThreadPoolExecutor(max_workers=10) as ex:
        fut_map = {ex.submit(_fetch_rss_all_entries, u, t, p): (u, t, p) for u, t, p in feed_jobs}
        for fut in as_completed(fut_map):
            u, t, p = fut_map[fut]
            try:
                for art in fut.result():
                    d = art["published_date"]
                    if d in target_set:
                        buckets.setdefault((d, t), []).append(art)
            except Exception as exc:
                errors.append(f"{p}/{t}/{u}: {exc}")

    # 2. Pick up to per_topic+2 diverse articles per (date, topic), then fetch HTML bodies once.
    selected_by_dt: dict[tuple[str, str], list[dict[str, Any]]] = {}
    body_jobs: list[dict[str, Any]] = []
    for d in to_build:
        for topic in VALID_TOPICS:
            arts = _dedupe_articles(buckets.get((d, topic), []))
            picked: list[dict[str, Any]] = []
            by_sec: dict[str, list[dict[str, Any]]] = {}
            for a in arts:
                by_sec.setdefault(a.get("section", topic), []).append(a)
            while len(picked) < min(len(arts), per_topic + 2):
                progressed = False
                for sec in sorted(by_sec.keys()):
                    if by_sec[sec]:
                        picked.append(by_sec[sec].pop(0))
                        progressed = True
                        if len(picked) >= per_topic + 2:
                            break
                if not progressed:
                    break
            selected_by_dt[(d, topic)] = picked
            body_jobs.extend(picked)

    if body_jobs:
        with ThreadPoolExecutor(max_workers=12) as ex:
            list(ex.map(_extract_full_body, body_jobs))

    # 3. Fallback to Google News RSS only where a (date, topic) is still short.
    out_bundles: list[dict[str, Any]] = []
    for d in to_build:
        all_articles: list[dict[str, Any]] = []
        for topic in VALID_TOPICS:
            picked = selected_by_dt[(d, topic)]
            if len(picked) < per_topic:
                fb = _fetch_google_news_fallback(d, topic, per_topic - len(picked))
                picked.extend(fb)
                picked = _dedupe_articles(picked)
            picked.sort(key=lambda a: (not a.get("has_full_text", False), -len(a.get("body", ""))))
            all_articles.extend(picked[:per_topic])

        all_articles = _dedupe_articles(all_articles)
        for idx, art in enumerate(all_articles, start=1):
            art["id"] = f"A{idx:02d}"
        counts = {t: sum(1 for a in all_articles if a["topic"] == t) for t in VALID_TOPICS}
        full_counts = {
            t: sum(1 for a in all_articles if a["topic"] == t and a.get("has_full_text"))
            for t in VALID_TOPICS
        }
        bundle = {
            "news_date": d,
            "fetched_at": datetime.now(timezone.utc).isoformat(),
            "counts_by_topic": counts,
            "full_text_by_topic": full_counts,
            "total_articles": len(all_articles),
            "errors": errors,
            "articles": all_articles,
        }
        cpath = NEWS_CACHE_DIR / f"{d}.json"
        tmp = cpath.with_suffix(".tmp")
        tmp.write_text(json.dumps(bundle, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(cpath)
        out_bundles.append(bundle)

    return [fetch_news_for_date(d, per_topic=per_topic) for d in target_dates]


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch daily news bundle.")
    parser.add_argument("--date", help="Single date in YYYY-MM-DD format")
    parser.add_argument("--dates", nargs="+", help="Prefetch multiple YYYY-MM-DD dates efficiently")
    parser.add_argument("--per-topic", type=int, default=8)
    parser.add_argument("--force-refresh", action="store_true")
    args = parser.parse_args()

    if args.dates:
        bundles = prefetch_dates(args.dates, per_topic=args.per_topic, force_refresh=args.force_refresh)
        for bundle in bundles:
            print(
                f"{bundle['news_date']} counts={bundle['counts_by_topic']} "
                f"full={bundle.get('full_text_by_topic')} errs={len(bundle['errors'])}"
            )
        return

    if not args.date:
        parser.error("Provide --date or --dates")

    bundle = fetch_news_for_date(
        args.date, per_topic=args.per_topic, force_refresh=args.force_refresh
    )
    print(
        json.dumps(
            {
                "news_date": bundle["news_date"],
                "counts_by_topic": bundle["counts_by_topic"],
                "full_text_by_topic": bundle.get("full_text_by_topic"),
                "total_articles": bundle["total_articles"],
                "errors": bundle["errors"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
