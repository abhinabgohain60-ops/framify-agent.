import os
import re
import json
import time
import logging
import threading
import urllib.request
import urllib.error
import urllib.parse
from datetime import datetime, timezone
from xml.etree import ElementTree as ET

logger = logging.getLogger("gig_scout")

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_LAST_ERROR = ""
GROQ_MODELS = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "qwen/qwen3.8-27b",
    "allam-2-7b",
]

REDDIT_UA = "web:scalefinity-gig-scout:v1.0 (by /u/scalefinity_scout)"
REDDIT_ACCEPT = "application/rss+xml, application/xml;q=0.9, text/xml;q=0.8"

SUBREDDITS = [
    "YouTubeEditorsForHire",
    "VideoEditingJobs",
    "HireAnEditor",
    "FindVideoEditors",
    "CreatorServices",
    "forhire",
    "freelance_forhire",
    "DesignJobs",
    "GraphicDesignJobs",
    "HungryArtists",
]

SEEN_FILE = "/tmp/gig_scout_seen.json"
_seen_cache = set()
_seen_lock = threading.Lock()


def _env(key, default=None):
    return os.environ.get(key, default)


def _load_seen():
    global _seen_cache
    try:
        with open(SEEN_FILE) as f:
            _seen_cache = set(json.load(f))
    except Exception:
        _seen_cache = set()


def _save_seen():
    try:
        with open(SEEN_FILE, "w") as f:
            json.dump(list(_seen_cache), f)
    except Exception as e:
        logger.warning("save_seen failed: %s", e)


_load_seen()


def _supabase_available():
    return bool(_env("SUPABASE_URL") and _env("SUPABASE_KEY"))


def _supabase_headers():
    key = _env("SUPABASE_KEY")
    return {"apikey": key, "Authorization": f"Bearer {key}",
            "Content-Type": "application/json", "Prefer": "return=minimal"}


def _is_seen_supabase(key):
    if not _supabase_available():
        return False
    try:
        q = urllib.parse.urlencode({"guid": f"eq.{key}", "select": "guid", "limit": "1"})
        url = _env("SUPABASE_URL").rstrip("/") + "/rest/v1/seen_reddit_gigs?" + q
        req = urllib.request.Request(url, headers=_supabase_headers(), method="GET")
        with urllib.request.urlopen(req, timeout=10) as resp:
            return bool(json.loads(resp.read().decode()))
    except Exception:
        return False


def _mark_seen_supabase(key):
    if not _supabase_available():
        return
    try:
        url = _env("SUPABASE_URL").rstrip("/") + "/rest/v1/seen_reddit_gigs"
        payload = json.dumps({"guid": key, "link": key}).encode()
        req = urllib.request.Request(url, data=payload, headers=_supabase_headers(), method="POST")
        urllib.request.urlopen(req, timeout=10).read()
    except Exception:
        pass


def _is_seen(key):
    with _seen_lock:
        if key in _seen_cache:
            return True
    if _is_seen_supabase(key):
        with _seen_lock:
            _seen_cache.add(key)
        _save_seen()
        return True
    return False


def _mark_seen(key):
    with _seen_lock:
        _seen_cache.add(key)
    _mark_seen_supabase(key)
    _save_seen()


def _http_get(url, accept=None):
    headers = {"User-Agent": REDDIT_UA}
    if accept:
        headers["Accept"] = accept
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=20) as resp:
        return resp.status, resp.read().decode("utf-8", errors="replace")


def _parse_rss(xml_text):
    posts = []
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as e:
        logger.error("RSS parse error: %s", e)
        return posts
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    for entry in root.findall("atom:entry", ns):
        title = (entry.findtext("atom:title", default="", namespaces=ns) or "").strip()
        link_el = entry.find("atom:link", ns)
        link = link_el.get("href") if link_el is not None else ""
        guid = entry.findtext("atom:id", default="", namespaces=ns) or link
        content = entry.findtext("atom:content", default="", namespaces=ns) or ""
        published = entry.findtext("atom:published", default="", namespaces=ns) or entry.findtext("atom:updated", default="", namespaces=ns) or ""
        posts.append({"title": title, "link": link, "guid": guid,
                      "content": re.sub(r"<[^>]+>", " ", content)[:3000],
                      "published": published})
    if not posts:
        for item in root.iter("item"):
            title = (item.findtext("title") or "").strip()
            link = (item.findtext("link") or "").strip()
            guid = (item.findtext("guid") or link).strip()
            desc = (item.findtext("description") or "").strip()
            pub = item.findtext("pubDate") or ""
            posts.append({"title": title, "link": link, "guid": guid,
                          "content": re.sub(r"<[^>]+>", " ", desc)[:3000],
                          "published": pub})
    return posts


def _parse_dt(s):
    if not s:
        return None
    s = s.strip()
    # ISO 8601
    try:
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except Exception:
        pass
    # RFC 2822 (RSS pubDate)
    try:
        from email.utils import parsedate_to_datetime
        dt = parsedate_to_datetime(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except Exception:
        return None


def _fetch_arctic_shift(sub):
    posts = []
    url = f"https://arctic-shift.photon-reddit.com/api/posts/search?subreddit={sub}&limit=25&sort=desc"
    status, body = _http_get(url, accept="application/json")
    data = json.loads(body)
    items = data.get("data", []) if isinstance(data, dict) else (data if isinstance(data, list) else [])
    for p in items:
        title = p.get("title", "")
        permalink = p.get("permalink") or p.get("url") or ""
        link = ("https://www.reddit.com" + permalink) if permalink.startswith("/") else permalink
        guid = p.get("id") or link
        content = p.get("selftext", "") or ""
        created = p.get("created_utc")
        if created is not None:
            try:
                published = datetime.fromtimestamp(float(created), tz=timezone.utc).isoformat()
            except Exception:
                published = ""
        else:
            published = ""
        posts.append({"title": title, "link": link, "guid": guid,
                      "content": content[:3000], "published": published,
                      "_created_utc": created})
    return posts


def fetch_posts():
    """Staggered per-subreddit fetch with Arctic Shift fallback. Returns (posts, source)."""
    combined = []
    ok_count = 0
    for i, sub in enumerate(SUBREDDITS):
        fetched = False
        for host in ("old.reddit.com", "www.reddit.com"):
            try:
                url = f"https://{host}/r/{sub}/new/.rss?limit=15"
                status, body = _http_get(url, accept=REDDIT_ACCEPT)
                if status == 200:
                    parsed = _parse_rss(body)
                    if parsed:
                        for pp in parsed:
                            pp["subreddit"] = sub
                        combined.extend(parsed)
                        ok_count += 1
                        fetched = True
                        break
            except urllib.error.HTTPError as e:
                logger.warning("%s %s failed: %s", host, sub, e.code)
            except Exception as e:
                logger.warning("%s %s error: %s", host, sub, e)
        if not fetched:
            try:
                posts = _fetch_arctic_shift(sub)
                if posts:
                    for pp in posts:
                        pp["subreddit"] = sub
                    combined.extend(posts)
                    ok_count += 1
            except Exception as e:
                logger.warning("arctic-shift %s failed: %s", sub, e)
        if i < len(SUBREDDITS) - 1:
            time.sleep(2)
    if combined:
        return combined, f"staggered rss+arctic ({ok_count}/{len(SUBREDDITS)} subs)"

    # Last resort
    for sub in SUBREDDITS:
        try:
            posts = _fetch_arctic_shift(sub)
            if posts:
                combined.extend(posts)
        except Exception as e:
            logger.warning("arctic-shift %s failed: %s", sub, e)
        time.sleep(1)
    if combined:
        return combined, "arctic-shift all"
    return [], "none"


def _post_time(post):
    if "_created_utc" in post and post["_created_utc"] is not None:
        try:
            return float(post["_created_utc"])
        except Exception:
            pass
    dt = _parse_dt(post.get("published", ""))
    if dt is not None:
        return dt.timestamp()
    return None


def filter_recent(posts, window=1800):
    now = time.time()
    out = []
    for p in posts:
        t = _post_time(p)
        if t is None:
            # keep unknown-time posts (can't verify) — conservative keep
            out.append(p)
            continue
        if now - t <= window:
            out.append(p)
    return out


def _strip_json_fences(text):
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


GROQ_SYSTEM = (
    "You are a lead qualifier for Scalefinity (https://scalefinitymedia.com/#work). "
    "Given a Reddit post, return strict JSON with fields: intent (\"HIRING\" or \"FOR_HIRE\"), "
    "serviceMatch (boolean), isHiring (boolean), paysOver100 (boolean), gigTitle (string), budget (string), "
    "serviceType (string), outreachDM (string). "
    "Decide intent by reading the full post: is the author a CLIENT looking to hire someone (HIRING) "
    "or a freelancer/agency offering their own services (FOR_HIRE)? Reject all FOR_HIRE. "
    "serviceMatch: true if the client's need matches Scalefinity services — video editing (YouTube long-form, "
    "Reels/Shorts, clipping, talking-head, promo), UGC creator ads, thumbnails, graphic/brand/ad design. "
    "Budget rule: if an explicit dollar/currency budget is stated, pass ONLY if >$100 (or multi-video "
    "package/retainer totals >$100); reject <=$100. If no budget is stated, PASS and set budget=\"Not specified\". "
    "If not qualifying, set isHiring=false and paysOver100=false. "
    "outreachDM: short friendly DM pitching Scalefinity based on the client's ask, highlighting retention-first "
    "edits, UGC ad creatives, 24-hour turnarounds, portfolio https://scalefinitymedia.com/#work. Under 6 sentences."
)


def _groq_one(model, post):
    api_key = _env("GROQ_API_KEY")
    user = json.dumps({"title": post["title"], "link": post["link"], "content": post["content"][:3000]})
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": GROQ_SYSTEM},
            {"role": "user", "content": user},
        ],
        "response_format": {"type": "json_object"},
    }
    req = urllib.request.Request(
        GROQ_URL,
        data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json",
                "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode())
        content = data["choices"][0]["message"]["content"]
        return json.loads(_strip_json_fences(content))


def groq_filter(post):
    global GROQ_LAST_ERROR
    api_key = _env("GROQ_API_KEY")
    if not api_key:
        GROQ_LAST_ERROR = "GROQ_API_KEY not set"
        logger.error("GROQ_API_KEY not set")
        return None
    for model in GROQ_MODELS:
        try:
            return _groq_one(model, post)
        except urllib.error.HTTPError as e:
            body = ""
            try:
                body = e.read().decode("utf-8", errors="replace")[:300]
            except Exception:
                pass
            if e.code in (404, 429):
                GROQ_LAST_ERROR = f"{model} {e.code}: {body}"
                logger.warning("Model %s returned %s, trying fallback", model, e.code)
                continue
            GROQ_LAST_ERROR = f"{model} HTTP {e.code}: {body}"
            logger.error("Groq HTTP error %s: %s %s", e.code, e, body)
            return None
        except Exception as e:
            import traceback
            GROQ_LAST_ERROR = f"{model} {type(e).__name__}: {e}"
            logger.error("Groq call failed (%s): %r\n%s", model, e, traceback.format_exc())
            return None
    GROQ_LAST_ERROR = f"all models failed ({GROQ_MODELS})"
    logger.error("All Groq models failed")
    return None


def send_telegram(text):
    token = _env("LEADS_BOT_TOKEN") or _env("TELEGRAM_BOT_TOKEN")
    chat_id = _env("LEADS_CHAT_ID", "8513926902") or _env("TELEGRAM_ADMIN_ID", "8513926902")
    if not token:
        logger.error("No Telegram bot token set")
        return False
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    body = {"chat_id": chat_id, "text": text}
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"}, method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            return resp.status == 200
    except Exception as e:
        logger.error("Telegram send failed: %s", e)
        return False


def run_scout_once(test=False):
    logger.info("Starting gig scout run (test=%s)", test)
    posts, source = fetch_posts()
    logger.info("Fetched %d posts from %s", len(posts), source)

    # dedup by guid/link
    unique = []
    for p in posts:
        key = p.get("guid") or p.get("link")
        if not key or _is_seen(key):
            continue
        unique.append((key, p))
    logger.info("Unique new posts: %d", len(unique))

    # test=true uses 2h window for inspection; normal uses 30 min
    window = 7200 if test else 1800
    recent_keys = []
    recent_posts = []
    for key, p in unique:
        t = _post_time(p)
        if t is None or time.time() - t <= window:
            recent_keys.append(key)
            recent_posts.append(p)
    logger.info("Posts within window: %d", len(recent_posts))

    qualified = 0
    sent = 0
    matches = []
    debug_recent = []
    for key, post in zip(recent_keys, recent_posts):
        if not test:
            _mark_seen(key)
        result = groq_filter(post)
        if not result:
            debug_recent.append({
                "subreddit": post.get("subreddit", ""),
                "title": post.get("title", "")[:120],
                "intent": "ERROR",
                "serviceMatch": False,
                "budget": "n/a",
                "reason": f"groq call failed: {GROQ_LAST_ERROR}",
            })
            continue
        intent = (result.get("intent") or "").upper()
        is_hiring = bool(result.get("isHiring")) and intent == "HIRING"
        service_match = bool(result.get("serviceMatch"))
        budget = (result.get("budget") or "").strip()
        no_budget = budget.lower() in ("not specified", "n/a", "none", "", "unknown")
        pays = bool(result.get("paysOver100"))
        # determine reason
        if not is_hiring:
            reason = "rejected: not HIRING (FOR_HIRE or unclear)"
        elif not service_match:
            reason = "rejected: service not a Scalefinity match"
        elif not (no_budget or pays):
            reason = f"rejected: budget <=$100 ({budget})"
        else:
            reason = "PASS"
        if is_hiring and service_match and (no_budget or pays):
            if no_budget:
                result["budget"] = "Not specified"
            qualified += 1
            matches.append(result.get("gigTitle", post["title"]))

            # Build clean lead message for BOTH test and normal runs
            budget_str = result.get('budget', 'Not specified')
            subreddit = post.get('subreddit', 'unknown')
            title = post.get('title', '')
            link = post.get('link', '')
            content = post.get('content', '')

            # Clean up content - remove HTML tags, truncate at 3500 chars
            clean_content = re.sub(r"<[^>]+>", " ", content).strip()
            if len(clean_content) > 3500:
                clean_content = clean_content[:3500].rstrip() + "..."

            # Ensure link is a full Reddit URL
            if link and not link.startswith("http"):
                link = "https://www.reddit.com" + link

            msg = (
                f"🎯 New [HIRING] Lead (Scalefinity)\n"
                f"Subreddit: r/{subreddit} | Budget: {budget_str}\n\n"
                f"Title: {title}\n\n"
                f"Post:\n{clean_content}\n\n"
                f"Link: {link}"
            )

            if send_telegram(msg):
                sent += 1
        debug_recent.append({
            "subreddit": post.get("subreddit", ""),
            "title": post.get("title", "")[:120],
            "intent": intent or "UNKNOWN",
            "serviceMatch": service_match,
            "budget": budget if budget else "Not specified",
            "reason": reason,
        })

    if test:
        summary = (
            f"✅ Scalefinity Gig Scout test run\n"
            f"Source: {source}\n"
            f"Posts fetched: {len(posts)}\n"
            f"Unique new: {len(unique)}\n"
            f"Within window ({window}s): {len(recent_posts)}\n"
            f"Qualified HIRING leads: {qualified}\n"
            f"Matches: {', '.join(matches) if matches else 'none'}"
        )
        tg_ok = send_telegram(summary)
        return {"ok": True, "status": "ok", "test": True, "source": source,
                "fetched": len(posts), "unique": len(unique),
                "recent": len(recent_posts), "qualified": qualified,
                "debug_recent": debug_recent,
                "telegram_sent": tg_ok}
    logger.info("Scout run done: qualified=%d sent=%d", qualified, sent)
    return {"ok": True, "status": "ok", "source": source, "fetched": len(posts),
            "unique": len(unique), "recent": len(recent_posts),
            "qualified": qualified, "sent": sent}


def start_background_loop(interval_minutes=30):
    def loop():
        time.sleep(5)
        while True:
            try:
                run_scout_once()
            except Exception as e:
                logger.error("Scout loop error: %s", e)
            time.sleep(interval_minutes * 60)
    t = threading.Thread(target=loop, daemon=True)
    t.start()
    logger.info("Background gig scout loop started (every %d min)", interval_minutes)
    return t
