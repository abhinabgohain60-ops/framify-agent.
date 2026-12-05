import os
import re
import json
import time
import logging
import threading
import urllib.request
import urllib.error
import urllib.parse
from xml.etree import ElementTree as ET

logger = logging.getLogger("gig_scout")

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL = "llama-3.3-70b-versatile"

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

_seen_cache = set()
_seen_lock = threading.Lock()


def _env(key, default=None):
    return os.environ.get(key, default)


def _supabase_headers():
    key = _env("SUPABASE_KEY")
    return {
        "apikey": key,
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
        "Prefer": "return=minimal",
    }


def _supabase_available():
    return bool(_env("SUPABASE_URL") and _env("SUPABASE_KEY"))


def _mark_seen_supabase(guid, link):
    if not _supabase_available():
        return False
    try:
        url = _env("SUPABASE_URL").rstrip("/") + "/rest/v1/seen_reddit_gigs"
        payload = json.dumps({"guid": guid, "link": link}).encode()
        req = urllib.request.Request(url, data=payload, headers=_supabase_headers(), method="POST")
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status in (200, 201, 204)
    except Exception as e:
        logger.warning("Supabase mark_seen failed: %s", e)
        return False


def _is_seen_supabase(guid, link):
    if not _supabase_available():
        return False
    try:
        q = urllib.parse.urlencode({"guid": f"eq.{guid}", "select": "guid", "limit": "1"})
        url = _env("SUPABASE_URL").rstrip("/") + "/rest/v1/seen_reddit_gigs?" + q
        req = urllib.request.Request(url, headers=_supabase_headers(), method="GET")
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode())
            return bool(data)
    except Exception as e:
        logger.warning("Supabase is_seen failed: %s", e)
        return False


def _is_seen(guid, link):
    key = guid or link
    with _seen_lock:
        if key in _seen_cache:
            return True
    if _is_seen_supabase(guid, link):
        with _seen_lock:
            _seen_cache.add(key)
        return True
    return False


def _mark_seen(guid, link):
    key = guid or link
    with _seen_lock:
        _seen_cache.add(key)
    _mark_seen_supabase(guid, link)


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
        posts.append({"title": title, "link": link, "guid": guid, "content": re.sub(r"<[^>]+>", " ", content)[:2000]})
    if not posts:
        for item in root.iter("item"):
            title = (item.findtext("title") or "").strip()
            link = (item.findtext("link") or "").strip()
            guid = (item.findtext("guid") or link).strip()
            desc = (item.findtext("description") or "").strip()
            posts.append({"title": title, "link": link, "guid": guid, "content": re.sub(r"<[^>]+>", " ", desc)[:2000]})
    return posts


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
        posts.append({"title": title, "link": link, "guid": guid, "content": content[:2000]})
    return posts


def fetch_posts():
    """Staggered per-subreddit fetch with Arctic Shift fallback. Returns (posts, source)."""
    combined = []
    source_label = "individual subreddits"
    # 1. Try old.reddit.com individual RSS for each subreddit (staggered 2s)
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
                        combined.extend(parsed)
                        ok_count += 1
                        fetched = True
                        break
            except urllib.error.HTTPError as e:
                logger.warning("%s %s failed: %s", host, sub, e.code)
            except Exception as e:
                logger.warning("%s %s error: %s", host, sub, e)
        if not fetched:
            # Arctic Shift fallback for this subreddit
            try:
                posts = _fetch_arctic_shift(sub)
                if posts:
                    combined.extend(posts)
                    ok_count += 1
            except Exception as e:
                logger.warning("arctic-shift %s failed: %s", sub, e)
        if i < len(SUBREDDITS) - 1:
            time.sleep(2)
    if combined:
        return combined, f"staggered rss+arctic ({ok_count}/{len(SUBREDDITS)} subs)"

    # 2. Last-resort: Arctic Shift for all subs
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


GROQ_SYSTEM = (
    "You are a lead qualifier for Scalefinity, a creative studio (https://scalefinitymedia.com/#work). "
    "Given a Reddit post, return strict JSON with fields: isHiring (boolean), paysOver100 (boolean), "
    "gigTitle (string), budget (string), serviceType (string), outreachDM (string). "
    "Qualify ONLY genuine [HIRING] posts (reject [FOR HIRE] posts from freelancers offering services) "
    "paying over $100 (or monthly retainers / multi-video packages clearly exceeding $100) for Scalefinity's "
    "core creative services: (1) Video editing - YouTube long-form, retention-first Reels/Shorts, "
    "podcast/stream clipping, talking-head, promo/launch videos; (2) UGC creator ads & performance ad creatives; "
    "(3) Graphic design - YouTube thumbnails, channel branding, social media creatives, ad banners, visual assets. "
    "If the post does not qualify, set isHiring=false and paysOver100=false. "
    "For outreachDM, write a short, natural, friendly DM pitching Scalefinity based on what the client asked for, "
    "highlighting retention-first edits, UGC ad creatives, and 24-hour turnarounds, and include the portfolio link "
    "https://scalefinitymedia.com/#work. Keep it under 6 sentences."
)


def groq_filter(post):
    api_key = _env("GROQ_API_KEY")
    if not api_key:
        logger.error("GROQ_API_KEY not set")
        return None
    user = json.dumps({"title": post["title"], "link": post["link"], "content": post["content"][:2000]})
    body = {
        "model": GROQ_MODEL,
        "messages": [
            {"role": "system", "content": GROQ_SYSTEM},
            {"role": "user", "content": user},
        ],
        "response_format": {"type": "json_object"},
    }
    req = urllib.request.Request(
        GROQ_URL,
        data=json.dumps(body).encode(),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode())
            content = data["choices"][0]["message"]["content"]
            return json.loads(content)
    except Exception as e:
        logger.error("Groq call failed: %s", e)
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
    qualified = 0
    sent = 0
    matches = []
    for post in posts:
        if _is_seen(post["guid"], post["link"]):
            continue
        if not test:
            _mark_seen(post["guid"], post["link"])
        result = groq_filter(post) if _env("GROQ_API_KEY") else None
        is_match = False
        if result and result.get("isHiring") and result.get("paysOver100"):
            is_match = True
            qualified += 1
            matches.append(result.get("gigTitle", post["title"]))
            if not test:
                dm = result.get("outreachDM", "")
                msg = (
                    f"🎯 New [HIRING] Lead (Scalefinity)\n"
                    f"Service: {result.get('serviceType', 'creative')}\n"
                    f"Title: {result.get('gigTitle', post['title'])}\n"
                    f"Budget: {result.get('budget', 'n/a')}\n"
                    f"Link: {post['link']}\n\n"
                    f"Draft outreach DM:\n{dm}"
                )
                if send_telegram(msg):
                    sent += 1
    if test:
        summary = (
            f"✅ Scalefinity Gig Scout test run\n"
            f"Source: {source}\n"
            f"Posts fetched: {len(posts)}\n"
            f"Qualified >$100 [HIRING] leads: {qualified}\n"
            f"Matches: {', '.join(matches) if matches else 'none'}"
        )
        tg_ok = send_telegram(summary)
        return {"ok": True, "status": "ok", "test": True, "source": source,
                "fetched": len(posts), "qualified": qualified, "telegram_sent": tg_ok}
    logger.info("Scout run done: qualified=%d sent=%d", qualified, sent)
    return {"ok": True, "status": "ok", "source": source, "fetched": len(posts),
            "qualified": qualified, "sent": sent}


def start_background_loop(interval_minutes=60):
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
