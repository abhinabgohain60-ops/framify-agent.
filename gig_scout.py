import asyncio
import logging
import os
import re
import xml.etree.ElementTree as ET
from datetime import datetime, timezone

import httpx

logger = logging.getLogger("gig_scout")

LEADS_BOT_TOKEN = os.environ.get("LEADS_BOT_TOKEN", "")
LEADS_CHAT_ID = os.environ.get("LEADS_CHAT_ID", "8513926902")
SUPABASE_URL = os.environ.get("SUPABASE_URL", "")
SUPABASE_KEY = os.environ.get("SUPABASE_KEY", "")
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
GROQ_MODEL = os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile")

RSS_URL = "https://www.reddit.com/r/YouTubeEditorsForHire+VideoEditingJobs+CreatorServices+forhire+freelance_forhire/new/.rss"
SEEN_TABLE = "seen_gigs"

_seen_cache = set()


def _supabase_headers():
    return {"apikey": SUPABASE_KEY, "Authorization": f"Bearer {SUPABASE_KEY}", "Content-Type": "application/json"}


async def _is_seen(guid: str) -> bool:
    if guid in _seen_cache:
        return True
    if not SUPABASE_URL or not SUPABASE_KEY:
        return False
    try:
        async with httpx.AsyncClient(timeout=10) as c:
            r = await c.get(f"{SUPABASE_URL}/rest/v1/{SEEN_TABLE}?guid=eq.{guid}&select=guid", headers=_supabase_headers())
            if r.status_code == 200 and r.json():
                _seen_cache.add(guid)
                return True
    except Exception as e:
        logger.warning(f"supabase check failed: {e}")
    return False


async def _mark_seen(guid: str):
    _seen_cache.add(guid)
    if not SUPABASE_URL or not SUPABASE_KEY:
        return
    try:
        async with httpx.AsyncClient(timeout=10) as c:
            await c.post(f"{SUPABASE_URL}/rest/v1/{SEEN_TABLE}", headers=_supabase_headers(), json={"guid": guid, "seen_at": datetime.now(timezone.utc).isoformat()})
    except Exception as e:
        logger.warning(f"supabase mark failed: {e}")


async def fetch_rss():
    headers = {"User-Agent": "Mozilla/5.0 (compatible; SyncifyLeadScout/1.0)"}
    async with httpx.AsyncClient(timeout=20, follow_redirects=True) as c:
        r = await c.get(RSS_URL, headers=headers)
        r.raise_for_status()
        return r.text


def parse_entries(xml_text):
    out = []
    try:
        root = ET.fromstring(xml_text)
    except Exception as e:
        logger.error(f"xml parse failed: {e}")
        return out
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    for entry in root.findall("atom:entry", ns) or root.findall("entry"):
        title = (entry.findtext("atom:title", "", ns) or entry.findtext("title", "")).strip()
        link_el = entry.find("atom:link", ns)
        link = link_el.get("href") if link_el is not None else (entry.findtext("atom:link", "", ns) or "")
        guid = entry.findtext("atom:id", "", ns) or entry.findtext("id", "") or link
        content = entry.findtext("atom:content", "", ns) or entry.findtext("content", "") or entry.findtext("atom:summary", "", ns) or ""
        out.append({"title": title, "link": link, "guid": guid, "content": re.sub(r"<[^>]+>", " ", content)[:2000]})
    return out


async def groq_filter(post):
    if not GROQ_API_KEY:
        return None
    system = ("You are a lead qualifier. Given a Reddit post, return JSON with fields: "
              "isHiring (boolean), paysOver100 (boolean), gigTitle (string), budget (string), "
              "outreachDM (string short Syncify outreach). Only genuine [HIRING] video editing gigs paying over $100.")
    user = f"Title: {post['title']}\nLink: {post['link']}\nContent: {post['content']}"
    payload = {
        "model": GROQ_MODEL,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "response_format": {"type": "json_object"},
    }
    headers = {"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"}
    async with httpx.AsyncClient(timeout=30) as c:
        r = await c.post("https://api.groq.com/openai/v1/chat/completions", headers=headers, json=payload)
        r.raise_for_status()
        data = r.json()
        import json
        return json.loads(data["choices"][0]["message"]["content"])


async def send_telegram(text):
    if not LEADS_BOT_TOKEN:
        logger.warning("LEADS_BOT_TOKEN missing; skipping telegram send")
        return
    url = f"https://api.telegram.org/bot{LEADS_BOT_TOKEN}/sendMessage"
    async with httpx.AsyncClient(timeout=15) as c:
        await c.post(url, json={"chat_id": LEADS_CHAT_ID, "text": text})


async def run_once():
    try:
        xml_text = await fetch_rss()
    except Exception as e:
        logger.error(f"rss fetch failed: {e}")
        return {"status": "error", "error": str(e)}
    entries = parse_entries(xml_text)
    sent = 0
    for post in entries:
        guid = post["guid"]
        if await _is_seen(guid):
            continue
        await _mark_seen(guid)
        try:
            result = await groq_filter(post)
        except Exception as e:
            logger.warning(f"groq failed for {guid}: {e}")
            continue
        if not result:
            continue
        if not (result.get("isHiring") and result.get("paysOver100")):
            continue
        msg = (f"🎯 {result.get('gigTitle','Gig')}\n"
               f"Budget: {result.get('budget','?')}\n"
               f"Link: {post['link']}\n\n"
               f"DM draft:\n{result.get('outreachDM','')}")
        await send_telegram(msg)
        sent += 1
    logger.info(f"gig scout run complete: {sent} leads sent")
    return {"status": "ok", "scanned": len(entries), "sent": sent}


async def gig_scout_loop():
    while True:
        try:
            await run_once()
        except Exception as e:
            logger.error(f"gig scout loop error: {e}")
        await asyncio.sleep(3600)


def start_background():
    try:
        asyncio.get_event_loop().create_task(gig_scout_loop())
    except RuntimeError:
        pass
