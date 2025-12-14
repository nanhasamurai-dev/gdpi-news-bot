"""
Production-ready Telegram bot for daily economics & business summaries
for IIM GDPI preparation.

- Async (python-telegram-bot v21+)
- RSS + NewsAPI aggregation
- AI summarisation using OpenAI (gpt-4.1, fallback gpt-4o-mini)
- Daily scheduling with JobQueue
"""

import os
import logging
import asyncio
from datetime import datetime, time
from typing import Set, Dict, List
from collections import defaultdict

import feedparser
import aiohttp
import pytz
from dateutil import parser as date_parser

from openai import AsyncOpenAI
from telegram import Update
from telegram.ext import (
    Application,
    CommandHandler,
    ContextTypes,
)

# ------------------ LOGGING ------------------

logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

# ------------------ ENV VARS ------------------

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
NEWS_API_KEY = os.getenv("NEWS_API_KEY")  # optional

if not TELEGRAM_BOT_TOKEN:
    raise RuntimeError("TELEGRAM_BOT_TOKEN not set")

if not OPENAI_API_KEY:
    raise RuntimeError("OPENAI_API_KEY not set")

# ------------------ RSS FEEDS ------------------

PIB_RSS_URL = "https://pib.gov.in/RssMain.aspx?ModId=6&Lang=1&Regid=1"
RBI_RSS_URL = "https://www.rbi.org.in/pressreleases_rss.xml"
SEBI_RSS_URL = "https://www.sebi.gov.in/sebirss.xml"

# ------------------ TIMEZONE ------------------

IST = pytz.timezone("Asia/Kolkata")

# ------------------ DEDUP STORAGE ------------------

SEEN_FILE = "seen_urls.txt"

# ------------------ ACTIVE JOB TRACKING ------------------

active_schedules: Dict[int, bool] = defaultdict(bool)

# ======================================================
# NEWS AGGREGATOR
# ======================================================

class NewsAggregator:
    def __init__(self):
        self.seen_urls: Set[str] = set()
        self._load_seen_urls()

    def _load_seen_urls(self):
        if os.path.exists(SEEN_FILE):
            with open(SEEN_FILE, "r") as f:
                self.seen_urls = set(line.strip() for line in f)

    def _save_seen_urls(self):
        with open(SEEN_FILE, "w") as f:
            for url in list(self.seen_urls)[-500:]:
                f.write(url + "\n")

    async def _fetch_rss(self, session, url: str, source: str) -> List[dict]:
        try:
            async with session.get(url, timeout=15) as resp:
                text = await resp.text()
                feed = feedparser.parse(text)

                items = []
                for entry in feed.entries[:15]:
                    link = entry.get("link")
                    if not link or link in self.seen_urls:
                        continue

                    self.seen_urls.add(link)

                    pub_dt = None
                    if entry.get("published"):
                        try:
                            pub_dt = date_parser.parse(entry.published)
                            if not pub_dt.tzinfo:
                                pub_dt = pub_dt.replace(tzinfo=pytz.UTC)
                        except:
                            pass

                    items.append({
                        "title": entry.get("title", "No title"),
                        "url": link,
                        "source": source,
                        "published_date": pub_dt,
                    })

                return items
        except Exception as e:
            logger.error(f"{source} RSS error: {e}")
            return []

    async def _fetch_newsapi(self, session) -> List[dict]:
        if not NEWS_API_KEY:
            return []

        try:
            params = {
                "country": "in",
                "category": "business",
                "pageSize": 20,
                "apiKey": NEWS_API_KEY,
            }
            async with session.get(
                "https://newsapi.org/v2/top-headlines",
                params=params,
                timeout=15,
            ) as resp:
                data = await resp.json()

                items = []
                for a in data.get("articles", [])[:15]:
                    link = a.get("url")
                    if not link or link in self.seen_urls:
                        continue

                    self.seen_urls.add(link)

                    pub_dt = None
                    if a.get("publishedAt"):
                        try:
                            pub_dt = date_parser.parse(a["publishedAt"])
                        except:
                            pass

                    items.append({
                        "title": a.get("title", "No title"),
                        "url": link,
                        "source": a.get("source", {}).get("name", "News"),
                        "published_date": pub_dt,
                    })

                return items
        except Exception as e:
            logger.error(f"NewsAPI error: {e}")
            return []

    async def aggregate(self) -> List[dict]:
        async with aiohttp.ClientSession() as session:
            results = await asyncio.gather(
                self._fetch_rss(session, PIB_RSS_URL, "PIB"),
                self._fetch_rss(session, RBI_RSS_URL, "RBI"),
                self._fetch_rss(session, SEBI_RSS_URL, "SEBI"),
                self._fetch_newsapi(session),
            )

        articles = [a for r in results for a in r]

        fallback_date = datetime(2000, 1, 1, tzinfo=pytz.UTC)
        articles.sort(
            key=lambda x: x["published_date"] or fallback_date,
            reverse=True,
        )

        self._save_seen_urls()
        return articles[:10]

# ======================================================
# AI SUMMARISER
# ======================================================

class AISummarizer:
    def __init__(self):
        self.client = AsyncOpenAI(api_key=OPENAI_API_KEY)
        self.primary = "gpt-4.1"
        self.fallback = "gpt-4o-mini"

    async def summarize(self, articles: List[dict]) -> str:
        if not articles:
            return "No relevant economics or business news today."

        news_block = ""
        for i, a in enumerate(articles, 1):
            news_block += (
                f"{i}) {a['title']}\n"
                f"   Source: {a['source']}\n"
                f"   URL: {a['url']}\n\n"
            )

        prompt = f"""
You are assisting MBA aspirants preparing for IIM GDPI interviews.

You are given recent Indian economics, business, markets, and policy headlines.
You MUST base answers ONLY on the headline wording.

STRICT RULES:
- Do NOT invent numbers, dates, percentages, or names.
- If information is unclear, keep statements high-level and conditional.
- Prefer analytical framing over factual detail.

FORMAT (MANDATORY):

For each item i:

i) Short neutral headline
• What happened: 1-line factual summary
• Why it matters: impact on Indian economy / markets / policy
• GDPI angle: one discussion-worthy question

Tone: neutral, analytical, interview-oriented.
Length: concise and Telegram-friendly.

News items:
{news_block}
"""

        try:
            resp = await self.client.chat.completions.create(
                model=self.primary,
                messages=[
                    {"role": "system", "content": "You summarise Indian econ & business news for GDPI prep."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.3,
                max_tokens=1200,
            )
            return resp.choices[0].message.content.strip()
        except Exception as e:
            logger.warning(f"Primary model failed: {e}")
            resp = await self.client.chat.completions.create(
                model=self.fallback,
                messages=[
                    {"role": "system", "content": "You summarise Indian econ & business news for GDPI prep."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.3,
                max_tokens=1200,
            )
            return resp.choices[0].message.content.strip()

# ======================================================
# BRIEF GENERATION
# ======================================================

async def generate_brief() -> str:
    aggregator = NewsAggregator()
    summarizer = AISummarizer()

    articles = await aggregator.aggregate()
    summary = await summarizer.summarize(articles)

    return (
        "📊 *Econ & Business Brief (GDPI Focus)*\n\n"
        f"{summary}\n\n"
        "💡 Tip: Read 1–2 full articles deeply before interviews."
    )

# ======================================================
# TELEGRAM JOBS & COMMANDS
# ======================================================

async def post_daily(context: ContextTypes.DEFAULT_TYPE):
    text = await generate_brief()
    await context.bot.send_message(
        chat_id=context.job.chat_id,
        text=text,
        parse_mode="Markdown",
    )

async def start_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat_id = update.effective_chat.id
    if active_schedules[chat_id]:
        await update.message.reply_text("Daily brief already active.")
        return

    context.job_queue.run_daily(
        post_daily,
        time=time(hour=8, minute=0),
        chat_id=chat_id,
        name=str(chat_id),
        tz=IST,
    )
    active_schedules[chat_id] = True
    await update.message.reply_text("✅ Daily GDPI brief scheduled for 8:00 AM IST.")

async def stop_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat_id = update.effective_chat.id
    for job in context.job_queue.get_jobs_by_name(str(chat_id)):
        job.schedule_removal()
    active_schedules[chat_id] = False
    await update.message.reply_text("⏹️ Daily brief stopped.")

async def now_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text("⏳ Generating brief...")
    text = await generate_brief()
    await update.message.reply_text(text, parse_mode="Markdown")

# ======================================================
# MAIN
# ======================================================

def main():
    app = Application.builder().token(TELEGRAM_BOT_TOKEN).build()

    app.add_handler(CommandHandler("start", start_cmd))
    app.add_handler(CommandHandler("stop", stop_cmd))
    app.add_handler(CommandHandler("now", now_cmd))

    logger.info("Bot running...")
    app.run_polling()

if __name__ == "__main__":
    main()
