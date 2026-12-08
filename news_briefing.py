"""
'한전' 뉴스 브리핑 파이프라인 (RAG/벡터DB 없음)

  1) 네이버 뉴스 검색 API로 최신 기사 수집
  2) 기사 본문 크롤링 (네이버뉴스 우선, 그 외 언론사 페이지는 범용 추출)
  3) 로컬 Ollama 초경량 모델로 3줄 요약
  4) 텔레그램 봇으로 전송

이미 보낸 기사는 sent_articles.json 에 기록해 중복 전송을 막는다.
"""

from __future__ import annotations

import html
import json
import logging
import os
import re
import sys
import time
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from pathlib import Path

import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv

load_dotenv()

# ── 설정 ────────────────────────────────────────────────────────────────
NAVER_CLIENT_ID = os.getenv("NAVER_CLIENT_ID", "")
NAVER_CLIENT_SECRET = os.getenv("NAVER_CLIENT_SECRET", "")
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_IDS = [
    c.strip()
    for c in (os.getenv("TELEGRAM_CHAT_ID") or os.getenv("ALLOWED_CHAT_IDS", "")).split(",")
    if c.strip()
]

QUERY = os.getenv("NEWS_QUERY", "한전")
DISPLAY = int(os.getenv("NEWS_DISPLAY", "10"))            # 가져올 기사 수 (최대 100)
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:1.5b")
MAX_BODY_CHARS = int(os.getenv("MAX_BODY_CHARS", "3000"))  # 초경량 모델 컨텍스트 보호
SENT_DB = Path(__file__).with_name("sent_articles.json")

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/131.0 Safari/537.36"
    )
}

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("briefing")


@dataclass
class Article:
    title: str
    link: str           # 네이버뉴스 링크(있으면) 또는 원문 링크
    original_link: str
    description: str
    pub_date: str
    body: str = ""
    summary: str = ""


# ── 1. 네이버 뉴스 검색 ─────────────────────────────────────────────────
def clean_html(text: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", text)).strip()


def search_news(query: str, display: int) -> list[Article]:
    resp = requests.get(
        "https://openapi.naver.com/v1/search/news.json",
        headers={
            "X-Naver-Client-Id": NAVER_CLIENT_ID,
            "X-Naver-Client-Secret": NAVER_CLIENT_SECRET,
        },
        params={"query": query, "display": display, "sort": "date"},
        timeout=10,
    )
    resp.raise_for_status()
    return [
        Article(
            title=clean_html(it["title"]),
            link=it.get("link") or it["originallink"],
            original_link=it.get("originallink") or it["link"],
            description=clean_html(it.get("description", "")),
            pub_date=it.get("pubDate", ""),
        )
        for it in resp.json().get("items", [])
    ]


# ── 2. 본문 크롤링 ──────────────────────────────────────────────────────
NAVER_BODY_SELECTORS = ["#dic_area", "#newsct_article", "#articleBodyContents", "#newsEndContents"]
GENERIC_BODY_SELECTORS = [
    "[itemprop=articleBody]", "#article-view-content-div", "#articleBody", "#article_body",
    "#newsContent", ".article_body", ".article-body", ".news_body", "article",
]


def fetch_html(url: str) -> BeautifulSoup:
    resp = requests.get(url, headers=HEADERS, timeout=10)
    resp.raise_for_status()
    # 일부 언론사는 EUC-KR 인데 헤더에 charset 을 안 줌
    if not resp.encoding or resp.encoding.lower() == "iso-8859-1":
        resp.encoding = resp.apparent_encoding
    return BeautifulSoup(resp.text, "html.parser")


def extract_text(node) -> str:
    for tag in node.select("script, style, figure, figcaption, iframe, .img_desc, .end_photo_org, .byline"):
        tag.decompose()
    text = node.get_text("\n", strip=True)
    lines = [ln.strip() for ln in text.splitlines() if len(ln.strip()) > 1]
    return "\n".join(lines)


def crawl_body(article: Article) -> str:
    candidates = []
    if "n.news.naver.com" in article.link or "news.naver.com" in article.link:
        candidates.append((article.link, NAVER_BODY_SELECTORS))
    candidates.append((article.original_link, GENERIC_BODY_SELECTORS))

    for url, selectors in candidates:
        try:
            soup = fetch_html(url)
        except requests.RequestException as e:
            log.warning("본문 요청 실패 %s: %s", url, e)
            continue
        for sel in selectors:
            node = soup.select_one(sel)
            if node:
                text = extract_text(node)
                if len(text) > 200:
                    return text
        # 선택자 실패 시: 길이 40자 이상인 <p> 를 모아서 사용
        paras = [p.get_text(" ", strip=True) for p in soup.find_all("p")]
        text = "\n".join(p for p in paras if len(p) >= 40)
        if len(text) > 200:
            return text
    return ""


# ── 3. Ollama 요약 ──────────────────────────────────────────────────────
PROMPT_TEMPLATE = """다음 뉴스 기사를 한국어로 정확히 3줄로 요약하세요.
규칙:
- 각 줄은 '- '로 시작하는 한 문장
- 기사에 없는 내용은 쓰지 말 것
- 요약 3줄 외에 다른 말은 쓰지 말 것

제목: {title}

본문:
{body}

3줄 요약:"""


def summarize(article: Article) -> str:
    body = (article.body or article.description)[:MAX_BODY_CHARS]
    resp = requests.post(
        f"{OLLAMA_URL}/api/generate",
        json={
            "model": OLLAMA_MODEL,
            "prompt": PROMPT_TEMPLATE.format(title=article.title, body=body),
            "stream": False,
            "options": {"temperature": 0.2, "num_ctx": 4096, "num_predict": 300},
        },
        timeout=180,
    )
    resp.raise_for_status()
    return normalize_summary(resp.json().get("response", ""))


def normalize_summary(raw: str) -> str:
    """초경량 모델은 형식을 잘 안 지키므로 후처리로 3줄을 맞춘다."""
    lines = []
    for ln in raw.splitlines():
        ln = re.sub(r"^\s*(?:[-*•·]|\d+[.)])\s*", "", ln).strip()
        if ln and not ln.endswith(":"):
            lines.append(ln)
    if len(lines) < 3:  # 한 줄에 몰아 쓴 경우 문장 단위로 분리
        joined = " ".join(lines)
        lines = [s.strip() for s in re.split(r"(?<=[.다요])\s+", joined) if s.strip()]
    return "\n".join(f"• {ln}" for ln in lines[:3])


# ── 4. 텔레그램 전송 ────────────────────────────────────────────────────
def format_message(a: Article) -> str:
    try:
        when = parsedate_to_datetime(a.pub_date).strftime("%m/%d %H:%M")
    except (TypeError, ValueError):
        when = ""
    return (
        f"📰 <b>{html.escape(a.title)}</b>\n"
        f"<i>{when}</i>\n\n"
        f"{html.escape(a.summary)}\n\n"
        f'<a href="{html.escape(a.original_link, quote=True)}">원문 보기</a>'
    )


def send_telegram(text: str) -> None:
    for chat_id in TELEGRAM_CHAT_IDS:
        resp = requests.post(
            f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage",
            json={
                "chat_id": chat_id,
                "text": text,
                "parse_mode": "HTML",
                "disable_web_page_preview": True,
            },
            timeout=10,
        )
        if not resp.ok:
            log.error("텔레그램 전송 실패(chat %s): %s", chat_id, resp.text)
        time.sleep(0.5)  # 레이트리밋 여유


# ── 중복 방지 ───────────────────────────────────────────────────────────
def load_sent() -> list[str]:
    if SENT_DB.exists():
        return json.loads(SENT_DB.read_text(encoding="utf-8"))
    return []


def save_sent(sent: list[str]) -> None:
    # 무한히 커지지 않게 최근 1000개만 유지 (추가 순서 = 시간 순)
    SENT_DB.write_text(json.dumps(sent[-1000:], ensure_ascii=False), encoding="utf-8")


# ── 메인 ───────────────────────────────────────────────────────────────
def check_config() -> None:
    missing = [
        name for name, val in [
            ("NAVER_CLIENT_ID", NAVER_CLIENT_ID),
            ("NAVER_CLIENT_SECRET", NAVER_CLIENT_SECRET),
            ("TELEGRAM_BOT_TOKEN", TELEGRAM_BOT_TOKEN),
            ("TELEGRAM_CHAT_ID / ALLOWED_CHAT_IDS", TELEGRAM_CHAT_IDS),
        ] if not val
    ]
    if missing:
        sys.exit(f".env 에 다음 값이 필요합니다: {', '.join(missing)}")


def main(dry_run: bool = False) -> None:
    if not dry_run:
        check_config()
    sent = load_sent()
    sent_set = set(sent)

    articles = search_news(QUERY, DISPLAY)
    new_articles = [a for a in articles if a.original_link not in sent_set]
    log.info("검색 %d건 / 신규 %d건", len(articles), len(new_articles))

    for a in reversed(new_articles):  # 오래된 것부터 보내서 채팅에서 시간순 정렬
        a.body = crawl_body(a)
        if not a.body:
            log.warning("본문 추출 실패, 검색 요약문으로 대체: %s", a.title)
        try:
            a.summary = summarize(a)
        except requests.RequestException as e:
            log.error("요약 실패 %s: %s", a.title, e)
            continue
        if not a.summary:
            a.summary = f"• {a.description}"

        msg = format_message(a)
        if dry_run:
            print(msg, "\n" + "-" * 60)
        else:
            send_telegram(msg)
            sent.append(a.original_link)
            save_sent(sent)  # 기사마다 저장 → 중간에 죽어도 재전송 최소화
        log.info("완료: %s", a.title)


if __name__ == "__main__":
    main(dry_run="--dry-run" in sys.argv)
