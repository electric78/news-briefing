"""
'한전' 뉴스 브리핑 — Google News 버전 (RAG/벡터DB 없음)

  1) Google News RSS 검색으로 최신 기사 수집 (API 키 불필요)
  2) 구글 인코딩 링크(news.google.com/rss/articles/...)를 원문 URL로 변환
  3) 원문 본문 크롤링
  4) 로컬 Ollama 초경량 모델로 3줄 요약
  5) 텔레그램 봇으로 전송

본문 크롤링·요약·전송·키워드 필터·중복 방지는 news_briefing.py 와 공유한다.
sent_articles.json 도 같이 쓰므로 네이버 버전과 같은 기사를 두 번 보내지 않는다.
"""

from __future__ import annotations

import json
import os
import sys
import time
import xml.etree.ElementTree as ET
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup

import news_briefing as nb
from news_briefing import Article, log

GOOGLE_QUERY = os.getenv("GOOGLE_NEWS_QUERY", f"{nb.QUERY} when:1d")  # when:1d = 최근 24시간


# ── 1. Google News RSS 검색 ─────────────────────────────────────────────
def search_google_news(query: str, limit: int) -> list[Article]:
    resp = get_with_retry(
        "https://news.google.com/rss/search",
        params={"q": query, "hl": "ko", "gl": "KR", "ceid": "KR:ko"},
    )

    articles = []
    for it in ET.fromstring(resp.content).iter("item"):
        title = it.findtext("title", "")
        source = it.findtext("source", "")
        if source and title.endswith(f" - {source}"):  # 제목 끝의 " - 언론사" 제거
            title = title[: -len(source) - 3]
        link = it.findtext("link", "")
        articles.append(
            Article(title=title, link=link, original_link=link, description="", pub_date=it.findtext("pubDate", ""))
        )

    # RSS 는 날짜순이 아니므로 최신순 정렬
    articles.sort(key=nb.pub_ts, reverse=True)
    return articles[:limit]


# ── 2. 구글 링크 → 원문 URL ─────────────────────────────────────────────
DECODE_INTERVAL = float(os.getenv("GOOGLE_DECODE_INTERVAL", "3"))  # 변환 요청 간격(초)


def get_with_retry(url: str, params: dict | None = None, tries: int = 4) -> requests.Response:
    """429(요청 과다)면 10초, 20초, 40초 기다렸다 재시도."""
    for attempt in range(tries):
        resp = requests.get(url, params=params, headers=nb.HEADERS, timeout=10)
        if resp.status_code != 429 or attempt == tries - 1:
            resp.raise_for_status()
            return resp
        wait = 10 * 2**attempt
        log.info("구글 429 응답, %d초 후 재시도", wait)
        time.sleep(wait)
    raise AssertionError("unreachable")


def decode_google_link(google_url: str) -> str:
    """news.google.com/rss/articles/<id> 를 실제 언론사 URL로 바꾼다.

    기사 페이지에서 서명(data-n-a-sg)과 타임스탬프(data-n-a-ts)를 읽고,
    구글 내부 batchexecute 엔드포인트에 넘겨 원문 URL을 받는다.
    """
    gid = urlparse(google_url).path.rstrip("/").split("/")[-1]
    page = get_with_retry(f"https://news.google.com/rss/articles/{gid}")
    node = BeautifulSoup(page.text, "html.parser").select_one("c-wiz > div[jscontroller]")
    if node is None or not node.get("data-n-a-sg"):
        raise ValueError("서명 정보를 찾지 못함")

    inner = (
        '["garturlreq",[["X","X",["X","X"],null,null,1,1,"US:en",null,1,null,null,null,null,null,0,1],'
        f'"X","X",1,[1,1,1],1,1,null,0,0,null,0],"{gid}",{node["data-n-a-ts"]},"{node["data-n-a-sg"]}"]'
    )
    resp = requests.post(
        "https://news.google.com/_/DotsSplashUi/data/batchexecute",
        headers={**nb.HEADERS, "Content-Type": "application/x-www-form-urlencoded;charset=UTF-8"},
        data={"f.req": json.dumps([[["Fbv4je", inner]]])},
        timeout=10,
    )
    resp.raise_for_status()
    return json.loads(json.loads(resp.text.split("\n\n")[1])[0][2])[1]


# ── 메인 ───────────────────────────────────────────────────────────────
def check_config() -> None:
    missing = [
        name for name, val in [
            ("TELEGRAM_BOT_TOKEN", nb.TELEGRAM_BOT_TOKEN),
            ("TELEGRAM_CHAT_ID / ALLOWED_CHAT_IDS", nb.TELEGRAM_CHAT_IDS),
        ] if not val
    ]
    if missing:
        sys.exit(f".env 에 다음 값이 필요합니다: {', '.join(missing)}")


_last_decode = 0.0


def resolve(article: Article) -> None:
    """구글 링크를 원문 URL로 바꾼다. 구글 차단 방지를 위해 요청 간격을 유지한다."""
    global _last_decode
    wait = DECODE_INTERVAL - (time.monotonic() - _last_decode)
    if wait > 0:
        time.sleep(wait)
    try:
        article.original_link = article.link = decode_google_link(article.link)
    finally:
        _last_decode = time.monotonic()


def main(dry_run: bool = False) -> None:
    if not dry_run:
        check_config()
    # 구글 링크는 묶기 전엔 원문 URL을 모르므로, 그룹 대표만 변환한다 (요청 수 절약)
    nb.run_pipeline(search_google_news(GOOGLE_QUERY, nb.DISPLAY), dry_run, resolve=resolve)


if __name__ == "__main__":
    main(dry_run="--dry-run" in sys.argv)
