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
# 제목·요약문에 이 중 하나라도 있어야 통과 (네이버 검색이 느슨하게 매칭하므로)
KEYWORDS = [k.strip() for k in os.getenv("NEWS_KEYWORDS", "한전,한국전력").split(",") if k.strip()]
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:1.5b")
MAX_BODY_CHARS = int(os.getenv("MAX_BODY_CHARS", "3000"))  # 초경량 모델 컨텍스트 보호
SENT_DB = Path(os.getenv("SENT_DB") or Path(__file__).with_name("sent_articles.json"))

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
    related: int = 0    # 하나로 묶인 비슷한 기사 수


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


def is_relevant(article: Article) -> bool:
    if not KEYWORDS:
        return True
    text = f"{article.title} {article.description}"
    return any(k in text for k in KEYWORDS)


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


def summarize(article: Article, attempts: int = 3) -> str:
    """초경량 모델이 한 줄로 몰아 쓰는 경우가 있어, 3줄이 나올 때까지 몇 번 재시도한다."""
    body = (article.body or article.description)[:MAX_BODY_CHARS]
    best = ""
    for i in range(attempts):
        resp = requests.post(
            f"{OLLAMA_URL}/api/generate",
            json={
                "model": OLLAMA_MODEL,
                "prompt": PROMPT_TEMPLATE.format(title=article.title, body=body),
                "stream": False,
                # 재시도 때는 온도를 올려 다른 출력이 나오게 한다
                "options": {"temperature": 0.2 + 0.3 * i, "num_ctx": 4096, "num_predict": 300},
            },
            timeout=180,
        )
        resp.raise_for_status()
        summary = normalize_summary(resp.json().get("response", ""))
        if summary.count("\n") > best.count("\n") or not best:
            best = summary
        if best.count("\n") >= 2:  # 3줄 확보
            break
    return best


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
        + (f"  ·  📎 비슷한 기사 {a.related}건" if a.related else "")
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
# sent_articles.json = {"links": [...보낸 원문 URL], "titles": [...보낸 제목]}
TITLE_SIMILARITY = float(os.getenv("TITLE_SIMILARITY", "0.3"))  # 0~1, 높을수록 덜 묶음
TITLE_MEMORY = int(os.getenv("TITLE_MEMORY", "200"))            # 비교에 쓸 최근 제목 수


def load_sent() -> dict[str, list[str]]:
    if not SENT_DB.exists():
        return {"links": [], "titles": []}
    data = json.loads(SENT_DB.read_text(encoding="utf-8"))
    if isinstance(data, list):  # 예전 형식(URL 목록) 호환
        return {"links": data, "titles": []}
    return {"links": data.get("links", []), "titles": data.get("titles", [])}


def save_sent(sent: dict[str, list[str]]) -> None:
    # 무한히 커지지 않게 최근 것만 유지 (추가 순서 = 시간 순)
    data = {"links": sent["links"][-1000:], "titles": sent["titles"][-TITLE_MEMORY:]}
    SENT_DB.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def title_bigrams(title: str) -> set[str]:
    """제목을 정규화해 글자 2-gram 집합으로 만든다.
    [말머리], 기호, 공백과 검색 키워드(모든 기사에 공통이라 유사도를 부풀림)는 뺀다."""
    t = re.sub(r"\[[^\]]*\]", "", title.lower())
    t = re.sub(r"[^0-9a-z가-힣]", "", t)
    for k in sorted(KEYWORDS, key=len, reverse=True):
        t = t.replace(k.lower(), "")
    return {t[i:i + 2] for i in range(len(t) - 1)}


def is_similar(a: set[str], b: set[str]) -> bool:
    """겹침 계수(교집합 / 작은 쪽 크기). 제목 길이 차이에 덜 민감하다."""
    if len(a) < 4 or len(b) < 4:
        return False
    return len(a & b) / min(len(a), len(b)) >= TITLE_SIMILARITY


def group_similar(articles: list[Article], sent_titles: list[str]) -> list[list[Article]]:
    """제목이 비슷한 기사끼리 묶는다. 이전 실행에서 이미 보낸 제목과 비슷하면 버린다.
    그룹 안 아무 기사와 비슷하면 같은 그룹 (A~B, B~C 이면 A·B·C 한 그룹)."""
    sent_bgs = [title_bigrams(t) for t in sent_titles]
    groups: list[list[Article]] = []
    group_bgs: list[list[set[str]]] = []
    skipped = 0
    for a in articles:
        bg = title_bigrams(a.title)
        if any(is_similar(bg, s) for s in sent_bgs):
            skipped += 1
            continue
        for g, gbs in zip(groups, group_bgs):
            if any(is_similar(bg, x) for x in gbs):
                g.append(a)
                gbs.append(bg)
                break
        else:
            groups.append([a])
            group_bgs.append([bg])
    if skipped:
        log.info("이전에 보낸 기사와 비슷해 제외: %d건", skipped)
    return groups


# ── 공통 파이프라인 ─────────────────────────────────────────────────────
def pub_ts(a: Article) -> float:
    try:
        return parsedate_to_datetime(a.pub_date).timestamp()
    except (TypeError, ValueError):
        return 0.0


def run_pipeline(articles: list[Article], dry_run: bool, resolve=None) -> None:
    """키워드 필터 → 비슷한 제목 묶기 → 그룹마다 1건 크롤링·요약·전송.

    resolve(article): 크롤링 전에 링크를 원문 URL로 바꿔야 할 때(구글) 쓰는 훅.
    대표 기사가 링크 변환·본문 추출·요약에 실패하면 같은 그룹의 다음 기사로 넘어간다.
    """
    sent = load_sent()
    sent_links = set(sent["links"])

    relevant = [a for a in articles if is_relevant(a)]
    fresh = [a for a in relevant if a.original_link not in sent_links]
    groups = group_similar(fresh, sent["titles"])
    log.info("검색 %d건 / 키워드 통과 %d건 / 신규 %d건 / 묶은 뒤 %d건",
             len(articles), len(relevant), len(fresh), len(groups))

    for g in groups:                        # 그룹 안에서 먼저 나온 기사(원 보도)부터 시도
        g.sort(key=pub_ts)
    groups.sort(key=lambda g: pub_ts(g[0]))  # 오래된 소식부터 보내서 채팅에서 시간순 정렬

    for group in groups:
        for a in group:
            if resolve:
                try:
                    resolve(a)
                except Exception as e:  # noqa: BLE001 — 링크 변환은 실패해도 다음 기사로
                    log.warning("링크 변환 실패 %s: %s", a.title, e)
                    continue
            if a.original_link in sent_links:   # 변환해 보니 이미 보낸 기사 → 이 소식은 처리됨
                break

            a.body = crawl_body(a)
            if not a.body and not a.description:
                log.warning("본문 추출 실패: %s", a.title)
                continue
            try:
                a.summary = summarize(a)
            except requests.RequestException as e:
                log.error("요약 실패 %s: %s", a.title, e)
                continue
            if not a.summary:
                continue

            a.related = len(group) - 1
            msg = format_message(a)
            if dry_run:
                print(msg, "\n" + "-" * 60)
            else:
                send_telegram(msg)
                # 그룹 전체를 보낸 것으로 기록 (구글 인코딩 링크는 변환 전이라 제외)
                links = {x.original_link for x in group} | {a.original_link}
                sent["links"].extend(l for l in links if "news.google.com" not in l)
                sent["titles"].extend(x.title for x in group)
                save_sent(sent)  # 소식마다 저장 → 중간에 죽어도 재전송 최소화
            log.info("완료: %s (비슷한 기사 %d건 묶음)", a.title, a.related)
            break
        else:
            log.warning("그룹 전체 처리 실패: %s", group[0].title)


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
    run_pipeline(search_news(QUERY, DISPLAY), dry_run)


if __name__ == "__main__":
    main(dry_run="--dry-run" in sys.argv)
