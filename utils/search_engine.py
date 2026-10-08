"""Web search backends used by the Search Agent.

The module exposes one small interface over four public search endpoints:

- Sina's site-search JSON endpoint for Chinese news;
- Wikipedia's MediaWiki API;
- Baidu web search;
- Bing web search.

The Sina and Wikipedia adapters use JSON endpoints. Baidu and Bing parse
public result pages, whose markup may change. No request is made on import.
Result rank is the 1-based position in one backend's raw list; Hit@K on
auto search uses the position in the final results array. All current text
is a search snippet, and Wikipedia edit timestamps are not publication dates.
retrieved_at is UTC; published_at keeps the source timezone if known and
otherwise carries no timezone offset.
"""

from __future__ import annotations

import json
import re
import threading
import time
from datetime import datetime, timezone
from typing import Any
from urllib.parse import quote, urljoin, urlsplit, urlunsplit

import requests
from bs4 import BeautifulSoup, Tag


BACKEND_NAMES = frozenset({"sina", "wikipedia", "baidu", "bing"})


class WebSearchEngine:
    """Return normalized text results from four web search backends."""

    # Shared by all instances so parallel agent replicas respect one host's pace.
    _host_locks: dict[str, threading.Lock] = {}
    _next_allowed: dict[str, float] = {}
    _rate_lock = threading.Lock()

    def __init__(
        self,
        *,
        top_k: int = 10,
        min_relevance_score: float = 0.55,
        timeout: float = 10.0,
        min_request_interval: float = 3.0,
        max_text_chars: int = 1200,
        user_agent: str = "SearchAgent/0.1 (research evaluation)",
        session: requests.Session | None = None,
    ) -> None:
        if top_k < 1:
            raise ValueError("top_k must be positive")
        if not 0 <= min_relevance_score <= 1:
            raise ValueError("min_relevance_score must be between 0 and 1")
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        if min_request_interval < 0:
            raise ValueError("min_request_interval cannot be negative")
        if max_text_chars < 1:
            raise ValueError("max_text_chars must be positive")

        self.top_k = top_k
        self.min_relevance_score = min_relevance_score
        self.timeout = timeout
        self.min_request_interval = min_request_interval
        self.max_text_chars = max_text_chars
        self.session = session or requests.Session()
        self.session.headers.update(
            {
                "User-Agent": user_agent,
                "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
            }
        )

    def search(self, query: str, backend: str = "auto") -> dict[str, Any]:
        """Search one backend, or try topic-aware backends until results are relevant."""

        query = self._clean_query(query)
        if not query:
            return self._invalid_query_response(query, backend)
        if backend != "auto":
            return self.search_backend(query, backend)

        # Match the first backend to the query's topic. A weak/empty result
        # triggers the next backend; keep only the best backend's ranked list.
        chinese = self._contains_cjk(query)
        news_query = self._is_news_query(query)
        if chinese:
            backends = ("sina", "bing") if news_query else (
                "wikipedia", "bing"
            )
        else:
            backends = ("bing", "wikipedia") if news_query else (
                "wikipedia", "bing"
            )

        attempts = []
        best_results: list[dict[str, Any]] = []
        best_backend = None
        best_score = -1.0
        for candidate in backends:
            response = self.search_backend(query, candidate)
            score = self._relevance_score(query, response["results"])
            attempt = self._attempt_summary(response)
            attempt["relevance_score"] = round(score, 3)
            attempts.append(attempt)
            if response["results"] and score > best_score:
                best_results = response["results"]
                best_backend = candidate
                best_score = score
            if score >= self.min_relevance_score:
                break

        return {
            "query": query,
            "backend": "auto",
            "selected_backend": best_backend,
            "results": best_results,
            "attempts": attempts,
        }

    @staticmethod
    def _is_news_query(query: str) -> bool:
        """Spot explicit time/news intent without treating every Web query as news."""

        if re.search(r"(?:19|20)\d{2}|\d{1,2}月|\d{1,2}日", query):
            return True
        if WebSearchEngine._contains_cjk(query):
            return any(word in query for word in (
                "新闻", "最新", "近日", "近期", "今天", "昨天", "目前",
                "发布", "宣布", "报道", "发生", "举行", "获奖", "去世",
                "何时", "什么时候", "哪一年", "几月", "日期",
            ))
        return bool(re.search(
            r"\b(news|latest|recent|today|yesterday|current|announced|"
            r"released|reported|election|died|when)\b",
            query,
            flags=re.IGNORECASE,
        ))

    @staticmethod
    def _relevance_score(query: str, results: list[dict[str, Any]]) -> float:
        """Cheap lexical coverage of query terms in the first five hits."""

        # Remove question phrasing so “量子纠缠是什么” matches “量子纠缠”.
        # Numbers/dates remain exact-match terms.
        normalized = re.sub(
            r"是什么|什么是|为什么|怎么样|请问|如何|多少|哪一年|什么时候|何时|"
            r"\b(?:what|when|where|who|why|how|is|are|the|a|an|of|in|on|for)\b",
            " ",
            query.lower(),
        )
        terms: set[str] = set()
        for token in re.findall(r"[a-z0-9]+|[\u3400-\u9fff]+", normalized):
            if WebSearchEngine._contains_cjk(token):
                terms.update(
                    token[index : index + 2]
                    for index in range(max(1, len(token) - 1))
                )
            elif len(token) > 1:
                terms.add(token)
        if not terms:
            return 0.0

        best = 0.0
        for rank, result in enumerate(results[:5]):
            title = str(result.get("title") or "").lower()
            text = str(result.get("text") or "").lower()
            title_hits = sum(term in title for term in terms) / len(terms)
            all_hits = sum(term in title or term in text for term in terms) / len(terms)
            score = (0.7 * title_hits + 0.3 * all_hits) / (1 + 0.08 * rank)
            best = max(best, score)
        return best

    def search_backend(self, query: str, backend: str) -> dict[str, Any]:
        """Dispatch a query to one explicitly selected backend."""

        query = self._clean_query(query)
        if backend not in BACKEND_NAMES:
            return {
                "query": query,
                "backend": backend,
                "results": [],
                "status": "error",
                "error": f"unknown backend: {backend}",
            }
        if not query:
            return self._invalid_query_response(query, backend)

        return getattr(self, f"search_{backend}")(query)

    def search_sina(self, query: str) -> dict[str, Any]:
        """Search Sina's news index through the endpoint used by its site."""

        query = self._clean_query(query)
        if not query:
            return self._invalid_query_response(query, "sina")
        rate_limit_retries = 0
        try:
            # Retry a 429 once; _get applies the shared host interval before it.
            for retry in range(2):
                try:
                    response = self._get(
                        "https://search.sina.com.cn/api/news",
                        params={
                            "q": query,
                            "tp": "news",
                            "sort": 0,
                            "page": 1,
                            "size": self.top_k,
                            "from": "search_result",
                        },
                    )
                    break
                except requests.HTTPError as exc:
                    if (
                        exc.response is None
                        or exc.response.status_code != 429
                        or retry == 1
                    ):
                        raise
                    rate_limit_retries = 1
            retrieved_at = self._utc_now()
            payload = response.json()
            if payload.get("code") != 0:
                raise ValueError(f"Sina API: {payload.get('message', 'unknown error')}")
            matches = payload.get("data", {}).get("list", [])
            if not isinstance(matches, list):
                raise ValueError("Sina API returned an invalid result list")
            results = []
            for rank, match in enumerate(matches, start=1):
                if not isinstance(match, dict):
                    continue
                item = self._make_result(
                    title=str(match.get("title") or ""),
                    url=str(match.get("url") or ""),
                    text=str(match.get("searchSummary") or match.get("intro") or ""),
                    backend="sina",
                    rank=rank,
                    published_at=self._sina_published_at(match),
                    retrieved_at=retrieved_at,
                )
                if item:
                    results.append(item)
                if len(results) == self.top_k:
                    break
            result = self._success_response(query, "sina", results)
            result["rate_limit_retries"] = rate_limit_retries
            return result
        except (requests.RequestException, ValueError) as exc:
            result = self._error_response(query, "sina", exc)
            result["rate_limit_retries"] = rate_limit_retries
            return result

    def search_wikipedia(
        self,
        query: str,
        language: str | None = None,
    ) -> dict[str, Any]:
        """Search Wikipedia, trying Wikimedia's API host if the wiki is unreachable."""

        query = self._clean_query(query)
        if not query:
            return self._invalid_query_response(query, "wikipedia")
        language = language or ("zh" if self._contains_cjk(query) else "en")
        if language not in {"zh", "en"}:
            return self._error_response(
                query,
                "wikipedia",
                ValueError("Wikipedia language must be 'zh' or 'en'"),
            )

        endpoints = (
            (
                f"https://{language}.wikipedia.org/w/api.php",
                {
                    "action": "query",
                    "format": "json",
                    "formatversion": 2,
                    "list": "search",
                    "srsearch": query,
                    "srlimit": self.top_k,
                    "srprop": "snippet|timestamp",
                    "utf8": 1,
                },
                "action",
            ),
            (
                f"https://api.wikimedia.org/core/v1/wikipedia/{language}/search/page",
                {"q": query, "limit": self.top_k},
                "rest",
            ),
        )
        errors = []
        for url, params, api_type in endpoints:
            try:
                response = self._get(url, params=params)
                retrieved_at = self._utc_now()
                payload = response.json()
                if not isinstance(payload, dict):
                    raise ValueError("Wikipedia API returned an invalid response")
                if "error" in payload:
                    raise ValueError(f"Wikipedia API: {payload['error']}")
                matches = (
                    payload.get("query", {}).get("search", [])
                    if api_type == "action"
                    else payload.get("pages", [])
                )
                if not isinstance(matches, list):
                    raise ValueError("Wikipedia API returned an invalid result list")

                results = []
                for rank, match in enumerate(matches[: self.top_k], start=1):
                    if not isinstance(match, dict):
                        continue
                    title = str(match.get("title") or "")
                    page_key = str(match.get("key") or title.replace(" ", "_"))
                    item = self._make_result(
                        title=title,
                        url=f"https://{language}.wikipedia.org/wiki/"
                        f"{quote(page_key, safe='()_-')}",
                        text=str(match.get("snippet") or match.get("excerpt") or ""),
                        backend="wikipedia",
                        rank=rank,
                        published_at=None,
                        retrieved_at=retrieved_at,
                    )
                    if item:
                        results.append(item)
                return self._success_response(query, "wikipedia", results)
            except (requests.RequestException, ValueError, TypeError) as exc:
                errors.append(f"{urlsplit(url).hostname}: {type(exc).__name__}: {exc}")

        return self._error_response(query, "wikipedia", RuntimeError("; ".join(errors)))

    def search_baidu(self, query: str) -> dict[str, Any]:
        """Search Baidu's mobile result page, reporting CAPTCHA as blocked."""

        query = self._clean_query(query)
        if not query:
            return self._invalid_query_response(query, "baidu")
        try:
            response = self._get(
                "https://m.baidu.com/s",
                params={"word": query},
            )
            retrieved_at = self._utc_now()
            if "wappass.baidu.com" in (urlsplit(response.url).hostname or ""):
                return self._blocked_response(query, "baidu", "Baidu CAPTCHA required")
            soup = BeautifulSoup(response.text, "html.parser")
            page_title = soup.title.get_text(" ", strip=True) if soup.title else ""
            if "安全验证" in page_title or "验证码" in page_title:
                return self._blocked_response(query, "baidu", "Baidu CAPTCHA required")
            results = []
            seen_urls: set[str] = set()
            for rank, container in enumerate(soup.select("div.result"), start=1):
                link = container.select_one("h3 a[href], h2 a[href]")
                if link is None:
                    continue
                target = ""
                try:
                    target = (
                        json.loads(container.get("data-log") or "{}").get("mu") or ""
                    )
                except (TypeError, ValueError):
                    pass
                target = target or container.get("mu") or link.get("href") or ""
                item = self._make_result(
                    title=link.get_text(" ", strip=True),
                    url=urljoin(response.url, str(target)),
                    text=self._first_text(
                        container, (".c-abstract", ".c-line-clamp", "p")
                    )
                    or container.get_text(" ", strip=True),
                    backend="baidu",
                    rank=rank,
                    published_at=None,
                    retrieved_at=retrieved_at,
                )
                if item:
                    canonical_url = self._canonical_url(item["url"])
                    if canonical_url in seen_urls:
                        continue
                    seen_urls.add(canonical_url)
                    results.append(item)
                if len(results) == self.top_k:
                    break
            return self._success_response(query, "baidu", results)
        except (requests.RequestException, ValueError) as exc:
            return self._error_response(query, "baidu", exc)

    def search_bing(self, query: str) -> dict[str, Any]:
        """Search Bing and parse its HTML result page."""

        query = self._clean_query(query)
        if not query:
            return self._invalid_query_response(query, "bing")
        chinese = self._contains_cjk(query)
        try:
            response = self._get(
                "https://www.bing.com/search",
                params={
                    "q": query,
                    "count": self.top_k,
                    "setlang": "zh-Hans" if chinese else "en-US",
                    "mkt": "zh-CN" if chinese else "en-US",
                },
            )
            retrieved_at = self._utc_now()
            soup = BeautifulSoup(response.text, "html.parser")
            results = []
            seen_urls: set[str] = set()
            for rank, container in enumerate(soup.select("li.b_algo"), start=1):
                link = container.select_one("h2 a[href]")
                if link is None:
                    continue
                item = self._make_result(
                    title=link.get_text(" ", strip=True),
                    url=urljoin(response.url, str(link.get("href") or "")),
                    text=self._first_text(container, (".b_caption p", "p")),
                    backend="bing",
                    rank=rank,
                    published_at=None,
                    retrieved_at=retrieved_at,
                )
                if item is None:
                    continue
                canonical_url = self._canonical_url(item["url"])
                if canonical_url in seen_urls:
                    continue
                seen_urls.add(canonical_url)
                results.append(item)
                if len(results) == self.top_k:
                    break
            return self._success_response(query, "bing", results)
        except (requests.RequestException, ValueError) as exc:
            return self._error_response(query, "bing", exc)

    def _get(self, url: str, params: dict[str, Any]) -> requests.Response:
        host = urlsplit(url).hostname or url
        with self._rate_lock:
            host_lock = self._host_locks.setdefault(host, threading.Lock())
        with host_lock:
            # Requests timeout bounds socket inactivity, not total wall-clock time.
            delay = self._next_allowed.get(host, 0.0) - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            try:
                response = self.session.get(url, params=params, timeout=self.timeout)
                response.raise_for_status()
                return response
            finally:
                # Space requests even when a backend times out or rejects us.
                self._next_allowed[host] = time.monotonic() + self.min_request_interval

    def _make_result(
        self,
        *,
        title: str,
        url: str,
        text: str,
        backend: str,
        rank: int,
        published_at: str | None,
        retrieved_at: str,
    ) -> dict[str, Any] | None:
        title = self._plain_text(title)
        url = url.strip()
        if not title or not url.startswith(("http://", "https://")):
            return None
        plain_text = self._plain_text(text)
        return {
            "title": title,
            "url": url,
            "text": self._truncate(plain_text),
            "backend": backend,
            "rank": rank,
            "published_at": published_at,
            "retrieved_at": retrieved_at,
            "text_type": "snippet",
            "text_truncated": len(plain_text) > self.max_text_chars,
        }

    @staticmethod
    def _utc_now() -> str:
        return (
            datetime.now(timezone.utc)
            .isoformat(timespec="milliseconds")
            .replace("+00:00", "Z")
        )

    @staticmethod
    def _sina_published_at(match: dict[str, Any]) -> str | None:
        timestamp = match.get("ctime")
        if (
            isinstance(timestamp, (int, float))
            and not isinstance(timestamp, bool)
            and timestamp > 0
        ):
            try:
                return (
                    datetime.fromtimestamp(timestamp, timezone.utc)
                    .isoformat(timespec="seconds")
                    .replace("+00:00", "Z")
                )
            except (OverflowError, OSError, ValueError):
                pass
        for field in ("dataTime", "time"):
            value = match.get(field)
            if isinstance(value, str):
                value = value.strip()
                if re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
                    try:
                        datetime.strptime(value, "%Y-%m-%d")
                        return value
                    except ValueError:
                        continue
                try:
                    # Preserve an unknown timezone as unknown; do not add an offset.
                    return datetime.fromisoformat(value).isoformat(timespec="seconds")
                except ValueError:
                    continue
        return None

    @staticmethod
    def _first_text(container: Tag, selectors: tuple[str, ...]) -> str:
        for selector in selectors:
            element = container.select_one(selector)
            if element is not None:
                return element.get_text(" ", strip=True)
        return ""

    def _truncate(self, text: str) -> str:
        if len(text) <= self.max_text_chars:
            return text
        return text[: self.max_text_chars].rstrip() + "…"

    @staticmethod
    def _clean_query(query: Any) -> str:
        return query.strip() if isinstance(query, str) else ""

    @staticmethod
    def _contains_cjk(text: str) -> bool:
        return bool(re.search(r"[\u3400-\u9fff]", text))

    @staticmethod
    def _plain_text(value: str) -> str:
        text = BeautifulSoup(value, "html.parser").get_text(" ", strip=True)
        return re.sub(r"\s+", " ", text).strip()

    @staticmethod
    def _canonical_url(url: str) -> str:
        parts = urlsplit(url)
        return urlunsplit(
            (
                parts.scheme.lower(),
                parts.netloc.lower(),
                parts.path.rstrip("/") or "/",
                parts.query,
                "",
            )
        )

    @staticmethod
    def _attempt_summary(response: dict[str, Any]) -> dict[str, Any]:
        summary = {
            "backend": response["backend"],
            "status": response["status"],
            "result_count": len(response["results"]),
        }
        if "error" in response:
            summary["error"] = response["error"]
        if "rate_limit_retries" in response:
            summary["rate_limit_retries"] = response["rate_limit_retries"]
        return summary

    @staticmethod
    def _success_response(
        query: str,
        backend: str,
        results: list[dict[str, Any]],
    ) -> dict[str, Any]:
        return {
            "query": query,
            "backend": backend,
            "results": results,
            "status": "ok" if results else "empty",
        }

    @staticmethod
    def _invalid_query_response(query: str, backend: str) -> dict[str, Any]:
        return {
            "query": query,
            "backend": backend,
            "results": [],
            "status": "invalid_query",
            "error": "query must be a non-empty string",
        }

    @staticmethod
    def _blocked_response(query: str, backend: str, reason: str) -> dict[str, Any]:
        return {
            "query": query,
            "backend": backend,
            "results": [],
            "status": "blocked",
            "error": reason,
        }

    @staticmethod
    def _error_response(
        query: str,
        backend: str,
        error: Exception,
    ) -> dict[str, Any]:
        return {
            "query": query,
            "backend": backend,
            "results": [],
            "status": "error",
            "error": f"{type(error).__name__}: {error}",
        }


if __name__ == "__main__":
    # Four manual examples. Running this file sends live HTTP requests.
    engine = WebSearchEngine(top_k=3)
    examples = [
        ("sina", "世卫组织 新冠疫苗 2021年1月8日"),
        ("wikipedia", "Nelson Mandela"),
        ("baidu", "2024年巴黎奥运会"),
        ("bing", "OpenAI GPT-4"),
    ]
    for example_backend, example_query in examples:
        print(f"\n=== {example_backend}: {example_query} ===")
        print(
            json.dumps(
                engine.search_backend(example_query, example_backend),
                ensure_ascii=False,
                indent=2,
            )
        )
