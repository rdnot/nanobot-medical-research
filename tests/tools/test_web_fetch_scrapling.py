"""Tests for the scrapling branch's browser tier and page heuristics."""

from __future__ import annotations

import json
import socket
import sys
import types
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch
from urllib.request import getproxies_environment

import httpx
import pytest

from nanobot.agent.tools import web as web_module
from nanobot.agent.tools.registry import is_tool_error_result
from nanobot.agent.tools.web import (
    WebFetchTool,
    WebSearchConfig,
    WebSearchTool,
    _has_pubmed_article_content,
    _is_cloudflare_protected,
    _is_content_sufficient,
    _is_recaptcha_challenge,
)

_HTML = "<html><head><title>T</title></head><body><p>Hello world</p></body></html>"
_PROXY_ENV_VARS = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy")


@pytest.fixture(autouse=True)
def _clear_proxy_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (*_PROXY_ENV_VARS, "NO_PROXY", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("nanobot.security.network.getproxies", getproxies_environment)


def _fake_resolve_public(hostname, port, family=0, type_=0, proto=0, flags=0):
    return [(socket.AF_INET, socket.SOCK_STREAM, 0, "", ("93.184.216.34", 0))]


# ---------------------------------------------------------------------------
# heuristics
# ---------------------------------------------------------------------------


def test_small_non_html_payloads_are_sufficient():
    assert _is_content_sufficient(b'{"esummaryresult": []}', "https://eutils.ncbi.nlm.nih.gov/x", "application/json")
    assert _is_content_sufficient(b"<rss/>", "https://x.example/feed", "application/rss+xml")
    assert _is_content_sufficient(b"%PDF-1.4", "https://x.example/a.pdf", "application/pdf")
    assert _is_content_sufficient(b"plain text", "https://x.example/robots.txt", "text/plain")
    # No content-type and no HTML markers: treat as data, not as a shell.
    assert _is_content_sufficient(b'{"a": 1}', "https://x.example/api", "")


def test_small_real_html_page_is_sufficient():
    page = "<html><body>" + "<p>Real sentence here.</p>" * 30 + "</body></html>"
    assert _is_content_sufficient(page.encode(), "https://x.example/page", "text/html")


def test_small_script_only_shell_is_insufficient():
    shell = '<html><head><script src="app.js"></script></head><body><div id="root"></div></body></html>'
    assert not _is_content_sufficient(shell.encode(), "https://x.example/app", "text/html")
    sparse = "<html><body><script>boot()</script><p>hi</p></body></html>"
    assert not _is_content_sufficient(sparse.encode(), "https://x.example/app", "text/html")


def test_cloudflare_and_javascript_walls_are_insufficient():
    cf = ("<html><title>Just a moment...</title>" + "x" * 9000 + "</html>").encode()
    assert not _is_content_sufficient(cf, "https://x.example/", "text/html")
    assert _is_cloudflare_protected(cf)
    beacon = ("<html><script src='/cdn-cgi/challenge-platform/scripts/jsd/main.js'></script>"
              + "<p>real</p>" * 2000 + "</html>").encode()
    assert not _is_cloudflare_protected(beacon)
    js_wall = ("<html><body>Please enable JavaScript to continue" + "x" * 9000 + "</body></html>").encode()
    assert not _is_content_sufficient(js_wall, "https://x.example/", "text/html")


def test_ncbi_bookshelf_banner_is_not_a_shell():
    page = ("<html><body>This site requires JavaScript<p>StatPearls</p>" + "x" * 9000 + "</body></html>").encode()
    assert _is_content_sufficient(page, "https://www.ncbi.nlm.nih.gov/books/NBK1/", "text/html")


def test_pubmed_markers():
    challenge = b"<html>Checking your browser <script src='recaptcha/enterprise.js'></script></html>"
    assert _is_recaptcha_challenge(challenge)
    assert not _has_pubmed_article_content(challenge)
    article = b'<html><body><div id="main-content"><section class="abstract">x</section></div></body></html>'
    assert _has_pubmed_article_content(article)
    assert not _has_pubmed_article_content(b"<html><title>only</title></html>")


def test_pubmed_article_without_known_markers_is_accepted_by_visible_text():
    # Current PMC markup carries none of the legacy markers; a real article is
    # recognised by its amount of visible prose instead of exact HTML hooks.
    body = "".join(f"<p>Pneumonia paragraph {i} with clinical detail and findings.</p>" for i in range(80))
    page = f"<html><head><title>Pneumonia - PMC</title></head><body><main>{body}</main></body></html>".encode()
    assert _has_pubmed_article_content(page)

    shell = (
        "<html><head><title>Pneumonia - PMC</title><script src='app.js'></script></head>"
        "<body><div id='root'></div></body></html>"
    ).encode()
    assert not _has_pubmed_article_content(shell)


def test_ncbi_cookie_proof_of_work_shell_is_a_challenge():
    shell = (
        "<html><head><title>PMC</title></head><body><p>Cookies must be enabled to use this site.</p>"
        "<script>/* proof of work */</script></body></html>"
    ).encode()
    assert _is_recaptcha_challenge(shell)
    assert not _has_pubmed_article_content(shell)
    # A long real article that merely mentions cookies is not a challenge.
    article = ("<html><body>" + "<p>Cookies must be enabled is a phrase in this methods text.</p>" * 400 + "</body></html>").encode()
    assert not _is_recaptcha_challenge(article)
    assert _has_pubmed_article_content(article)


def test_reddit_pages_need_content_markers():
    # New reddit render: actual shreddit post/comment ELEMENTS.
    shreddit = "<html><body><shreddit-post>post</shreddit-post><shreddit-comment>comment</shreddit-comment></body></html>"
    assert _is_content_sufficient(shreddit.encode(), "https://www.reddit.com/r/x/comments/1/", "text/html")
    old_thread = "<html><body><div class='commentarea'><div class='usertext-body'>comment</div></div></body></html>"
    assert _is_content_sufficient(old_thread.encode(), "https://old.reddit.com/r/x/comments/1/", "text/html")
    listing = "<html><body><div id='siteTable_t3_1'>post</div></body></html>"
    assert _is_content_sufficient(listing.encode(), "https://old.reddit.com/r/x/", "text/html")
    # Regression (live, Nov 2026): when reddit gates the IP, old.reddit 302s to
    # a 200 "welcome to reddit" page (~330 KB) whose CSS references
    # shreddit-post inside selectors (":has(shreddit-post[hidden])") and whose
    # chrome carries shreddit-app/faceplate-tracker. Markers must be matched
    # against markup only, in element syntax — the CSS text must not count.
    welcome = (
        "<html><head><style>"
        ".x:has(shreddit-post[hidden]) .perspectives-comment-list{display:none}"
        ".commentarea{color:red} .usertext-body{margin:0}"
        "</style></head><body><shreddit-app></shreddit-app>"
        "<faceplate-tracker></faceplate-tracker>"
        + "<a href='/login'>log in</a>" * 400
        + "</body></html>"
    ).encode()
    assert not _is_content_sufficient(welcome, "https://old.reddit.com/r/x/comments/1/", "text/html")
    assert not _is_content_sufficient(welcome, "https://www.reddit.com/r/x/comments/1/", "text/html")
    # Login/nag wall without any shell markers — insufficient however big.
    wall = ("<html><body><div class='header'>reddit</div>"
            + "<a href='/login'>log in to continue</a>" * 400 + "</body></html>").encode()
    assert not _is_content_sufficient(wall, "https://old.reddit.com/r/x/comments/1/", "text/html")
    # Marker-less shell (the old id="comment-tree" case) is still insufficient.
    shell = b"<html><body><div id='comment-tree'></div></body></html>"
    assert not _is_content_sufficient(shell, "https://www.reddit.com/r/x/comments/1/", "text/html")
    # JSON payloads never need a browser; empty bodies are never sufficient
    # (reddit's 302 hop returns an empty body with no content-type).
    assert _is_content_sufficient(b'{"kind": "Listing"}', "https://www.reddit.com/x.json", "application/json")
    assert not _is_content_sufficient(b"", "https://old.reddit.com/r/x/", "")
    assert not _is_content_sufficient(b"   ", "https://old.reddit.com/r/x/", "")
    # The gate is host-based: a non-reddit URL that merely mentions reddit.com
    # in its path is not reddit-gated.
    other = ("<html><body>" + "<p>Unrelated article text here.</p>" * 300 + "</body></html>").encode()
    assert _is_content_sufficient(other, "https://example.com/reddit.com/thread", "text/html")


# ---------------------------------------------------------------------------
# browser tier
# ---------------------------------------------------------------------------


class _FakePage:
    def __init__(self, html: str, status: int = 200, headers: dict[str, str] | None = None, dom: str | None = None):
        self.html_content = html
        self.status = status
        self.dom = dom  # live DOM the page action sees, when different from html_content
        if headers is not None:
            self.headers = headers


class _FakeBrowserPage:
    """Minimal Playwright-page stand-in for page actions."""

    def __init__(self, dom: str):
        self._dom = dom

    async def content(self) -> str:
        return self._dom

    async def wait_for_timeout(self, ms: int) -> None:
        return None


def _install_fake_scrapling(monkeypatch, pages: list[Any], calls: list[dict[str, Any]]) -> None:
    class AsyncStealthySession:
        def __init__(self, **kwargs):
            calls.append({"session": kwargs})

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def fetch(self, **kwargs):
            calls.append({"fetch": kwargs})
            page = pages.pop(0)
            if isinstance(page, Exception):
                raise page
            action = kwargs.get("page_action")
            if action is not None and getattr(page, "dom", None) is not None:
                await action(_FakeBrowserPage(page.dom))
            return page

    fetchers = types.ModuleType("scrapling.fetchers")
    fetchers.AsyncStealthySession = AsyncStealthySession  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "scrapling", types.ModuleType("scrapling"))
    monkeypatch.setitem(sys.modules, "scrapling.fetchers", fetchers)
    monkeypatch.setattr(web_module, "SCRAPLING_AVAILABLE", True)


@pytest.mark.asyncio
async def test_browser_tier_serves_generic_js_shell_site(monkeypatch):
    """Regression: the browser tier must work for non-NCBI URLs (no page action)."""
    calls: list[dict[str, Any]] = []
    rendered = "<html><body>" + "<p>Rendered comment text.</p>" * 50 + "</body></html>"
    _install_fake_scrapling(monkeypatch, [_FakePage(rendered)], calls)

    async def _curl_shell(url, proxy, user_agent):
        shell = '<html><head><script src="a.js"></script></head><body><div id="root"></div></body></html>'
        return shell.encode(), {"content-type": "text/html"}, 200, "curl_cffi"

    async def _unexpected_httpx(*a, **kw):
        raise AssertionError("httpx tier must not run when the browser tier succeeds")

    monkeypatch.setattr(web_module, "_fetch_curl_cffi", _curl_shell)
    monkeypatch.setattr(web_module, "_fetch_httpx", _unexpected_httpx)

    content, headers, status, fetcher = await web_module._fetch_raw("https://spa.example/thread")

    assert fetcher == "scrapling" and status == 200
    assert b"Rendered comment text." in content
    assert headers["content-type"].startswith("text/html")
    fetch_call = next(c["fetch"] for c in calls if "fetch" in c)
    assert callable(fetch_call["page_action"])  # DOM capture runs for every site
    assert fetch_call["network_idle"] is False
    assert fetch_call["load_dom"] is True  # Scrapling 0.5.4 defaults to DOMContentLoaded only
    assert calls[0]["session"]["solve_cloudflare"] is False


@pytest.mark.asyncio
async def test_browser_tier_uses_real_headers_and_pubmed_action(monkeypatch):
    calls: list[dict[str, Any]] = []
    article = '<html><body><div id="main-content"><section class="abstract">Abstract.</section></div></body></html>'
    _install_fake_scrapling(monkeypatch, [_FakePage(article, headers={"Content-Type": "text/html; charset=utf-8"})], calls)

    async def _unexpected_curl(url, proxy, user_agent):
        raise AssertionError("curl_cffi tier must be skipped for PubMed")

    monkeypatch.setattr(web_module, "_fetch_curl_cffi", _unexpected_curl)

    content, headers, status, fetcher = await web_module._fetch_raw("https://pmc.ncbi.nlm.nih.gov/articles/PMC1/")

    assert fetcher == "scrapling"
    assert headers == {"content-type": "text/html; charset=utf-8"}
    fetch_call = next(c["fetch"] for c in calls if "fetch" in c)
    assert callable(fetch_call["page_action"])


@pytest.mark.asyncio
async def test_browser_tier_retries_pubmed_shell_then_falls_to_httpx(monkeypatch):
    calls: list[dict[str, Any]] = []
    shell = _FakePage("<html><title>only a title</title></html>")
    _install_fake_scrapling(monkeypatch, [shell, shell], calls)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "text/html"}, content=b"<html>fallback</html>", request=request)

    monkeypatch.setattr(web_module, "PinnedDNSAsyncTransport", lambda: httpx.MockTransport(handler))
    with patch("nanobot.security.network.socket.getaddrinfo", _fake_resolve_public):
        content, _headers, _status, fetcher = await web_module._fetch_raw("https://pubmed.ncbi.nlm.nih.gov/123/")

    assert fetcher == "httpx" and content == b"<html>fallback</html>"
    assert len([c for c in calls if "fetch" in c]) == 2


@pytest.mark.asyncio
async def test_browser_tier_enables_cloudflare_solver_and_rejects_unsolved_page(monkeypatch):
    calls: list[dict[str, Any]] = []
    cf_html = "<html><title>Just a moment...</title>" + "x" * 9000 + "</html>"
    _install_fake_scrapling(monkeypatch, [_FakePage(cf_html)], calls)

    async def _curl_cf(url, proxy, user_agent):
        return cf_html.encode(), {"content-type": "text/html"}, 403, "curl_cffi"

    async def _httpx(url, proxy, user_agent):
        return b"<html>plain</html>", {"content-type": "text/html"}, 200, "httpx"

    monkeypatch.setattr(web_module, "_fetch_curl_cffi", _curl_cf)
    monkeypatch.setattr(web_module, "_fetch_httpx", _httpx)

    _content, _headers, _status, fetcher = await web_module._fetch_raw("https://cf.example/")

    assert calls[0]["session"]["solve_cloudflare"] is True
    assert fetcher == "httpx"


@pytest.mark.asyncio
async def test_browser_tier_skipped_when_scrapling_missing(monkeypatch):
    monkeypatch.setattr(web_module, "SCRAPLING_AVAILABLE", False)

    async def _curl_none(url, proxy, user_agent):
        return None

    async def _httpx(url, proxy, user_agent):
        return b"<html>plain</html>", {"content-type": "text/html"}, 200, "httpx"

    monkeypatch.setattr(web_module, "_fetch_curl_cffi", _curl_none)
    monkeypatch.setattr(web_module, "_fetch_httpx", _httpx)
    _c, _h, _s, fetcher = await web_module._fetch_raw("https://www.reddit.com/r/x/comments/1/")
    assert fetcher == "httpx"


@pytest.mark.asyncio
async def test_browser_tier_honors_no_proxy_with_shared_proxy(monkeypatch):
    """Chromium ignores NO_PROXY, so the browser tier applies upstream's shared-proxy
    routing itself: NO_PROXY hosts (and their subdomains) launch without the proxy."""

    async def _unexpected_curl(url, proxy, user_agent):
        raise AssertionError("curl_cffi tier must be skipped for PMC")

    monkeypatch.setattr(web_module, "_fetch_curl_cffi", _unexpected_curl)
    article = '<html><body><div id="main-content"><section class="abstract">Abstract.</section></div></body></html>'
    url = "https://pmc.ncbi.nlm.nih.gov/articles/PMC1/"
    shared = "http://shared.example:7890"
    cases = [
        ("", shared),
        ("example.com", shared),
        ("nih.gov", None),
        (".nlm.nih.gov", None),
        ("*.nlm.nih.gov", None),  # upstream ProxyRoutes wildcard rule
        ("pmc.ncbi.nlm.nih.gov:8443", shared),  # port rules only match that port
        ("http://pmc.ncbi.nlm.nih.gov", shared),  # scheme rules only match that scheme
        ("lm.nih.gov", shared),  # suffix match needs a label boundary
        ("example.com, *", None),
        ("https://pmc.ncbi.nlm.nih.gov", None),
    ]
    for no_proxy, expected in cases:
        calls: list[dict[str, Any]] = []
        _install_fake_scrapling(monkeypatch, [_FakePage(article)], calls)
        monkeypatch.setenv("NO_PROXY", no_proxy)
        _c, _h, _s, fetcher = await web_module._fetch_raw(url, proxy=shared)
        assert fetcher == "scrapling"
        assert calls[0]["session"]["proxy"] == expected, no_proxy

    monkeypatch.setenv("NO_PROXY", "*")
    assert web_module._browser_proxy(url, None) is None

    # FORK: without a shared proxy the browser follows the environment proxy too,
    # matching the route the SSRF check trusts for DNS.
    monkeypatch.setenv("HTTPS_PROXY", "http://env.example:8080")
    monkeypatch.setenv("NO_PROXY", "")
    assert web_module._browser_proxy(url, None) == "http://env.example:8080"
    monkeypatch.setenv("NO_PROXY", "nih.gov")
    assert web_module._browser_proxy(url, None) is None


# ---------------------------------------------------------------------------
# execute() integration
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_execute_unwraps_reddit_json_rendered_by_browser(monkeypatch):
    payload = [{"kind": "Listing", "data": {"children": [{"data": {
        "subreddit": "medicine", "author": "a", "score": 3, "title": "Sepsis bundle", "selftext": "Body text", "is_self": True,
    }}]}}, {"kind": "Listing", "data": {"children": []}}]
    wrapped = "<html><body><pre>" + json.dumps(payload).replace("<", "&lt;") + "</pre></body></html>"

    async def _fake(url, proxy=None, user_agent=None):
        return wrapped.encode(), {"content-type": "text/html; charset=utf-8"}, 200, "scrapling"

    monkeypatch.setattr(web_module, "_fetch_raw", _fake)
    result = await WebFetchTool().execute(url="https://www.reddit.com/r/medicine/comments/1/x/.json")
    data = json.loads(result)
    assert not is_tool_error_result(result)
    assert data["extractor"] == "reddit"
    assert "Title: Sepsis bundle" in data["text"]


@pytest.mark.asyncio
async def test_execute_pmc_shell_uses_jina_fallback(monkeypatch):
    async def _fake(url, proxy=None, user_agent=None):
        return b"<html><title>only</title></html>", {"content-type": "text/html"}, 200, "httpx"

    monkeypatch.setattr(web_module, "_fetch_raw", _fake)
    tool = WebFetchTool()
    jina = AsyncMock(return_value=json.dumps({"extractor": "jina", "text": "article"}))
    monkeypatch.setattr(tool, "_fetch_jina", jina)
    result = await tool.execute(url="https://pmc.ncbi.nlm.nih.gov/articles/PMC1/")
    jina.assert_awaited_once()
    assert json.loads(result)["extractor"] == "jina"


# ---------------------------------------------------------------------------
# SearXNG fallback
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider", "method"),
    [("searxng", "_search_duckduckgo"), ("brave", "_search_brave"), ("tavily", "_search_tavily"), ("", "_search_duckduckgo")],
)
async def test_searxng_failure_falls_back_to_configured_provider(monkeypatch, provider, method):
    tool = WebSearchTool(config=WebSearchConfig(provider=provider, base_url="http://searx.local"))

    class FailingClient:
        def __init__(self, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def get(self, *a, **kw):
            raise RuntimeError("searxng down")

    monkeypatch.setattr(web_module.httpx, "AsyncClient", FailingClient)
    fallback = AsyncMock(return_value="fallback results")
    monkeypatch.setattr(tool, method, fallback)

    assert await tool._search_searxng("sepsis", 3) == "fallback results"
    fallback.assert_awaited_once_with("sepsis", 3)


# ---------------------------------------------------------------------------
# Chromium provisioning
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_browser_is_provisioned_once_per_process_before_first_fetch(monkeypatch):
    monkeypatch.setattr(web_module, "_browser_provisioned", False)
    monkeypatch.setattr(web_module, "_browser_provision_lock", None)
    installs: list[list[str]] = []

    def _fake_install(argv: list[str]) -> tuple[int, str]:
        installs.append(argv)
        return 0, "Chromium already installed"

    monkeypatch.setattr(web_module, "_run_browser_install", _fake_install)
    calls: list[dict[str, Any]] = []
    rendered = "<html><body>" + "<p>Rendered.</p>" * 50 + "</body></html>"
    _install_fake_scrapling(monkeypatch, [_FakePage(rendered), _FakePage(rendered)], calls)

    async def _curl_none(url, proxy, user_agent):
        return None

    monkeypatch.setattr(web_module, "_fetch_curl_cffi", _curl_none)
    await web_module._fetch_raw("https://spa.example/a")
    await web_module._fetch_raw("https://spa.example/b")

    assert len(installs) == 1
    assert installs[0][1:] == ["-m", "patchright", "install", "chromium"]
    assert web_module._browser_provisioned is True


def test_browser_install_keeps_other_programs_browsers(monkeypatch):
    """Playwright's browser cache is shared, and its installer deletes every build no known install claims."""
    monkeypatch.setenv("FORK_ENV_PROBE", "kept")
    seen: dict[str, Any] = {}

    def _fake_run(argv: list[str], **kwargs: Any) -> Any:
        seen.update(kwargs)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(web_module.subprocess, "run", _fake_run)
    assert web_module._run_browser_install(["installer"])[0] == 0
    assert seen["env"]["PLAYWRIGHT_SKIP_BROWSER_GC"] == "1"
    assert seen["env"]["FORK_ENV_PROBE"] == "kept"


@pytest.mark.asyncio
async def test_browser_install_failure_is_logged_not_raised(monkeypatch):
    monkeypatch.setattr(web_module, "_browser_provisioned", False)
    monkeypatch.setattr(web_module, "_browser_provision_lock", None)

    def _failing_install(argv: list[str]) -> tuple[int, str]:
        raise FileNotFoundError("patchright")

    monkeypatch.setattr(web_module, "_run_browser_install", _failing_install)
    calls: list[dict[str, Any]] = []
    rendered = "<html><body>" + "<p>Rendered.</p>" * 50 + "</body></html>"
    _install_fake_scrapling(monkeypatch, [_FakePage(rendered)], calls)

    async def _curl_none(url, proxy, user_agent):
        return None

    monkeypatch.setattr(web_module, "_fetch_curl_cffi", _curl_none)
    _c, _h, _s, fetcher = await web_module._fetch_raw("https://spa.example/a")
    assert fetcher == "scrapling"
    assert web_module._browser_provisioned is True


@pytest.mark.asyncio
async def test_browser_tier_uses_rendered_dom_when_response_body_is_an_interstitial(monkeypatch):
    """NCBI serves an interstitial as the navigation response; the article only exists in the DOM."""
    calls: list[dict[str, Any]] = []
    interstitial = "<html><head><title>PMC</title></head><body>Checking your browser <script src='recaptcha.js'></script></body></html>"
    article_dom = (
        '<html><body><main id="main-content"><article><section class="abstract"><h2>Abstract</h2>'
        + "<p>Pneumonia is very common and continues to exact a high burden on health.</p>" * 40
        + "</section></article></main></body></html>"
    )
    _install_fake_scrapling(monkeypatch, [_FakePage(interstitial, dom=article_dom)], calls)

    async def _unexpected_httpx(*a, **kw):
        raise AssertionError("httpx tier must not run when the rendered DOM holds the article")

    monkeypatch.setattr(web_module, "_fetch_httpx", _unexpected_httpx)

    content, _headers, status, fetcher = await web_module._fetch_raw("https://pmc.ncbi.nlm.nih.gov/articles/PMC7241411/")

    assert (fetcher, status) == ("scrapling", 200)
    assert b"Pneumonia is very common" in content
    assert len([c for c in calls if "fetch" in c]) == 1


class _NavigatingPage:
    """Fake Playwright page: the challenge document is destroyed by a reload, then the article appears."""

    def __init__(self, interstitial: str, article: str, *, failing_calls: int):
        self._interstitial = interstitial
        self._article = article
        self._failing_calls = failing_calls
        self.calls = 0
        self.reloads = 0

    async def content(self) -> str:
        self.calls += 1
        if self.calls == 1:
            return self._interstitial
        if self.calls <= 1 + self._failing_calls:
            raise RuntimeError("Execution context was destroyed, most likely because of a navigation")
        return self._article

    async def wait_for_timeout(self, ms: int) -> None:
        return None

    async def reload(self, **kwargs) -> None:
        self.reloads += 1


_ARTICLE_DOM = (
    '<html><body><main id="main-content"><article><section class="abstract"><h2>Abstract</h2>'
    + "<p>Pneumonia is very common and continues to exact a high burden on health.</p>" * 40
    + "</section></article></main></body></html>"
)
_INTERSTITIAL = "<html><head><title>PMC</title></head><body>Checking your browser <script src='recaptcha.js'></script></body></html>"


@pytest.mark.asyncio
async def test_pubmed_wait_survives_navigation_errors_during_challenge_reload():
    page = _NavigatingPage(_INTERSTITIAL, _ARTICLE_DOM, failing_calls=5)
    await web_module._pubmed_recaptcha_action(page)
    assert page.calls >= 7  # interstitial, five destroyed-context probes, then the article
    assert page.reloads == 0


@pytest.mark.asyncio
async def test_pubmed_wait_reloads_once_when_interstitial_persists(monkeypatch):
    class _StuckPage(_NavigatingPage):
        async def content(self) -> str:
            self.calls += 1
            return self._article if self.reloads else self._interstitial

    page = _StuckPage(_INTERSTITIAL, _ARTICLE_DOM, failing_calls=0)
    ok = await web_module._wait_for_ncbi_content(
        page, web_module._has_pubmed_article_content, label="PubMed", poll_ms=100, reload_after_ms=300,
    )
    assert ok and page.reloads == 1


@pytest.mark.asyncio
async def test_browser_tier_captures_dom_after_challenge_reload(monkeypatch):
    calls: list[dict[str, Any]] = []
    page_obj = _NavigatingPage(_INTERSTITIAL, _ARTICLE_DOM, failing_calls=3)

    class AsyncStealthySession:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def fetch(self, **kwargs):
            calls.append(kwargs)
            await kwargs["page_action"](page_obj)
            return _FakePage(_INTERSTITIAL)  # navigation body stays the interstitial

    fetchers = types.ModuleType("scrapling.fetchers")
    fetchers.AsyncStealthySession = AsyncStealthySession  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "scrapling", types.ModuleType("scrapling"))
    monkeypatch.setitem(sys.modules, "scrapling.fetchers", fetchers)
    monkeypatch.setattr(web_module, "SCRAPLING_AVAILABLE", True)
    monkeypatch.setattr(web_module, "_browser_provisioned", True)

    async def _unexpected_httpx(*a, **kw):
        raise AssertionError("httpx must not run")

    monkeypatch.setattr(web_module, "_fetch_httpx", _unexpected_httpx)

    content, _h, _s, fetcher = await web_module._fetch_raw("https://pmc.ncbi.nlm.nih.gov/articles/PMC5958567/")
    assert fetcher == "scrapling"
    assert b"Pneumonia is very common" in content
    assert len(calls) == 1


def test_reddit_legacy_url():
    assert web_module._reddit_legacy_url("https://www.reddit.com/r/x/comments/1/t/") == "https://old.reddit.com/r/x/comments/1/t/"
    assert web_module._reddit_legacy_url("https://reddit.com/r/x/?sort=new") == "https://old.reddit.com/r/x/?sort=new"
    assert web_module._reddit_legacy_url("https://www.reddit.com/r/x/comments/1/t/.json") is None
    assert web_module._reddit_legacy_url("https://old.reddit.com/r/x/") is None
    assert web_module._reddit_legacy_url("https://example.com/reddit.com/") is None


@pytest.mark.asyncio
async def test_reddit_thread_served_by_old_reddit_before_browser(monkeypatch):
    seen: list[str] = []
    thread = (
        "<html><body><div class='commentarea'><div class='sitetable'>"
        + "<div class='comment'><div class='usertext-body'><p>Real comment text here.</p></div></div>" * 60
        + "</div></div></body></html>"
    )

    async def _curl(url, proxy, user_agent):
        seen.append(url)
        return thread.encode(), {"content-type": "text/html"}, 200, "curl_cffi"

    async def _unexpected_browser(*a, **kw):
        raise AssertionError("browser tier must not run when old.reddit.com works")

    monkeypatch.setattr(web_module, "_fetch_curl_cffi", _curl)
    monkeypatch.setattr(web_module, "_fetch_scrapling", _unexpected_browser)

    content, _h, status, fetcher = await web_module._fetch_raw("https://www.reddit.com/r/hermesagent/comments/1wvhzvv/x/")
    assert (status, fetcher) == (200, "curl_cffi")
    assert seen == ["https://old.reddit.com/r/hermesagent/comments/1wvhzvv/x/"]
    assert b"Real comment text" in content


@pytest.mark.asyncio
async def test_reddit_login_wall_on_old_reddit_escalates_to_browser(monkeypatch):
    """A logged-out login wall from old.reddit.com (HTTP 200, site chrome, no
    thread markers) must not be returned as content: the stealth browser on the
    original URL runs next — this is the "login screen" regression."""
    seen: list[str] = []
    # Wall chrome big enough to pass the generic <8000 small-page heuristic.
    wall = ("<html><body><div class='header'>reddit</div>"
            + "<a href='/login'>log in to continue</a>" * 400
            + "</body></html>")

    async def _curl(url, proxy, user_agent):
        seen.append(url)
        return wall.encode(), {"content-type": "text/html"}, 200, "curl_cffi"

    rendered = ("<html><body><shreddit-app><shreddit-post>post</shreddit-post>"
                "<shreddit-comment>Real comment text here.</shreddit-comment>"
                "</shreddit-app></body></html>")
    calls: list[dict[str, Any]] = []
    _install_fake_scrapling(monkeypatch, [_FakePage(rendered)], calls)

    async def _unexpected_httpx(*a, **kw):
        raise AssertionError("httpx tier must not run when the browser tier succeeds")

    monkeypatch.setattr(web_module, "_fetch_curl_cffi", _curl)
    monkeypatch.setattr(web_module, "_fetch_httpx", _unexpected_httpx)

    content, _h, status, fetcher = await web_module._fetch_raw(
        "https://www.reddit.com/r/ClaudeAI/comments/1/x/"
    )

    assert (status, fetcher) == (200, "scrapling")
    assert seen == ["https://old.reddit.com/r/ClaudeAI/comments/1/x/"]
    assert b"shreddit-comment" in content
    browser_urls = [c["fetch"]["url"] for c in calls if "fetch" in c]
    assert browser_urls == ["https://www.reddit.com/r/ClaudeAI/comments/1/x/"]


@pytest.mark.asyncio
async def test_reddit_browser_login_wall_falls_to_httpx(monkeypatch):
    """When the stealth browser itself renders the login wall (HTTP 200, no
    thread markers), _fetch_raw fails over to httpx instead of returning it."""
    wall = "<html><body>log in to continue</body></html>"
    calls: list[dict[str, Any]] = []
    _install_fake_scrapling(monkeypatch, [_FakePage(wall)], calls)

    async def _curl_none(url, proxy, user_agent):
        return None

    async def _httpx(url, proxy, user_agent):
        return b"<html>blocked</html>", {"content-type": "text/html"}, 403, "httpx"

    monkeypatch.setattr(web_module, "_fetch_curl_cffi", _curl_none)
    monkeypatch.setattr(web_module, "_fetch_httpx", _httpx)

    _c, _h, status, fetcher = await web_module._fetch_raw(
        "https://www.reddit.com/r/ClaudeAI/comments/1/x/"
    )
    assert (status, fetcher) == (403, "httpx")


@pytest.mark.asyncio
async def test_reddit_json_via_browser_bypasses_marker_gate(monkeypatch):
    """Browser-tier reddit .json responses are HTML-wrapped JSON with no thread
    markers — the marker gate must not reject them (execute() unwraps them)."""
    wrapped = "<html><body><pre>" + json.dumps([{"kind": "Listing"}]).replace("<", "&lt;") + "</pre></body></html>"
    calls: list[dict[str, Any]] = []
    _install_fake_scrapling(monkeypatch, [_FakePage(wrapped)], calls)

    async def _unexpected_curl(url, proxy, user_agent):
        raise AssertionError("curl_cffi tier must be skipped for reddit")

    async def _unexpected_httpx(*a, **kw):
        raise AssertionError("httpx tier must not run when the browser tier succeeds")

    monkeypatch.setattr(web_module, "_fetch_curl_cffi", _unexpected_curl)
    monkeypatch.setattr(web_module, "_fetch_httpx", _unexpected_httpx)

    content, _h, status, fetcher = await web_module._fetch_raw(
        "https://www.reddit.com/r/medicine/comments/1/x/.json"
    )
    assert (status, fetcher) == (200, "scrapling")
    assert b"Listing" in content
