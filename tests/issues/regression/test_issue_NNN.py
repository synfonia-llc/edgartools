"""Truncated gzip responses and unclosed SGML submissions must fail instead of caching partial data.

GitHub Issue: https://github.com/dgunning/edgartools/issues/NNN

Prior SGML validation context: edgartools-88ml (mid-document SGML cuts) and
edgartools-r5ye (declared vs parsed document count).
"""

from __future__ import annotations

import asyncio
import gzip
import json
import logging
import threading
import time
import zlib
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

import httpx2
import pytest
import stamina

import edgar.httpclient as httpclient
from edgar.exceptions import TransportError, ValidationError
from edgar.httprequests import download_text_between_tags, get_once, get_with_retry
from edgar.sgml import FilingSGML
from edgar.sgml import iter_documents as iter_source_documents
from edgar.sgml.sgml_parser import iter_documents

pytestmark = pytest.mark.fast

APPLE_10K_FIXTURE = Path(__file__).parents[3] / "data" / "sgml" / "0000320193-24-000123.txt"
TESLA_MINIMAL_FIXTURE = (
    Path(__file__).parents[3] / "data" / "sgml" / "0001564590-20-004475-minimal.txt"
)
APPLE_ARCHIVE_PATH = "/Archives/edgar/data/320193/000032019324000123/0000320193-24-000123.txt"
TEST_IDENTITY = "Your Name your.email@example.com"


@pytest.fixture(scope="module")
def apple_10k_text() -> str:
    return APPLE_10K_FIXTURE.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def apple_10k_gzip(apple_10k_text: str) -> bytes:
    return gzip.compress(apple_10k_text.encode("utf-8"), compresslevel=1)


class _QueuedLoopbackServer:
    """Deterministic loopback HTTP/1.1 server with queued wire responses."""

    def __init__(self) -> None:
        self.queue: deque[tuple[int, dict[str, str], bytes]] = deque()
        self.requests: list[tuple[str, str]] = []
        self.request_headers: list[dict[str, str]] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def _serve(self, send_body: bool) -> None:
                outer.requests.append((self.command, self.path))
                outer.request_headers.append(
                    {k.lower(): v for k, v in self.headers.items()}
                )
                if not outer.queue:
                    self.send_response(500)
                    self.send_header("Content-Length", "0")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    return
                status, headers, body = outer.queue.popleft()
                self.send_response(status)
                has_length = any(k.lower() == "content-length" for k in headers)
                for key, value in headers.items():
                    self.send_header(key, value)
                if not has_length:
                    self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                if send_body and body:
                    try:
                        self.wfile.write(body)
                        self.wfile.flush()
                    except BrokenPipeError:
                        pass

            def do_GET(self) -> None:  # noqa: N802
                self._serve(send_body=True)

            def do_HEAD(self) -> None:  # noqa: N802
                self._serve(send_body=False)

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    @property
    def base_url(self) -> str:
        host, port = self._httpd.server_address[:2]
        return f"http://{host}:{port}"

    def enqueue(self, status: int, headers: dict[str, str], body: bytes) -> None:
        self.queue.append((status, headers, body))

    def close(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=2)


@pytest.fixture
def loopback_server():
    server = _QueuedLoopbackServer()
    try:
        yield server
    finally:
        server.close()


def _install_test_http_mgr(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    cache_enabled: bool = True,
    rate_limiter_enabled: bool = True,
) -> Path:
    cache_dir = tmp_path / "_tcache"
    monkeypatch.setenv("EDGAR_IDENTITY", TEST_IDENTITY)
    monkeypatch.setenv("EDGAR_LOCAL_DATA_DIR", str(tmp_path))
    mgr = httpclient.get_http_mgr(cache_enabled=cache_enabled, request_per_sec_limit=100)
    mgr.rate_limiter_enabled = rate_limiter_enabled
    if cache_enabled:
        cache_dir.mkdir(parents=True, exist_ok=True)
        mgr.cache_dir = cache_dir
        mgr.cache_rules = {
            r"127\.0\.0\.1$": {
                "/Archives/edgar/data": True,
                r"/api/xbrl/companyfacts/.*": 30,
            }
        }
    monkeypatch.setattr(httpclient, "HTTP_MGR", mgr)
    return cache_dir


def _cache_artifacts(cache_dir: Path) -> list[Path]:
    if not cache_dir.exists():
        return []
    return sorted(
        p for p in cache_dir.rglob("*") if p.is_file() and not p.name.endswith(".lock")
    )


def _sec_doc_submission(declared_count: int, *bodies: str, close_root: bool = True) -> str:
    header = (
        "<SEC-DOCUMENT>0000000001-24-000001.txt : 20240101\n"
        "<SEC-HEADER>0000000001-24-000001.hdr.sgml : 20240101\n"
        "<ACCEPTANCE-DATETIME>20240101060000\n"
        "ACCESSION NUMBER:  0000000001-24-000001\n"
        "CONFORMED SUBMISSION TYPE:  8-K\n"
        f"PUBLIC DOCUMENT COUNT:  {declared_count}\n"
        "FILED AS OF DATE:  20240101\n"
        "FILER:\n"
        "\tCOMPANY DATA:\n"
        "\t\tCOMPANY CONFORMED NAME:  TEST CO\n"
        "\t\tCENTRAL INDEX KEY:  0000000001\n"
        "\tFILING VALUES:\n"
        "\t\tFORM TYPE:  8-K\n"
        "</SEC-HEADER>\n"
    )
    docs = "".join(
        f"<DOCUMENT>\n<TYPE>8-K\n<SEQUENCE>{idx}\n<FILENAME>doc{idx}.htm\n"
        f"<TEXT>\n{body}\n</TEXT>\n</DOCUMENT>\n"
        for idx, body in enumerate(bodies, start=1)
    )
    tail = "</SEC-DOCUMENT>\n" if close_root else ""
    return header + docs + tail


class TestTruncatedGzipHttpGuard:
    """Incomplete gzip streams raise DecodingError across sync, async, cached, and uncached paths."""

    def test_sync_client_get_and_stream_reject_truncated_gzip(
        self, loopback_server: _QueuedLoopbackServer, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ):
        cache_dir = _install_test_http_mgr(monkeypatch, tmp_path, cache_enabled=True)
        payload = gzip.compress(b"A" * 65536 + b"TAIL-MARKER")
        truncated = payload[:-16]  # Strip trailer + final deflate bytes; Content-Length matches cut

        url = f"{loopback_server.base_url}/Archives/edgar/data/1/sync-trunc.txt"
        for _ in range(3):
            loopback_server.enqueue(
                200,
                {"Content-Type": "text/plain; charset=utf-8", "Content-Encoding": "gzip"},
                truncated,
            )

        try:
            with httpclient.http_client() as client:
                with pytest.raises(httpx2.DecodingError, match="Incomplete gzip stream"):
                    client.get(url)

                with pytest.raises(httpx2.DecodingError, match="Incomplete gzip stream"):
                    with client.stream("GET", url) as resp:
                        list(resp.iter_bytes())

                with pytest.raises(httpx2.DecodingError, match="Incomplete gzip stream"):
                    with client.stream("GET", url) as resp:
                        list(resp.iter_raw())

            assert _cache_artifacts(cache_dir) == []
        finally:
            httpclient.HTTP_MGR.close()

    def test_async_client_get_and_stream_reject_truncated_gzip(
        self, loopback_server: _QueuedLoopbackServer, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ):
        cache_dir = _install_test_http_mgr(monkeypatch, tmp_path, cache_enabled=True)
        payload = gzip.compress(b"B" * 65536 + b"ASYNC-TAIL")
        truncated = payload[:-12]
        url = f"{loopback_server.base_url}/Archives/edgar/data/1/async-trunc.txt"
        for _ in range(2):
            loopback_server.enqueue(
                200,
                {"Content-Type": "text/plain; charset=utf-8", "Content-Encoding": "gzip"},
                truncated,
            )

        async def _exercise() -> None:
            async with httpclient.async_http_client() as client:
                with pytest.raises(httpx2.DecodingError, match="Incomplete gzip stream"):
                    await client.get(url)

                with pytest.raises(httpx2.DecodingError, match="Incomplete gzip stream"):
                    async with client.stream("GET", url) as resp:
                        _ = [chunk async for chunk in resp.aiter_bytes()]

        try:
            asyncio.run(_exercise())
            assert _cache_artifacts(cache_dir) == []
        finally:
            httpclient.HTTP_MGR.close()

    @pytest.mark.parametrize(
        "cache_enabled,rate_limiter_enabled,use_uncached_helper",
        [
            (True, True, True),
            (False, True, False),
            (False, False, False),
        ],
    )
    def test_uncached_and_cache_disabled_modes_reject_truncated_gzip(
        self,
        loopback_server: _QueuedLoopbackServer,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        cache_enabled: bool,
        rate_limiter_enabled: bool,
        use_uncached_helper: bool,
    ):
        _install_test_http_mgr(
            monkeypatch,
            tmp_path,
            cache_enabled=cache_enabled,
            rate_limiter_enabled=rate_limiter_enabled,
        )
        truncated = gzip.compress(b"uncached-payload-" * 500)[:-8]
        url = f"{loopback_server.base_url}/Archives/edgar/data/1/uncached.txt"
        loopback_server.enqueue(200, {"Content-Encoding": "gzip"}, truncated)

        try:
            cm = (
                httpclient.uncached_http_client()
                if use_uncached_helper
                else httpclient.http_client()
            )
            with cm as client:
                with pytest.raises(httpx2.DecodingError, match="Incomplete gzip stream"):
                    client.get(url)
        finally:
            httpclient.HTTP_MGR.close()

    def test_concatenated_multi_member_gzip_complete_and_truncated(
        self, loopback_server: _QueuedLoopbackServer, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ):
        cache_dir = _install_test_http_mgr(monkeypatch, tmp_path, cache_enabled=True)
        member_one = gzip.compress(b"first-member:")
        member_two = gzip.compress(b"second-member-complete")

        url_ok = f"{loopback_server.base_url}/Archives/edgar/data/1/multi-ok.txt"
        url_cut = f"{loopback_server.base_url}/Archives/edgar/data/1/multi-cut.txt"
        url_junk = f"{loopback_server.base_url}/Archives/edgar/data/1/multi-junk.txt"

        loopback_server.enqueue(200, {"Content-Encoding": "gzip"}, member_one + member_two)
        loopback_server.enqueue(200, {"Content-Encoding": "gzip"}, member_one + member_two[:-6])
        loopback_server.enqueue(200, {"Content-Encoding": "gzip"}, member_one + b"not-gzip-member")

        try:
            with httpclient.http_client() as client:
                resp = client.get(url_ok)
                assert resp.content == b"first-member:second-member-complete"

                # Cached hit on multi-member gzip also preserves all members
                resp_hit = client.get(url_ok)
                assert resp_hit.headers.get("x-cache") == "HIT"
                assert resp_hit.content == b"first-member:second-member-complete"

                with pytest.raises(httpx2.DecodingError, match="Incomplete gzip stream"):
                    client.get(url_cut)

                with pytest.raises(httpx2.DecodingError):
                    client.get(url_junk)

            cached_names = [p.name for p in _cache_artifacts(cache_dir)]
            assert any("multi-ok" in name for name in cached_names)
            assert not any("multi-cut" in name for name in cached_names)
            assert not any("multi-junk" in name for name in cached_names)
        finally:
            httpclient.HTTP_MGR.close()

    def test_empty_head_and_204_gzip_responses_succeed(
        self, loopback_server: _QueuedLoopbackServer, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ):
        _install_test_http_mgr(monkeypatch, tmp_path, cache_enabled=True)
        url_head = f"{loopback_server.base_url}/Archives/edgar/data/1/head.txt"
        url_204 = f"{loopback_server.base_url}/Archives/edgar/data/1/empty204.txt"
        loopback_server.enqueue(
            200, {"Content-Encoding": "gzip", "Content-Length": "128"}, b""
        )
        loopback_server.enqueue(204, {"Content-Encoding": "gzip"}, b"")

        try:
            with httpclient.http_client() as client:
                head_resp = client.head(url_head)
                assert head_resp.status_code == 200
                assert head_resp.content == b""

                no_content = client.get(url_204)
                assert no_content.status_code == 204
                assert no_content.content == b""
        finally:
            httpclient.HTTP_MGR.close()

    def test_early_stream_break_extracts_header_without_false_error_or_partial_cache(
        self,
        loopback_server: _QueuedLoopbackServer,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        apple_10k_gzip: bytes,
    ):
        cache_dir = _install_test_http_mgr(monkeypatch, tmp_path, cache_enabled=True)
        url = f"{loopback_server.base_url}{APPLE_ARCHIVE_PATH}"
        loopback_server.enqueue(
            200,
            {"Content-Type": "text/plain; charset=utf-8", "Content-Encoding": "gzip"},
            apple_10k_gzip,
        )

        try:
            header_text = download_text_between_tags(url, "SEC-HEADER")
            assert "0000320193-24-000123" in header_text
            assert "APPLE INC" in header_text
            # Early break must never commit a half-streamed gzip file into _tcache
            assert _cache_artifacts(cache_dir) == []
        finally:
            httpclient.HTTP_MGR.close()

    def test_download_text_between_tags_retries_mid_header_truncation_and_wraps_transport_error(
        self,
        loopback_server: _QueuedLoopbackServer,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        apple_10k_gzip: bytes,
    ):
        cache_dir = _install_test_http_mgr(monkeypatch, tmp_path, cache_enabled=True)
        url = f"{loopback_server.base_url}{APPLE_ARCHIVE_PATH}"

        # Cut inside <SEC-HEADER> before </SEC-HEADER> so line iteration hits EOF mid-tag.
        cut_header_gzip = apple_10k_gzip[:256]
        loopback_server.enqueue(
            200,
            {"Content-Type": "text/plain; charset=utf-8", "Content-Encoding": "gzip"},
            cut_header_gzip,
        )
        loopback_server.enqueue(
            200,
            {"Content-Type": "text/plain; charset=utf-8", "Content-Encoding": "gzip"},
            apple_10k_gzip,
        )
        loopback_server.enqueue(
            200,
            {"Content-Type": "text/plain; charset=utf-8", "Content-Encoding": "gzip"},
            cut_header_gzip,
        )

        try:
            stamina.set_testing(True, attempts=2)
            header_text = download_text_between_tags(url, "SEC-HEADER")
            assert header_text.count("ACCESSION NUMBER:") == 1
            assert "0000320193-24-000123" in header_text
            assert len(loopback_server.requests) == 2
            assert _cache_artifacts(cache_dir) == []

            stamina.set_testing(True, attempts=1)
            with pytest.raises(TransportError) as exc_info:
                download_text_between_tags(url, "SEC-HEADER")
            assert isinstance(exc_info.value.__cause__, httpx2.DecodingError)
        finally:
            stamina.set_testing(False)
            httpclient.HTTP_MGR.close()

    def test_preread_response_and_stacked_content_encoding_guard(
        self,
        loopback_server: _QueuedLoopbackServer,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ):
        cache_dir = _install_test_http_mgr(monkeypatch, tmp_path, cache_enabled=True)
        req = httpx2.Request("GET", "https://www.sec.gov/Archives/edgar/data/1/preread.txt")
        valid_multi = gzip.compress(b"member-1:") + gzip.compress(b"member-2")
        preread_ok = httpx2.Response(
            200,
            headers={"Content-Encoding": "gzip"},
            content=valid_multi,
            request=req,
        )
        guarded_ok = httpclient._guard_gzip_response(preread_ok, req)
        assert guarded_ok.content == b"member-1:member-2"

        preread_cut = httpx2.Response(
            200,
            headers={"Content-Encoding": "gzip"},
            content=gzip.compress(b"cut-preread")[:-8],
            request=req,
        )
        with pytest.raises(httpx2.DecodingError, match="Incomplete gzip stream"):
            httpclient._guard_gzip_response(preread_cut, req)

        # Stacked Content-Encoding: gzip, deflate where inner gzip is truncated must fail even on iter_raw()
        url_cut = f"{loopback_server.base_url}/Archives/edgar/data/1/stacked-cut.txt"
        url_ok = f"{loopback_server.base_url}/Archives/edgar/data/1/stacked-ok.txt"
        stacked_cut = zlib.compress(gzip.compress(b"stacked-data-" * 400)[:-10])
        stacked_ok = zlib.compress(gzip.compress(b"stacked-complete-payload"))
        loopback_server.enqueue(200, {"Content-Encoding": "gzip, deflate"}, stacked_cut)
        loopback_server.enqueue(200, {"Content-Encoding": "gzip, deflate"}, stacked_ok)

        try:
            with httpclient.http_client() as client:
                with pytest.raises(httpx2.DecodingError, match="Incomplete gzip stream"):
                    with client.stream("GET", url_cut) as resp:
                        list(resp.iter_raw())
                assert _cache_artifacts(cache_dir) == []

                ok_resp = client.get(url_ok)
                assert ok_resp.content == b"stacked-complete-payload"
        finally:
            httpclient.HTTP_MGR.close()


class TestCacheNonPoisoningAndApple10KGroundTruth:
    """Truncated gzip never enters _tcache; subsequent complete response parses Apple's FY2024 10-K."""

    def test_truncated_gzip_leaves_cache_clean_then_complete_apple_10k_parses_ground_truth(
        self,
        loopback_server: _QueuedLoopbackServer,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        apple_10k_gzip: bytes,
    ):
        cache_dir = _install_test_http_mgr(monkeypatch, tmp_path, cache_enabled=True)
        url = f"{loopback_server.base_url}{APPLE_ARCHIVE_PATH}"

        # Cut the compressed stream halfway through so the header and early documents
        # decompress cleanly, while the tail XBRL instance and gzip trailer are missing.
        truncated_gzip = apple_10k_gzip[: len(apple_10k_gzip) // 2]
        loopback_server.enqueue(
            200,
            {"Content-Type": "text/plain; charset=utf-8", "Content-Encoding": "gzip"},
            truncated_gzip,
        )
        loopback_server.enqueue(
            200,
            {"Content-Type": "text/plain; charset=utf-8", "Content-Encoding": "gzip"},
            apple_10k_gzip,
        )

        stamina.set_testing(True, attempts=1)
        try:
            with pytest.raises(TransportError) as exc_info:
                FilingSGML.from_source(url)
            assert isinstance(exc_info.value.__cause__, httpx2.DecodingError)
            assert _cache_artifacts(cache_dir) == []

            # Second fetch receives the complete gzip stream, parses all 102 shipped
            # documents, and caches the verified submission.
            sgml = FilingSGML.from_source(url)
            assert sgml.accession_number == "0000320193-24-000123"
            assert sgml.cik == 320193
            assert sgml.form == "10-K"
            assert sgml.filing_date == "2024-11-01"
            assert sgml.period_of_report == "2024-09-28"
            assert sgml.header.document_count == 103
            assert sgml.get_document_count() == 102

            # Verify the 102nd (final) <DOCUMENT> at the tail of the submission:
            # sequence 106, extracted XBRL instance aapl-20240928_htm.xml.
            xbrl_doc = sgml.get_document_by_sequence("106")
            assert xbrl_doc is not None
            assert xbrl_doc.filename == "aapl-20240928_htm.xml"
            xbrl_xml = xbrl_doc.raw_content
            assert (
                '<us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax '
                'contextRef="c-1" decimals="-6" id="f-66" unitRef="usd">'
                "391035000000"
                "</us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax>"
            ) in xbrl_xml
            assert (
                '<us-gaap:NetIncomeLoss contextRef="c-1" decimals="-6" id="f-102" unitRef="usd">'
                "93736000000"
                "</us-gaap:NetIncomeLoss>"
            ) in xbrl_xml
            assert (
                '<dei:EntityCommonStockSharesOutstanding contextRef="c-12" decimals="-3" '
                'id="f-54" unitRef="shares">15115823000</dei:EntityCommonStockSharesOutstanding>'
            ) in xbrl_xml

            # Third fetch is served from _tcache without hitting the loopback server again.
            assert len(loopback_server.requests) == 2
            sgml_cached = FilingSGML.from_source(url)
            assert len(loopback_server.requests) == 2
            assert sgml_cached.get_document_count() == 102
        finally:
            stamina.set_testing(False)
            httpclient.HTTP_MGR.close()

    def test_from_source_retries_transient_truncated_gzip_automatically(
        self,
        loopback_server: _QueuedLoopbackServer,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        apple_10k_gzip: bytes,
    ):
        cache_dir = _install_test_http_mgr(monkeypatch, tmp_path, cache_enabled=True)
        url = f"{loopback_server.base_url}{APPLE_ARCHIVE_PATH}"

        loopback_server.enqueue(
            200,
            {"Content-Type": "text/plain; charset=utf-8", "Content-Encoding": "gzip"},
            apple_10k_gzip[:4096],
        )
        loopback_server.enqueue(
            200,
            {"Content-Type": "text/plain; charset=utf-8", "Content-Encoding": "gzip"},
            apple_10k_gzip,
        )

        stamina.set_testing(True, attempts=2)
        try:
            sgml = FilingSGML.from_source(url)
            assert len(loopback_server.requests) == 2
            assert sgml.get_document_count() == 102
            tail_doc = sgml.get_document_by_sequence("106")
            assert tail_doc is not None
            assert "391035000000" in tail_doc.raw_content
            assert len(_cache_artifacts(cache_dir)) == 2  # data + .meta for the complete retry
        finally:
            stamina.set_testing(False)
            httpclient.HTTP_MGR.close()

    @pytest.mark.parametrize("force_streaming_hit", [False, True])
    def test_preexisting_poisoned_cache_entry_is_evicted_and_refetched(
        self,
        loopback_server: _QueuedLoopbackServer,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        force_streaming_hit: bool,
    ):
        cache_dir = _install_test_http_mgr(monkeypatch, tmp_path, cache_enabled=True)
        rel_path = "/Archives/edgar/data/320193/poisoned-entry.txt"
        url = f"{loopback_server.base_url}{rel_path}"

        complete_plain = b"Complete SEC archive body: 391035000000\n" * 64
        complete_gz = gzip.compress(complete_plain)
        truncated_gz = complete_gz[:-10]

        try:
            with httpclient.http_client() as client:
                caching_transport = client._transport
                if force_streaming_hit:
                    monkeypatch.setattr(caching_transport, "streaming_cutoff", 16)
                cache_path = caching_transport._cache.to_path("127.0.0.1", rel_path, "")
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                cache_path.write_bytes(truncated_gz)
                now = int(time.time())
                meta_path = cache_path.with_suffix(cache_path.suffix + ".meta")
                meta_path.write_text(
                    json.dumps(
                        {
                            "fetched": now,
                            "origin_lm": now,
                            "headers": {
                                "content-type": "text/plain; charset=utf-8",
                                "content-encoding": "gzip",
                            },
                        }
                    ),
                    encoding="utf-8",
                )

            loopback_server.enqueue(
                200,
                {"Content-Type": "text/plain; charset=utf-8", "Content-Encoding": "gzip"},
                complete_gz,
            )

            # Must self-heal on a single attempt (no external retry required) for both sizes.
            resp = get_once(url)
            assert resp.content == complete_plain
            assert len(loopback_server.requests) == 1
            assert len(_cache_artifacts(cache_dir)) == 2
        finally:
            httpclient.HTTP_MGR.close()

    def test_expired_poisoned_cache_entry_on_304_revalidation_self_heals_sync_and_async(
        self,
        loopback_server: _QueuedLoopbackServer,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ):
        _install_test_http_mgr(monkeypatch, tmp_path, cache_enabled=True)
        rel_path = "/api/xbrl/companyfacts/CIK0000320193.json"
        url = f"{loopback_server.base_url}{rel_path}"

        complete_json = b'{"cik": 320193, "entityName": "Apple Inc.", "revenue": 391035000000}'
        complete_gz = gzip.compress(complete_json)
        truncated_gz = complete_gz[:-8]
        stale_ts = int(time.time()) - 120  # Expired past the 30s TTL rule

        try:
            with httpclient.http_client() as client:
                cache_path = client._transport._cache.to_path("127.0.0.1", rel_path, "")
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                meta_path = cache_path.with_suffix(cache_path.suffix + ".meta")

                # 1. Sync: conditional GET gets 304 -> detects corrupt cache -> strips IMS -> refetches 200
                cache_path.write_bytes(truncated_gz)
                meta_path.write_text(
                    json.dumps(
                        {
                            "fetched": stale_ts,
                            "origin_lm": stale_ts,
                            "headers": {
                                "content-type": "application/json",
                                "content-encoding": "gzip",
                            },
                        }
                    ),
                    encoding="utf-8",
                )
                loopback_server.enqueue(304, {}, b"")
                loopback_server.enqueue(
                    200,
                    {"Content-Type": "application/json", "Content-Encoding": "gzip"},
                    complete_gz,
                )

                sync_resp = client.get(url)
                assert sync_resp.status_code == 200
                assert sync_resp.json()["revenue"] == 391035000000
                assert "if-modified-since" in loopback_server.request_headers[0]
                assert "if-modified-since" not in loopback_server.request_headers[1]

            # 2. Async: same expired 304 self-healing path
            async def _exercise_async() -> None:
                async with httpclient.async_http_client() as aclient:
                    cache_path = aclient._transport._cache.to_path("127.0.0.1", rel_path, "")
                    meta_path = cache_path.with_suffix(cache_path.suffix + ".meta")
                    cache_path.write_bytes(truncated_gz)
                    meta_path.write_text(
                        json.dumps(
                            {
                                "fetched": stale_ts,
                                "origin_lm": stale_ts,
                                "headers": {
                                    "content-type": "application/json",
                                    "content-encoding": "gzip",
                                },
                            }
                        ),
                        encoding="utf-8",
                    )
                    loopback_server.enqueue(304, {}, b"")
                    loopback_server.enqueue(
                        200,
                        {"Content-Type": "application/json", "Content-Encoding": "gzip"},
                        complete_gz,
                    )
                    async_resp = await aclient.get(url)
                    assert async_resp.status_code == 200
                    assert async_resp.json()["entityName"] == "Apple Inc."
                    assert "if-modified-since" in loopback_server.request_headers[2]
                    assert "if-modified-since" not in loopback_server.request_headers[3]

            asyncio.run(_exercise_async())
        finally:
            httpclient.HTTP_MGR.close()


class TestSGMLIncompleteSubmissionGuard:
    """SGML submissions missing their closing header or root tag raise ValueError."""

    def test_apple_10k_cut_before_final_document_raises(self, apple_10k_text: str):
        # Cut immediately before the 102nd <DOCUMENT> (sequence 106, aapl-20240928_htm.xml):
        # 101 complete documents precede the cut, and </SEC-DOCUMENT> is missing.
        last_doc_pos = apple_10k_text.rfind("<DOCUMENT>")
        assert last_doc_pos > 0
        cut_apple = apple_10k_text[:last_doc_pos]

        with pytest.raises(ValueError, match="Truncated SGML content"):
            FilingSGML.from_text(cut_apple)

        with pytest.raises(ValueError, match="Truncated SGML content"):
            list(iter_documents(cut_apple))

    def test_cut_between_documents_within_off_by_one_tolerance_raises(self):
        # Declared 2, 1 complete document before the cut, missing </SEC-DOCUMENT>:
        # previously slipped past both _extract_all_documents and the declared-1 warning.
        cut_two_doc = _sec_doc_submission(
            2,
            "<html><body><p>Primary 8-K body</p></body></html>",
            close_root=False,
        )
        with pytest.raises(ValueError, match="1 complete document"):
            FilingSGML.from_text(cut_two_doc)

        with pytest.raises(ValueError, match="Truncated SGML content"):
            list(iter_documents(cut_two_doc))

    def test_cut_between_documents_in_modern_submission_format_raises(self):
        cut_submission = (
            "<SUBMISSION>\n"
            "<ACCESSION-NUMBER>0000320193-24-000123\n"
            "<TYPE>10-K\n"
            "<PUBLIC-DOCUMENT-COUNT>2\n"
            "<FILING-DATE>20241101\n"
            "<FILER>\n"
            "<COMPANY-DATA>\n"
            "<CIK>0000320193\n"
            "<CONFORMED-NAME>Apple Inc.\n"
            "</COMPANY-DATA>\n"
            "</FILER>\n"
            "<DOCUMENT>\n"
            "<TYPE>10-K\n"
            "<SEQUENCE>1\n"
            "<FILENAME>primary.htm\n"
            "<TEXT>\n<html><body>Primary</body></html>\n</TEXT>\n"
            "</DOCUMENT>\n"
        )
        with pytest.raises(ValueError, match="Truncated SGML content"):
            FilingSGML.from_text(cut_submission)

        with pytest.raises(ValueError, match="Truncated SGML content"):
            list(iter_documents(cut_submission))

    def test_cut_mid_header_or_before_first_document_or_after_embedded_tag_raises(self):
        full = _sec_doc_submission(1, "<html><body>Body</body></html>", close_root=True)
        cut_mid_header = full[: full.index("PUBLIC DOCUMENT COUNT:")]
        cut_after_header = full[: full.index("<DOCUMENT>")]

        with pytest.raises(ValueError, match="Truncated SGML content"):
            FilingSGML.from_text(cut_mid_header)

        with pytest.raises(ValueError, match="Truncated SGML content"):
            FilingSGML.from_text(cut_after_header)

        # A literal </SEC-DOCUMENT> inside an exhibit's <TEXT> must not mask a cut after it.
        embedded = _sec_doc_submission(
            2,
            "Example quoting </SEC-DOCUMENT> inside exhibit text.",
            close_root=False,
        )
        with pytest.raises(ValueError, match="Truncated SGML content"):
            FilingSGML.from_text(embedded)

    def test_wrapped_zero_document_deficit_warns_while_legitimate_fixtures_stay_intact(
        self, caplog: pytest.LogCaptureFixture
    ):
        wrapped_empty = _sec_doc_submission(3, close_root=True)
        with caplog.at_level(logging.WARNING, logger="edgar.sgml.sgml_common"):
            sgml_empty = FilingSGML.from_text(wrapped_empty)
        assert sgml_empty.get_document_count() == 0
        assert "declares 3" in caplog.text
        assert "0 were parsed" in caplog.text

        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="edgar.sgml.sgml_common"):
            tesla_minimal = FilingSGML.from_source(TESLA_MINIMAL_FIXTURE)
        assert tesla_minimal.get_document_count() == 2
        assert "declares 160" in caplog.text

    def test_from_source_refetches_when_cached_plaintext_sgml_is_truncated(self):
        stale_truncated = _sec_doc_submission(
            2,
            "<html><body><p>Document one only</p></body></html>",
            close_root=False,
        )
        fresh_complete = _sec_doc_submission(
            2,
            "<html><body><p>Document one</p></body></html>",
            "<html><body><p>Exhibit 99.1</p></body></html>",
            close_root=True,
        )
        sec_url = "https://www.sec.gov/Archives/edgar/data/1/000000000124000001/0000000001-24-000001.txt"

        with (
            patch("edgar.sgml.sgml_common.read_content_as_string", return_value=stale_truncated),
            patch("edgar.sgml.sgml_common._fetch_url_directly", return_value=fresh_complete) as mock_direct,
        ):
            recovered = FilingSGML.from_source(sec_url)

        mock_direct.assert_called_once_with(sec_url)
        assert recovered.get_document_count() == 2

    def test_from_source_evicts_and_heals_stale_plaintext_cache_and_wraps_refetch_errors(
        self,
        loopback_server: _QueuedLoopbackServer,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ):
        _install_test_http_mgr(monkeypatch, tmp_path, cache_enabled=True)
        rel_path = "/Archives/edgar/data/1/000000000124000001/0000000001-24-000001.txt"
        url = f"{loopback_server.base_url}{rel_path}"

        stale_truncated = _sec_doc_submission(
            2,
            "<html><body><p>Document one only</p></body></html>",
            close_root=False,
        ).encode("utf-8")
        fresh_complete = _sec_doc_submission(
            2,
            "<html><body><p>Document one</p></body></html>",
            "<html><body><p>Exhibit 99.1</p></body></html>",
            close_root=True,
        ).encode("utf-8")
        now = int(time.time())

        try:
            with httpclient.http_client() as client:
                cache_path = client._transport._cache.to_path("127.0.0.1", rel_path, "")
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                meta_path = cache_path.with_suffix(cache_path.suffix + ".meta")

                # 1. If the direct refetch itself fails with truncated gzip, wrap in TransportError.
                cache_path.write_bytes(stale_truncated)
                meta_path.write_text(
                    json.dumps(
                        {
                            "fetched": now,
                            "origin_lm": now,
                            "headers": {"content-type": "text/plain; charset=utf-8"},
                        }
                    ),
                    encoding="utf-8",
                )
                loopback_server.enqueue(
                    200,
                    {"Content-Encoding": "gzip"},
                    gzip.compress(fresh_complete)[:-10],
                )
                stamina.set_testing(True, attempts=1)
                with pytest.raises(TransportError) as exc_info:
                    FilingSGML.from_source(url)
                assert isinstance(exc_info.value.__cause__, httpx2.DecodingError)

                # 2. When direct refetch succeeds, stale cache is evicted and healed so next read is a cache HIT.
                cache_path.write_bytes(stale_truncated)
                meta_path.write_text(
                    json.dumps(
                        {
                            "fetched": now,
                            "origin_lm": now,
                            "headers": {"content-type": "text/plain; charset=utf-8"},
                        }
                    ),
                    encoding="utf-8",
                )
                loopback_server.enqueue(
                    200,
                    {"Content-Type": "text/plain; charset=utf-8", "Content-Encoding": "gzip"},
                    gzip.compress(fresh_complete),
                )

                healed = FilingSGML.from_source(url)
                assert healed.get_document_count() == 2
                reqs_after_heal = len(loopback_server.requests)

                cached_again = FilingSGML.from_source(url)
                assert cached_again.get_document_count() == 2
                assert len(loopback_server.requests) == reqs_after_heal
        finally:
            stamina.set_testing(False)
            httpclient.HTTP_MGR.close()

    def test_utf8_bom_submission_and_source_iter_documents_validation(self, tmp_path: Path):
        bom_base = (
            "\ufeff<SUBMISSION>\n"
            "<ACCESSION-NUMBER>0000320193-24-000123\n"
            "<TYPE>8-K\n"
            "<PUBLIC-DOCUMENT-COUNT>1\n"
            "<DOCUMENT>\n"
            "<TYPE>8-K\n"
            "<SEQUENCE>1\n"
            "<FILENAME>bom.htm\n"
            "<TEXT>\n<html><body>BOM test</body></html>\n</TEXT>\n"
            "</DOCUMENT>\n"
        )
        parsed_ok = FilingSGML.from_text(bom_base + "</SUBMISSION>\n")
        assert parsed_ok.get_document_count() == 1

        with pytest.raises(ValidationError, match="Truncated SGML content"):
            FilingSGML.from_text(bom_base)

        cut_file = tmp_path / "cut_submission.txt"
        cut_file.write_text(bom_base, encoding="utf-8")
        with pytest.raises(ValidationError, match="Truncated SGML content"):
            list(iter_source_documents(cut_file))
