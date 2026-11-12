import json
import locale
import os
import re
import uuid
import warnings
import zlib
from contextlib import asynccontextmanager, contextmanager
from email.utils import formatdate, parsedate_to_datetime
from pathlib import Path
from typing import Any, AsyncGenerator, Callable, Generator, Iterator, Literal, Optional, Tuple, Union, cast

import aiofiles
import httpx2
from filelock import AsyncFileLock, FileLock
from httpx2._decoders import MAX_DECODE_CHUNK_SIZE, SUPPORTED_DECODERS, ContentDecoder, MultiDecoder

# Fix for issue #457: Force C locale for httpxthrottlecache to avoid locale-dependent date parsing
# httpxthrottlecache uses time.strptime() which is locale-dependent. On non-English systems
# (Chinese, Japanese, German, etc.), HTTP date headers fail to parse because month/day names
# are in the local language. Setting LC_TIME to 'C' ensures English date parsing.
# See: https://github.com/dgunning/edgartools/issues/457
try:
    locale.setlocale(locale.LC_TIME, 'C')
except (locale.Error, ValueError):
    # If 'C' locale is not available, try to continue anyway
    # This shouldn't happen on most systems, but better safe than sorry
    pass

# We used to monkeypatch HttpxThrottleCache._get_httpx_transport_params below this
# import, because it dropped the 'verify' parameter on the floor and users behind
# SSL-inspecting corporate proxies could not turn verification off. httpxthrottlecache
# now extracts 'verify' itself, so the patch was redundant — and worse than redundant,
# since shadowing an upstream method silently reverts any future fix to it.
# test_verify_reaches_the_transport_params pins the behaviour the patch protected.
from httpxthrottlecache import HTTPX_IMPL as _THROTTLECACHE_HTTPX_IMPL
from httpxthrottlecache import HttpxThrottleCache
from httpxthrottlecache.filecache.transport import (
    CACHED_REDIRECTS as _CACHED_REDIRECTS,
)
from httpxthrottlecache.filecache.transport import (
    CachingTransport as _UpstreamCachingTransport,
)
from httpxthrottlecache.filecache.transport import (
    DualFileStream as _DualFileStream,
)
from httpxthrottlecache.filecache.transport import (
    FileCache as _FileCache,
)
from httpxthrottlecache.ratelimiter import (
    AsyncRateLimitingTransport as _UpstreamAsyncRateLimitingTransport,
)
from httpxthrottlecache.ratelimiter import (
    RateLimitingTransport as _UpstreamRateLimitingTransport,
)

# httpxthrottlecache chooses its HTTP library once, at import: httpx2 when it can
# import it, plain httpx otherwise, whichever extra was installed. Every except
# clause, isinstance check and Timeout in edgartools names httpx2 types, so a
# client built from the other library raises exceptions none of them recognise:
# no retries, no TransportError wrap, and the "unreachable" fallbacks stop
# firing. That mismatch was live in 5.x the other way round, whenever httpx2
# happened to be installed. We depend on httpx2 and imported it above, so the two
# can only disagree again if httpxthrottlecache changes its preference — fail at
# import rather than at the first network error.
if _THROTTLECACHE_HTTPX_IMPL != "httpx2":
    raise ImportError(
        f"httpxthrottlecache is using {_THROTTLECACHE_HTTPX_IMPL!r}, but edgartools "
        "requires httpx2. Reinstall with: pip install 'httpxthrottlecache[httpx2]'"
    )

from edgar.core import log, strtobool
from edgar.exceptions import ValidationError
from edgar.settings import get_edgar_data_directory, get_identity

MAX_SUBMISSIONS_AGE_SECONDS = 30  # Check for submissions every 30 seconds (reduced from 10 min for Issue #471)
MAX_INDEX_AGE_SECONDS = 30 * 60  # Check for updates to index (ie: daily-index) every 30 minutes

# rules are regular expressions matching the request url path:
# The value determines whether it is cached or not:
# - int > 0: how many seconds it'll be considered valid. During this time, the cached object will not be revalidated.
# - False or 0: Do not cache
# - True: Cache forever, never revalidate
# - None: Determine cachability using response cache headers only.
#
# Note that: revalidation consumes rate limit "hit", but will be served from cache if the data hasn't changed.


def _host_key(url: str) -> str:
    """Build a cache-rule key that matches exactly one host.

    httpxthrottlecache keys its cache rules by a regex matched against
    ``request.url.host`` (``controller.get_rules``), and returns the FIRST key
    that matches. Two consequences shape this function:

    * **The only regex we want here is equality.** An unanchored key leaks across
      hosts: ``.*mirror\\.com`` also matches ``data.mirror.com``, so a base-host
      rule set would answer for the data host and the data rules would never be
      reached — the same shape as the bug this fixes, moved from sec.gov to
      mirrors.
    * **The host must come from the same parser that produces it at match time.**
      ``httpx2.URL(...).host`` lowercases, drops ``user@`` and the port, and
      normalises IDNA; a hand-rolled ``https?://([^/]+)`` regex does none of
      those, so ``EDGAR_DATA_URL=https://DATA.mirror.example.org`` (or a URL
      carrying a port or credentials) yields a key no real request can match.

    An unparseable URL yields a key that matches nothing: a misconfigured mirror
    goes uncached, which is slow, rather than borrowing another host's rules,
    which would be wrong.
    """
    host = httpx2.URL(url).host
    if not host:
        log.warning("No host in %r; requests to it will not be cached.", url)
        return r"(?!)"  # matches nothing
    return f"{re.escape(host)}$"


def _get_cache_rules() -> dict:
    """
    Get cache rules based on configured SEC base and data URLs.
    This allows caching to work with custom SEC mirrors.

    SEC serves two hosts: ``www.sec.gov`` (tickers, index, Archives) and
    ``data.sec.gov`` (``/submissions``, ``/api/xbrl/companyfacts``).
    httpxthrottlecache matches the request HOST against each top-level key
    before it ever looks at the path, so a rule filed under the base-URL host
    never applies to a request to the data host, whatever its path. Build one
    key per host actually used by ``edgar.urls`` and file each rule under the
    host that really serves it. A custom mirror pointing both at the same host
    merges into a single key.
    """
    from edgar.config import SEC_BASE_URL, SEC_DATA_URL

    base_domain = _host_key(SEC_BASE_URL)
    data_domain = _host_key(SEC_DATA_URL)

    base_rules = {
        r"/include/ticker\.txt.*": MAX_SUBMISSIONS_AGE_SECONDS,
        r"/files/company_tickers\.json.*": MAX_SUBMISSIONS_AGE_SECONDS,
        ".*index/.*": MAX_INDEX_AGE_SECONDS,
        "/Archives/edgar/data": True,  # cache forever
    }
    data_rules = {
        "/submissions.*": MAX_SUBMISSIONS_AGE_SECONDS,
        # companyfacts is invalidated by the same event as /submissions (a new
        # filing lands), so it takes the same freshness budget. Issue #471
        # deliberately tuned that budget down to 30s because a longer TTL
        # delayed visibility of same-day 8-Ks; a companyfacts-specific longer
        # TTL would reintroduce that staleness for a sibling endpoint.
        r"/api/xbrl/companyfacts/.*": MAX_SUBMISSIONS_AGE_SECONDS,
    }

    if base_domain == data_domain:
        return {base_domain: {**base_rules, **data_rules}}
    return {
        base_domain: base_rules,
        data_domain: data_rules,
    }

# Cache rules evaluated at module load time
CACHE_RULES = _get_cache_rules()

def get_cache_directory() -> str:
    """Get the HTTP cache directory, respecting EDGAR_LOCAL_DATA_DIR env var."""
    cachedir = get_edgar_data_directory() / "_tcache"
    cachedir.mkdir(parents=True, exist_ok=True)

    return str(cachedir)


def get_edgar_verify_ssl():
    """
    Returns True if using SSL verification on http requests
    """
    return strtobool(os.environ.get("EDGAR_VERIFY_SSL", "true"))


def get_edgar_use_system_certs() -> bool:
    """
    Returns True if using system certificate store via truststore.
    Set EDGAR_USE_SYSTEM_CERTS=true to enable.
    """
    return strtobool(os.environ.get("EDGAR_USE_SYSTEM_CERTS", "false"))


def get_edgar_use_http2() -> bool:
    """
    Returns True if the internal httpx2 client should negotiate HTTP/2.

    Defaults to False (HTTP/1.1). EdgarTools talks to SEC EDGAR with a small
    number of large, rate-limited (~9 req/s) requests, so HTTP/2's stream
    multiplexing buys little, while its single-connection model turns a
    transient reset into a correlated failure across every in-flight request.
    From cloud egress this surfaces as intermittent
    ``h2.exceptions.InvalidBodyLengthError`` (truncated body) and
    ``httpx2.RemoteProtocolError: ConnectionTerminated`` mid-download, crashing
    long fan-out jobs. HTTP/1.1 isolates each request to its own connection so
    the retry layer can recover. Set EDGAR_USE_HTTP2=true to opt back into HTTP/2.

    See: https://github.com/dgunning/edgartools/issues (edgartools-x2tv)
    """
    return strtobool(os.environ.get("EDGAR_USE_HTTP2", "false"))


def get_truststore_context():
    """
    Get a truststore SSLContext that uses the OS native certificate store.
    """
    import ssl

    import truststore
    return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)


CertSource = Literal["os-store", "SSL_CERT_FILE", "SSL_CERT_DIR", "custom", "disabled"]


def get_cert_source(verify=None) -> CertSource:
    """
    Name where certificate verification takes its trusted CAs from.

    With verify=True, httpx2 reads SSL_CERT_FILE, then SSL_CERT_DIR, and
    otherwise the operating system's trust store (httpcore2.default_ssl_context).
    It never reads certifi or REQUESTS_CA_BUNDLE. An explicit truststore
    context, from use_system_certs=True, is the OS store and ignores SSL_CERT_*.

    Args:
        verify: The verify value to describe. Defaults to the shared client's.
    """
    if verify is None:
        verify = HTTP_MGR.httpx_params.get("verify", True)
    if verify is False:
        return "disabled"
    if verify is True:
        if os.environ.get("SSL_CERT_FILE"):
            return "SSL_CERT_FILE"
        if os.environ.get("SSL_CERT_DIR"):
            return "SSL_CERT_DIR"
        return "os-store"
    import truststore
    if isinstance(verify, truststore.SSLContext):
        return "os-store"
    return "custom"


def get_edgar_http_timeout() -> Optional[float]:
    """
    Default request timeout in seconds for the internal httpx2 client.

    Without an explicit timeout, a stalled upstream or slow TLS handshake
    can cause a blocking socket read that never returns — the process is
    not interruptible until the syscall completes. Override via the
    EDGAR_HTTP_TIMEOUT environment variable (seconds); pass an explicit
    timeout to configure_http() to change it at runtime.

    Returns None for "unlimited" (no timeout set on the client), which is
    signalled by the env var being empty or one of "none"/"unlimited"/"0"
    (case-insensitive). Non-positive numerics also route through the
    unlimited path so EDGAR_HTTP_TIMEOUT=0 cannot configure httpx2 with
    a 0.0 read timeout (which httpx2 treats as immediate-timeout).
    """
    raw = os.environ.get("EDGAR_HTTP_TIMEOUT", "30.0")
    if raw.strip() == "" or raw.strip().lower() in ("none", "unlimited"):
        return None
    value = float(raw)
    if value <= 0:
        return None
    return value


def _validate_rate_limit(value, source: str) -> int:
    """A positive whole number of requests per second, or ValidationError.

    pyrate-limiter guards its rate only with ``assert``, so under ``python -O``
    a zero or negative rate silently disables throttling (30 requests in 0.00 s)
    and without ``-O`` it fails with a bare AssertionError.
    """
    from edgar.exceptions import ValidationError
    try:
        rate = int(str(value).strip())
    except (TypeError, ValueError):
        rate = None
    if rate is None or rate < 1:
        raise ValidationError(
            f"{source} must be a whole number of requests per second, at least 1 "
            f"(SEC allows 10; the default is 9), got {value!r}",
            parameter=source,
            invalid_value=value,
        )
    return rate


def get_edgar_rate_limit_per_sec():
    """
    Returns the rate limit in requests per second.
    Defaults to 9 requests/sec (SEC's rate limit).
    Use higher values for custom mirrors with relaxed limits.

    Raises ValidationError if EDGAR_RATE_LIMIT_PER_SEC is not a whole number >= 1.
    """
    return _validate_rate_limit(os.environ.get("EDGAR_RATE_LIMIT_PER_SEC", "9"),
                                "EDGAR_RATE_LIMIT_PER_SEC")


_ssl_disabled_warned = False


def _warn_if_ssl_verification_disabled(verify, stacklevel: int = 3) -> None:
    """Warn once per process when certificate verification is turned off."""
    global _ssl_disabled_warned
    if verify is not False or _ssl_disabled_warned:
        return
    _ssl_disabled_warned = True
    warnings.warn(
        "SSL certificate verification is disabled (EDGAR_VERIFY_SSL=false or "
        "configure_http(verify_ssl=False)); responses from SEC can be intercepted "
        "or altered in transit. Prefer configure_http(use_system_certs=True) "
        "behind a corporate proxy.",
        UserWarning,
        stacklevel=stacklevel,
    )


def _create_rate_limiter(requests_per_second: int):
    """Create the shared rate limiter: requests_per_second per second, blocking.

    A full bucket makes try_acquire() wait for a free slot rather than refuse the
    request, which is pyrate-limiter 4's default and how we stay under SEC's limit.
    """
    from pyrate_limiter import Duration, InMemoryBucket, Limiter, Rate

    requests_per_second = _validate_rate_limit(requests_per_second, "requests_per_second")
    rate = Rate(requests_per_second, Duration.SECOND)
    return Limiter(InMemoryBucket([rate]))


_INCOMPLETE_GZIP_MESSAGE = "Incomplete gzip stream: compressed data ended before end-of-stream marker"


def _content_encodings(headers: httpx2.Headers) -> list[str]:
    values = headers.get_list("content-encoding", split_commas=True)
    return [v.strip().lower() for v in values if v.strip().lower() not in ("", "identity")]


def _has_gzip_encoding(headers: httpx2.Headers) -> bool:
    return any(enc in ("gzip", "x-gzip") for enc in _content_encodings(headers))


class _StrictGZipDecoder(ContentDecoder):
    """Gzip ContentDecoder that enforces RFC 1952 end-of-stream and multi-member streams.

    httpx2's built-in ``GZipDecoder.flush()`` calls ``zlib.decompressobj.flush()``
    without checking ``decompressor.eof``, so a compressed stream cut before its
    8-byte CRC32 + ISIZE trailer returns partial content silently, and
    concatenated gzip members after the first are dropped in ``unused_data``.
    """

    def __init__(self, on_error: Optional[Callable[[], None]] = None) -> None:
        self.decompressor = zlib.decompressobj(zlib.MAX_WBITS | 16)
        self.seen_data = False
        self._on_error = on_error

    def _fail(self, message: str, cause: Optional[BaseException] = None) -> None:
        if self._on_error is not None:
            self._on_error()
        if cause is not None:
            raise httpx2.DecodingError(message) from cause
        raise httpx2.DecodingError(message)

    def decode(self, data: bytes) -> Iterator[bytes]:
        if not data:
            return
        self.seen_data = True
        try:
            if self.decompressor.eof:
                data = self.decompressor.unused_data + data
                self.decompressor = zlib.decompressobj(zlib.MAX_WBITS | 16)
            while True:
                decompressed = self.decompressor.decompress(data, MAX_DECODE_CHUNK_SIZE)
                while decompressed or self.decompressor.unconsumed_tail:
                    if decompressed:
                        yield decompressed
                    if not self.decompressor.unconsumed_tail:
                        break
                    decompressed = self.decompressor.decompress(
                        self.decompressor.unconsumed_tail, MAX_DECODE_CHUNK_SIZE
                    )
                if not (self.decompressor.eof and self.decompressor.unused_data):
                    break
                data = self.decompressor.unused_data
                self.decompressor = zlib.decompressobj(zlib.MAX_WBITS | 16)
        except zlib.error as exc:
            self._fail(str(exc), exc)

    def flush(self) -> Iterator[bytes]:
        if not self.seen_data:
            return
        try:
            flushed = self.decompressor.flush()
        except zlib.error as exc:
            self._fail(str(exc), exc)
            return
        if not self.decompressor.eof or self.decompressor.unused_data:
            self._fail(_INCOMPLETE_GZIP_MESSAGE)
        if flushed:
            yield flushed


def _build_strict_content_decoder(
    headers: httpx2.Headers,
    on_error: Optional[Callable[[], None]] = None,
) -> Optional[ContentDecoder]:
    """Build a ContentDecoder chain whose gzip stages enforce RFC 1952 EOF."""
    if not _has_gzip_encoding(headers):
        return None
    codings = [
        enc
        for enc in _content_encodings(headers)
        if enc in SUPPORTED_DECODERS or enc == "x-gzip"
    ]
    if not codings or len(codings) > MultiDecoder.max_decode_links:
        return None
    if len(codings) == 1:
        return _StrictGZipDecoder(on_error=on_error)
    multi = MultiDecoder([])
    multi.children = [
        _StrictGZipDecoder(on_error=on_error)
        if coding in ("gzip", "x-gzip")
        else SUPPORTED_DECODERS[coding]()
        for coding in reversed(codings)
    ]
    return multi


class _GzipStreamValidator:
    """Validate raw wire gzip (including stacked encodings) in O(1) memory before cache commit."""

    def __init__(
        self,
        headers: Optional[httpx2.Headers] = None,
        request: Optional[httpx2.Request] = None,
        on_error: Optional[Callable[[], None]] = None,
    ) -> None:
        decoder = (
            _build_strict_content_decoder(headers, on_error=on_error)
            if headers is not None
            else None
        )
        self._decoder: ContentDecoder = decoder or _StrictGZipDecoder(on_error=on_error)
        self._request = request

    def _attach_request(self, exc: httpx2.DecodingError) -> httpx2.DecodingError:
        if self._request is not None and getattr(exc, "_request", None) is None:
            exc._request = self._request
        return exc

    def feed(self, chunk: bytes) -> None:
        try:
            for _ in self._decoder.decode(chunk):
                pass
        except httpx2.DecodingError as exc:
            raise self._attach_request(exc) from exc.__cause__

    def finish(self) -> None:
        try:
            for _ in self._decoder.flush():
                pass
        except httpx2.DecodingError as exc:
            raise self._attach_request(exc) from exc.__cause__


class _GzipValidatingSyncStream(httpx2.SyncByteStream):
    def __init__(
        self,
        stream: httpx2.SyncByteStream,
        headers: Optional[httpx2.Headers] = None,
        request: Optional[httpx2.Request] = None,
        on_error: Optional[Callable[[], None]] = None,
    ) -> None:
        self._stream = stream
        self._headers = headers
        self._request = request
        self._on_error = on_error

    def __iter__(self) -> Iterator[bytes]:
        validator = _GzipStreamValidator(
            headers=self._headers, request=self._request, on_error=self._on_error
        )
        for chunk in self._stream:
            validator.feed(chunk)
            yield chunk
        validator.finish()

    def close(self) -> None:
        self._stream.close()


class _GzipValidatingAsyncStream(httpx2.AsyncByteStream):
    def __init__(
        self,
        stream: httpx2.AsyncByteStream,
        headers: Optional[httpx2.Headers] = None,
        request: Optional[httpx2.Request] = None,
        on_error: Optional[Callable[[], None]] = None,
    ) -> None:
        self._stream = stream
        self._headers = headers
        self._request = request
        self._on_error = on_error

    async def __aiter__(self):
        validator = _GzipStreamValidator(
            headers=self._headers, request=self._request, on_error=self._on_error
        )
        async for chunk in self._stream:
            validator.feed(chunk)
            yield chunk
        validator.finish()

    async def aclose(self) -> None:
        await self._stream.aclose()


class _GzipValidatingDualStream(httpx2.SyncByteStream, httpx2.AsyncByteStream):
    """Dual sync/async stream wrapper for cached files >= streaming_cutoff or ByteStreams."""

    def __init__(
        self,
        stream: Any,
        headers: Optional[httpx2.Headers] = None,
        request: Optional[httpx2.Request] = None,
        on_error: Optional[Callable[[], None]] = None,
    ) -> None:
        self._stream = stream
        self._headers = headers
        self._request = request
        self._on_error = on_error

    def __iter__(self) -> Iterator[bytes]:
        validator = _GzipStreamValidator(
            headers=self._headers, request=self._request, on_error=self._on_error
        )
        for chunk in self._stream:
            validator.feed(chunk)
            yield chunk
        validator.finish()

    def close(self) -> None:
        self._stream.close()

    async def __aiter__(self):
        validator = _GzipStreamValidator(
            headers=self._headers, request=self._request, on_error=self._on_error
        )
        async for chunk in self._stream:
            validator.feed(chunk)
            yield chunk
        validator.finish()

    async def aclose(self) -> None:
        await self._stream.aclose()


def _install_strict_gzip_decoder(
    response: httpx2.Response,
    on_error: Optional[Callable[[], None]] = None,
) -> None:
    if hasattr(response, "_content"):
        return
    decoder = _build_strict_content_decoder(response.headers, on_error=on_error)
    if decoder is not None:
        response._decoder = decoder


def _guard_gzip_response(response: httpx2.Response, request: httpx2.Request) -> httpx2.Response:
    if request.method == "HEAD" or response.status_code in (204, 304):
        return response
    if _build_strict_content_decoder(response.headers) is None:
        return response
    if hasattr(response, "_content"):
        if isinstance(response.stream, httpx2.ByteStream):
            raw = b"".join(response.stream)
            response.stream = httpx2.ByteStream(raw)
            response.is_stream_consumed = False
            response.is_closed = False
            delattr(response, "_content")
            if hasattr(response, "_text"):
                delattr(response, "_text")
            _install_strict_gzip_decoder(response)
            response.read()
        return response
    if isinstance(response.stream, httpx2.SyncByteStream) and isinstance(
        response.stream, httpx2.AsyncByteStream
    ):
        # httpx2.ByteStream (e.g. VCR or mock stream) supports both sync and async
        raw_stream = response.stream
        response.stream = _GzipValidatingDualStream(
            raw_stream, headers=response.headers, request=request
        )
    elif isinstance(response.stream, httpx2.SyncByteStream):
        response.stream = _GzipValidatingSyncStream(
            response.stream, headers=response.headers, request=request
        )
    elif isinstance(response.stream, httpx2.AsyncByteStream):
        response.stream = _GzipValidatingAsyncStream(
            response.stream, headers=response.headers, request=request
        )
    _install_strict_gzip_decoder(response)
    return response


def _evict_cache_entry(path: Path) -> None:
    for candidate in (path, path.with_suffix(path.suffix + ".meta")):
        try:
            candidate.unlink(missing_ok=True)
        except OSError:
            pass


def _validate_cached_gzip_file(
    path: Path,
    headers: httpx2.Headers,
    req: httpx2.Request,
    on_error: Callable[[], None],
) -> None:
    """Validate a cached gzip file on disk in O(1) memory before returning a HIT."""
    validator = _GzipStreamValidator(headers=headers, request=req, on_error=on_error)
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(MAX_DECODE_CHUNK_SIZE)
            if not chunk:
                break
            validator.feed(chunk)
    validator.finish()


class _SafeTeeToDisk(httpx2.SyncByteStream):
    """Sync cache tee that commits to _tcache ONLY after clean, complete raw iteration."""

    def __init__(
        self,
        resp: httpx2.Response,
        path: Path,
        locking: bool,
        last_modified: Optional[str],
        access_date: Optional[str],
    ) -> None:
        self.resp = resp
        self.path = path
        token = f"{os.getpid()}.{uuid.uuid4().hex[:8]}"
        self.tmp = path.with_name(f"{path.name}.{token}.tmp")
        self.meta_tmp = path.with_name(f"{path.name}.{token}.meta.tmp")
        self.lock = FileLock(str(path) + ".lock") if locking else None
        self.mtime = int(parsedate_to_datetime(last_modified).timestamp()) if last_modified else None
        self.atime = int(parsedate_to_datetime(access_date).timestamp()) if access_date else None
        self._fh = None
        self._committed = False

    def _cleanup_incomplete(self) -> None:
        if self._fh is not None and not self._fh.closed:
            try:
                self._fh.close()
            except OSError:
                pass
        if not self._committed:
            for candidate in (self.tmp, self.meta_tmp):
                try:
                    candidate.unlink(missing_ok=True)
                except OSError:
                    pass
        if self.lock and getattr(self.lock, "is_locked", False):
            self.lock.release()

    def __iter__(self) -> Iterator[bytes]:
        if self.lock:
            self.lock.acquire()
        try:
            self.tmp.parent.mkdir(parents=True, exist_ok=True)
            self._fh = open(self.tmp, "wb")
            for chunk in self.resp.iter_raw():
                self._fh.write(chunk)
                yield chunk
            self._fh.flush()
            os.fsync(self._fh.fileno())
            self._fh.close()
            meta_path = self.path.with_suffix(self.path.suffix + ".meta")
            headers = {
                "content-type": self.resp.headers.get("content-type"),
                "content-encoding": self.resp.headers.get("content-encoding"),
            }
            self.meta_tmp.write_text(
                json.dumps({"fetched": self.atime, "origin_lm": self.mtime, "headers": headers}),
                encoding="utf-8",
            )
            os.replace(self.meta_tmp, meta_path)
            os.replace(self.tmp, self.path)
            self._committed = True
        finally:
            self._cleanup_incomplete()

    def close(self) -> None:
        try:
            self.resp.close()
        finally:
            self._cleanup_incomplete()


class _SafeAsyncTeeToDisk(httpx2.AsyncByteStream):
    """Async cache tee that commits to _tcache ONLY after clean, complete raw iteration."""

    def __init__(
        self,
        resp: httpx2.Response,
        path: Path,
        locking: bool,
        last_modified: Optional[str],
        access_date: Optional[str],
    ) -> None:
        self.resp = resp
        self.path = path
        token = f"{os.getpid()}.{uuid.uuid4().hex[:8]}"
        self.tmp = path.with_name(f"{path.name}.{token}.tmp")
        self.meta_tmp = path.with_name(f"{path.name}.{token}.meta.tmp")
        self.lock = AsyncFileLock(str(path) + ".lock") if locking else None
        self.mtime = int(parsedate_to_datetime(last_modified).timestamp()) if last_modified else None
        self.atime = int(parsedate_to_datetime(access_date).timestamp()) if access_date else None
        self._committed = False

    def _unlink_tmp(self) -> None:
        if not self._committed:
            for candidate in (self.tmp, self.meta_tmp):
                try:
                    candidate.unlink(missing_ok=True)
                except OSError:
                    pass

    async def __aiter__(self):
        if self.lock:
            await self.lock.acquire()
        try:
            self.tmp.parent.mkdir(parents=True, exist_ok=True)
            async with aiofiles.open(self.tmp, "wb") as f:
                async for chunk in self.resp.aiter_raw():
                    await f.write(chunk)
                    yield chunk
                await f.flush()
            meta_path = self.path.with_suffix(self.path.suffix + ".meta")
            headers = {
                "content-type": self.resp.headers.get("content-type"),
                "content-encoding": self.resp.headers.get("content-encoding"),
            }
            async with aiofiles.open(self.meta_tmp, "w", encoding="utf-8") as m:
                await m.write(
                    json.dumps({"fetched": self.atime, "origin_lm": self.mtime, "headers": headers})
                )
            os.replace(self.meta_tmp, meta_path)
            os.replace(self.tmp, self.path)
            self._committed = True
        finally:
            self._unlink_tmp()
            if self.lock and getattr(self.lock, "is_locked", False):
                await self.lock.release()

    async def aclose(self) -> None:
        try:
            await self.resp.aclose()
        finally:
            self._unlink_tmp()
            if self.lock and getattr(self.lock, "is_locked", False):
                await self.lock.release()


class RateLimitingTransport(_UpstreamRateLimitingTransport):
    def handle_request(self, request: httpx2.Request, **kwargs: Any) -> httpx2.Response:
        response = super().handle_request(request, **kwargs)
        return _guard_gzip_response(response, request)


class AsyncRateLimitingTransport(_UpstreamAsyncRateLimitingTransport):
    async def handle_async_request(self, request: httpx2.Request, **kwargs: Any) -> httpx2.Response:
        response = await super().handle_async_request(request, **kwargs)
        return _guard_gzip_response(response, request)


class _GuardedHTTPTransport(httpx2.HTTPTransport):
    def handle_request(self, request: httpx2.Request) -> httpx2.Response:
        response = super().handle_request(request)
        return _guard_gzip_response(response, request)


class _GuardedAsyncHTTPTransport(httpx2.AsyncHTTPTransport):
    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        response = await super().handle_async_request(request)
        return _guard_gzip_response(response, request)


class CachingTransport(_UpstreamCachingTransport):
    """File-cache transport that never commits partial streams and evicts corrupt gzip hits."""

    def _cache_hit_response(self, req: httpx2.Request, path: Path, status_code: int = 200):
        meta = json.loads(path.with_suffix(path.suffix + ".meta").read_text(encoding="utf-8"))
        date = formatdate(timeval=meta["fetched"], usegmt=True)
        if meta.get("status") in _CACHED_REDIRECTS:
            headers = [
                ("x-cache", "HIT"),
                ("location", meta["location"]),
                ("Date", date),
                ("content-length", "0"),
            ]
            return httpx2.Response(status_code=meta["status"], headers=headers, content=b"", request=req)

        last_modified = formatdate(timeval=meta["origin_lm"], usegmt=True)
        ct = meta.get("headers", {}).get("content-type", "application/octet-stream")
        ce = meta.get("headers", {}).get("content-encoding")
        size = os.path.getsize(path)

        headers = [
            ("x-cache", "HIT"),
            ("content-length", str(size)),
            ("Date", date),
            ("Last-Modified", last_modified),
        ]
        if ce:
            headers.append(("content-encoding", ce))
        if ct:
            headers.append(("content-type", ct))

        evict = lambda: _evict_cache_entry(path)  # noqa: E731
        if size < self.streaming_cutoff:
            raw_bytes = path.read_bytes()
            resp = httpx2.Response(
                status_code=status_code,
                headers=headers,
                stream=httpx2.ByteStream(raw_bytes),
                request=req,
            )
            _install_strict_gzip_decoder(resp, on_error=evict)
            resp.read()
            return resp

        resp_headers = httpx2.Headers(headers)
        stream: Union[httpx2.SyncByteStream, httpx2.AsyncByteStream] = _DualFileStream(path)
        if req.method != "HEAD" and _build_strict_content_decoder(resp_headers) is not None:
            _validate_cached_gzip_file(path, resp_headers, req, evict)
            stream = _GzipValidatingDualStream(
                stream, headers=resp_headers, request=req, on_error=evict
            )
        resp = httpx2.Response(
            status_code=status_code,
            headers=headers,
            stream=stream,
            request=req,
        )
        _install_strict_gzip_decoder(resp, on_error=evict)
        return resp

    def _cache_miss_response(
        self,
        req: httpx2.Request,
        net: httpx2.Response,
        path: Path,
        tee_factory: Callable[..., Union[httpx2.SyncByteStream, httpx2.AsyncByteStream]],
    ):
        resp = super()._cache_miss_response(req, net, path, tee_factory)
        if resp is not net:
            _install_strict_gzip_decoder(resp, on_error=lambda: _evict_cache_entry(path))
        return resp

    def return_if_fresh(self, request: httpx2.Request) -> Tuple[Optional[httpx2.Response], Optional[Path]]:
        had_caller_ims = "if-modified-since" in request.headers
        try:
            return super().return_if_fresh(request)
        except (httpx2.DecodingError, OSError, json.JSONDecodeError, KeyError) as exc:
            if not had_caller_ims:
                request.headers.pop("if-modified-since", None)
            query = request.url.query.decode() if request.url.query else ""
            bad_path = self._cache.to_path(request.url.host, request.url.path, query)
            _evict_cache_entry(bad_path)
            log.warning(
                "Evicted corrupted cached response for %s (%s); refetching from origin.",
                request.url,
                exc,
            )
            return None, None

    def handle_request(self, request: httpx2.Request) -> httpx2.Response:
        if request.method != "GET":
            return self.transport.handle_request(request)

        had_caller_ims = "if-modified-since" in request.headers
        response, path = self.return_if_fresh(request)
        if response:
            return response

        net = self.transport.handle_request(request)
        if net.status_code == 304 and path is not None:
            net.read()
            net.close()
            try:
                return self._cache_hit_response(request, path, status_code=304)
            except (httpx2.DecodingError, OSError, json.JSONDecodeError, KeyError) as exc:
                _evict_cache_entry(path)
                log.warning(
                    "Evicted corrupted cached response on 304 for %s (%s); refetching from origin.",
                    request.url,
                    exc,
                )
                if not had_caller_ims:
                    request.headers.pop("if-modified-since", None)
                net = self.transport.handle_request(request)

        query = request.url.query.decode() if request.url.query else ""
        cache_path = self._cache.to_path(request.url.host, request.url.path, query)
        return self._cache_miss_response(request, net, cache_path, _SafeTeeToDisk)

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        transport = cast(httpx2.AsyncBaseTransport, self.transport)
        if request.method != "GET":
            return await transport.handle_async_request(request)

        had_caller_ims = "if-modified-since" in request.headers
        response, path = self.return_if_fresh(request)
        if response:
            return response

        net: httpx2.Response = await transport.handle_async_request(request)
        if net.status_code == 304 and path is not None:
            await net.aread()
            await net.aclose()
            try:
                return self._cache_hit_response(request, path, status_code=304)
            except (httpx2.DecodingError, OSError, json.JSONDecodeError, KeyError) as exc:
                _evict_cache_entry(path)
                log.warning(
                    "Evicted corrupted cached response on 304 for %s (%s); refetching from origin.",
                    request.url,
                    exc,
                )
                if not had_caller_ims:
                    request.headers.pop("if-modified-since", None)
                net = await transport.handle_async_request(request)

        query = request.url.query.decode() if request.url.query else ""
        cache_path = self._cache.to_path(request.url.host, request.url.path, query)
        return self._cache_miss_response(request, net, cache_path, _SafeAsyncTeeToDisk)


class _EdgarHttpThrottleCache(HttpxThrottleCache):
    """HttpxThrottleCache wired to EdgarTools' gzip-validating and safe-tee transports."""

    def _get_transport(self, bypass_cache: bool, httpx_transport_params: dict[str, Any]) -> httpx2.BaseTransport:
        if self.backend == "primp":
            return super()._get_transport(bypass_cache=bypass_cache, httpx_transport_params=httpx_transport_params)
        if self.rate_limiter_enabled:
            assert self.rate_limiter is not None
            next_transport: httpx2.BaseTransport = RateLimitingTransport(
                self.rate_limiter, **httpx_transport_params
            )
        else:
            next_transport = _GuardedHTTPTransport(**httpx_transport_params)

        if bypass_cache or self.cache_mode == "Disabled" or self.cache_mode is False:
            return next_transport
        if self.cache_mode == "FileCache":
            assert self.cache_dir is not None
            return CachingTransport(
                cache_dir=self.cache_dir,
                transport=next_transport,
                cache_rules=self.cache_rules,
            )
        raise ValidationError(
            f"Unsupported cache_mode: {self.cache_mode}",
            parameter="cache_mode",
            invalid_value=self.cache_mode,
        )

    def _get_async_transport(
        self, bypass_cache: bool, httpx_transport_params: dict[str, Any]
    ) -> httpx2.AsyncBaseTransport:
        if self.backend == "primp":
            return super()._get_async_transport(
                bypass_cache=bypass_cache, httpx_transport_params=httpx_transport_params
            )
        if self.rate_limiter_enabled:
            assert self.rate_limiter is not None
            next_transport: httpx2.AsyncBaseTransport = AsyncRateLimitingTransport(
                self.rate_limiter, **httpx_transport_params
            )
        else:
            next_transport = _GuardedAsyncHTTPTransport(**httpx_transport_params)

        if bypass_cache or self.cache_mode == "Disabled" or self.cache_mode is False:
            return next_transport
        if self.cache_mode == "FileCache":
            assert self.cache_dir is not None
            return CachingTransport(
                cache_dir=self.cache_dir,
                transport=next_transport,  # type: ignore[arg-type]
                cache_rules=self.cache_rules,
            )
        raise ValidationError(
            f"Unsupported cache_mode: {self.cache_mode}",
            parameter="cache_mode",
            invalid_value=self.cache_mode,
        )


def get_http_mgr(cache_enabled: bool = True, request_per_sec_limit: int = 9) -> HttpxThrottleCache:
    cache_mode: Literal[False, "Disabled", "Hishel-S3", "Hishel-File", "FileCache"]
    if cache_enabled:
        cache_dir = get_cache_directory()
        cache_mode = "Hishel-File"
    else:
        cache_dir = None
        cache_mode = "Disabled"

    http_mgr = _EdgarHttpThrottleCache(
        user_agent_factory=get_identity, cache_dir=cache_dir, cache_mode=cache_mode, request_per_sec_limit=request_per_sec_limit,
        rate_limiter=_create_rate_limiter(request_per_sec_limit),
        cache_rules = CACHE_RULES
    )
    # Determine SSL verification setting
    # Priority: system certs (truststore) > verify_ssl env var
    if get_edgar_use_system_certs():
        http_mgr.httpx_params["verify"] = get_truststore_context()
    else:
        http_mgr.httpx_params["verify"] = get_edgar_verify_ssl()
    _warn_if_ssl_verification_disabled(http_mgr.httpx_params["verify"])

    # Default to HTTP/1.1 (http2=False). HTTP/2 multiplexes every request over a
    # single TCP connection, so a mid-stream reset from cloud egress fails all
    # in-flight requests at once (InvalidBodyLengthError / ConnectionTerminated).
    # SEC's ~9 req/s rate limit means HTTP/2's multiplexing offers no real upside
    # here. Override with EDGAR_USE_HTTP2=true or configure_http(http2=True).
    http_mgr.httpx_params["http2"] = get_edgar_use_http2()

    # Increase keepalive from default 5s to 30s for better connection reuse
    # This reduces TCP+TLS handshake overhead (~100ms) for interactive use
    http_mgr.httpx_params["limits"] = httpx2.Limits(keepalive_expiry=30)

    # Set a non-None default timeout so a stalled upstream cannot wedge
    # a worker indefinitely. Override via EDGAR_HTTP_TIMEOUT env var or
    # configure_http(timeout=...). Set EDGAR_HTTP_TIMEOUT=none (or call
    # disable_http_timeout() at runtime) to opt out entirely.
    timeout = get_edgar_http_timeout()
    if timeout is not None:
        http_mgr.httpx_params["timeout"] = httpx2.Timeout(timeout, connect=10.0)
    return http_mgr


@asynccontextmanager
async def async_http_client(client: Optional[httpx2.AsyncClient] = None, **kwargs) -> AsyncGenerator[httpx2.AsyncClient, None]:
    async with HTTP_MGR.async_http_client(client=client, **kwargs) as client:
        yield client


@contextmanager
def http_client(**kwargs) -> Generator[httpx2.Client, None, None]:
    with HTTP_MGR.http_client(**kwargs) as client:
        yield client


@contextmanager
def uncached_http_client(**kwargs) -> Generator[httpx2.Client, None, None]:
    """A short-lived client that skips the HTTP cache and nothing else.

    It sends the user's identity, honours the configured SSL, proxy and timeout
    settings, and draws from the same rate limiter as every other request. Use
    it to refetch a response the cache may have stored bad (#672).

    `http_client(bypass_cache=True)` cannot do this: the shared client is
    created once, and httpxthrottlecache ignores `bypass_cache` after that, so
    the flag silently had no effect. Opening a bare `httpx2.Client` instead
    skipped the rate limiter as well (edgartools-ot9sn).
    """
    params = HTTP_MGR.httpx_params.copy()
    HTTP_MGR._populate_user_agent(params)
    params.update(**kwargs)
    HTTP_MGR._normalize_timeout(params)
    params["transport"] = HTTP_MGR._get_transport(
        bypass_cache=True, httpx_transport_params=HTTP_MGR._get_httpx_transport_params(params)
    )
    with httpx2.Client(**params) as client:
        yield client


def evict_cached_url(url: str) -> bool:
    """Remove any FileCache entry for ``url``; returns True when no cached file remains."""
    cache_dir = HTTP_MGR.cache_dir
    if not cache_dir:
        return True
    cache_root = Path(cache_dir)
    if not cache_root.exists():
        return True
    parsed = httpx2.URL(url)
    if not parsed.host:
        return True
    query = parsed.query.decode() if parsed.query else ""
    cache_path = _FileCache(cache_dir=cache_root).to_path(parsed.host, parsed.path, query)
    _evict_cache_entry(cache_path)
    return not cache_path.exists()


def get_http_params():
    return HTTP_MGR._populate_user_agent(HTTP_MGR.httpx_params.copy())


def close_clients():
    HTTP_MGR.close()


def configure_http(
    verify_ssl: Optional[bool] = None,
    use_system_certs: Optional[bool] = None,
    proxy: Optional[str] = None,
    timeout: Optional[float] = None,
    http2: Optional[bool] = None,
) -> None:
    """
    Configure HTTP client settings at runtime.

    This function allows you to modify HTTP settings after importing edgar,
    which is useful when you can't set environment variables before import.

    Args:
        verify_ssl: Enable/disable SSL certificate verification.
                   WARNING: Disabling SSL verification reduces security.
        use_system_certs: Verify against the OS native certificate store via the
                         truststore library. From 6.0 that is already the default;
                         passing True also makes the client ignore SSL_CERT_FILE
                         and SSL_CERT_DIR.
        proxy: HTTP/HTTPS proxy URL (e.g., "http://proxy.company.com:8080").
               Supports authentication: "http://user:pass@proxy.company.com:8080"
        timeout: Request timeout in seconds (default: 30.0). Passing None
                 leaves the current timeout unchanged — to disable the
                 timeout entirely, call disable_http_timeout() instead.
        http2: Enable/disable HTTP/2 negotiation. Defaults to HTTP/1.1
               (http2=False) because HTTP/2 multiplexes all requests over one
               connection, so a mid-stream reset from cloud egress fails every
               in-flight request at once (InvalidBodyLengthError /
               ConnectionTerminated). Set to True to opt back into HTTP/2.

    Examples:
        # Use the OS certificate store even when SSL_CERT_FILE is set
        from edgar import configure_http
        configure_http(use_system_certs=True)

        # Disable SSL verification (last resort)
        configure_http(verify_ssl=False)

        # Disable system certs and SSL verification
        configure_http(use_system_certs=False, verify_ssl=False)

        # Configure proxy
        configure_http(proxy="http://proxy.company.com:8080")

        # Opt back into HTTP/2 (default is HTTP/1.1)
        configure_http(http2=True)

    Note:
        Changes take effect immediately for new requests.
        If an HTTP client was already created, it will be recreated with the new settings.
        use_system_certs=True takes precedence over verify_ssl when both are set.
    """
    global HTTP_MGR

    settings_changed = False

    if use_system_certs is not None:
        if use_system_certs:
            HTTP_MGR.httpx_params["verify"] = get_truststore_context()
            settings_changed = True
        else:
            # Disable system certs. If verify_ssl is also provided, use that.
            # Otherwise, only reset if currently using an SSLContext.
            import truststore
            current = HTTP_MGR.httpx_params.get("verify", True)
            if verify_ssl is not None:
                HTTP_MGR.httpx_params["verify"] = verify_ssl
            elif isinstance(current, truststore.SSLContext):
                HTTP_MGR.httpx_params["verify"] = get_edgar_verify_ssl()
            settings_changed = True
    elif verify_ssl is not None:
        HTTP_MGR.httpx_params["verify"] = verify_ssl
        settings_changed = True
    _warn_if_ssl_verification_disabled(HTTP_MGR.httpx_params.get("verify", True))

    if proxy is not None:
        # The proxy belongs on the innermost transport, under the cache and the rate
        # limiter. As a client param, httpx2 mounts its own proxy transport for all://
        # in front of the supplied transport, and every request skips both.
        HTTP_MGR.proxy = proxy
        HTTP_MGR.httpx_params.pop("proxy", None)
        settings_changed = True

    if http2 is not None:
        HTTP_MGR.httpx_params["http2"] = http2
        settings_changed = True

    if timeout is not None:
        from httpx2 import Timeout
        HTTP_MGR.httpx_params["timeout"] = Timeout(timeout, connect=10.0)
        settings_changed = True

    # Force client recreation if settings changed and client already exists
    # This ensures new settings take effect even if client was already created
    if settings_changed and HTTP_MGR._client is not None:
        HTTP_MGR._client.close()
        HTTP_MGR._client = None


def disable_http_timeout() -> None:
    """Remove the default HTTP timeout — requests will wait indefinitely.

    Use only when blocking reads on stalled upstreams is acceptable
    (for example, long-running batch jobs with external supervision).
    By default the client has a 30s read/write/pool timeout configured;
    that timeout exists to prevent a single stalled SEC request from
    wedging a worker forever, so removing it should be a deliberate choice.

    `configure_http(timeout=None)` is intentionally a no-op (matches the
    "leave unchanged" semantics of the other parameters), which is why
    opting out lives behind this dedicated function.
    """
    HTTP_MGR.httpx_params.pop("timeout", None)
    if HTTP_MGR._client is not None:
        HTTP_MGR._client.close()
        HTTP_MGR._client = None


def get_http_config() -> dict:
    """
    Get current HTTP client configuration.

    Returns:
        dict: Current configuration including verify_ssl, cert_source, proxy,
        and timeout settings. cert_source is one of "os-store", "SSL_CERT_FILE",
        "SSL_CERT_DIR", "custom" or "disabled" (see get_cert_source).

    Example:
        >>> from edgar import get_http_config
        >>> config = get_http_config()
        >>> print(f"SSL verification: {config['verify_ssl']}")
    """
    params = HTTP_MGR.httpx_params
    cert_source = get_cert_source(params.get("verify", True))

    return {
        "verify_ssl": cert_source != "disabled",
        # True whenever the OS store is what verifies, which is the default
        # from 6.0, not only after configure_http(use_system_certs=True).
        "use_system_certs": cert_source == "os-store",
        "cert_source": cert_source,
        "proxy": HTTP_MGR.proxy,
        "timeout": params.get("timeout"),
        "http2": params.get("http2", False),
    }


HTTP_MGR = get_http_mgr(request_per_sec_limit=get_edgar_rate_limit_per_sec())


# One-time cache-clear migrations (#457, #672).
#
# Marker files are kept in <edgar-data-dir>/.migrations — OUTSIDE the cache
# directory — so that clearing the cache for one migration can never delete
# another migration's marker (Issue #1051: both markers used to live inside
# _tcache, so each import wiped the cache twice, forever).
#
# Maps migration id (the marker filename in .migrations) to the legacy marker
# filename that older versions kept inside the cache directory. A legacy marker
# means the migration already ran under an older version, so it is recorded in
# the new location without clearing again.
_CACHE_CLEAR_MIGRATIONS = {
    "locale_fix_457": ".locale_fix_457_applied",
    "empty_response_fix_672": ".empty_response_fix_672_applied",
}


def _apply_cache_clear_migrations(migrations: dict) -> bool:
    """
    Clear the HTTP cache at most once for whichever of `migrations` are pending.

    All pending/satisfied decisions are made up front, then the cache directory
    is removed at most once, then every marker is written — so a single pass
    over multiple migrations performs one clear, not one per migration.

    Returns:
        bool: True if the cache directory was cleared, False otherwise
    """
    import logging
    import shutil
    from pathlib import Path

    try:
        cache_dir = Path(get_cache_directory())
        migrations_dir = cache_dir.parent / ".migrations"

        # Decide what is pending BEFORE touching anything. A legacy marker
        # inside the cache directory counts as already applied (#1051).
        pending, already_applied = [], []
        for migration, legacy_name in migrations.items():
            marker_file = migrations_dir / migration
            try:
                if marker_file.exists():
                    continue
            except (PermissionError, OSError):
                # If we can't check the marker file, assume we need to proceed
                pass
            if (cache_dir / legacy_name).exists():
                already_applied.append(marker_file)
            else:
                pending.append(marker_file)

        if not pending and not already_applied:
            return False

        migrations_dir.mkdir(parents=True, exist_ok=True)

        cleared = False
        if pending and cache_dir.exists():
            shutil.rmtree(cache_dir)
            cleared = True
        cache_dir.mkdir(parents=True, exist_ok=True)
        for marker_file in pending + already_applied:
            marker_file.touch()
        return cleared

    except Exception as e:
        # Log error but don't fail - worst case user still has cache issues
        logging.getLogger(__name__).warning(
            "Failed to clear stale cache entries: %s. "
            "You may need to manually delete ~/.edgar/_tcache directory.", e
        )
        return False


def _run_import_time_cache_migrations() -> bool:
    """Run all one-time cache-clear migrations as a single pass (at most one clear)."""
    return _apply_cache_clear_migrations(_CACHE_CLEAR_MIGRATIONS)


def clear_empty_cached_responses():
    """
    One-time cache clearing function to remove potentially stale empty responses (Issue #672).

    The cache-forever rule for /Archives/edgar/data could permanently cache empty or
    error responses from transient SEC outages. Since we cannot distinguish good from
    bad cached entries without inspecting each file, this performs a full cache clear
    once per installation when upgrading to the version with the fix.

    After clearing, the retry-with-bypass logic in FilingSGML.from_source() prevents
    future empty responses from being permanently cached.

    Returns:
        bool: True if cache was cleared, False if already cleared previously
    """
    return _apply_cache_clear_migrations(
        {"empty_response_fix_672": _CACHE_CLEAR_MIGRATIONS["empty_response_fix_672"]}
    )


def clear_locale_corrupted_cache():
    """
    One-time cache clearing function to remove locale-corrupted cache files from Issue #457.

    This function addresses a specific issue where cache files created with non-English locales
    (Chinese, Japanese, German, etc.) contain timestamps that cannot be deserialized after
    the locale fix was applied in v4.19.0.

    The function:
    1. Checks for a marker file (kept outside the cache directory) to avoid repeated clearing
    2. Clears the HTTP cache directory if the migration is pending
    3. Creates the marker file to prevent future clearing

    This is safe to call multiple times - it will only clear cache once per installation.

    Returns:
        bool: True if cache was cleared, False if already cleared previously
    """
    return _apply_cache_clear_migrations(
        {"locale_fix_457": _CACHE_CLEAR_MIGRATIONS["locale_fix_457"]}
    )


# Run the migrations once per process, before the first request can read the
# cache. This used to happen in edgar/__init__.py, which no longer imports any
# submodule (GH #1325); every request goes through this module, so running here
# keeps "before the cache is first used". Never fatal.
try:
    _run_import_time_cache_migrations()
except Exception as _error:  # not critical: the cache may still hold stale entries
    log.debug("One-time cache migrations failed: %s", _error)
