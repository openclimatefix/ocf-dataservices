import http.client
import logging
import threading
import time
import urllib.parse
import xml.etree.ElementTree as ET
from types import TracebackType
from typing import Self

logger = logging.getLogger(__name__)

AWS_DEFAULT_BUCKET_URL = "https://met-office-atmospheric-model-data.s3.eu-west-2.amazonaws.com"

_RETRYABLE_STATUSES = frozenset({429, 500, 502, 503, 504})
_S3_NS = "{http://s3.amazonaws.com/doc/2006-03-01/}"


class MetOfficeAwsClient:
    """Anonymous HTTP client for the MetOffice atmospheric model data S3 bucket.

    Uses thread-local persistent `http.client` connections, so a single client can be shared
    between worker threads. Call :meth:`close` (or use `with MetOfficeAwsClient() as client:`)
    to close all worker sockets when done.
    """

    def __init__(
        self,
        bucket_url: str = AWS_DEFAULT_BUCKET_URL,
        max_retries: int = 5,
        timeout: float = 60.0,
        backoff_seconds: float = 1.0,
        max_backoff_seconds: float = 30.0,
    ) -> None:
        parsed = urllib.parse.urlsplit(bucket_url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError(f"Invalid bucket URL: {bucket_url!r}")
        self.bucket_url = bucket_url.rstrip("/")
        self._scheme = parsed.scheme
        self._host = parsed.hostname
        self._port = parsed.port
        self._base_path = parsed.path.rstrip("/")
        self.max_retries = max_retries
        self.timeout = timeout
        self.backoff_seconds = backoff_seconds
        self.max_backoff_seconds = max_backoff_seconds
        self._local = threading.local()
        self._conns_lock = threading.Lock()
        self._conns: list[http.client.HTTPConnection] = []

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        """Close all persistent HTTP connections opened across worker threads."""
        with self._conns_lock:
            conns = list(self._conns)
            self._conns.clear()
        for conn in conns:
            conn.close()
        self._local = threading.local()

    def _get_connection(self) -> http.client.HTTPConnection:
        conn: http.client.HTTPConnection | None = getattr(self._local, "conn", None)
        if conn is None:
            conn_cls = (
                http.client.HTTPSConnection
                if self._scheme == "https"
                else http.client.HTTPConnection
            )
            conn = conn_cls(self._host, self._port, timeout=self.timeout)
            with self._conns_lock:
                self._conns.append(conn)
            self._local.conn = conn
        return conn

    def _reset_connection(self) -> None:
        conn: http.client.HTTPConnection | None = getattr(self._local, "conn", None)
        if conn is not None:
            with self._conns_lock:
                try:
                    self._conns.remove(conn)
                except ValueError:
                    pass
            conn.close()
        self._local.conn = None

    def _url_path(self, key: str = "", query: dict[str, str] | None = None) -> str:
        path = f"{self._base_path}/{urllib.parse.quote(key.lstrip('/'), safe='/')}"
        if query:
            path = f"{path}?{urllib.parse.urlencode(query)}"
        return path

    def _get(self, path: str) -> bytes:
        """Perform an HTTP GET request with retry/backoff, returning the response body."""
        last_error: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                conn = self._get_connection()
                conn.request("GET", path)
                resp = conn.getresponse()
                body = resp.read()
            except (http.client.HTTPException, OSError) as e:
                last_error = e
                self._reset_connection()
            else:
                if resp.status == 200:
                    return body
                if resp.status == 404:
                    raise FileNotFoundError(f"Object not found (HTTP 404): {path}")
                if resp.status not in _RETRYABLE_STATUSES:
                    raise OSError(f"Unexpected HTTP {resp.status} for GET {path}")
                last_error = OSError(f"HTTP {resp.status} for GET {path}")
            if attempt < self.max_retries - 1:
                delay = min(self.backoff_seconds * (2**attempt), self.max_backoff_seconds)
                logger.debug(
                    "Retrying GET %s in %.1fs (attempt %d/%d): %s",
                    path,
                    delay,
                    attempt + 1,
                    self.max_retries,
                    last_error,
                )
                time.sleep(delay)
        raise OSError(f"Request GET {path} failed after {self.max_retries} attempts: {last_error}")

    def list_run_objects(self, prefix: str) -> set[str]:
        """List every object key under `prefix` (following S3 pagination)."""
        objects: set[str] = set()
        token: str | None = None
        while True:
            query = {"list-type": "2", "prefix": prefix}
            if token is not None:
                query["continuation-token"] = token
            body = self._get(self._url_path("", query))
            root = ET.fromstring(body)
            for item in root.iter(f"{_S3_NS}Contents"):
                key = item.findtext(f"{_S3_NS}Key")
                if key is not None:
                    objects.add(key)
            truncated = (root.findtext(f"{_S3_NS}IsTruncated") or "false").lower() == "true"
            token = root.findtext(f"{_S3_NS}NextContinuationToken")
            if not truncated or not token:
                break
        return objects

    def fetch_bytes(self, key: str) -> bytes:
        """Download the full object at `key`."""
        return self._get(self._url_path(key))
