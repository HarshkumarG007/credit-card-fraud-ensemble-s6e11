"""Thread-safe pluggable sliding-window rate limiters: bounded in-memory LRU + optional shared Redis backend."""

from __future__ import annotations

from collections import OrderedDict, deque
import socket
import ssl
import threading
import time
from typing import Deque, List, Tuple
from urllib.parse import urlparse
import uuid


class InMemorySlidingWindowRateLimiter:
    """Bounded, thread-safe in-memory per-IP 60s sliding-window request limiter with deterministic LRU eviction."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._buckets: OrderedDict[str, Deque[float]] = OrderedDict()

    def reset(self) -> None:
        with self._lock:
            self._buckets.clear()

    def bucket_count(self) -> int:
        with self._lock:
            return len(self._buckets)

    def allow(self, client_key: str, limit_per_min: int, max_clients: int = 10000) -> bool:
        if limit_per_min <= 0:
            return True
        max_clients = max(1, max_clients)
        now = time.monotonic()
        cutoff = now - 60.0
        with self._lock:
            while self._buckets:
                _, oldest_q = next(iter(self._buckets.items()))
                if not oldest_q or oldest_q[-1] < cutoff:
                    self._buckets.popitem(last=False)
                else:
                    break

            q = self._buckets.get(client_key)
            if q is not None:
                while q and q[0] < cutoff:
                    q.popleft()
                if not q:
                    self._buckets.pop(client_key, None)
                    q = None

            if q is None:
                while len(self._buckets) >= max_clients:
                    self._buckets.popitem(last=False)
                q = deque()
                self._buckets[client_key] = q
            else:
                self._buckets.move_to_end(client_key)

            if len(q) >= limit_per_min:
                return False
            q.append(now)
            return True


def _encode_resp_command(*parts: str) -> bytes:
    buf = [f"*{len(parts)}\r\n".encode("ascii")]
    for part in parts:
        raw = part.encode("utf-8")
        buf.append(f"${len(raw)}\r\n".encode("ascii") + raw + b"\r\n")
    return b"".join(buf)


def _read_resp_line(sock: socket.socket) -> bytes:
    chunks = bytearray()
    while True:
        b = sock.recv(1)
        if not b:
            raise ConnectionError("Unexpected EOF from Redis server")
        chunks.extend(b)
        if len(chunks) >= 2 and chunks[-2:] == b"\r\n":
            return bytes(chunks[:-2])


def _read_resp_value(sock: socket.socket) -> object:
    line = _read_resp_line(sock)
    prefix, body = line[:1], line[1:]
    if prefix == b"+":
        return body.decode("utf-8", errors="replace")
    if prefix == b"-":
        raise RuntimeError(body.decode("utf-8", errors="replace"))
    if prefix == b":":
        return int(body)
    if prefix == b"$":
        length = int(body)
        if length == -1:
            return None
        data = bytearray()
        while len(data) < length + 2:
            chunk = sock.recv(length + 2 - len(data))
            if not chunk:
                raise ConnectionError("Truncated RESP bulk string")
            data.extend(chunk)
        return bytes(data[:-2]).decode("utf-8", errors="replace")
    if prefix == b"*":
        count = int(body)
        if count == -1:
            return None
        return [_read_resp_value(sock) for _ in range(count)]
    raise ValueError(f"Unsupported RESP prefix: {prefix!r}")


class RedisSlidingWindowRateLimiter:
    """Multi-worker shared 60s sorted-set sliding-window limiter using stdlib RESP2 or redis-py."""

    def __init__(self, redis_url: str, key_prefix: str = "nexus:ratelimit:") -> None:
        parsed = urlparse(redis_url)
        if parsed.scheme not in {"redis", "rediss"} or not parsed.hostname:
            raise ValueError("Invalid Redis URL scheme or host")
        self.redis_url = redis_url
        self.host = parsed.hostname
        self.port = int(parsed.port or 6379)
        self.use_tls = parsed.scheme == "rediss"
        self.password = parsed.password
        self.username = parsed.username
        self.db = int(parsed.path.lstrip("/") or "0") if parsed.path else 0
        self.key_prefix = key_prefix
        self._seq_lock = threading.Lock()
        self._seq = 0
        # Unique per-instance token prevents same-ms ZSET member collisions across workers
        self._instance_id = uuid.uuid4().hex[:8]

    def _next_nonce(self) -> str:
        with self._seq_lock:
            self._seq += 1
            return f"{self._instance_id}:{self._seq}"

    def _exec_pipeline_resp(self, commands: List[Tuple[str, ...]], timeout: float = 0.75) -> List[object]:
        raw_sock = socket.create_connection((self.host, self.port), timeout=timeout)
        sock: socket.socket = (
            ssl.create_default_context().wrap_socket(raw_sock, server_hostname=self.host) if self.use_tls else raw_sock
        )
        try:
            sock.settimeout(timeout)
            preamble: List[Tuple[str, ...]] = []
            if self.password:
                if self.username:
                    preamble.append(("AUTH", self.username, self.password))
                else:
                    preamble.append(("AUTH", self.password))
            if self.db:
                preamble.append(("SELECT", str(self.db)))

            all_cmds = preamble + commands
            payload = b"".join(_encode_resp_command(*c) for c in all_cmds)
            sock.sendall(payload)
            responses = [_read_resp_value(sock) for _ in all_cmds]
            return responses[len(preamble) :]
        finally:
            sock.close()

    def allow(self, client_key: str, limit_per_min: int) -> bool:
        if limit_per_min <= 0:
            return True
        now_ms = int(time.time() * 1000)
        cutoff_ms = now_ms - 60_000
        zkey = f"{self.key_prefix}{client_key}"
        member = f"{now_ms}:{self._next_nonce()}"
        cmds: List[Tuple[str, ...]] = [
            ("MULTI",),
            ("ZREMRANGEBYSCORE", zkey, "-inf", str(cutoff_ms)),
            ("ZADD", zkey, str(now_ms), member),
            ("ZCARD", zkey),
            ("EXPIRE", zkey, "75"),
            ("EXEC",),
        ]
        res = self._exec_pipeline_resp(cmds)
        exec_res = res[-1]
        if not isinstance(exec_res, list) or len(exec_res) < 3:
            raise RuntimeError("Unexpected Redis MULTI/EXEC response")
        count = int(exec_res[2])
        if count > limit_per_min:
            # Remove speculative entry so rejected bursts don't bloat the sorted set
            self._exec_pipeline_resp([("ZREM", zkey, member)])
            return False
        return True
