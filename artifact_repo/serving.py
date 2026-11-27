"""HTTP range serving over a pinned release.

A reader for one byte range opens *all* body files that intersect that range
and keeps them open until the range has been streamed.  That makes the
"maximum number of body files a hot range may open" budget a real runtime
property rather than a planning abstraction: the number of open handles is
exactly the number of distinct body files the range touches.

Integrity verification
---------------------
Every registered hot range carries the SHA-256 of its bytes as observed while
that release was published (old releases get the material backfilled after a
full product check against the registered product SHA-256).  When trusted
material exists for the exact interval being served:

1. a verification pass reads **only that interval**, in blocks of at most
   :data:`VERIFY_BLOCK` (1 MiB), hashes it and compares against the trusted
   digest; a mismatch raises :class:`~artifact_repo.store.BodyIntegrityError`
   *before any response body byte has been produced*;
2. the streaming pass reads the same interval a second time, block by block,
   and releases a block to the socket only after matching it against the
   per-block digests captured in pass one.  A block that changed underneath us
   is never yielded: the generator raises and the already-started HTTP
   transfer is interrupted, while every byte already sent was verified.

At most two passes over the requested interval are made, at most one 1 MiB
body block is buffered per stream, and the peak number of simultaneously open
body files stays exactly :func:`plan_open_count`.
"""

from __future__ import annotations

import builtins as _builtins
import hashlib
import re
from contextlib import ExitStack
from dataclasses import dataclass, field
from typing import Iterator

from .store import BodyIntegrityError, Release, Repo


def open(file, mode="r", *args, **kwargs):  # noqa: A001 - intentional indirection
    """Open a body file.

    This module-level indirection makes body reads instrumentable by patching
    either ``artifact_repo.serving.open`` or ``builtins.open``: calls always
    delegate dynamically to :func:`builtins.open`.
    """
    return _builtins.open(file, mode, *args, **kwargs)

RANGE_RE = re.compile(r"^bytes=(\d*)-(\d*)$")
STREAM_CHUNK = 64 * 1024
# Maximum body bytes buffered for one stream / one verification pass.
VERIFY_BLOCK = 1024 * 1024  # 1 MiB


@dataclass
class RangeSpec:
    start: int
    end: int  # inclusive

    @property
    def length(self) -> int:
        return self.end - self.start + 1

    def content_range(self, total: int) -> str:
        return f"bytes {self.start}-{self.end}/{total}"


@dataclass
class ServeStats:
    release_id: int = 0
    start: int = 0
    length: int = 0
    planned_opens: int = 0
    body_files_opened: int = 0
    bytes_sent: int = 0
    opened_body_ids: list[str] = field(default_factory=list)
    # Publish-time integrity verdict for this serve.  ``integrity_checked`` is
    # False when no trusted interval material existed (e.g. an arbitrary range
    # that is not a registered hot range); ``integrity_ok`` stays None then.
    integrity_checked: bool = False
    integrity_ok: bool | None = None
    trust_source: str | None = None
    expected_sha256: str | None = None
    verified_sha256: str | None = None
    integrity_error: str | None = None

    @property
    def verified(self) -> bool | None:
        return self.integrity_ok

    def as_dict(self) -> dict:
        return {
            "release_id": self.release_id,
            "start": self.start,
            "length": self.length,
            "planned_opens": self.planned_opens,
            "body_files_opened": self.body_files_opened,
            "bytes_sent": self.bytes_sent,
            "opened_body_ids": list(self.opened_body_ids),
            "integrity_checked": self.integrity_checked,
            "integrity_ok": self.integrity_ok,
            "verified": self.integrity_ok,
            "trust_source": self.trust_source,
            "expected_sha256": self.expected_sha256,
            "verified_sha256": self.verified_sha256,
            "integrity_error": self.integrity_error,
        }


class UnsatisfiableRange(Exception):
    pass


def parse_range_header(header: str | None, total: int) -> RangeSpec | None:
    """Parse a single-range ``Range`` header.

    Returns ``None`` when the header is absent, malformed or holds several
    ranges: RFC 9110 lets a server ignore bad range *syntax* and serve the
    full representation.  A syntactically valid range outside the
    representation raises :class:`UnsatisfiableRange` (HTTP 416).
    """
    if not header:
        return None
    header = header.strip()
    if "," in header:
        return None
    match = RANGE_RE.match(header)
    if not match:
        return None
    raw_start, raw_end = match.groups()
    if raw_start == "" and raw_end == "":
        return None
    if raw_start == "":
        suffix = int(raw_end)
        if suffix == 0 or total == 0:
            raise UnsatisfiableRange()
        return RangeSpec(max(total - suffix, 0), total - 1)
    start = int(raw_start)
    if raw_end == "":
        end = total - 1
    else:
        end = int(raw_end)
        if end < start:
            raise UnsatisfiableRange()
    if start >= total:
        raise UnsatisfiableRange()
    return RangeSpec(start, min(end, total - 1))


def intersecting_segments(release: Release, start: int, length: int):
    end = start + length
    return [
        seg
        for seg in release.segments
        if seg.offset < end and seg.offset + seg.size > start
    ]


def plan_open_count(release: Release, start: int, length: int) -> int:
    """Distinct body files a request for this range must open."""
    return len({seg.body_id for seg in intersecting_segments(release, start, length)})


def _work_items(release: Release, start: int, length: int, hits=None):
    """Yield ``(segment, body_offset, take)`` pieces covering the interval."""
    if hits is None:
        hits = intersecting_segments(release, start, length)
    range_end = start + length
    for seg in hits:
        seg_start = max(start, seg.offset)
        seg_stop = min(range_end, seg.offset + seg.size)
        take = seg_stop - seg_start
        if take > 0:
            yield seg, seg_start - seg.offset, take


def _read_exact(fh, size: int) -> bytes:
    """Read exactly ``size`` bytes unless EOF is reached first.

    The returned value is at most ``size`` bytes; callers compare lengths.
    Regular local body files fill the request in a single read, but looping
    keeps the contract honest for short-read file objects.
    """
    pieces: list[bytes] = []
    remaining = size
    while remaining > 0:
        block = fh.read(remaining)
        if not block:
            break
        pieces.append(block)
        remaining -= len(block)
    if len(pieces) == 1:
        return pieces[0]
    return b"".join(pieces)


def _open_handles(repo: Repo, hits, stack: ExitStack) -> tuple[dict[str, object], list[str]]:
    """Open each distinct intersecting body once inside ``stack``."""
    handles: dict[str, object] = {}
    body_ids: list[str] = []
    for seg in hits:
        path = repo.body_path_for(seg.body_id)
        if path not in handles:
            handles[path] = stack.enter_context(open(path, "rb"))
            body_ids.append(seg.body_id)
    return handles, body_ids


@dataclass
class RangeVerification:
    """Result of the eager verification pass (pass one)."""

    start: int
    length: int
    expected_sha256: str | None
    actual_sha256: str
    # Per VERIFY_BLOCK digest sequence consumed by the streaming pass.
    block_digests: list[str]
    block_size: int
    read_bytes: int
    body_ids: list[str]
    trust_source: str = "registered-range"

    def as_dict(self) -> dict:
        return {
            "start": self.start,
            "length": self.length,
            "expected_sha256": self.expected_sha256,
            "actual_sha256": self.actual_sha256,
            "block_digests": list(self.block_digests),
            "block_size": self.block_size,
            "read_bytes": self.read_bytes,
            "body_ids": list(self.body_ids),
            "trust_source": self.trust_source,
        }


def verify_product_range(
    repo: Repo,
    release: Release,
    start: int,
    length: int,
    expected_sha256: str | None,
    *,
    trust_source: str = "registered-range",
    stats: ServeStats | None = None,
) -> RangeVerification:
    """Pass one: read exactly the requested interval and verify its digest.

    Raises :class:`BodyIntegrityError` on a digest mismatch or a truncated
    body.  When ``expected_sha256`` is None the interval is only hashed (no
    trust decision is possible); callers normally skip this function then.
    """
    if start < 0 or length < 0 or start + length > release.total_size:
        raise BodyIntegrityError(
            f"区间 {start}+{length} 超出发布 #{release.id} 的成品范围 "
            f"{release.total_size} 字节",
            release_id=release.id,
            start=start,
            length=length,
        )
    hits = intersecting_segments(release, start, length)
    whole = hashlib.sha256()
    block_digests: list[str] = []
    read_bytes = 0
    body_ids: list[str] = []
    with ExitStack() as stack:
        handles, body_ids = _open_handles(repo, hits, stack)
        if stats is not None:
            # Same distinct-body handle set the streaming pass would open.
            stats.body_files_opened = len(handles)
            stats.opened_body_ids = list(body_ids)
        for seg, body_offset, take in _work_items(release, start, length, hits):
            fh = handles[repo.body_path_for(seg.body_id)]
            fh.seek(body_offset)
            left = take
            while left > 0:
                want = min(VERIFY_BLOCK, left)
                block = _read_exact(fh, want)
                if len(block) != want:
                    raise BodyIntegrityError(
                        f"正文 {seg.body_id} 在区间 {start}+{length} 内提前结束："
                        f"应有 {want} 字节，实得 {len(block)} 字节",
                        release_id=release.id,
                        start=start,
                        length=length,
                        body_id=seg.body_id,
                    )
                whole.update(block)
                block_digests.append(hashlib.sha256(block).hexdigest())
                read_bytes += len(block)
                left -= len(block)
    actual = whole.hexdigest()
    if stats is not None:
        stats.expected_sha256 = expected_sha256
        stats.verified_sha256 = actual
        stats.trust_source = trust_source
    if expected_sha256 and actual.lower() != str(expected_sha256).lower():
        message = (
            f"区间 bytes={start}-{start + length - 1}（长度 {length}）的 "
            f"SHA-256 与发布 #{release.id} 时登记的字节摘要不符："
            f"应为 {expected_sha256}，实读 {actual}；"
            "卷上正文可能已被等长改写或损坏，尚未发送任何正文，已拒绝本次下载"
        )
        if stats is not None:
            stats.integrity_checked = True
            stats.integrity_ok = False
            stats.integrity_error = message
        raise BodyIntegrityError(
            message,
            release_id=release.id,
            expected_sha256=expected_sha256,
            actual_sha256=actual,
            start=start,
            length=length,
        )
    return RangeVerification(
        start=start,
        length=length,
        expected_sha256=expected_sha256,
        actual_sha256=actual,
        block_digests=block_digests,
        block_size=VERIFY_BLOCK,
        read_bytes=read_bytes,
        body_ids=body_ids,
        trust_source=trust_source,
    )


def resolve_trusted_digest(repo: Repo, release: Release, start: int, length: int):
    """Resolve publish-time trusted bytes for an exact interval.

    Returns ``(expected_sha256_or_None, source, release_to_use)``.  Exact
    registered hot ranges win; legacy entries without a digest go through the
    product-SHA audit/backfill; the whole-product interval uses
    ``product_sha256``.  Raises :class:`BodyIntegrityError` when legacy
    backfill proves the product corrupt.
    """
    check = Repo.find_range_check(release, start, length)
    if check is not None:
        digest = check.get("sha256")
        if digest:
            return str(digest), "registered-range-sha256", release
        refreshed = repo.ensure_range_materials(release.id)
        fresh = Repo.find_range_check(refreshed, start, length)
        digest = fresh.get("sha256") if fresh else None
        if digest:
            return str(digest), "product-sha256-backfilled-range", refreshed
        return None, None, refreshed
    if start == 0 and length == release.total_size:
        return release.product_sha256, "registered-product-sha256", release
    return None, None, release


def iter_product_bytes(
    repo: Repo,
    release: Release,
    start: int,
    length: int,
    stats: ServeStats,
    block_proofs: list[str] | tuple[str, ...] | str | bool | None = None,
    *,
    expected_sha256: str | None = None,
    verify: bool | None = None,
) -> Iterator[bytes]:
    """Yield the requested product bytes, holding all intersecting bodies open.

    Opening every intersecting body up front and closing them together is
    what makes the open-file budget enforceable: at the peak of the read the
    process holds exactly ``plan_open_count`` handles for this range.

    With no arguments beyond the original five, a bare direct call resolves
    publish-time material itself and verifies when the exact interval is a
    registered hot range or the whole product; arbitrary unattested intervals
    keep the original single raw pass.  Verification can also be driven
    explicitly:

    * ``block_proofs`` as a sequence of per-block digests captured by
      :func:`verify_product_range` (the eager web response path);
    * ``expected_sha256`` (or a SHA string passed positionally sixth) — pass
      one is run lazily on the first iteration and pass two is proof-gated;
    * ``verify=False`` — always stream one raw pass without any enforcement
      (used by the local snapshot hasher and the already-verified web path).

    A failed check raises :class:`BodyIntegrityError` instead of emitting the
    bad block, so a response that already started is interrupted at the
    first changed block.
    """
    # Backwards/alternative calling-convention normalisation.
    if isinstance(block_proofs, str):
        expected_sha256 = block_proofs
        block_proofs = None
    elif block_proofs is True:
        verify = True
        block_proofs = None
    elif block_proofs is False:
        block_proofs = None
        verify = False
    # By default a bare direct call also enforces publish-time material when
    # the interval has some; callers that implement their own eager pass one
    # (the web view, the raw snapshot hasher) pass verify=False.
    if verify is not False and expected_sha256 is None and block_proofs is None:
        expected_sha256, _source, release = resolve_trusted_digest(
            repo, release, start, length
        )
        # An interval without registered/product material resolves to None
        # and is served with the original single raw pass below.

    hits = intersecting_segments(release, start, length)
    if expected_sha256 is not None and block_proofs is None:
        # Direct-caller convenience: pass one runs on first iteration.
        verification = verify_product_range(
            repo,
            release,
            start,
            length,
            expected_sha256,
            stats=stats,
        )
        block_proofs = verification.block_digests
        stats.integrity_checked = True
        stats.integrity_ok = True
        stats.verified_sha256 = verification.actual_sha256
    range_end = start + length
    handles: dict[str, object] = {}
    body_of_path: dict[str, str] = {}
    with ExitStack() as stack:
        for seg in hits:
            path = repo.body_path_for(seg.body_id)
            if path not in handles:
                handles[path] = stack.enter_context(open(path, "rb"))
                body_of_path[path] = seg.body_id
        stats.body_files_opened = len(handles)
        stats.opened_body_ids = list(body_of_path.values())
        served = 0
        proof_index = 0
        for seg in hits:
            seg_start = max(start, seg.offset)
            seg_stop = min(range_end, seg.offset + seg.size)
            take = seg_stop - seg_start
            if take <= 0:
                continue
            path = repo.body_path_for(seg.body_id)
            fh = handles[path]
            fh.seek(seg_start - seg.offset)
            left = take

            if block_proofs is None:
                # Unverified / legacy streaming path: fixed 64 KiB reads.
                while left > 0:
                    block = fh.read(min(STREAM_CHUNK, left))
                    if not block:
                        raise OSError(f"正文 {seg.body_id} 在区间内提前结束")
                    stats.bytes_sent += len(block)
                    served += len(block)
                    left -= len(block)
                    yield block
                continue

            # Verified second pass: at most one VERIFY_BLOCK is cached, and it
            # is only released in STREAM_CHUNK pieces after proof matching.
            while left > 0:
                want = min(VERIFY_BLOCK, left)
                block = _read_exact(fh, want)
                if len(block) != want:
                    raise OSError(
                        f"正文 {seg.body_id} 在区间内提前结束："
                        f"应有 {want} 字节，实得 {len(block)} 字节"
                    )
                if proof_index >= len(block_proofs):
                    raise BodyIntegrityError(
                        "二次读取的分块数量超过首次核验记录，传输已中断",
                        release_id=release.id,
                        start=start,
                        length=length,
                        body_id=seg.body_id,
                    )
                proof = block_proofs[proof_index]
                proof_index += 1
                if hashlib.sha256(block).hexdigest() != proof:
                    message = (
                        f"发布 #{release.id} 区间 {start}+{length} 在首次核验后"
                        f"发生变化或损坏（正文 {seg.body_id}）；"
                        "已中断传输，损坏分块的字节不会发出"
                    )
                    stats.integrity_ok = False
                    stats.integrity_error = message
                    raise BodyIntegrityError(
                        message,
                        release_id=release.id,
                        start=start,
                        length=length,
                        body_id=seg.body_id,
                    )
                for offset in range(0, len(block), STREAM_CHUNK):
                    piece = block[offset : offset + STREAM_CHUNK]
                    stats.bytes_sent += len(piece)
                    served += len(piece)
                    yield piece
                left -= len(block)

        if block_proofs is not None and proof_index != len(block_proofs):
            raise BodyIntegrityError(
                "二次读取的分块数量少于首次核验记录，传输已中断",
                release_id=release.id,
                start=start,
                length=length,
            )
    if served != length:
        raise OSError("发布清单覆盖的字节数少于请求区间")


def verified_stream(
    repo: Repo,
    release: Release,
    start: int,
    length: int,
    stats: ServeStats,
    expected_sha256: str,
    *,
    trust_source: str = "registered-range",
) -> Iterator[bytes]:
    """Eagerly verify pass one, then return the proof-gated streaming pass.

    Calling this regular function runs pass one immediately, so callers (the
    Flask view) can convert a :class:`BodyIntegrityError` into a clean error
    response before HTTP headers/body are emitted.  The returned iterator
    performs at most the second read pass.
    """
    verification = verify_product_range(
        repo,
        release,
        start,
        length,
        expected_sha256,
        trust_source=trust_source,
        stats=stats,
    )
    stats.integrity_checked = True
    stats.integrity_ok = True
    stats.verified_sha256 = verification.actual_sha256
    return iter_product_bytes(
        repo,
        release,
        start,
        length,
        stats,
        block_proofs=verification.block_digests,
    )


def digest_range(repo: Repo, release: Release, start: int, length: int) -> str:
    """Raw on-disk snapshot digest (deliberately no publish-time enforcement)."""
    stats = ServeStats()
    h = hashlib.sha256()
    for block in iter_product_bytes(
        repo, release, start, length, stats, verify=False
    ):
        h.update(block)
    return h.hexdigest()


# Descriptive aliases for callers/tests that phrase the operation differently.
verify_range = verify_product_range
verify_and_stream = verified_stream
