"""Optional API diagnostics. Local JSON overlap never substitutes for provider usage."""
from __future__ import annotations

from hashlib import sha256
import json
from typing import Any, Mapping


def compact_json(value: Any) -> bytes:
    # Keep object order, number types and every byte of opaque provider fields.
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")


def fingerprints(items: list[dict]) -> tuple[tuple[bytes, int], ...]:
    """Preserve ordered item boundaries without retaining a second image history."""
    return tuple((sha256(data).digest(), len(data)) for data in map(compact_json, items))


def _reported(value: Any, name: str) -> Any:
    if isinstance(value, Mapping):
        return value.get(name)
    # Some SDKs populate absent cache counts with a default zero on model_dump().
    fields = getattr(value, "model_fields_set", None)
    if fields is not None and name not in fields:
        return None
    return getattr(value, name, None)


def _count(*values: Any) -> int | None:
    return next((v for v in values if type(v) is int and v >= 0), None)


def cache_counts(usage: Any) -> dict:
    """Use the first reported alias once, including an explicit zero."""
    details = [_reported(usage, key) for key in ("input_tokens_details", "prompt_tokens_details")]
    reads = _count(*(_reported(d, "cached_tokens") for d in details),
                   _reported(usage, "cache_read_input_tokens"), _reported(usage, "prompt_cache_hit_tokens"))
    writes = _count(*(_reported(d, key) for d in details for key in
                      ("cache_write_tokens", "cache_creation_tokens", "cache_creation_input_tokens")),
                    _reported(usage, "cache_creation_input_tokens"))
    return {"cached_tokens": reads, "cache_write_tokens": writes}


class CacheTrace:
    """Last logical request per purpose, scoped to one agent within one case."""
    def __init__(self) -> None:
        self._previous = {}

    def record(self, call: dict, items=None) -> None:
        metadata = call.get("response_metadata") or {}
        counts = metadata.pop("cache_counts", None)
        call["cache"] = counts if counts is not None else cache_counts(metadata.get("usage"))
        # Hash each whole SDK input item separately. A common prefix can survive
        # compaction even if the complete previous input no longer matches.
        try:
            settings = sha256(compact_json(call.get("parameters"))).digest()
            if items is None:
                items = fingerprints(call["request_messages"])
        except (TypeError, ValueError, OverflowError, RecursionError):
            self._previous.pop(call["purpose"], None)
            return
        previous = self._previous.get(call["purpose"])
        self._previous[call["purpose"]] = settings, items
        matched = 0
        if previous is not None and previous[0] == settings:
            for old, new in zip(previous[1], items):
                if old != new:
                    break
                matched += 1
        # Count item bytes only, without array brackets and separating commas.
        call["cache"].update(
            logical_items=len(items), logical_item_bytes=sum(size for _, size in items),
            matched_items=matched, matched_item_bytes=sum(size for _, size in items[:matched]),
            same_parameters=None if previous is None else previous[0] == settings,
        )


def cache_totals(calls: list[dict]) -> dict:
    """Observed sums and coverage for this decision, including billed failed calls."""
    def totals(group):
        reads, writes = [], []
        covered_inputs = covered_reads = 0
        for call in group:
            cache = call.get("cache", {})
            read, write = cache.get("cached_tokens"), cache.get("cache_write_tokens")
            if read is not None:
                reads.append(read)
                inputs = _count((call.get("usage") or {}).get("input_tokens"))
                if inputs is not None and inputs >= read:
                    covered_inputs += inputs
                    covered_reads += read
            if write is not None:
                writes.append(write)
        return {"calls": len(group), "read_reports": len(reads), "write_reports": len(writes),
                "cached_tokens": sum(reads) if reads else None,
                "cache_write_tokens": sum(writes) if writes else None,
                "covered_input_tokens": covered_inputs,
                "hit_rate": covered_reads / covered_inputs if covered_inputs else None}

    return {purpose: totals([c for c in calls if purpose == "total" or c["purpose"] == purpose])
            for purpose in ("action", "summary", "total")}
