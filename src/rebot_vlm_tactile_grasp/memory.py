"""Persistent tactile grasp experience memory (learns real stiffness, weight & slip lessons)."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Union

from .schemas import GraspMemoryEntry


def normalize_object_key(name: str) -> str:
    cleaned = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", " ", str(name or "").strip().lower()).strip()
    return cleaned or "object"


def _token_set(text: str) -> set[str]:
    norm = normalize_object_key(text)
    toks = {t for t in norm.split() if len(t) >= 2}
    if not toks and norm:
        toks.add(norm)
    return toks


class GraspMemoryStore:
    """JSON-backed object force/stiffness experience store for closed-loop VLM learning."""

    def __init__(self, path: Union[str, Path], *, enabled: bool = True, max_entries: int = 500) -> None:
        self.path = Path(path)
        self.enabled = bool(enabled)
        self.max_entries = max(10, int(max_entries))
        self._entries: List[GraspMemoryEntry] = []
        if self.enabled and self.path.is_file():
            self._load()

    def _load(self) -> None:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                self._entries = [GraspMemoryEntry.from_dict(item) for item in raw if isinstance(item, dict)]
        except Exception:
            self._entries = []

    def _save(self) -> None:
        if not self.enabled:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".json.tmp")
        payload = [e.to_dict() for e in self._entries[-self.max_entries :]]
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.path)

    def __len__(self) -> int:
        return len(self._entries)

    def list_recent(self, limit: int = 10) -> List[GraspMemoryEntry]:
        return list(reversed(self._entries[-max(1, int(limit)) :]))

    def record(self, entry: GraspMemoryEntry) -> GraspMemoryEntry:
        if not entry.timestamp:
            entry.timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        if not entry.object_key:
            entry.object_key = normalize_object_key(entry.target_name)
        self._entries.append(entry)
        if len(self._entries) > self.max_entries:
            self._entries = self._entries[-self.max_entries :]
        self._save()
        return entry

    def find_best_match(
        self,
        target_name: str,
        *,
        material: Optional[str] = None,
        require_success: bool = True,
    ) -> Optional[GraspMemoryEntry]:
        """Return the most recent matching tactile experience for `target_name`."""
        key = normalize_object_key(target_name)
        q_tokens = _token_set(target_name)
        mat_tokens = _token_set(material) if material else set()

        best_entry: Optional[GraspMemoryEntry] = None
        best_score = 0.0

        # Iterate newest-first so ties prefer the most recent real-robot outcome
        for recency_idx, entry in enumerate(reversed(self._entries)):
            if require_success and not entry.success:
                continue
            score = 0.0
            if entry.object_key == key:
                score += 10.0
            else:
                e_tokens = _token_set(entry.target_name)
                overlap = len(q_tokens & e_tokens)
                if overlap > 0:
                    score += 5.0 * (overlap / max(1, len(q_tokens | e_tokens)))
                elif key in entry.object_key or entry.object_key in key:
                    score += 3.5

            if score <= 0.0:
                continue

            if mat_tokens and (mat_tokens & _token_set(entry.material)):
                score += 1.0
            # Slight recency bonus
            score += max(0.0, 0.5 - 0.01 * recency_idx)
            if score > best_score:
                best_score = score
                best_entry = entry

        return best_entry

    def query_relevant(
        self,
        instruction: str,
        candidate_labels: Optional[Sequence[str]] = None,
        *,
        limit: int = 4,
    ) -> List[GraspMemoryEntry]:
        """Retrieve up to `limit` distinct past lessons relevant to the current scene."""
        if not self._entries or limit <= 0:
            return []

        queries: List[str] = [instruction] + list(candidate_labels or [])
        q_tokens: set[str] = set()
        for q in queries:
            q_tokens |= _token_set(q)

        scored = []
        seen_keys: set[str] = set()
        for idx, entry in enumerate(reversed(self._entries)):
            if entry.object_key in seen_keys:
                continue
            e_tokens = _token_set(entry.target_name) | _token_set(entry.material)
            overlap = len(q_tokens & e_tokens)
            if overlap > 0 or not q_tokens:
                seen_keys.add(entry.object_key)
                scored.append((overlap * 2.0 - idx * 0.01, entry))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [item[1] for item in scored[:limit]]

    def clear(self) -> None:
        self._entries = []
        self._save()
