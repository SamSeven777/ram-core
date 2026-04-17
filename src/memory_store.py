"""Persistent memory store and self-improvement state for R.A.M."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Any, Optional
from uuid import uuid4

from config import BASE_DIR


MEMORY_DIR = BASE_DIR / "memory"
MEMORY_FILE = MEMORY_DIR / "ram_memory.jsonl"
PROCEDURAL_FILE = MEMORY_DIR / "ram_procedural_skills.jsonl"
PROPOSAL_FILE = MEMORY_DIR / "ram_improvement_proposals.jsonl"


class MemoryStore:
    """JSONL-backed episodic, procedural, and proposal memory layers."""

    def __init__(self, path: Optional[Path] = None, max_entries: int = 2000) -> None:
        self.path = path or MEMORY_FILE
        self.max_entries = max_entries
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.touch(exist_ok=True)
        PROCEDURAL_FILE.touch(exist_ok=True)
        PROPOSAL_FILE.touch(exist_ok=True)

    def append_event(self, kind: str, content: str, meta: Optional[dict[str, Any]] = None) -> None:
        """Persist one event record to memory."""
        record = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "record_type": "event",
            "kind": kind,
            "content": content,
            "meta": meta or {},
        }
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=True) + "\n")

        self._trim_if_needed()

    def start_episode(self, task_text: str) -> str:
        """Create a new episode and return its id."""
        episode_id = str(uuid4())
        self.append_event(
            "episode_start",
            task_text,
            meta={"episode_id": episode_id},
        )
        return episode_id

    def append_episode_event(
        self,
        episode_id: str,
        kind: str,
        content: str,
        meta: Optional[dict[str, Any]] = None,
    ) -> None:
        """Append an event linked to a specific episode."""
        details = dict(meta or {})
        details["episode_id"] = episode_id
        self.append_event(kind, content, meta=details)

    def close_episode(self, episode_id: str, status: str, summary: str) -> None:
        """Mark episode closure for retrieval and analytics."""
        self.append_event(
            "episode_end",
            summary,
            meta={"episode_id": episode_id, "status": status},
        )

    def add_reflection(
        self,
        episode_id: str,
        reflection: dict[str, Any],
    ) -> None:
        """Persist structured reflection output."""
        payload = {
            "record_type": "reflection",
            "episode_id": episode_id,
            "reflection": reflection,
            "ts": datetime.now(timezone.utc).isoformat(),
        }
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=True) + "\n")
        self._trim_if_needed()

    def maybe_promote_skill(
        self,
        command_text: str,
        episode_id: str,
        notes: str = "",
        threshold: int = 3,
    ) -> Optional[dict[str, Any]]:
        """Promote recurring successful commands into procedural skills."""
        normalized = self._normalize_command(command_text)
        if not normalized:
            return None

        skills = self._read_jsonl(PROCEDURAL_FILE)
        existing: Optional[dict[str, Any]] = None
        for skill in skills:
            if skill.get("normalized_command") == normalized:
                existing = skill
                break

        now = datetime.now(timezone.utc).isoformat()
        if existing is None:
            existing = {
                "record_type": "procedural_skill",
                "skill_id": str(uuid4()),
                "normalized_command": normalized,
                "command_template": command_text.strip(),
                "success_count": 0,
                "first_seen": now,
                "last_seen": now,
                "source_episode_ids": [],
                "notes": notes.strip(),
            }
            skills.append(existing)

        existing["success_count"] = int(existing.get("success_count", 0)) + 1
        existing["last_seen"] = now
        episode_ids = list(existing.get("source_episode_ids", []))
        if episode_id not in episode_ids:
            episode_ids.append(episode_id)
        existing["source_episode_ids"] = episode_ids
        if notes and not existing.get("notes"):
            existing["notes"] = notes.strip()

        self._write_jsonl(PROCEDURAL_FILE, skills)

        if int(existing.get("success_count", 0)) >= threshold:
            return existing
        return None

    def add_improvement_proposal(
        self,
        episode_id: str,
        title: str,
        rationale: str,
        change_commands: str,
        validation_commands: str,
        confidence: float,
    ) -> str:
        """Queue a self-improvement proposal for autonomous application."""
        proposal_id = str(uuid4())
        proposal = {
            "record_type": "improvement_proposal",
            "proposal_id": proposal_id,
            "episode_id": episode_id,
            "status": "pending",
            "title": title.strip()[:240],
            "rationale": rationale.strip()[:1200],
            "change_commands": change_commands.strip(),
            "validation_commands": validation_commands.strip(),
            "confidence": float(confidence),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "result": "",
        }
        with PROPOSAL_FILE.open("a", encoding="utf-8") as f:
            f.write(json.dumps(proposal, ensure_ascii=True) + "\n")
        return proposal_id

    def get_pending_proposals(self, limit: int = 1) -> list[dict[str, Any]]:
        """Return highest-confidence pending proposals first."""
        proposals = self._read_jsonl(PROPOSAL_FILE)
        pending = [p for p in proposals if p.get("status") == "pending"]
        pending.sort(key=lambda p: float(p.get("confidence", 0.0)), reverse=True)
        return pending[:limit]

    def update_proposal_status(self, proposal_id: str, status: str, result: str) -> bool:
        """Update one proposal status and persist changes."""
        proposals = self._read_jsonl(PROPOSAL_FILE)
        changed = False
        now = datetime.now(timezone.utc).isoformat()
        for proposal in proposals:
            if proposal.get("proposal_id") != proposal_id:
                continue
            proposal["status"] = status
            proposal["result"] = result.strip()[:4000]
            proposal["updated_at"] = now
            changed = True
            break

        if changed:
            self._write_jsonl(PROPOSAL_FILE, proposals)
        return changed

    def recent_events(self, limit: int = 12) -> list[dict[str, Any]]:
        """Return recent valid events in chronological order."""
        try:
            lines = self.path.read_text(encoding="utf-8").splitlines()
        except FileNotFoundError:
            return []

        events: list[dict[str, Any]] = []
        for raw in lines[-max(limit * 3, limit) :]:
            raw = raw.strip()
            if not raw:
                continue
            try:
                event = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if isinstance(event, dict):
                events.append(event)

        return events[-limit:]

    def render_recent_context(self, limit: int = 12, max_chars: int = 2400) -> str:
        """Format recent events into compact context for the model."""
        events = self.recent_events(limit=limit)
        if not events:
            return "[no stored memory yet]"

        lines: list[str] = []
        for event in events:
            kind = str(event.get("kind", "event"))
            ts = str(event.get("ts", ""))
            content = str(event.get("content", "")).replace("\n", " ").strip()
            if len(content) > 240:
                content = content[:240] + "..."
            lines.append(f"- {ts} | {kind}: {content}")

        context = "\n".join(lines)
        if len(context) > max_chars:
            context = "...\n" + context[-max_chars:]
        return context

    def render_similar_context(self, query: str, limit: int = 6, max_chars: int = 2400) -> str:
        """Return top similar completed episode summaries for retrieval context."""
        query_terms = self._tokenize(query)
        if not query_terms:
            return "[no similar episodes]"

        scored: list[tuple[int, dict[str, Any]]] = []
        for event in self.recent_events(limit=300):
            if event.get("kind") != "episode_end":
                continue
            content = str(event.get("content", ""))
            terms = self._tokenize(content)
            score = len(query_terms.intersection(terms))
            if score <= 0:
                continue
            scored.append((score, event))

        if not scored:
            return "[no similar episodes]"

        scored.sort(key=lambda item: item[0], reverse=True)
        lines: list[str] = []
        for _, event in scored[:limit]:
            ts = str(event.get("ts", ""))
            status = str(event.get("meta", {}).get("status", "unknown"))
            content = str(event.get("content", "")).replace("\n", " ").strip()
            if len(content) > 240:
                content = content[:240] + "..."
            lines.append(f"- {ts} | {status}: {content}")

        context = "\n".join(lines)
        if len(context) > max_chars:
            context = context[:max_chars] + "..."
        return context

    def render_procedural_context(self, query: str, limit: int = 4, max_chars: int = 2000) -> str:
        """Return relevant promoted skills sorted by confidence and relevance."""
        query_terms = self._tokenize(query)
        skills = self._read_jsonl(PROCEDURAL_FILE)
        if not skills:
            return "[no promoted skills yet]"

        scored: list[tuple[int, int, dict[str, Any]]] = []
        for skill in skills:
            template = str(skill.get("command_template", ""))
            terms = self._tokenize(template)
            relevance = len(query_terms.intersection(terms)) if query_terms else 0
            successes = int(skill.get("success_count", 0))
            if relevance <= 0 and successes < 3:
                continue
            scored.append((relevance, successes, skill))

        if not scored:
            return "[no relevant promoted skills]"

        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        lines: list[str] = []
        for relevance, successes, skill in scored[:limit]:
            template = str(skill.get("command_template", "")).replace("\n", " ; ").strip()
            if len(template) > 220:
                template = template[:220] + "..."
            lines.append(
                f"- skill#{skill.get('skill_id')} | success_count={successes} | relevance={relevance} | {template}"
            )

        context = "\n".join(lines)
        if len(context) > max_chars:
            context = context[:max_chars] + "..."
        return context

    def _trim_if_needed(self) -> None:
        """Keep memory file bounded to the most recent max_entries lines."""
        lines = self.path.read_text(encoding="utf-8").splitlines()
        if len(lines) <= self.max_entries:
            return

        trimmed = lines[-self.max_entries :]
        self.path.write_text("\n".join(trimmed) + "\n", encoding="utf-8")

    def _read_jsonl(self, path: Path) -> list[dict[str, Any]]:
        """Read JSONL records from a file, skipping malformed lines."""
        try:
            raw_lines = path.read_text(encoding="utf-8").splitlines()
        except FileNotFoundError:
            return []

        records: list[dict[str, Any]] = []
        for raw in raw_lines:
            raw = raw.strip()
            if not raw:
                continue
            try:
                data = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if isinstance(data, dict):
                records.append(data)
        return records

    def _write_jsonl(self, path: Path, records: list[dict[str, Any]]) -> None:
        """Write full JSONL file from record list."""
        payload = "\n".join(json.dumps(record, ensure_ascii=True) for record in records)
        if payload:
            payload += "\n"
        path.write_text(payload, encoding="utf-8")

    def _normalize_command(self, command_text: str) -> str:
        """Normalize command text for repeat detection and skill promotion."""
        text = re.sub(r"\s+", " ", command_text.strip())
        return text[:500]

    def _tokenize(self, text: str) -> set[str]:
        """Tokenize text into lowercase terms for simple relevance scoring."""
        return {
            token
            for token in re.findall(r"[a-zA-Z0-9_\-.]{3,}", (text or "").lower())
            if not token.isdigit()
        }
