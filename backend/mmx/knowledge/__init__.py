"""Curated knowledge base: the single source of truth for concepts, formulas and how the workbench is operated.

The Insights Agent answers concept questions only from these sections (and must cite them as [kb:<id>]); the
Methodology page renders the same file. Retrieval is keyword scoring: the file is small and curated, so a vector
store would add a dependency without adding accuracy.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

PATH = Path(__file__).with_name("methodology.md")
_WORD = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*")
_STOP = {"the", "a", "an", "is", "are", "of", "to", "in", "and", "or", "for", "on", "what", "why", "how", "does", "do", "it", "this",
         "that", "with", "we", "you", "i", "be", "by", "my", "our", "can", "me", "about", "explain", "mean", "means", "tell"}


@dataclass
class Section:
    id: str
    title: str
    keywords: list[str]
    body: str
    terms: set[str] = field(default_factory=set)

    def public(self) -> dict[str, Any]:
        return {"id": self.id, "title": self.title, "text": self.body}


def _tokens(text: str) -> list[str]:
    return [t for t in _WORD.findall(text.lower()) if t not in _STOP]


@lru_cache(maxsize=1)
def sections() -> tuple[Section, ...]:
    text = PATH.read_text(encoding="utf-8")
    out: list[Section] = []
    for chunk in re.split(r"^## ", text, flags=re.M)[1:]:
        lines = chunk.strip().splitlines()
        title = lines[0].strip()
        sid = next((ln.split(":", 1)[1].strip() for ln in lines[1:3] if ln.startswith("id:")), "")
        kw = next((ln.split(":", 1)[1] for ln in lines[1:3] if ln.startswith("keywords:")), "")
        body = "\n".join(ln for ln in lines[1:] if not ln.startswith(("id:", "keywords:"))).strip()
        if not sid:
            continue
        keywords = [k.strip().lower() for k in kw.split(",") if k.strip()]
        out.append(Section(sid, title, keywords, body, set(_tokens(title + " " + " ".join(keywords) + " " + body))))
    return tuple(out)


def get(section_id: str) -> Section | None:
    return next((s for s in sections() if s.id == section_id), None)


def ids() -> list[str]:
    return [s.id for s in sections()]


def search(query: str, k: int = 3) -> list[Section]:
    """Keyword scoring: whole keyword phrases in the query weigh most, then title words, then body words."""
    q = query.lower()
    qt = set(_tokens(q))
    scored = []
    for s in sections():
        score = 0.0
        for kw in s.keywords:
            if kw and re.search(r"\b" + re.escape(kw) + r"\b", q):
                score += 3.0 + 0.5 * kw.count(" ")
        score += 1.5 * len(qt & set(_tokens(s.title)))
        score += 0.3 * len(qt & s.terms)
        if score > 0:
            scored.append((score, s))
    scored.sort(key=lambda x: -x[0])
    return [s for _, s in scored[:k]]


def thresholds(section_ids: list[str]) -> set[float]:
    """Numbers that appear in the given sections (thresholds, breakevens, counts)."""
    vals: set[float] = set()
    for sid in section_ids:
        s = get(sid)
        if s:
            for m in re.findall(r"(?<![A-Za-z_])\d+(?:\.\d+)?", s.body):
                vals.add(float(m))
    return vals
