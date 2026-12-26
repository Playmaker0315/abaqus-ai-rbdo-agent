"""Lightweight local RAG retriever over engineering design standards (BM25 + bilingual synonyms)."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List


BILINGUAL_EXPANSIONS: Dict[str, List[str]] = {
    "应力": ["stress", "mises", "sigma", "yield", "s355", "safety", "allowable", "fkm", "eurocode"],
    "屈服": ["yield", "s355", "355", "stress", "safety"],
    "安全系数": ["safety", "factor", "sf", "eurocode", "fkm", "allowable"],
    "位移": ["deflection", "displacement", "stiffness", "delta", "cantilever"],
    "刚度": ["stiffness", "deflection", "displacement", "rib", "flange"],
    "频率": ["frequency", "modal", "resonance", "vibration", "hz", "150", "din"],
    "模态": ["modal", "frequency", "resonance", "hz", "150"],
    "共振": ["resonance", "frequency", "modal", "vibration", "50", "100", "150"],
    "材料": ["material", "s355", "steel", "modulus", "density", "din"],
    "制造": ["manufacturability", "welding", "hole", "clearance", "thickness", "gauge"],
    "工艺": ["manufacturability", "welding", "hole", "clearance", "thickness"],
    "网格": ["mesh", "s4r", "convergence", "shell", "fea", "nodes"],
    "局限": ["limitations", "3d", "solid", "fillet", "buckling", "contact", "weld"],
    "可靠": ["rbdo", "reliability", "surrogate", "uncertainty", "sigma", "verification"],
    "规范": ["standard", "din", "eurocode", "fkm", "limit", "allowable"],
}


@dataclass
class DocChunk:
    doc_id: str
    title: str
    content: str
    tokens: List[str]


def _tokenize(text: str) -> List[str]:
    lower = text.lower()
    # English/numeric tokens
    words = re.findall(r"[a-z0-9_]+", lower)
    # Expand Chinese engineering keywords to English domain terms
    extra: List[str] = []
    for zh_key, en_terms in BILINGUAL_EXPANSIONS.items():
        if zh_key in text:
            extra.extend(en_terms)
    return words + extra


class StandardsRAG:
    """BM25 retriever over markdown sections in knowledge/engineering_standards.md."""

    def __init__(self, md_path: str | Path) -> None:
        self.md_path = Path(md_path)
        self.chunks: List[DocChunk] = self._load_chunks()
        self.avg_dl = sum(len(c.tokens) for c in self.chunks) / max(len(self.chunks), 1)
        self.df: Counter[str] = Counter()
        for c in self.chunks:
            for tok in set(c.tokens):
                self.df[tok] += 1

    def _load_chunks(self) -> List[DocChunk]:
        text = self.md_path.read_text(encoding="utf-8")
        sections = re.split(r"\n(?=## )", text)
        chunks: List[DocChunk] = []
        for sec in sections:
            sec = sec.strip()
            if not sec.startswith("## "):
                continue
            lines = sec.splitlines()
            header = lines[0].lstrip("# ").strip()
            m = re.match(r"\[(STD-\d+)\]\s*(.+)", header)
            doc_id = m.group(1) if m else f"SEC-{len(chunks)+1:02d}"
            title = m.group(2) if m else header
            body = "\n".join(lines[1:]).strip()
            chunks.append(DocChunk(doc_id=doc_id, title=title, content=body, tokens=_tokenize(header + " " + body)))
        return chunks

    def search(self, query: str, top_k: int = 3) -> List[Dict[str, object]]:
        q_tokens = _tokenize(query)
        if not q_tokens:
            return []

        n_docs = len(self.chunks)
        k1 = 1.5
        b = 0.75
        scored = []
        for c in self.chunks:
            tf = Counter(c.tokens)
            dl = len(c.tokens)
            score = 0.0
            for tok in q_tokens:
                if tok not in tf:
                    continue
                df = self.df[tok]
                idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
                num = tf[tok] * (k1 + 1.0)
                den = tf[tok] + k1 * (1.0 - b + b * dl / max(self.avg_dl, 1.0))
                score += idf * (num / den)
            if score > 0:
                scored.append((score, c))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [
            {
                "doc_id": c.doc_id,
                "title": c.title,
                "score": round(score, 3),
                "content": c.content,
            }
            for score, c in scored[:top_k]
        ]
