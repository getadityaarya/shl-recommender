"""
retriever.py
------------
Lightweight TF-IDF + keyword retrieval over the SHL catalog.
No external embedding API required — works offline and is fast enough
for the 30-second timeout constraint.

Design choice: TF-IDF with field-weighted scoring rather than dense
embeddings. Rationale: the catalog is small (~50-200 items), queries are
structured (job title + level + domain), and TF-IDF on rich text fields
already achieves high recall. Dense embeddings add latency and an API
dependency without meaningfully improving Recall@10 on this task.
"""

import json
import math
import re
import string
from pathlib import Path
from typing import Optional


# ---------------------------------------------------------------------------
# Stopwords (minimal set for English)
# ---------------------------------------------------------------------------
STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "is", "are", "was", "were", "be", "been",
    "being", "have", "has", "had", "do", "does", "did", "will", "would",
    "shall", "should", "may", "might", "can", "could", "that", "this",
    "these", "those", "i", "we", "you", "he", "she", "it", "they", "their",
    "our", "your", "its", "who", "which", "what", "how", "when", "where",
    "as", "if", "not", "no", "so", "than", "then", "also", "just", "more",
    "about", "up", "out", "into", "over", "after", "all", "any", "some",
    "such", "other", "new", "used", "use", "using", "role", "roles",
}

# Synonym / expansion map — maps user terms to catalog terms
SYNONYMS: dict[str, list[str]] = {
    "developer": ["programming", "software", "coding", "development", "code"],
    "programmer": ["programming", "software", "coding", "development"],
    "engineer": ["software", "technical", "engineering", "development"],
    "java": ["java", "spring", "jvm"],
    "python": ["python", "scripting"],
    "javascript": ["javascript", "js", "frontend", "front-end"],
    "frontend": ["javascript", "front-end", "web"],
    "backend": ["java", "python", "sql", "server"],
    "fullstack": ["java", "javascript", "python", "sql"],
    "data": ["sql", "numerical", "analytical", "data"],
    "analyst": ["numerical", "analytical", "data", "sql"],
    "manager": ["management", "leadership", "managerial"],
    "leadership": ["management", "leader", "managerial", "executive"],
    "senior": ["professional", "mid-professional"],
    "junior": ["entry-level", "graduate"],
    "graduate": ["graduate", "entry-level"],
    "personality": ["personality", "opq", "behavioral"],
    "cognitive": ["reasoning", "numerical", "verbal", "inductive", "deductive", "ability"],
    "aptitude": ["reasoning", "numerical", "verbal", "ability"],
    "reasoning": ["numerical", "verbal", "inductive", "deductive", "abstract"],
    "simulation": ["simulation", "coding simulation", "call center"],
    "situational": ["situational", "sjt", "judgment"],
    "sales": ["sales", "persuasion", "customer"],
    "customer service": ["customer service", "contact center", "call center"],
    "qa": ["testing", "quality", "manual testing"],
    "agile": ["agile", "scrum", "sprint"],
    "stakeholder": ["communication", "verbal", "personality", "opq"],
    "communication": ["verbal", "personality", "opq"],
    "hiring": ["selection", "recruitment", "assessment"],
    "sql": ["sql", "database", "data"],
    "database": ["sql", "data"],
}

# Test type label mapping
TEST_TYPE_LABELS = {
    "A": "Ability & Aptitude",
    "B": "Biodata & Situational Judgement",
    "C": "Competencies",
    "D": "Development & 360",
    "E": "Assessment Exercises",
    "K": "Knowledge & Skills",
    "P": "Personality & Behavior",
    "S": "Simulations",
}


def tokenize(text: str) -> list[str]:
    """Lowercase, remove punctuation, tokenize, remove stopwords."""
    text = text.lower()
    text = text.translate(str.maketrans(string.punctuation, " " * len(string.punctuation)))
    tokens = text.split()
    return [t for t in tokens if t not in STOPWORDS and len(t) > 1]


def expand_query(tokens: list[str]) -> list[str]:
    """Add synonym expansions to the token list."""
    expanded = list(tokens)
    for token in tokens:
        if token in SYNONYMS:
            expanded.extend(SYNONYMS[token])
    # Also check two-word phrases
    text = " ".join(tokens)
    for phrase, expansions in SYNONYMS.items():
        if " " in phrase and phrase in text:
            expanded.extend(expansions)
    return list(set(expanded))


class CatalogRetriever:
    def __init__(self, catalog_path: str = "catalog.json"):
        self.catalog = self._load(catalog_path)
        self._build_index()

    def _load(self, path: str) -> list[dict]:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Catalog not found at {path}. Run scraper.py first.")
        with open(p, encoding="utf-8") as f:
            data = json.load(f)
        # Validate required fields
        for item in data:
            item.setdefault("description", "")
            item.setdefault("job_levels", [])
            item.setdefault("languages", [])
            item.setdefault("test_types", [])
            item.setdefault("remote_testing", False)
            item.setdefault("adaptive_irt", False)
        return data

    def _build_index(self):
        """Build TF-IDF index over catalog documents."""
        self._doc_tokens: list[list[str]] = []
        self._doc_weights: list[dict[str, float]] = []

        for item in self.catalog:
            # Combine fields with weights (name appears 3x for higher weight)
            text_parts = (
                [item["name"]] * 3
                + [item["description"]]
                + item["job_levels"]
                + item["test_types"]
            )
            full_text = " ".join(text_parts)
            tokens = tokenize(full_text)
            self._doc_tokens.append(tokens)

        # Compute IDF
        N = len(self._doc_tokens)
        df: dict[str, int] = {}
        for tokens in self._doc_tokens:
            for t in set(tokens):
                df[t] = df.get(t, 0) + 1

        self._idf: dict[str, float] = {
            t: math.log((N + 1) / (count + 1)) + 1
            for t, count in df.items()
        }

        # Compute TF-IDF vectors
        for tokens in self._doc_tokens:
            tf: dict[str, float] = {}
            for t in tokens:
                tf[t] = tf.get(t, 0) + 1
            total = len(tokens) or 1
            vec = {t: (count / total) * self._idf.get(t, 1) for t, count in tf.items()}
            self._doc_weights.append(vec)

    def _score(self, query_tokens: list[str], doc_vec: dict[str, float]) -> float:
        score = 0.0
        for t in query_tokens:
            idf = self._idf.get(t, 1.0)
            score += doc_vec.get(t, 0.0) * idf
        return score

    def search(
        self,
        query: str,
        top_k: int = 10,
        test_type_filter: Optional[list[str]] = None,
        job_level_filter: Optional[list[str]] = None,
        remote_only: bool = False,
    ) -> list[dict]:
        """
        Returns top_k catalog items ranked by relevance to query.
        Applies hard filters before scoring.
        """
        tokens = tokenize(query)
        tokens = expand_query(tokens)

        candidates = self.catalog
        if remote_only:
            candidates = [c for c in candidates if c.get("remote_testing")]
        if test_type_filter:
            tf = [t.upper() for t in test_type_filter]
            candidates = [
                c for c in candidates
                if any(t in c.get("test_types", []) for t in tf)
            ]
        if job_level_filter:
            jf_lower = [j.lower() for j in job_level_filter]
            candidates = [
                c for c in candidates
                if any(
                    any(jf in jl.lower() for jf in jf_lower)
                    for jl in c.get("job_levels", [])
                )
            ]

        # Score
        idx_map = {id(c): i for i, c in enumerate(self.catalog)}
        scored = []
        for item in candidates:
            orig_idx = idx_map.get(id(item))
            if orig_idx is None:
                continue
            score = self._score(tokens, self._doc_weights[orig_idx])
            scored.append((score, item))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [item for _, item in scored[:top_k]]

    def get_by_name(self, name: str) -> Optional[dict]:
        """Find an item by (fuzzy) name match."""
        name_lower = name.lower()
        # Exact match first
        for item in self.catalog:
            if item["name"].lower() == name_lower:
                return item
        # Substring match
        for item in self.catalog:
            if name_lower in item["name"].lower() or item["name"].lower() in name_lower:
                return item
        return None

    def get_all(self) -> list[dict]:
        return self.catalog

    @staticmethod
    def format_item(item: dict) -> dict:
        """Format a catalog item for API response."""
        types = item.get("test_types", [])
        type_str = ", ".join(types) if types else "N/A"
        return {
            "name": item["name"],
            "url": item["url"],
            "test_type": type_str,
        }
