"""
Sheaf Consistency Checking for CBLM — Direction 4 Integration.

Uses Cech cohomology from Direction 4 to detect contradictions in generated
text.  The key idea: model generated text as a knowledge presheaf where:

  - Contexts = sentences/chunks of generated text
  - Propositions = entity-predicate claims extracted from each sentence
  - Overlaps = shared entities between sentences

Then H^1 of this presheaf detects non-local inconsistencies: claims that
are pairwise consistent but globally contradictory.

This is something standard LLMs CANNOT do — they have no structural
mechanism for detecting that sentence 3 contradicts the combination of
sentences 1 and 2.

Usage
-----
    checker = ConsistencyChecker()
    result = checker.check(generated_text)
    print(f"Consistency score: {result.score:.2f}")
    for c in result.contradictions:
        print(f"  Contradiction: {c}")
"""

from __future__ import annotations

import sys
import os
import re
import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

# Import Direction 4 sheaf reasoning
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from src.direction4_sheaf.sheaf_reasoning import (
    Proposition, Theory, ContextSpace, KnowledgePresheaf,
    compute_cech_cohomology,
)


# ===================================================================
#  Claim Extraction
# ===================================================================

@dataclass(frozen=True)
class Claim:
    """An extracted claim from text: subject-predicate-object."""
    subject: str
    predicate: str
    obj: str
    negated: bool = False

    def __repr__(self):
        neg = "NOT " if self.negated else ""
        return f"{self.subject} {neg}{self.predicate} {self.obj}"

    def to_proposition(self) -> Proposition:
        """Convert to a sheaf Proposition."""
        name = f"{self.subject}_{self.predicate}_{self.obj}"
        return Proposition(name=name, negated=self.negated)

    def contradicts(self, other: 'Claim') -> bool:
        """Check if this claim directly contradicts another."""
        return (self.subject == other.subject and
                self.predicate == other.predicate and
                self.obj == other.obj and
                self.negated != other.negated)


@dataclass
class Sentence:
    """A sentence with its extracted claims."""
    text: str
    index: int
    claims: list[Claim] = field(default_factory=list)
    entities: set[str] = field(default_factory=set)


def split_sentences(text: str) -> list[str]:
    """Split text into sentences."""
    # Simple sentence splitter: split on . ! ? followed by space or end
    parts = re.split(r'(?<=[.!?])\s+', text.strip())
    return [p.strip() for p in parts if p.strip() and len(p.strip()) > 2]


def extract_claims(sentence: str) -> list[Claim]:
    """
    Extract entity-predicate claims from a sentence.

    Uses simple pattern matching for common English constructions:
    - "X is Y" / "X is not Y"
    - "X was Y" / "X was not Y"
    - "X has Y" / "X has no Y"
    - "X can Y" / "X cannot Y"
    - "X said Y" / "X told Y"

    This is intentionally simple — the sheaf structure handles the
    hard part (detecting non-local inconsistencies).
    """
    claims = []
    s = sentence.strip().rstrip('.')

    # Normalize
    s_lower = s.lower()

    # Pattern: "X is/was [not] Y"
    for verb in ['is', 'was', 'are', 'were']:
        # Negated
        pat_neg = rf'(\w[\w\s]*?)\s+{verb}\s+not\s+(\w[\w\s]*?)$'
        m = re.match(pat_neg, s_lower)
        if m:
            subj = _clean_entity(m.group(1))
            obj = _clean_entity(m.group(2))
            if subj and obj:
                claims.append(Claim(subj, verb, obj, negated=True))
            continue

        # Positive
        pat = rf'(\w[\w\s]*?)\s+{verb}\s+(\w[\w\s]*?)$'
        m = re.match(pat, s_lower)
        if m:
            subj = _clean_entity(m.group(1))
            obj = _clean_entity(m.group(2))
            if subj and obj:
                claims.append(Claim(subj, verb, obj, negated=False))

    # Pattern: "X has/had [no] Y"
    for verb in ['has', 'had', 'have']:
        pat_neg = rf'(\w[\w\s]*?)\s+{verb}\s+no\s+(\w[\w\s]*?)$'
        m = re.match(pat_neg, s_lower)
        if m:
            subj = _clean_entity(m.group(1))
            obj = _clean_entity(m.group(2))
            if subj and obj:
                claims.append(Claim(subj, verb, obj, negated=True))
            continue

        pat = rf'(\w[\w\s]*?)\s+{verb}\s+(\w[\w\s]*?)$'
        m = re.match(pat, s_lower)
        if m:
            subj = _clean_entity(m.group(1))
            obj = _clean_entity(m.group(2))
            if subj and obj:
                claims.append(Claim(subj, verb, obj, negated=False))

    # Pattern: "X can/cannot Y"
    pat_neg = r'(\w[\w\s]*?)\s+cannot\s+(\w[\w\s]*?)$'
    m = re.match(pat_neg, s_lower)
    if m:
        subj = _clean_entity(m.group(1))
        obj = _clean_entity(m.group(2))
        if subj and obj:
            claims.append(Claim(subj, 'can', obj, negated=True))
    else:
        pat = r'(\w[\w\s]*?)\s+can\s+(\w[\w\s]*?)$'
        m = re.match(pat, s_lower)
        if m:
            subj = _clean_entity(m.group(1))
            obj = _clean_entity(m.group(2))
            if subj and obj:
                claims.append(Claim(subj, 'can', obj, negated=False))

    return claims


def _clean_entity(s: str) -> str:
    """Clean and normalize an entity string."""
    s = s.strip()
    # Remove leading articles
    for article in ['the ', 'a ', 'an ']:
        if s.startswith(article):
            s = s[len(article):]
    # Collapse whitespace
    s = re.sub(r'\s+', '_', s.strip())
    return s[:30]  # cap length


def extract_entities(sentence: str) -> set[str]:
    """Extract entity mentions from a sentence (capitalized words)."""
    entities = set()
    words = sentence.split()
    for w in words:
        # Capitalized words (not sentence-start) are likely entities
        clean = re.sub(r'[^a-zA-Z]', '', w)
        if clean and clean[0].isupper() and len(clean) > 1:
            entities.add(clean.lower())
    return entities


# ===================================================================
#  Consistency Result
# ===================================================================

@dataclass
class Contradiction:
    """A detected contradiction between claims."""
    claim1: Claim
    claim2: Claim
    sentence1_idx: int
    sentence2_idx: int
    kind: str  # "direct" or "non-local"

    def __repr__(self):
        return (f"[{self.kind}] S{self.sentence1_idx}: '{self.claim1}' "
                f"vs S{self.sentence2_idx}: '{self.claim2}'")


@dataclass
class ConsistencyResult:
    """Result of consistency checking."""
    score: float          # 0.0 = fully contradictory, 1.0 = fully consistent
    n_sentences: int
    n_claims: int
    n_contradictions: int
    contradictions: list[Contradiction]
    h0_dim: int           # global sections (consistent claims)
    n_disagreements: int  # edge disagreements in coboundary
    cohomology: dict      # raw cohomology result


# ===================================================================
#  Consistency Checker
# ===================================================================

class ConsistencyChecker:
    """
    Check generated text for contradictions using sheaf cohomology.

    Pipeline:
      1. Split text into sentences
      2. Extract claims from each sentence
      3. Build context space (sentences as vertices, shared entities as edges)
      4. Build knowledge presheaf (claims as propositions)
      5. Compute Cech cohomology
      6. Report contradictions

    Parameters
    ----------
    min_overlap : int
        Minimum shared entities for two sentences to be considered overlapping.
    """

    def __init__(self, min_overlap: int = 1):
        self.min_overlap = min_overlap

    def check(self, text: str, verbose: int = 0) -> ConsistencyResult:
        """
        Check text for contradictions.

        Parameters
        ----------
        text : str
            Generated text to check.
        verbose : int
            Verbosity level.

        Returns
        -------
        ConsistencyResult
            Consistency analysis results.
        """
        # 1. Split into sentences
        raw_sentences = split_sentences(text)
        if len(raw_sentences) < 2:
            return ConsistencyResult(
                score=1.0, n_sentences=len(raw_sentences),
                n_claims=0, n_contradictions=0,
                contradictions=[], h0_dim=0, n_disagreements=0,
                cohomology={},
            )

        # 2. Extract claims and entities
        sentences = []
        for i, raw in enumerate(raw_sentences):
            claims = extract_claims(raw)
            entities = extract_entities(raw)
            # Also add claim subjects/objects as entities
            for c in claims:
                entities.add(c.subject.replace('_', ' ').lower())
                entities.add(c.obj.replace('_', ' ').lower())
            sentences.append(Sentence(
                text=raw, index=i, claims=claims, entities=entities
            ))

        total_claims = sum(len(s.claims) for s in sentences)
        if verbose >= 1:
            print(f"  ConsistencyChecker: {len(sentences)} sentences, "
                  f"{total_claims} claims extracted")

        if total_claims == 0:
            return ConsistencyResult(
                score=1.0, n_sentences=len(sentences),
                n_claims=0, n_contradictions=0,
                contradictions=[], h0_dim=0, n_disagreements=0,
                cohomology={},
            )

        # 3. Build context space
        vertices = [f"s{s.index}" for s in sentences]
        edges = []
        for i in range(len(sentences)):
            for j in range(i + 1, len(sentences)):
                shared = sentences[i].entities & sentences[j].entities
                if len(shared) >= self.min_overlap:
                    edges.append((vertices[i], vertices[j]))

        # Also find triangles (triple overlaps)
        triangles = []
        for i in range(len(sentences)):
            for j in range(i + 1, len(sentences)):
                for k in range(j + 1, len(sentences)):
                    shared_ij = sentences[i].entities & sentences[j].entities
                    shared_jk = sentences[j].entities & sentences[k].entities
                    shared_ik = sentences[i].entities & sentences[k].entities
                    if (len(shared_ij) >= self.min_overlap and
                            len(shared_jk) >= self.min_overlap and
                            len(shared_ik) >= self.min_overlap):
                        triangles.append(
                            (vertices[i], vertices[j], vertices[k])
                        )

        if verbose >= 1:
            print(f"  Context space: {len(vertices)} vertices, "
                  f"{len(edges)} edges, {len(triangles)} triangles")

        if not edges:
            # No overlapping contexts — can't check consistency
            return ConsistencyResult(
                score=1.0, n_sentences=len(sentences),
                n_claims=total_claims, n_contradictions=0,
                contradictions=[], h0_dim=0, n_disagreements=0,
                cohomology={},
            )

        space = ContextSpace.from_graph(
            vertices=vertices,
            edges=[(e[0], e[1]) for e in edges],
            triangles=[(t[0], t[1], t[2]) for t in triangles]
            if triangles else None,
        )

        # 4. Build knowledge presheaf
        sections = {}
        relevance = {}
        for s in sentences:
            v = frozenset([f"s{s.index}"])
            props = frozenset(c.to_proposition() for c in s.claims)
            sections[v] = Theory(props)
            prop_names = {c.to_proposition().name for c in s.claims}
            relevance[v] = prop_names

        presheaf = KnowledgePresheaf(
            space=space, sections=sections, relevance=relevance
        )

        # 5. Compute Cech cohomology
        cohomology = compute_cech_cohomology(presheaf)

        # 6. Collect contradictions
        contradictions = []

        # Direct contradictions from edge inconsistencies
        for inc in cohomology.get('H1_from_edges', []):
            u_name, v_name = inc['edge']
            u_idx = int(u_name[1:])
            v_idx = int(v_name[1:])
            prop_name = inc['proposition']

            # Find the corresponding claims
            c1 = self._find_claim(sentences[u_idx], prop_name)
            c2 = self._find_claim(sentences[v_idx], prop_name)
            if c1 and c2:
                contradictions.append(Contradiction(
                    claim1=c1, claim2=c2,
                    sentence1_idx=u_idx, sentence2_idx=v_idx,
                    kind="direct",
                ))

        # Non-local contradictions from H^1 obstructions
        for obs in cohomology.get('H1_obstructions', []):
            tri = obs['triangle']
            idxs = [int(v[1:]) for v in tri]
            prop_name = obs['proposition']

            # Find claims involved
            for i in range(len(idxs)):
                for j in range(i + 1, len(idxs)):
                    c1 = self._find_claim(sentences[idxs[i]], prop_name)
                    c2 = self._find_claim(sentences[idxs[j]], prop_name)
                    if c1 and c2 and c1 != c2:
                        contradictions.append(Contradiction(
                            claim1=c1, claim2=c2,
                            sentence1_idx=idxs[i],
                            sentence2_idx=idxs[j],
                            kind="non-local",
                        ))

        # Deduplicate
        seen = set()
        unique = []
        for c in contradictions:
            key = (min(c.sentence1_idx, c.sentence2_idx),
                   max(c.sentence1_idx, c.sentence2_idx),
                   str(c.claim1))
            if key not in seen:
                seen.add(key)
                unique.append(c)
        contradictions = unique

        # Compute score
        n_disagree = cohomology.get('n_disagreements', 0)
        h0_dim = cohomology.get('H0_dim', len(cohomology.get('H0', [])))

        # Score: proportion of claims that are globally consistent
        if total_claims > 0:
            score = max(0.0, 1.0 - len(contradictions) / total_claims)
        else:
            score = 1.0

        if verbose >= 1:
            print(f"  H^0 dim (global sections): {h0_dim}")
            print(f"  Edge disagreements: {n_disagree}")
            print(f"  Contradictions found: {len(contradictions)}")
            print(f"  Consistency score: {score:.2f}")

        return ConsistencyResult(
            score=score,
            n_sentences=len(sentences),
            n_claims=total_claims,
            n_contradictions=len(contradictions),
            contradictions=contradictions,
            h0_dim=h0_dim,
            n_disagreements=n_disagree,
            cohomology=cohomology,
        )

    def check_claims(
        self,
        claims_by_context: dict[str, list[Claim]],
        overlaps: list[tuple[str, str]],
        verbose: int = 0,
    ) -> ConsistencyResult:
        """
        Check pre-extracted claims for consistency.

        Parameters
        ----------
        claims_by_context : dict
            {context_name: [claims]} for each context.
        overlaps : list
            Pairs of context names that share scope.

        Returns
        -------
        ConsistencyResult
        """
        contexts = list(claims_by_context.keys())
        if len(contexts) < 2 or not overlaps:
            total = sum(len(v) for v in claims_by_context.values())
            return ConsistencyResult(
                score=1.0, n_sentences=len(contexts),
                n_claims=total, n_contradictions=0,
                contradictions=[], h0_dim=0, n_disagreements=0,
                cohomology={},
            )

        # Build context space
        space = ContextSpace.from_graph(
            vertices=contexts,
            edges=overlaps,
        )

        # Build presheaf
        sections = {}
        relevance = {}
        for ctx, claims in claims_by_context.items():
            v = frozenset([ctx])
            props = frozenset(c.to_proposition() for c in claims)
            sections[v] = Theory(props)
            relevance[v] = {c.to_proposition().name for c in claims}

        presheaf = KnowledgePresheaf(
            space=space, sections=sections, relevance=relevance
        )

        cohomology = compute_cech_cohomology(presheaf)

        n_disagree = cohomology.get('n_disagreements', 0)
        h0_dim = len(cohomology.get('H0', []))
        total_claims = sum(len(v) for v in claims_by_context.values())

        score = max(0.0, 1.0 - n_disagree / max(total_claims, 1))

        return ConsistencyResult(
            score=score,
            n_sentences=len(contexts),
            n_claims=total_claims,
            n_contradictions=n_disagree,
            contradictions=[],
            h0_dim=h0_dim,
            n_disagreements=n_disagree,
            cohomology=cohomology,
        )

    @staticmethod
    def _find_claim(
        sentence: Sentence, prop_name: str
    ) -> Optional[Claim]:
        """Find a claim in a sentence by proposition name."""
        for c in sentence.claims:
            if c.to_proposition().name == prop_name:
                return c
        return None
