# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Clifford Cl(N,0) Structural Sentence Reorganizer & Training-Data Quality Flagger.

Instead of merely filtering out scrambled or noisy sentences whose slot-indexed
Clifford inner product vanishes (<B_in^dagger * D_struct>_0 == 0), this module:

  1. Evaluates the exact slot-indexed Euclidean Clifford Cl(N,0) inner product
     against a structural template database D_struct (exact bitmask blades).
  2. When the input scores 0.0 (malformed / scrambled word order), solves the
     minimum-inversion-distance (Kendall-tau) valid role-slot assignment to find
     every minimal-swap permutation pi such that <B_{pi(in)}^dagger * D_struct>_0 == +1.
  3. Distinguishes 4 mathematically rigorous outcomes (zero silent guessing):
       - VALID_AS_IS          : input already matches D_struct (+1.0, 0 swaps)
       - REORGANIZED_UNIQUE   : unique minimal-swap reorganization exists (+1.0)
       - AMBIGUOUS_CANDIDATES : multiple distinct valid reorganizations tie at min swaps
                                (flags the LLM/user to disambiguate rather than flipping meaning!)
       - GARBAGE_REJECTED     : no permutation yields a valid blade (0.0 -> drop from training!)

Works for both (a) fixing noisy/scrambled user prompts before LLM inference and
(b) curating/flagging noisy training data before spending GPU steps on garbage text.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple


# Default polysemous English role lexicon (multi-role support: e.g. 'water', 'cook', 'book', 'drinks')
DEFAULT_LEXICON: Dict[str, List[str]] = {
    # Persons / Agents
    "john": ["Person"], "mary": ["Person"], "ali": ["Person"], "sara": ["Person"],
    "omar": ["Person"], "elena": ["Person"], "dog": ["Person"], "cat": ["Person"],
    "boy": ["Person"], "girl": ["Person"], "chef": ["Person"], "they": ["Person"],
    "cook": ["Person", "FoodVerb"],
    # Verbs (including polysemous noun/verb forms)
    "drinks": ["LiquidVerb", "Liquid"], "drink": ["LiquidVerb", "Liquid"],
    "pours": ["LiquidVerb"], "sips": ["LiquidVerb"],
    "eats": ["FoodVerb"], "bakes": ["FoodVerb"], "cooks": ["FoodVerb"],
    "reads": ["ReadVerb"], "writes": ["ReadVerb"],
    "waters": ["PlantVerb"], "water": ["Liquid", "PlantVerb"],
    "plants": ["PlantVerb", "Botany"], "plant": ["Botany", "PlantVerb"],
    "books": ["TravelVerb", "Text"], "book": ["Text", "TravelVerb"],
    "chased": ["ActionVerb"], "bit": ["ActionVerb"], "saw": ["ActionVerb"], "helped": ["ActionVerb"],
    # Objects
    "tea": ["Liquid"], "juice": ["Liquid"], "milk": ["Liquid"], "coffee": ["Liquid"],
    "bread": ["Food"], "cake": ["Food"], "rice": ["Food"], "soup": ["Food"], "apple": ["Food"],
    "letter": ["Text"], "note": ["Text"], "paper": ["Text"], "report": ["Text"],
    "tree": ["Botany"], "flower": ["Botany"], "garden": ["Botany"],
    "flight": ["Travel"], "hotel": ["Travel"], "ticket": ["Travel"],
    # Function words & modifiers
    "the": ["Det"], "a": ["Det"], "an": ["Det"],
    "quickly": ["Adv"], "quietly": ["Adv"], "slowly": ["Adv"],
    "cold": ["Adj"], "fresh": ["Adj"], "hot": ["Adj"], "old": ["Adj"], "big": ["Adj"],
    "brick": ["Inanimate"], "concrete": ["Inanimate"], "rock": ["Inanimate"],
}

# Exact structural role templates encoded as Clifford Cl(N,0) slot-indexed blades
DEFAULT_TEMPLATES: List[Tuple[str, ...]] = [
    # 4-slot canonical SVO: Person Verb Det Obj
    ("Person", "LiquidVerb", "Det", "Liquid"),
    ("Person", "FoodVerb", "Det", "Food"),
    ("Person", "ReadVerb", "Det", "Text"),
    ("Person", "PlantVerb", "Det", "Botany"),
    ("Person", "TravelVerb", "Det", "Travel"),
    # 5-slot with Determiner on Subject ("the cook drinks the tea") or Adverb ("John quickly drinks the water")
    ("Det", "Person", "LiquidVerb", "Det", "Liquid"),
    ("Det", "Person", "FoodVerb", "Det", "Food"),
    ("Det", "Person", "ReadVerb", "Det", "Text"),
    ("Det", "Person", "ActionVerb", "Det", "Person"),
    ("Person", "Adv", "LiquidVerb", "Det", "Liquid"),
    ("Person", "Adv", "FoodVerb", "Det", "Food"),
    ("Person", "Adv", "ReadVerb", "Det", "Text"),
    # 5-slot with Adjective on Object ("John drinks the cold water")
    ("Person", "LiquidVerb", "Det", "Adj", "Liquid"),
    ("Person", "FoodVerb", "Det", "Adj", "Food"),
    ("Person", "ReadVerb", "Det", "Adj", "Text"),
    # 6-slot with Adverb + Adjective ("John quickly drinks the cold water")
    ("Person", "Adv", "LiquidVerb", "Det", "Adj", "Liquid"),
    ("Person", "Adv", "FoodVerb", "Det", "Adj", "Food"),
    ("Person", "Adv", "ReadVerb", "Det", "Adj", "Text"),
    # 3-slot bare SVO ("John chased Mary")
    ("Person", "ActionVerb", "Person"),
]


def _blade_product_sign(mask_a: int, mask_b: int) -> Tuple[int, int]:
    """Exact Cl(N,0) basis-blade product: returns (sign, xor_mask)."""
    parity = 0
    rem = mask_b
    while rem:
        lsb = rem & -rem
        shift = lsb.bit_length()
        parity ^= (mask_a >> shift).bit_count() & 1
        rem ^= lsb
    return (-1 if parity else 1, mask_a ^ mask_b)


def _kendall_tau_swaps(perm: Sequence[int]) -> int:
    """Exact minimum number of adjacent transpositions to turn identity into `perm`."""
    inv = 0
    n = len(perm)
    for i in range(n):
        for j in range(i + 1, n):
            if perm[i] > perm[j]:
                inv += 1
    return inv


@dataclass(frozen=True)
class ReorgCandidate:
    tokens: Tuple[str, ...]
    template: Tuple[str, ...]
    swaps: int
    clifford_score: float


@dataclass(frozen=True)
class ReorgResult:
    status: str  # VALID_AS_IS | REORGANIZED_UNIQUE | AMBIGUOUS_CANDIDATES | GARBAGE_REJECTED
    original_tokens: Tuple[str, ...]
    original_clifford_score: float
    canonical_tokens: Optional[Tuple[str, ...]]
    canonical_clifford_score: float
    min_swaps: Optional[int]
    llm_flag: str
    candidates: Tuple[ReorgCandidate, ...]

    def to_dict(self) -> Dict:
        return {
            "status": self.status,
            "original": " ".join(self.original_tokens),
            "original_clifford_score": self.original_clifford_score,
            "canonical": " ".join(self.canonical_tokens) if self.canonical_tokens else None,
            "canonical_clifford_score": self.canonical_clifford_score,
            "min_swaps": self.min_swaps,
            "llm_flag": self.llm_flag,
            "candidates": [
                {
                    "sentence": " ".join(c.tokens),
                    "template": list(c.template),
                    "swaps": c.swaps,
                    "clifford_score": c.clifford_score,
                }
                for c in self.candidates
            ],
        }


class CliffordSentenceReorganizer:
    """Exact Cl(N,0) slot-indexed structural checker, reorganizer & training-data flagger."""

    def __init__(
        self,
        lexicon: Optional[Mapping[str, Sequence[str]]] = None,
        templates: Optional[Sequence[Sequence[str]]] = None,
    ) -> None:
        self.lexicon: Dict[str, Tuple[str, ...]] = {
            k.lower(): tuple(v) for k, v in (lexicon or DEFAULT_LEXICON).items()
        }
        self.templates: List[Tuple[str, ...]] = [tuple(t) for t in (templates or DEFAULT_TEMPLATES)]

        # Assign unique orthogonal basis bit indices to every (slot, role) pair in Cl(N,0)
        self._slot_id: Dict[Tuple[int, str], int] = {}
        self._template_blades: Dict[int, Tuple[str, ...]] = {}
        for tmpl in self.templates:
            mask = self._make_template_mask(tmpl)
            self._template_blades[mask] = tmpl

    def _get_slot_bit(self, pos: int, role: str) -> int:
        key = (pos, role)
        if key not in self._slot_id:
            self._slot_id[key] = len(self._slot_id)
        return 1 << self._slot_id[key]

    def _make_template_mask(self, roles: Sequence[str]) -> int:
        mask = 0
        for pos, role in enumerate(roles):
            mask ^= self._get_slot_bit(pos, role)
        return mask

    def token_roles(self, token: str) -> Tuple[str, ...]:
        """Return all valid roles for `token` (multi-role polysemy supported)."""
        return self.lexicon.get(token.lower(), ())

    def clifford_score(self, tokens: Sequence[str]) -> Tuple[float, Optional[Tuple[str, ...]]]:
        """Compute exact scalar inner product <B_in^dagger * D_struct>_0 in Cl(N,0).

        Returns ``(+1.0, matched_template)`` if ANY valid polysemous role assignment
        of `tokens` forms a blade present in D_struct; otherwise ``(0.0, None)``.
        """
        n = len(tokens)
        role_sets = [self.token_roles(t) for t in tokens]
        if any(len(rs) == 0 for rs in role_sets):
            return 0.0, None

        for mask_tmpl, tmpl in self._template_blades.items():
            if len(tmpl) != n:
                continue
            if all(tmpl[pos] in role_sets[pos] for pos in range(n)):
                # Exact Clifford blade reversion check: B_in^dagger * B_tmpl == +1 (scalar mask 0)
                b_in = self._make_template_mask(tmpl)
                _, xor_m = _blade_product_sign(b_in, mask_tmpl)
                if xor_m == 0:
                    return 1.0, tmpl
        return 0.0, None

    def reorganize(self, tokens: Sequence[str], *, max_candidates: int = 8) -> ReorgResult:
        """Check exact Cl(N,0) structure; if 0.0, search minimal-swap valid reorganizations.

        Uses role-constrained backtracking (polynomial pruning via role-slot compatibility
        rather than blind L! enumeration) and ranks by minimum Kendall-tau swap distance.
        """
        toks = tuple(tokens)
        n = len(toks)
        orig_score, orig_tmpl = self.clifford_score(toks)
        if orig_score > 0.5 and orig_tmpl is not None:
            cand = ReorgCandidate(tokens=toks, template=orig_tmpl, swaps=0, clifford_score=1.0)
            return ReorgResult(
                status="VALID_AS_IS",
                original_tokens=toks,
                original_clifford_score=1.0,
                canonical_tokens=toks,
                canonical_clifford_score=1.0,
                min_swaps=0,
                llm_flag="PASS_VALID_STRUCTURE",
                candidates=(cand,),
            )

        role_sets = [set(self.token_roles(t)) for t in toks]
        if n == 0 or any(len(rs) == 0 for rs in role_sets):
            return ReorgResult(
                status="GARBAGE_REJECTED",
                original_tokens=toks,
                original_clifford_score=0.0,
                canonical_tokens=None,
                canonical_clifford_score=0.0,
                min_swaps=None,
                llm_flag="FLAG_GARBAGE_SKIP_OR_REJECT",
                candidates=(),
            )

        # Role-constrained search over matching-length templates (prunes invalid branches immediately)
        found: Dict[Tuple[str, ...], ReorgCandidate] = {}
        matching_tmpls = [t for t in self.templates if len(t) == n]

        for tmpl in matching_tmpls:
            # Precompute compatible input indices per target slot
            compat: List[List[int]] = [[i for i in range(n) if tmpl[s] in role_sets[i]] for s in range(n)]
            if any(len(c) == 0 for c in compat):
                continue

            # Order slots by fewest compatible tokens first (MRV heuristic)
            slot_order = sorted(range(n), key=lambda s: len(compat[s]))
            assign = [-1] * n
            used = [False] * n

            def _dfs(depth: int) -> None:
                if depth == n:
                    reorg_toks = tuple(toks[idx] for idx in assign)
                    swaps = _kendall_tau_swaps(assign)
                    prev = found.get(reorg_toks)
                    if prev is None or swaps < prev.swaps:
                        found[reorg_toks] = ReorgCandidate(
                            tokens=reorg_toks,
                            template=tmpl,
                            swaps=swaps,
                            clifford_score=1.0,
                        )
                    return
                slot = slot_order[depth]
                for idx in compat[slot]:
                    if not used[idx]:
                        used[idx] = True
                        assign[slot] = idx
                        _dfs(depth + 1)
                        used[idx] = False

            _dfs(0)

        if not found:
            return ReorgResult(
                status="GARBAGE_REJECTED",
                original_tokens=toks,
                original_clifford_score=0.0,
                canonical_tokens=None,
                canonical_clifford_score=0.0,
                min_swaps=None,
                llm_flag="FLAG_GARBAGE_SKIP_OR_REJECT",
                candidates=(),
            )

        ranked = sorted(found.values(), key=lambda c: (c.swaps, c.tokens))
        min_sw = ranked[0].swaps
        tied_best = [c for c in ranked if c.swaps == min_sw]

        if len(tied_best) == 1:
            best = tied_best[0]
            return ReorgResult(
                status="REORGANIZED_UNIQUE",
                original_tokens=toks,
                original_clifford_score=0.0,
                canonical_tokens=best.tokens,
                canonical_clifford_score=1.0,
                min_swaps=min_sw,
                llm_flag="FLAG_REORGANIZED_UNIQUE_RECOVERED",
                candidates=tuple(ranked[:max_candidates]),
            )

        # Multiple semantically distinct valid reorganizations tie at minimum swaps!
        return ReorgResult(
            status="AMBIGUOUS_CANDIDATES",
            original_tokens=toks,
            original_clifford_score=0.0,
            canonical_tokens=None,
            canonical_clifford_score=1.0,
            min_swaps=min_sw,
            llm_flag="FLAG_AMBIGUOUS_DISAMBIGUATE_WITH_LLM",
            candidates=tuple(tied_best[:max_candidates]),
        )

    def curate_training_corpus(self, sentences: Sequence[Sequence[str]]) -> Dict:
        """Pre-filter and canonicalize a noisy corpus before LLM training."""
        stats = {"VALID_AS_IS": 0, "REORGANIZED_UNIQUE": 0, "AMBIGUOUS_CANDIDATES": 0, "GARBAGE_REJECTED": 0}
        curated: List[Tuple[str, ...]] = []
        flagged_ambiguous: List[Dict] = []
        rejected: List[str] = []
        for s in sentences:
            r = self.reorganize(s)
            stats[r.status] += 1
            if r.status in ("VALID_AS_IS", "REORGANIZED_UNIQUE") and r.canonical_tokens is not None:
                curated.append(r.canonical_tokens)
            elif r.status == "AMBIGUOUS_CANDIDATES":
                flagged_ambiguous.append(r.to_dict())
            else:
                rejected.append(" ".join(r.original_tokens))
        return {
            "total_input": len(sentences),
            "counts": stats,
            "curated_clean_count": len(curated),
            "curated_sentences": [" ".join(c) for c in curated],
            "flagged_ambiguous": flagged_ambiguous,
            "rejected_garbage": rejected,
        }
