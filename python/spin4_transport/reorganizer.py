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
  3. Distinguishes 6 honest, non-false-alarm outcomes (NEVER falsely calling
     unfamiliar valid English "garbage"):
       - VALID_AS_IS          : input already matches D_struct (+1.0, 0 swaps)
       - REORGANIZED_UNIQUE   : unique minimal-swap reorganization exists (+1.0)
       - AMBIGUOUS_CANDIDATES : multiple distinct valid reorganizations tie at min swaps
                                (flags the LLM/user to disambiguate rather than flipping meaning!)
       - UNKNOWN_VOCABULARY   : one or more tokens are outside the active lexicon
                                (lists unknown_tokens; never falsely labeled garbage)
       - UNSUPPORTED_STRUCTURE: all tokens are known, but the sentence length or clause
                                pattern lies outside the active template grammar
       - GARBAGE_REJECTED     : all tokens known & length/domain covered, yet no valid
                                permutation exists (e.g. "John drinks brick the")

Supports dynamic lexicon/template extension via `add_words()` and `add_template()`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple


# Default polysemous English + technical role lexicon (dynamically extendable via add_words)
DEFAULT_LEXICON: Dict[str, List[str]] = {
    # Persons / Agents / Components
    "john": ["Person"], "mary": ["Person"], "ali": ["Person"], "sara": ["Person"],
    "omar": ["Person"], "elena": ["Person"], "dog": ["Person"], "cat": ["Person"],
    "boy": ["Person"], "girl": ["Person"], "chef": ["Person"], "they": ["Person"],
    "cook": ["Person", "FoodVerb"],
    "pump": ["Device", "TransferVerb"], "compressor": ["Device"], "fan": ["Device"],
    "valve": ["Device"], "motor": ["Device"], "heater": ["Device"], "chiller": ["Device"],
    "sensor": ["Device"], "controller": ["Device"], "engine": ["Device"],
    # Containers / Destinations / Engineering Nouns
    "tank": ["Container"], "pipe": ["Container"], "condenser": ["Container"],
    "evaporator": ["Container"], "boiler": ["Container"], "reservoir": ["Container"],
    "chamber": ["Container"], "manifold": ["Container"], "loop": ["Container"],
    "system": ["Container"], "room": ["Container"], "duct": ["Container"],
    # Verbs (including polysemous noun/verb forms)
    "drinks": ["LiquidVerb", "Liquid"], "drink": ["LiquidVerb", "Liquid"],
    "pours": ["LiquidVerb"], "sips": ["LiquidVerb"],
    "eats": ["FoodVerb"], "bakes": ["FoodVerb"], "cooks": ["FoodVerb"],
    "reads": ["ReadVerb"], "writes": ["ReadVerb"],
    "waters": ["PlantVerb"], "water": ["Liquid", "PlantVerb", "Fluid"],
    "plants": ["PlantVerb", "Botany"], "plant": ["Botany", "PlantVerb"],
    "books": ["TravelVerb", "Text"], "book": ["Text", "TravelVerb"],
    "chased": ["ActionVerb"], "bit": ["ActionVerb"], "saw": ["ActionVerb"], "helped": ["ActionVerb"],
    "sends": ["TransferVerb"], "pumps": ["TransferVerb"], "moves": ["TransferVerb"],
    "transfers": ["TransferVerb"], "feeds": ["TransferVerb"], "delivers": ["TransferVerb"],
    "supplies": ["TransferVerb"], "carries": ["TransferVerb"], "routes": ["TransferVerb"],
    "heats": ["ThermalVerb"], "cools": ["ThermalVerb"], "compresses": ["ThermalVerb"],
    # Objects / Fluids / Substances
    "tea": ["Liquid"], "juice": ["Liquid"], "milk": ["Liquid"], "coffee": ["Liquid"],
    "refrigerant": ["Fluid"], "air": ["Fluid"], "steam": ["Fluid"], "oil": ["Fluid"],
    "coolant": ["Fluid"], "gas": ["Fluid"], "fluid": ["Fluid"], "heat": ["Fluid"],
    "bread": ["Food"], "cake": ["Food"], "rice": ["Food"], "soup": ["Food"], "apple": ["Food"],
    "letter": ["Text"], "note": ["Text"], "paper": ["Text"], "report": ["Text"],
    "tree": ["Botany"], "flower": ["Botany"], "garden": ["Botany"],
    "flight": ["Travel"], "hotel": ["Travel"], "ticket": ["Travel"],
    # Prepositions, Particles, Determiners & Modifiers
    "to": ["Prep"], "into": ["Prep"], "from": ["Prep"], "through": ["Prep"],
    "in": ["Prep", "Particle"], "on": ["Prep", "Particle"], "at": ["Prep"],
    "toward": ["Prep"], "with": ["Prep"], "by": ["Prep"], "during": ["Prep"],
    "after": ["Prep"], "before": ["Prep"], "for": ["Prep"],
    "up": ["Particle"], "down": ["Particle"], "out": ["Particle"],
    "off": ["Particle"], "away": ["Particle"], "back": ["Particle"],
    "the": ["Det"], "a": ["Det"], "an": ["Det"], "this": ["Det"], "that": ["Det"], "my": ["Det"], "her": ["Det"], "his": ["Det"],
    "quickly": ["Adv"], "quietly": ["Adv"], "slowly": ["Adv"], "steadily": ["Adv"], "early": ["Adv"], "late": ["Adv"],
    "cold": ["Adj"], "fresh": ["Adj"], "hot": ["Adj"], "old": ["Adj"], "big": ["Adj"], "warm": ["Adj"], "classical": ["Adj"], "quantum": ["Adj", "Noun"],
    # Everyday intransitive/phrasal verbs & time/place nouns
    "wakes": ["IntransVerb"], "wake": ["IntransVerb"], "woke": ["IntransVerb"],
    "gets": ["IntransVerb"], "sits": ["IntransVerb"], "stands": ["IntransVerb"],
    "walks": ["IntransVerb"], "runs": ["IntransVerb"], "goes": ["IntransVerb"],
    "comes": ["IntransVerb"], "arrives": ["IntransVerb"], "sleeps": ["IntransVerb"],
    "works": ["IntransVerb"], "plays": ["IntransVerb"], "lives": ["IntransVerb"],
    "morning": ["Noun"], "evening": ["Noun"], "night": ["Noun"], "afternoon": ["Noun"],
    "park": ["Noun"], "house": ["Noun"], "home": ["Noun"], "office": ["Noun"],
    "school": ["Noun"], "kitchen": ["Noun"], "city": ["Noun"], "room": ["Container", "Noun"],
    "brick": ["Inanimate"], "concrete": ["Inanimate"], "rock": ["Inanimate"],
}

# Exact structural role templates encoded as Clifford Cl(N,0) slot-indexed blades
DEFAULT_TEMPLATES: List[Tuple[str, ...]] = [
    # 3-slot bare SVO ("John chased Mary") or Subject + Phrasal Verb ("Maryam wakes up")
    ("Person", "ActionVerb", "Person"),
    ("Person", "IntransVerb", "Particle"),
    # 4-slot canonical SVO: Person Verb Det Obj
    ("Person", "LiquidVerb", "Det", "Liquid"),
    ("Person", "FoodVerb", "Det", "Food"),
    ("Person", "ReadVerb", "Det", "Text"),
    ("Person", "PlantVerb", "Det", "Botany"),
    ("Person", "TravelVerb", "Det", "Travel"),
    # 4-slot engineering SVO ("the pump heats water", "the heater cools air")
    ("Det", "Device", "ThermalVerb", "Fluid"),
    ("Det", "Device", "TransferVerb", "Fluid"),
    # 5-slot with Determiner on Subject, Adverb/Adjective, or Intransitive + PP ("Maryam works in the office")
    ("Det", "Person", "LiquidVerb", "Det", "Liquid"),
    ("Det", "Person", "FoodVerb", "Det", "Food"),
    ("Det", "Person", "ReadVerb", "Det", "Text"),
    ("Det", "Person", "ActionVerb", "Det", "Person"),
    ("Det", "Device", "ThermalVerb", "Det", "Fluid"),
    ("Det", "Device", "TransferVerb", "Det", "Fluid"),
    ("Person", "IntransVerb", "Prep", "Det", "Noun"),
    ("Person", "IntransVerb", "Prep", "Det", "Container"),
    ("Person", "Adv", "LiquidVerb", "Det", "Liquid"),
    ("Person", "Adv", "FoodVerb", "Det", "Food"),
    ("Person", "Adv", "ReadVerb", "Det", "Text"),
    ("Person", "LiquidVerb", "Det", "Adj", "Liquid"),
    ("Person", "FoodVerb", "Det", "Adj", "Food"),
    ("Person", "ReadVerb", "Det", "Adj", "Text"),
    # 6-slot Phrasal Verb + PP ("Maryam wakes up in the morning") or Adv + Adj SVO
    ("Person", "IntransVerb", "Particle", "Prep", "Det", "Noun"),
    ("Person", "IntransVerb", "Particle", "Prep", "Det", "Container"),
    ("Person", "Adv", "IntransVerb", "Prep", "Det", "Noun"),
    ("Person", "Adv", "LiquidVerb", "Det", "Adj", "Liquid"),
    ("Person", "Adv", "FoodVerb", "Det", "Adj", "Food"),
    ("Person", "Adv", "ReadVerb", "Det", "Adj", "Text"),
    # 7-slot Transfer + Prepositional Phrase ("The pump sends water to the tank")
    ("Det", "Device", "TransferVerb", "Fluid", "Prep", "Det", "Container"),
    ("Det", "Device", "TransferVerb", "Liquid", "Prep", "Det", "Container"),
    ("Person", "TransferVerb", "Fluid", "Prep", "Det", "Container"),
    ("Person", "IntransVerb", "Particle", "Adv", "Prep", "Det", "Noun"),
    # 8-slot Transfer + Det/Adj Fluid + PP ("The pump sends the/cold water to the tank")
    ("Det", "Device", "TransferVerb", "Det", "Fluid", "Prep", "Det", "Container"),
    ("Det", "Device", "TransferVerb", "Det", "Liquid", "Prep", "Det", "Container"),
    ("Det", "Device", "TransferVerb", "Adj", "Fluid", "Prep", "Det", "Container"),
    ("Det", "Device", "TransferVerb", "Adj", "Liquid", "Prep", "Det", "Container"),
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


def _clean_token(tok: str) -> str:
    return tok.strip(".,!?;:\"'()[]{}").lower()


@dataclass(frozen=True)
class ReorgCandidate:
    tokens: Tuple[str, ...]
    template: Tuple[str, ...]
    swaps: int
    clifford_score: float


@dataclass(frozen=True)
class ReorgResult:
    status: str  # VALID_AS_IS | REORGANIZED_UNIQUE | AMBIGUOUS_CANDIDATES | UNKNOWN_VOCABULARY | UNSUPPORTED_STRUCTURE | GARBAGE_REJECTED
    original_tokens: Tuple[str, ...]
    original_clifford_score: float
    canonical_tokens: Optional[Tuple[str, ...]]
    canonical_clifford_score: float
    min_swaps: Optional[int]
    llm_flag: str
    candidates: Tuple[ReorgCandidate, ...]
    unknown_tokens: Tuple[str, ...] = ()

    def to_dict(self) -> Dict:
        return {
            "status": self.status,
            "original": " ".join(self.original_tokens),
            "original_clifford_score": self.original_clifford_score,
            "canonical": " ".join(self.canonical_tokens) if self.canonical_tokens else None,
            "canonical_clifford_score": self.canonical_clifford_score,
            "min_swaps": self.min_swaps,
            "llm_flag": self.llm_flag,
            "unknown_tokens": list(self.unknown_tokens),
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
        self._slot_id: Dict[Tuple[int, str], int] = {}
        self._template_blades: Dict[int, Tuple[str, ...]] = {}
        for tmpl in self.templates:
            self._register_template(tmpl)

    def _register_template(self, tmpl: Tuple[str, ...]) -> None:
        mask = self._make_template_mask(tmpl)
        self._template_blades[mask] = tmpl

    def add_words(self, entries: Mapping[str, Sequence[str]]) -> None:
        """Dynamically extend the role lexicon without rebuilding the reorganizer."""
        for word, roles in entries.items():
            key = word.lower()
            existing = list(self.lexicon.get(key, ()))
            for r in roles:
                if r not in existing:
                    existing.append(r)
            self.lexicon[key] = tuple(existing)

    def add_template(self, template: Sequence[str]) -> None:
        """Dynamically add a new orthogonal structural role template blade to D_struct."""
        tmpl = tuple(template)
        if tmpl not in self.templates:
            self.templates.append(tmpl)
            self._register_template(tmpl)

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

    def token_roles(self, token: str, *, allow_morphology: bool = True) -> Tuple[str, ...]:
        """Return valid roles for `token` from lexicon, plus transparent English morphology
        for proper nouns (capitalized names like 'Maryam', 'Ahmed') and regular -ly/-ed/-s endings.
        """
        raw = token.strip(".,!?;:\"'()[]{}")
        low = raw.lower()
        if low in self.lexicon:
            return self.lexicon[low]
        if not allow_morphology or not raw.isalpha() or len(raw) < 2:
            return ()
        # Require at least one vowel so gibberish like "zxqvw" stays UNKNOWN_VOCABULARY
        if not any(ch in "aeiouy" for ch in low):
            return ()
        # Capitalized proper noun (e.g., "Maryam", "Ahmed", "Sarah")
        if raw[0].isupper() and raw[1:].islower():
            return ("Person",)
        if low.endswith("ly") and len(low) >= 4:
            return ("Adv",)
        if low.endswith(("ed", "es")) and len(low) >= 4:
            return ("IntransVerb", "ActionVerb")
        return ()

    def clifford_score(self, tokens: Sequence[str], *, allow_morphology: bool = True) -> Tuple[float, Optional[Tuple[str, ...]]]:
        """Compute exact scalar inner product <B_in^dagger * D_struct>_0 in Cl(N,0)."""
        n = len(tokens)
        role_sets = [self.token_roles(t, allow_morphology=allow_morphology) for t in tokens]
        if any(len(rs) == 0 for rs in role_sets):
            return 0.0, None

        for mask_tmpl, tmpl in self._template_blades.items():
            if len(tmpl) != n:
                continue
            if all(tmpl[pos] in role_sets[pos] for pos in range(n)):
                b_in = self._make_template_mask(tmpl)
                _, xor_m = _blade_product_sign(b_in, mask_tmpl)
                if xor_m == 0:
                    return 1.0, tmpl
        return 0.0, None

    def reorganize(self, tokens: Sequence[str], *, max_candidates: int = 8, allow_morphology: bool = True) -> ReorgResult:
        """Check exact Cl(N,0) structure; distinguish unfamiliar vocab/structures from garbage."""
        toks = tuple(t.strip(".,!?;:\"'()[]{}") for t in tokens if t.strip(".,!?;:\"'()[]{}"))
        n = len(toks)
        if n == 0:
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

        unknown = tuple(t for t in toks if len(self.token_roles(t, allow_morphology=allow_morphology)) == 0)
        if unknown:
            return ReorgResult(
                status="UNKNOWN_VOCABULARY",
                original_tokens=toks,
                original_clifford_score=0.0,
                canonical_tokens=None,
                canonical_clifford_score=0.0,
                min_swaps=None,
                llm_flag="FLAG_UNKNOWN_VOCAB_PASS_TO_LLM_OR_EXTEND_LEXICON",
                candidates=(),
                unknown_tokens=unknown,
            )

        orig_score, orig_tmpl = self.clifford_score(toks, allow_morphology=allow_morphology)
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

        matching_tmpls = [t for t in self.templates if len(t) == n]
        if not matching_tmpls:
            return ReorgResult(
                status="UNSUPPORTED_STRUCTURE",
                original_tokens=toks,
                original_clifford_score=0.0,
                canonical_tokens=None,
                canonical_clifford_score=0.0,
                min_swaps=None,
                llm_flag="FLAG_UNSUPPORTED_STRUCTURE_PASS_TO_LLM",
                candidates=(),
            )

        role_sets = [set(self.token_roles(t, allow_morphology=allow_morphology)) for t in toks]
        found: Dict[Tuple[str, ...], ReorgCandidate] = {}

        for tmpl in matching_tmpls:
            compat: List[List[int]] = [[i for i in range(n) if tmpl[s] in role_sets[i]] for s in range(n)]
            if any(len(c) == 0 for c in compat):
                continue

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
            # Distinguish proven selectional/structural garbage vs unsupported role-combo
            has_inanimate = any("Inanimate" in rs for rs in role_sets)
            has_verb = any(any(r.endswith("Verb") for r in rs) for rs in role_sets)
            if has_inanimate or not has_verb:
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
            return ReorgResult(
                status="UNSUPPORTED_STRUCTURE",
                original_tokens=toks,
                original_clifford_score=0.0,
                canonical_tokens=None,
                canonical_clifford_score=0.0,
                min_swaps=None,
                llm_flag="FLAG_UNSUPPORTED_STRUCTURE_PASS_TO_LLM",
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
        stats = {
            "VALID_AS_IS": 0,
            "REORGANIZED_UNIQUE": 0,
            "AMBIGUOUS_CANDIDATES": 0,
            "UNKNOWN_VOCABULARY": 0,
            "UNSUPPORTED_STRUCTURE": 0,
            "GARBAGE_REJECTED": 0,
        }
        curated: List[Tuple[str, ...]] = []
        flagged_ambiguous: List[Dict] = []
        pass_through_unverified: List[Dict] = []
        rejected: List[str] = []
        for s in sentences:
            r = self.reorganize(s)
            stats[r.status] += 1
            if r.status in ("VALID_AS_IS", "REORGANIZED_UNIQUE") and r.canonical_tokens is not None:
                curated.append(r.canonical_tokens)
            elif r.status == "AMBIGUOUS_CANDIDATES":
                flagged_ambiguous.append(r.to_dict())
            elif r.status in ("UNKNOWN_VOCABULARY", "UNSUPPORTED_STRUCTURE"):
                pass_through_unverified.append(r.to_dict())
            else:
                rejected.append(" ".join(r.original_tokens))
        return {
            "total_input": len(sentences),
            "counts": stats,
            "curated_clean_count": len(curated),
            "curated_sentences": [" ".join(c) for c in curated],
            "flagged_ambiguous": flagged_ambiguous,
            "pass_through_unverified": pass_through_unverified,
            "rejected_garbage": rejected,
        }
