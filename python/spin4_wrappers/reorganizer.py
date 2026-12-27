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
import json
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple, Union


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
    # Negation operators & do-support auxiliaries (non-commuting polarity/scope tokens)
    "not": ["Neg"], "never": ["NegAdv"], "no": ["NegDet"],
    "does": ["Aux"], "do": ["Aux"], "did": ["Aux"],
    "quickly": ["Adv"], "quietly": ["Adv"], "slowly": ["Adv"], "steadily": ["Adv"], "early": ["Adv"], "late": ["Adv"],
    "cold": ["Adj"], "fresh": ["Adj"], "hot": ["Adj"], "old": ["Adj"], "big": ["Adj"], "warm": ["Adj"], "classical": ["Adj"], "quantum": ["Adj", "Noun"],
    # Everyday intransitive/phrasal verbs (both 3sg and base/plural forms live in the same verb subspace!)
    "wakes": ["IntransVerb"], "wake": ["IntransVerb"], "woke": ["IntransVerb"],
    "gets": ["IntransVerb"], "get": ["IntransVerb"], "sits": ["IntransVerb"], "sit": ["IntransVerb"],
    "stands": ["IntransVerb"], "stand": ["IntransVerb"], "walks": ["IntransVerb"], "walk": ["IntransVerb"],
    "runs": ["IntransVerb"], "run": ["IntransVerb"], "goes": ["IntransVerb"], "go": ["IntransVerb"],
    "comes": ["IntransVerb"], "come": ["IntransVerb"], "arrives": ["IntransVerb"], "arrive": ["IntransVerb"],
    "sleeps": ["IntransVerb"], "sleep": ["IntransVerb"], "slept": ["IntransVerb"],
    "works": ["IntransVerb"], "work": ["IntransVerb"], "plays": ["IntransVerb"], "play": ["IntransVerb"],
    "lives": ["IntransVerb"], "live": ["IntransVerb"],
    "send": ["TransferVerb"], "move": ["TransferVerb"], "transfer": ["TransferVerb"],
    "feed": ["TransferVerb"], "deliver": ["TransferVerb"], "supply": ["TransferVerb"],
    "heat": ["ThermalVerb"], "cool": ["ThermalVerb"], "eat": ["FoodVerb"], "read": ["ReadVerb"], "write": ["ReadVerb"],
    "morning": ["Noun"], "evening": ["Noun"], "night": ["Noun"], "afternoon": ["Noun"],
    "park": ["Noun"], "house": ["Noun"], "home": ["Noun"], "office": ["Noun"],
    "school": ["Noun"], "kitchen": ["Noun"], "city": ["Noun"], "room": ["Container", "Noun"],
    "brick": ["Inanimate"], "concrete": ["Inanimate"], "rock": ["Inanimate"],
}

# Verb subspace agreement rotor: maps base/plural verb <-> 3rd-person singular (e_pl <-> e_3sg)
VERB_BASE_TO_3SG: Dict[str, str] = {
    "sleep": "sleeps", "wake": "wakes", "get": "gets", "sit": "sits", "stand": "stands",
    "walk": "walks", "run": "runs", "go": "goes", "come": "comes", "arrive": "arrives",
    "work": "works", "play": "plays", "live": "lives", "drink": "drinks", "eat": "eats",
    "read": "reads", "write": "writes", "send": "sends", "pump": "pumps", "move": "moves",
    "transfer": "transfers", "feed": "feeds", "deliver": "delivers", "supply": "supplies",
    "heat": "heats", "cool": "cools", "bake": "bakes", "pour": "pours", "sip": "sips",
    "route": "routes",
}
VERB_3SG_TO_BASE: Dict[str, str] = {v: k for k, v in VERB_BASE_TO_3SG.items()}
PLURAL_SUBJECTS = {"they", "we", "i", "you"}
NEGATION_TOKENS = frozenset({"not", "never", "no"})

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
    ("Person", "IntransVerb", "Adv", "Prep", "Det", "Noun"),
    ("Det", "Person", "LiquidVerb", "Det", "Adj", "Liquid"),
    ("Det", "Person", "FoodVerb", "Det", "Adj", "Food"),
    ("Det", "Person", "ReadVerb", "Det", "Adj", "Text"),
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
    # Negation & Polarity-Scope Templates ("not", "never", "no" — non-commuting scope!)
    ("NegDet", "Person", "ActionVerb", "Person"),
    ("Person", "ActionVerb", "NegDet", "Person"),
    ("Person", "LiquidVerb", "NegDet", "Liquid"),
    ("Person", "FoodVerb", "NegDet", "Food"),
    ("Person", "ReadVerb", "NegDet", "Text"),
    ("Det", "Device", "ThermalVerb", "NegDet", "Fluid"),
    ("Det", "Device", "TransferVerb", "NegDet", "Fluid"),
    ("NegDet", "Device", "TransferVerb", "Fluid", "Prep", "Det", "Container"),
    ("Det", "Device", "TransferVerb", "NegDet", "Fluid", "Prep", "Det", "Container"),
    ("NegDet", "Device", "TransferVerb", "Det", "Fluid", "Prep", "Det", "Container"),
    ("Person", "NegAdv", "LiquidVerb", "Det", "Liquid"),
    ("Person", "NegAdv", "FoodVerb", "Det", "Food"),
    ("Person", "NegAdv", "ReadVerb", "Det", "Text"),
    ("Person", "NegAdv", "IntransVerb", "Prep", "Det", "Noun"),
    ("Det", "Device", "NegAdv", "ThermalVerb", "Det", "Fluid"),
    ("Det", "Device", "NegAdv", "TransferVerb", "Fluid", "Prep", "Det", "Container"),
    ("Person", "Aux", "Neg", "LiquidVerb", "Det", "Liquid"),
    ("Person", "Aux", "Neg", "FoodVerb", "Det", "Food"),
    ("Person", "Aux", "Neg", "ReadVerb", "Det", "Text"),
    ("Person", "Aux", "Neg", "IntransVerb", "Prep", "Det", "Noun"),
    ("Det", "Device", "Aux", "Neg", "ThermalVerb", "Fluid"),
    ("Det", "Device", "Aux", "Neg", "ThermalVerb", "Det", "Fluid"),
    ("Det", "Device", "Aux", "Neg", "TransferVerb", "Fluid", "Prep", "Det", "Container"),
    ("Det", "Device", "Aux", "Neg", "TransferVerb", "Det", "Fluid", "Prep", "Det", "Container"),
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
    agreement_repairs: Tuple[Dict[str, str], ...] = ()
    negation_tokens: Tuple[str, ...] = ()
    negation_scope: Tuple[Dict[str, str], ...] = ()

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
            "agreement_repairs": list(self.agreement_repairs),
            "negation_tokens": list(self.negation_tokens),
            "negation_scope": list(self.negation_scope),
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

    def to_rules_dict(self, domain: str = "custom") -> Dict:
        """Export the active lexicon and orthogonal templates as a versioned JSON-ready dict."""
        return {
            "schema_version": "1.0",
            "domain": domain,
            "lexicon": {k: list(v) for k, v in sorted(self.lexicon.items())},
            "templates": [list(t) for t in self.templates],
        }

    def save_rules(self, path: Union[str, Path], domain: str = "custom") -> Path:
        """Persist active lexicon and structural templates to a JSON domain rule pack."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_rules_dict(domain=domain), indent=2), encoding="utf-8")
        return out

    @classmethod
    def from_rules_dict(cls, data: Mapping) -> "CliffordSentenceReorganizer":
        """Instantiate a reorganizer strictly from an enterprise JSON domain rule pack."""
        lex = data.get("lexicon")
        tmpls = data.get("templates")
        if not isinstance(lex, Mapping) or not isinstance(tmpls, Sequence):
            raise ValueError("Domain rule pack must contain 'lexicon' (mapping) and 'templates' (list).")
        return cls(lexicon=lex, templates=tmpls)

    @classmethod
    def from_rules_file(cls, path: Union[str, Path]) -> "CliffordSentenceReorganizer":
        """Load a reorganizer from a JSON domain rule pack file."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_rules_dict(data)

    def merge_rules_file(self, path: Union[str, Path]) -> None:
        """Merge an external JSON domain rule pack into the active lexicon and templates."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if isinstance(data.get("lexicon"), Mapping):
            self.add_words(data["lexicon"])
        if isinstance(data.get("templates"), Sequence):
            for tmpl in data["templates"]:
                self.add_template(tmpl)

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

    @staticmethod
    def _extract_negation_tokens(tokens: Sequence[str]) -> Tuple[str, ...]:
        return tuple(t.lower() for t in tokens if t.lower() in NEGATION_TOKENS)

    @staticmethod
    def _negation_scope_signature(
        tokens: Tuple[str, ...],
        template: Tuple[str, ...],
    ) -> Tuple[Tuple[str, str, str], ...]:
        """Bind each negation operator to its immediately governed syntactic head (role, token)."""
        sig: List[Tuple[str, str, str]] = []
        for i, role in enumerate(template):
            tok_low = tokens[i].lower()
            if tok_low in NEGATION_TOKENS or role in ("Neg", "NegAdv", "NegDet"):
                if i + 1 < len(template):
                    sig.append((tok_low, template[i + 1], tokens[i + 1].lower()))
                else:
                    sig.append((tok_low, "<EOS>", "<EOS>"))
        return tuple(sig)

    @staticmethod
    def _format_negation_scope(sig: Tuple[Tuple[str, str, str], ...]) -> Tuple[Dict[str, str], ...]:
        return tuple(
            {"operator": op, "target_role": role, "target_token": tgt}
            for op, role, tgt in sig
        )

    @staticmethod
    def _verify_negation_preserved(orig_tokens: Sequence[str], out_tokens: Sequence[str]) -> bool:
        """Exact negation cardinality & identity invariant: never drop or substitute a negation token."""
        orig_neg = sorted(t.lower() for t in orig_tokens if t.lower() in NEGATION_TOKENS)
        out_neg = sorted(t.lower() for t in out_tokens if t.lower() in NEGATION_TOKENS)
        return orig_neg == out_neg

    @staticmethod
    def _apply_verb_agreement_rotor(
        tokens: Tuple[str, ...],
        template: Tuple[str, ...],
    ) -> Tuple[Tuple[str, ...], Tuple[Dict[str, str], ...]]:
        """Check subject-verb/aux number agreement inside the verb subspace and apply the
        agreement rotor (e_pl <-> e_3sg), enforcing base lexical verb form under do-support.
        """
        subj_pos = next((i for i, r in enumerate(template) if r in ("Person", "Device")), None)
        aux_pos = next((i for i, r in enumerate(template) if r == "Aux"), None)
        verb_pos = next((i for i, r in enumerate(template) if r.endswith("Verb")), None)
        if subj_pos is None or verb_pos is None:
            return tokens, ()
        subj_low = tokens[subj_pos].lower()
        verb_tok = tokens[verb_pos]
        verb_low = verb_tok.lower()
        is_plural_subj = subj_low in PLURAL_SUBJECTS

        repaired = list(tokens)
        repairs: List[Dict[str, str]] = []
        if aux_pos is not None:
            aux_tok = tokens[aux_pos]
            aux_low = aux_tok.lower()
            if aux_low == "do" and not is_plural_subj:
                repaired[aux_pos] = "Does" if aux_tok[0].isupper() else "does"
                repairs.append({"from": aux_tok, "to": repaired[aux_pos], "rotor": "e_pl -> e_3sg (aux)"})
            elif aux_low == "does" and is_plural_subj:
                repaired[aux_pos] = "Do" if aux_tok[0].isupper() else "do"
                repairs.append({"from": aux_tok, "to": repaired[aux_pos], "rotor": "e_3sg -> e_pl (aux)"})
            # Under do-support (do/does/did + not + V), the lexical verb takes base form.
            if aux_low in ("do", "does", "did") and verb_low in VERB_3SG_TO_BASE:
                target = VERB_3SG_TO_BASE[verb_low]
                repaired[verb_pos] = target.capitalize() if verb_tok[0].isupper() else target
                repairs.append({"from": verb_tok, "to": repaired[verb_pos], "rotor": "e_3sg -> e_base (do-support)"})
            return tuple(repaired), tuple(repairs)

        if not is_plural_subj and verb_low in VERB_BASE_TO_3SG:
            target = VERB_BASE_TO_3SG[verb_low]
            repaired[verb_pos] = target.capitalize() if verb_tok[0].isupper() else target
            repairs.append({"from": verb_tok, "to": repaired[verb_pos], "rotor": "e_base -> e_3sg"})
        elif is_plural_subj and verb_low in VERB_3SG_TO_BASE:
            target = VERB_3SG_TO_BASE[verb_low]
            repaired[verb_pos] = target.capitalize() if verb_tok[0].isupper() else target
            repairs.append({"from": verb_tok, "to": repaired[verb_pos], "rotor": "e_3sg -> e_pl"})
        return tuple(repaired), tuple(repairs)

    def reorganize(self, tokens: Sequence[str], *, max_candidates: int = 8, allow_morphology: bool = True) -> ReorgResult:
        """Check exact Cl(N,0) structure; distinguish unfamiliar vocab/structures from garbage
        and strictly preserve negation cardinality and operator scope boundaries.
        """
        toks = tuple(t.strip(".,!?;:\"'()[]{}") for t in tokens if t.strip(".,!?;:\"'()[]{}"))
        neg_toks = self._extract_negation_tokens(toks)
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
                negation_tokens=neg_toks,
            )

        orig_score, orig_tmpl = self.clifford_score(toks, allow_morphology=allow_morphology)
        if orig_score > 0.5 and orig_tmpl is not None:
            fixed_toks, repairs = self._apply_verb_agreement_rotor(toks, orig_tmpl)
            assert self._verify_negation_preserved(toks, fixed_toks), "Negation invariant violated"
            neg_scope = self._format_negation_scope(self._negation_scope_signature(fixed_toks, orig_tmpl))
            if not repairs:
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
                    negation_tokens=neg_toks,
                    negation_scope=neg_scope,
                )
            cand = ReorgCandidate(tokens=fixed_toks, template=orig_tmpl, swaps=0, clifford_score=1.0)
            return ReorgResult(
                status="REORGANIZED_UNIQUE",
                original_tokens=toks,
                original_clifford_score=0.0,
                canonical_tokens=fixed_toks,
                canonical_clifford_score=1.0,
                min_swaps=0,
                llm_flag="FLAG_AGREEMENT_ROTOR_REPAIRED",
                candidates=(cand,),
                agreement_repairs=repairs,
                negation_tokens=neg_toks,
                negation_scope=neg_scope,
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
                negation_tokens=neg_toks,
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
                    negation_tokens=neg_toks,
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
                negation_tokens=neg_toks,
            )

        ranked = sorted(found.values(), key=lambda c: (c.swaps, c.tokens))
        min_sw = ranked[0].swaps
        tied_best = [c for c in ranked if c.swaps == min_sw]

        # First-principles semantic-role preservation: if multiple distinct valid structures
        # exist that swap distinct entity tokens (e.g., Agent <-> Patient in "dog cat chased"),
        # Kendall-tau swap count must NOT silently decide who acted on whom.
        entity_roles = {"Person", "Device", "Container"}
        entity_assignments = {
            tuple((pos, c.tokens[pos].lower()) for pos, role in enumerate(c.template) if role in entity_roles)
            for c in ranked
        }
        has_role_swap_ambiguity = len(entity_assignments) > 1

        # First-principles negation-scope preservation: if multiple valid structures bind a
        # negation operator ("not", "never", "no") to different governed heads/roles (e.g.
        # "no dog chased cat" vs "dog chased no cat"), never silently flip polarity scope!
        neg_sigs = {self._negation_scope_signature(c.tokens, c.template) for c in ranked} if neg_toks else set()
        has_neg_scope_ambiguity = len(neg_sigs) > 1

        if len(tied_best) == 1 and not has_role_swap_ambiguity and not has_neg_scope_ambiguity:
            best = tied_best[0]
            fixed_toks, repairs = self._apply_verb_agreement_rotor(best.tokens, best.template)
            assert self._verify_negation_preserved(toks, fixed_toks), "Negation invariant violated"
            neg_scope = self._format_negation_scope(self._negation_scope_signature(fixed_toks, best.template))
            best_fixed = ReorgCandidate(tokens=fixed_toks, template=best.template, swaps=best.swaps, clifford_score=1.0)
            return ReorgResult(
                status="REORGANIZED_UNIQUE",
                original_tokens=toks,
                original_clifford_score=0.0,
                canonical_tokens=fixed_toks,
                canonical_clifford_score=1.0,
                min_swaps=min_sw,
                llm_flag="FLAG_REORGANIZED_AND_AGREEMENT_REPAIRED" if repairs else "FLAG_REORGANIZED_UNIQUE_RECOVERED",
                candidates=(best_fixed,) + tuple(c for c in ranked[1:max_candidates]),
                agreement_repairs=repairs,
                negation_tokens=neg_toks,
                negation_scope=neg_scope,
            )

        ambig_cands = ranked if (has_role_swap_ambiguity or has_neg_scope_ambiguity) else tied_best
        flag = (
            "FLAG_NEGATION_SCOPE_AMBIGUOUS_DISAMBIGUATE_WITH_LLM"
            if has_neg_scope_ambiguity
            else "FLAG_AMBIGUOUS_DISAMBIGUATE_WITH_LLM"
        )
        return ReorgResult(
            status="AMBIGUOUS_CANDIDATES",
            original_tokens=toks,
            original_clifford_score=0.0,
            canonical_tokens=None,
            canonical_clifford_score=1.0,
            min_swaps=min_sw,
            llm_flag=flag,
            candidates=tuple(ambig_cands[:max_candidates]),
            negation_tokens=neg_toks,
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

    @staticmethod
    def format_curation_markdown(report: Mapping) -> str:
        """Render an audit-ready Markdown summary report from `curate_training_corpus()`."""
        total = max(int(report["total_input"]), 1)
        counts = report["counts"]
        lines = [
            "# Clifford Cl(N,0) Corpus Curation Report",
            "",
            f"- **Total input sentences:** `{report['total_input']}`",
            f"- **Curated clean sentences (valid + uniquely recovered):** `{report['curated_clean_count']}` (`{100.0 * report['curated_clean_count'] / total:.1f}%`)",
            "",
            "## Classification Breakdown",
            "",
            "| Status | Count | Share | Action |",
            "| :--- | ---: | ---: | :--- |",
            f"| `VALID_AS_IS` | {counts['VALID_AS_IS']} | {100.0 * counts['VALID_AS_IS'] / total:.1f}% | Pass directly to training/inference |",
            f"| `REORGANIZED_UNIQUE` | {counts['REORGANIZED_UNIQUE']} | {100.0 * counts['REORGANIZED_UNIQUE'] / total:.1f}% | Canonicalized via minimal Kendall-tau swaps |",
            f"| `AMBIGUOUS_CANDIDATES` | {counts['AMBIGUOUS_CANDIDATES']} | {100.0 * counts['AMBIGUOUS_CANDIDATES'] / total:.1f}% | Routed to LLM/human disambiguation (zero silent flips) |",
            f"| `UNKNOWN_VOCABULARY` | {counts['UNKNOWN_VOCABULARY']} | {100.0 * counts['UNKNOWN_VOCABULARY'] / total:.1f}% | Passed through unverified (never falsely rejected) |",
            f"| `UNSUPPORTED_STRUCTURE` | {counts['UNSUPPORTED_STRUCTURE']} | {100.0 * counts['UNSUPPORTED_STRUCTURE'] / total:.1f}% | Passed through unverified (extend templates if desired) |",
            f"| `GARBAGE_REJECTED` | {counts['GARBAGE_REJECTED']} | {100.0 * counts['GARBAGE_REJECTED'] / total:.1f}% | Filtered out before training/inference |",
            "",
        ]
        if report["rejected_garbage"]:
            lines.append("## Rejected Semantic/Structural Garbage")
            lines.append("")
            for s in report["rejected_garbage"][:20]:
                lines.append(f"- `{s}`")
            lines.append("")
        if report["flagged_ambiguous"]:
            lines.append("## Flagged Ambiguous Candidates")
            lines.append("")
            for item in report["flagged_ambiguous"][:20]:
                cands = ", ".join(f"`{c['sentence']}`" for c in item["candidates"][:4])
                lines.append(f"- `{item['original']}` -> {cands}")
            lines.append("")
        return "\n".join(lines)

    def curate_and_export(
        self,
        sentences: Sequence[Sequence[str]],
        *,
        json_path: Optional[Union[str, Path]] = None,
        md_path: Optional[Union[str, Path]] = None,
    ) -> Dict:
        """Curate a batch of sentences and optionally write JSON + Markdown audit reports."""
        report = self.curate_training_corpus(sentences)
        if json_path is not None:
            jp = Path(json_path)
            jp.parent.mkdir(parents=True, exist_ok=True)
            jp.write_text(json.dumps(report, indent=2), encoding="utf-8")
        if md_path is not None:
            mp = Path(md_path)
            mp.parent.mkdir(parents=True, exist_ok=True)
            mp.write_text(self.format_curation_markdown(report), encoding="utf-8")
        return report
