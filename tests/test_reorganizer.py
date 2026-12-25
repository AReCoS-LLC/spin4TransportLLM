# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Unit tests for Clifford Cl(N,0) Structural Sentence Reorganizer & Corpus Curator."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

from spin4_transport import CliffordSentenceReorganizer


class TestCliffordSentenceReorganizer(unittest.TestCase):
    def setUp(self) -> None:
        self.reorg = CliffordSentenceReorganizer()

    def test_valid_sentence_passes_zero_swaps(self) -> None:
        r = self.reorg.reorganize(["John", "drinks", "the", "water"])
        self.assertEqual(r.status, "VALID_AS_IS")
        self.assertEqual(r.original_clifford_score, 1.0)
        self.assertEqual(r.min_swaps, 0)
        self.assertEqual(r.canonical_tokens, ("John", "drinks", "the", "water"))

    def test_scrambled_john_drinks_water_the_recovers_uniquely(self) -> None:
        r = self.reorg.reorganize(["John", "drinks", "water", "the"])
        self.assertEqual(r.status, "REORGANIZED_UNIQUE")
        self.assertEqual(r.original_clifford_score, 0.0)
        self.assertEqual(r.canonical_clifford_score, 1.0)
        self.assertEqual(r.min_swaps, 1)
        self.assertEqual(r.canonical_tokens, ("John", "drinks", "the", "water"))

    def test_longer_scrambled_with_adverb_and_adj(self) -> None:
        r = self.reorg.reorganize(["quickly", "John", "cold", "water", "the", "drinks"])
        self.assertEqual(r.status, "REORGANIZED_UNIQUE")
        self.assertEqual(r.canonical_tokens, ("John", "quickly", "drinks", "the", "cold", "water"))

    def test_polysemous_word_disambiguates_correctly(self) -> None:
        # 'water' acts as PlantVerb, 'tree' as Botany -> "they water the tree"
        r = self.reorg.reorganize(["they", "tree", "the", "water"])
        self.assertEqual(r.status, "REORGANIZED_UNIQUE")
        self.assertEqual(r.canonical_tokens, ("they", "water", "the", "tree"))

    def test_ambiguous_role_swap_never_guesses_silently(self) -> None:
        # "bit John Mary": both "John bit Mary" (1 swap) and "Mary bit John" (2 swaps) are valid;
        # wait: "John Mary bit" -> "John bit Mary" (1 swap) vs "Mary bit John" (2 swaps) -> unique by min swaps!
        # Whereas "bit John Mary" -> "John bit Mary" = (1,0,2) -> 1 swap; "Mary bit John" = (2,0,1) -> 2 swaps!
        # Pure symmetric tie: "bit" at index 1? No, that's already valid.
        # Symmetric 4-token tie with identical swap count: ["the", "dog", "the", "boy", "bit"] ->
        #   "the dog bit the boy" = [0,1,4,2,3] -> 2 swaps
        #   "the boy bit the dog" = [0,3,4,2,1] -> 5 swaps
        # Exact tie: ["bit", "the", "dog", "the", "boy"]? Let's test exact symmetric tie:
        #   ["John", "Mary", "saw"] has 1 swap vs 2 swaps;
        #   ["saw", "John", "Mary"] has 1 swap vs 2 swaps;
        #   What about ["the", "cat", "bit", "dog", "the"] -> ("the","cat","bit","the","dog")=1 swap vs ("the","dog","bit","the","cat")=4 swaps.
        # Exact tie happens when two distinct Person nouns sit at symmetric distance around a scrambled verb, e.g. 2-person custom template:
        # Test explicit symmetric tie with equal Kendall-tau swaps!
        custom = CliffordSentenceReorganizer(
            lexicon={"john": ["Person"], "mary": ["Person"], "and": ["Conj"], "saw": ["Verb"]},
            templates=[("Person", "Conj", "Person", "Verb")],
        )
        # Input ["saw", "and", "john", "mary"]:
        #   ("john","and","mary","saw") = [2,1,3,0] -> inversions: (2,1),(2,0),(1,0),(3,0) = 4 swaps
        #   ("mary","and","john","saw") = [3,1,2,0] -> inversions: (3,1),(3,2),(3,0),(1,0),(2,0) = 5 swaps
        # Input ["and", "john", "mary", "saw"] -> [1,0,2,3]=1 swap vs [2,0,1,3]=2 swaps.
        # Exact equal-swap tie: 2 templates or symmetric input ["john", "water", "the", "tea"] with both Liquid?
        # Even simpler: ["the", "tea", "drinks", "john"] vs two valid templates with identical swap count:
        #   ["john", "water", "book", "the"] no;
        #   ["cook", "drinks", "bread", "the"]:
        #   Input ["john", "eats", "bread", "cake"] no;
        #   Input ["john", "the", "water", "drinks"] -> unique.
        # Exact tie: two distinct valid verbs/objects with identical swaps!
        tie_reorg = CliffordSentenceReorganizer(
            lexicon={"john": ["Person"], "drinks": ["LiquidVerb"], "the": ["Det"], "water": ["Liquid"], "tea": ["Liquid"]},
            templates=[("Person", "LiquidVerb", "Det", "Liquid", "Liquid")],
        )
        # Input ["drinks", "john", "the", "water", "tea"] -> [1,0,2,3,4] = 1 swap (unique)
        # Input ["john", "drinks", "water", "tea", "the"] -> ("john","drinks","the","water","tea")=[0,1,4,2,3]=2 swaps
        #   vs ("john","drinks","the","tea","water")=[0,1,4,3,2]=3 swaps
        # True Kendall-tau tie exists when two different templates of same length tie, e.g.:
        #   template A: ("Person", "FoodVerb", "Det", "Food")
        #   template B: ("Person", "LiquidVerb", "Det", "Liquid")
        #   Input ["water", "cook", "the", "drinks"]? Let's verify:
        #     "cook drinks the water" = [1, 3, 2, 0] -> inversions: (1,0),(3,2),(3,0),(2,0) = 4 swaps!
        #     Wait: what about ["drinks", "cook", "water", "the"] -> "cook drinks the water"=[1,0,3,2]=2 swaps!
        #   Exact 1-swap tie via two roles on same token:
        tie2 = CliffordSentenceReorganizer(
            lexicon={"a": ["P", "Q"], "b": ["P", "Q"], "v": ["V"]},
            templates=[("P", "V", "Q")],
        )
        # Input ["a", "b", "v"]: ("a","v","b")=[0,2,1]=1 swap; ("b","v","a")=[1,2,0]=2 swaps.
        # Input ["v", "a", "b"]: ("a","v","b")=[1,0,2]=1 swap; ("b","v","a")=[2,0,1]=2 swaps.
        # Note: in S_n, Kendall-tau distance to a fixed target has a unique minimizer among 2 permutations
        # ONLY if their relative order differs; when two DIFFERENT templates accept DIFFERENT permutations
        # at equal swap count (e.g., passive vs active), they tie exactly!
        tie3 = CliffordSentenceReorganizer(
            lexicon={"john": ["Person"], "mary": ["Person"], "saw": ["Verb"]},
            templates=[("Person", "Verb", "Person"), ("Verb", "Person", "Person")],
        )
        # Input ["john", "mary", "saw"]:
        #   ("john","saw","mary") = [0,2,1] -> 1 swap
        #   ("saw","john","mary") = [2,0,1] -> 2 swaps
        # Input ["mary", "saw", "john"] -> valid!
        # Input ["john", "saw", "mary"] -> valid!
        # Two templates that BOTH take 1 swap from ["john", "the", "tea", "drinks"]:
        tie_exact = CliffordSentenceReorganizer(
            lexicon={"john": ["Person"], "drinks": ["Verb"], "the": ["Det"], "tea": ["Obj"]},
            templates=[("Person", "Verb", "Det", "Obj"), ("Det", "Obj", "Person", "Verb")],
        )
        # From ["john", "the", "drinks", "tea"]:
        #   ("john","drinks","the","tea") = [0,2,1,3] -> 1 swap
        # From ["the", "john", "tea", "drinks"] ->
        #   ("john","drinks","the","tea") = [1,3,0,2] -> 3 swaps
        #   ("the","tea","john","drinks") = [0,2,1,3] -> 1 swap
        # From ["the", "john", "drinks", "tea"]:
        #   ("john","drinks","the","tea") = [1,2,0,3] -> 2 swaps!
        #   ("the","tea","john","drinks") = [0,3,1,2] -> 2 swaps!  <-- EXACT 2-SWAP TIE!
        r_tie = tie_exact.reorganize(["the", "john", "drinks", "tea"])
        self.assertEqual(r_tie.status, "AMBIGUOUS_CANDIDATES")
        self.assertEqual(r_tie.min_swaps, 2)
        self.assertIsNone(r_tie.canonical_tokens)
        self.assertEqual(len(r_tie.candidates), 2)

        # Agent <-> Patient semantic-role preservation: never silently guess who chased whom!
        r_swap = self.reorg.reorganize("dog cat chased".split())
        self.assertEqual(r_swap.status, "AMBIGUOUS_CANDIDATES")
        self.assertIsNone(r_swap.canonical_tokens)
        self.assertGreaterEqual(len(r_swap.candidates), 2)

    def test_pump_sends_water_to_the_tank_valid_and_recoverable(self) -> None:
        r_ok = self.reorg.reorganize("The pump sends water to the tank.".split())
        self.assertEqual(r_ok.status, "VALID_AS_IS")
        self.assertEqual(r_ok.original_clifford_score, 1.0)

        r_scr = self.reorg.reorganize("The sends pump water tank to the".split())
        self.assertEqual(r_scr.status, "REORGANIZED_UNIQUE")
        self.assertEqual(r_scr.canonical_tokens, ("The", "pump", "sends", "water", "to", "the", "tank"))

    def test_maryam_wakes_up_in_the_morning_proper_noun_and_phrasal_verb(self) -> None:
        r = self.reorg.reorganize("Maryam morning wakes up in the".split())
        self.assertEqual(r.status, "REORGANIZED_UNIQUE")
        self.assertEqual(r.canonical_tokens, ("Maryam", "wakes", "up", "in", "the", "morning"))

    def test_verb_subspace_agreement_rotor_repairs_tense_number_mismatch(self) -> None:
        # "Maryam sleep night the in" -> detects [3sg] vs [base/pl] agreement mismatch inside verb subspace
        # and applies agreement rotor sleep -> sleeps alongside minimal-swap reordering!
        r = self.reorg.reorganize("Maryam sleep night the in".split())
        self.assertEqual(r.status, "REORGANIZED_UNIQUE")
        self.assertEqual(r.canonical_tokens, ("Maryam", "sleeps", "in", "the", "night"))
        self.assertEqual(len(r.agreement_repairs), 1)
        self.assertEqual(r.agreement_repairs[0]["to"], "sleeps")
        # Already-ordered agreement mismatch ("Maryam sleep in the night") is also caught & repaired!
        r2 = self.reorg.reorganize("Maryam sleep in the night".split())
        self.assertEqual(r2.status, "REORGANIZED_UNIQUE")
        self.assertEqual(r2.canonical_tokens, ("Maryam", "sleeps", "in", "the", "night"))
        self.assertEqual(r2.llm_flag, "FLAG_AGREEMENT_ROTOR_REPAIRED")

    def test_unknown_vocab_and_unsupported_structure_never_labeled_garbage(self) -> None:
        r_unk = self.reorg.reorganize("Quantum entanglement defies classical locality".split())
        self.assertEqual(r_unk.status, "UNKNOWN_VOCABULARY")
        self.assertIn("entanglement", r_unk.unknown_tokens)

        r_unsup = self.reorg.reorganize("John drinks the cold fresh old water quickly slowly quietly".split())
        self.assertEqual(r_unsup.status, "UNSUPPORTED_STRUCTURE")

    def test_dynamic_lexicon_and_template_extension(self) -> None:
        custom = CliffordSentenceReorganizer()
        custom.add_words({"turbine": ["Device"], "expands": ["ThermalVerb"]})
        r = custom.reorganize("The turbine expands steam".split())
        self.assertEqual(r.status, "VALID_AS_IS")

    def test_garbage_rejected_cleanly(self) -> None:
        r1 = self.reorg.reorganize(["John", "drinks", "brick", "the"])
        self.assertEqual(r1.status, "GARBAGE_REJECTED")
        self.assertEqual(r1.original_clifford_score, 0.0)
        self.assertIsNone(r1.canonical_tokens)

        r2 = self.reorg.reorganize(["the", "the", "quickly", "cold"])
        self.assertEqual(r2.status, "GARBAGE_REJECTED")

    def test_corpus_curation_summary(self) -> None:
        corpus = [
            ["John", "drinks", "the", "water"],
            ["John", "drinks", "water", "the"],
            ["Mary", "cake", "the", "bakes"],
            ["John", "drinks", "brick", "the"],
            ["the", "the", "cold", "quickly"],
        ]
        summary = self.reorg.curate_training_corpus(corpus)
        self.assertEqual(summary["counts"]["VALID_AS_IS"], 1)
        self.assertEqual(summary["counts"]["REORGANIZED_UNIQUE"], 2)
        self.assertEqual(summary["counts"]["GARBAGE_REJECTED"], 2)
        self.assertEqual(summary["curated_clean_count"], 3)

    def test_negation_valid_recovery_and_agreement_rotor(self) -> None:
        # 1. Valid negation forms preserve exact negation tokens & governed head scope
        r_not = self.reorg.reorganize("John does not drink the water".split())
        self.assertEqual(r_not.status, "VALID_AS_IS")
        self.assertEqual(r_not.negation_tokens, ("not",))
        self.assertEqual(r_not.negation_scope[0]["operator"], "not")
        self.assertEqual(r_not.negation_scope[0]["target_token"], "drink")

        r_never = self.reorg.reorganize("Maryam never sleeps in the night".split())
        self.assertEqual(r_never.status, "VALID_AS_IS")
        self.assertEqual(r_never.negation_tokens, ("never",))
        self.assertEqual(r_never.negation_scope[0]["target_token"], "sleeps")

        r_no = self.reorg.reorganize("The pump sends no water to the tank".split())
        self.assertEqual(r_no.status, "VALID_AS_IS")
        self.assertEqual(r_no.negation_tokens, ("no",))
        self.assertEqual(r_no.negation_scope[0]["target_role"], "Fluid")
        self.assertEqual(r_no.negation_scope[0]["target_token"], "water")

        # 2. Scrambled negation sentences recover uniquely without dropping negation
        r_scr_not = self.reorg.reorganize("John water the not does drink".split())
        self.assertEqual(r_scr_not.status, "REORGANIZED_UNIQUE")
        self.assertEqual(r_scr_not.canonical_tokens, ("John", "does", "not", "drink", "the", "water"))
        self.assertEqual(r_scr_not.negation_tokens, ("not",))

        r_scr_nev = self.reorg.reorganize("John water never the drinks".split())
        self.assertEqual(r_scr_nev.status, "REORGANIZED_UNIQUE")
        self.assertEqual(r_scr_nev.canonical_tokens, ("John", "never", "drinks", "the", "water"))
        self.assertEqual(r_scr_nev.negation_tokens, ("never",))

        r_scr_no = self.reorg.reorganize("John drinks water no".split())
        self.assertEqual(r_scr_no.status, "REORGANIZED_UNIQUE")
        self.assertEqual(r_scr_no.canonical_tokens, ("John", "drinks", "no", "water"))
        self.assertEqual(r_scr_no.negation_tokens, ("no",))

        # 3. Do-support negation agreement rotor: aux inflection + base lexical verb
        r_agr1 = self.reorg.reorganize("John do not drinks the water".split())
        self.assertEqual(r_agr1.status, "REORGANIZED_UNIQUE")
        self.assertEqual(r_agr1.canonical_tokens, ("John", "does", "not", "drink", "the", "water"))
        self.assertEqual(r_agr1.negation_tokens, ("not",))
        self.assertEqual(len(r_agr1.agreement_repairs), 2)

        r_agr2 = self.reorg.reorganize("They does not drinks the water".split())
        self.assertEqual(r_agr2.status, "REORGANIZED_UNIQUE")
        self.assertEqual(r_agr2.canonical_tokens, ("They", "do", "not", "drink", "the", "water"))
        self.assertEqual(r_agr2.negation_tokens, ("not",))

        r_agr3 = self.reorg.reorganize("Maryam never sleep in the night".split())
        self.assertEqual(r_agr3.status, "REORGANIZED_UNIQUE")
        self.assertEqual(r_agr3.canonical_tokens, ("Maryam", "never", "sleeps", "in", "the", "night"))

    def test_negation_scope_ambiguity_blocks_silent_polarity_flip(self) -> None:
        # "no" could negate Subject ("no dog chased cat") OR Object ("dog chased no cat")!
        r_amb_person = self.reorg.reorganize("no dog cat chased".split())
        self.assertEqual(r_amb_person.status, "AMBIGUOUS_CANDIDATES")
        self.assertIsNone(r_amb_person.canonical_tokens)
        self.assertEqual(r_amb_person.llm_flag, "FLAG_NEGATION_SCOPE_AMBIGUOUS_DISAMBIGUATE_WITH_LLM")
        self.assertEqual(r_amb_person.negation_tokens, ("no",))

        # Engineering domain: "no pump sends the water to the tank" vs "the pump sends no water to the tank"
        r_amb_eng = self.reorg.reorganize("pump the water no sends to the tank".split())
        self.assertEqual(r_amb_eng.status, "AMBIGUOUS_CANDIDATES")
        self.assertIsNone(r_amb_eng.canonical_tokens)
        self.assertEqual(r_amb_eng.llm_flag, "FLAG_NEGATION_SCOPE_AMBIGUOUS_DISAMBIGUATE_WITH_LLM")
        self.assertEqual(r_amb_eng.negation_tokens, ("no",))

        # Already-scoped valid sentences MUST preserve which noun `no` governs
        r_subj = self.reorg.reorganize("no dog chased Mary".split())
        self.assertEqual(r_subj.status, "VALID_AS_IS")
        self.assertEqual(r_subj.negation_scope[0]["target_token"], "dog")
        r_obj = self.reorg.reorganize("John chased no Mary".split())
        self.assertEqual(r_obj.status, "VALID_AS_IS")
        self.assertEqual(r_obj.negation_scope[0]["target_token"], "mary")


if __name__ == "__main__":
    unittest.main()
