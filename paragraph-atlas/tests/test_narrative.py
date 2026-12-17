"""Sentence splitting, negation, and same-sentence cue links."""
import unittest

from atlas import narrative, signals


class SentenceSplitTests(unittest.TestCase):
    def test_abbreviation_does_not_end_a_sentence(self):
        sentences = narrative.split_sentences(
            "Mr. Dodgson said nothing. Alice was happy."
        )
        self.assertEqual(sentences, ["Mr. Dodgson said nothing.", "Alice was happy."])

    def test_initials_do_not_end_a_sentence(self):
        sentences = narrative.split_sentences("J. R. R. Tolkien agreed. He left.")
        self.assertEqual(len(sentences), 2)

    def test_question_and_closing_quote(self):
        sentences = narrative.split_sentences('She asked, "Why?" He shrugged.')
        self.assertEqual(sentences, ['She asked, "Why?"', "He shrugged."])

    def test_single_sentence_keeps_final_stop_in_tail(self):
        self.assertEqual(narrative.split_sentences("A single line."), ["A single line."])


class NegationTests(unittest.TestCase):
    def test_direct_negation_drops_the_emotion(self):
        facets, _ = narrative.contextualize({"book": "alice", "text": "She was not happy."})
        self.assertNotIn("Joy", facets.get("emotions", []))

    def test_negation_with_intervening_adverbs(self):
        facets, _ = narrative.contextualize(
            {"book": "alice", "text": "She was not at all happy."}
        )
        self.assertNotIn("Joy", facets.get("emotions", []))

    def test_reported_cue_errors(self):
        cases = [
            ("looking-glass", "The Queen was not the least bit angry.", "Anger"),
            ("alice", "I wish to see the Mouse.", "Hope"),
        ]
        for book, text, unwanted in cases:
            with self.subTest(text=text):
                facets, _ = narrative.contextualize({"book": book, "text": text})
                self.assertNotIn(unwanted, facets.get("emotions", ()))

    def test_unnegated_mention_keeps_the_emotion(self):
        facets, _ = narrative.contextualize(
            {"book": "alice", "text": "She was not sad. Alice was happy."}
        )
        self.assertIn("Joy", facets["emotions"])


class ContextCueTests(unittest.TestCase):
    def test_time_and_place_shift(self):
        facets, _ = narrative.contextualize(
            {"book": "alice", "text": "The next morning she entered the garden."}
        )
        self.assertIn("Time shift", facets["motifs"])
        self.assertIn("Place change", facets["motifs"])

    def test_cause_cue(self):
        facets, _ = narrative.contextualize(
            {"book": "orwell", "text": "He confessed because of the pain."}
        )
        self.assertIn("Cause or consequence", facets["motifs"])

    def test_links_carry_direction(self):
        _, links = narrative.contextualize(
            {"book": "alice", "text": "Alice ran across the garden."}
        )
        self.assertEqual(links, ["Alice > Running and Chasing"])

    def test_object_is_linked_after_the_action(self):
        _, links = narrative.contextualize(
            {"book": "alice", "text": "The White Rabbit ran after Alice."}
        )
        self.assertEqual(links, ["White Rabbit > Running and Chasing",
                                 "Running and Chasing > Alice"])

    def test_actor_links_stop_at_the_window(self):
        text = "Alice waited, and " + "the wind moved the leaves " * 3 + "and then ran."
        spans = signals.extract_spans({"book": "alice", "text": text})
        self.assertEqual(narrative.actor_links(spans), [])

    def test_no_character_means_no_links(self):
        _, links = narrative.contextualize(
            {"book": "alice", "text": "Someone ran across the garden."}
        )
        self.assertEqual(links, [])


if __name__ == "__main__":
    unittest.main()
