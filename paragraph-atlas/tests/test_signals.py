"""Cue extraction: matching boundaries and facet labels."""
import unittest

from atlas import signals


def extract(text, book="alice"):
    return signals.extract({"book": book, "text": text})


class CharacterBoundaryTests(unittest.TestCase):
    def test_hyphenated_place_is_not_a_character(self):
        cues = extract("The Rabbit-hole went straight on like a tunnel.")
        self.assertNotIn("characters", cues)

    def test_hyphenated_name_is_not_split(self):
        cues = extract("The White-Rabbit vanished.")
        self.assertNotIn("characters", cues)

    def test_white_rabbit_is_still_matched(self):
        cues = extract("The White Rabbit ran past Alice.")
        self.assertIn("White Rabbit", cues["characters"])

    def test_bare_queen_maps_to_queen_of_hearts(self):
        cues = extract("The Queen turned crimson with fury.")
        self.assertEqual(cues["characters"], ["Queen of Hearts"])


class FacetExtractionTests(unittest.TestCase):
    def test_action_and_emotion_labels(self):
        cues = extract("Alice asked the question, frightened and curious.")
        self.assertIn("Questioning and Arguing", cues["actions"])
        self.assertIn("Fear", cues["emotions"])
        self.assertIn("Curiosity", cues["emotions"])

    def test_motif_labels(self):
        cues = extract("The telescreen showed Big Brother.", book="orwell")
        self.assertIn("Surveillance and Denunciation", cues["motifs"])

    def test_spans_report_every_mention(self):
        spans = signals.extract_spans(
            {"book": "alice", "text": "Alice met Alice again."})
        positions = [pos for pos, label in spans["characters"] if label == "Alice"]
        self.assertEqual(len(positions), 2)

    def test_unknown_book_has_no_character_labels(self):
        cues = extract("Alice hurried away.", book="unknown")
        self.assertNotIn("characters", cues)


class SpecificityTests(unittest.TestCase):
    def test_unqualified_titles_do_not_assign_a_color(self):
        cues = signals.extract({
            "book": "looking-glass",
            "text": "The Queen greeted the King and the White Queen.",
        })
        self.assertEqual(set(cues["characters"]),
                         {"Queen (unspecified)", "King (unspecified)", "White Queen"})

    def test_common_words_do_not_trigger_themes(self):
        cues = signals.extract({"book": "orwell", "text": "Words, work, plans and rules."})
        self.assertFalse(cues.get("motifs"))


if __name__ == "__main__":
    unittest.main()
