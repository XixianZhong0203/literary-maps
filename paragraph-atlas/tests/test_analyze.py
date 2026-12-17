"""Layout projection and cross-book neighbours."""
import sys
import unittest
import unittest.mock

import numpy as np

from atlas import analyze


class ProjectionTests(unittest.TestCase):
    def test_pca_returns_three_dimensions_and_is_deterministic(self):
        rng = np.random.default_rng(0)
        matrix = rng.normal(size=(40, 8))
        first, reducer = analyze.project_3d(matrix, reducer="pca")
        second, _ = analyze.project_3d(matrix, reducer="pca")
        self.assertEqual(reducer, "pca")
        self.assertEqual(first.shape, (40, 3))
        np.testing.assert_allclose(first, second)

    def test_unknown_reducer_is_rejected(self):
        with self.assertRaises(ValueError):
            analyze.project_3d(np.zeros((5, 4)), reducer="isomap")

    def test_single_row_returns_origin(self):
        coordinates, reducer = analyze.project_3d(np.zeros((1, 4)), reducer="pca")
        self.assertEqual(coordinates.shape, (1, 3))
        self.assertEqual(reducer, "none")

    def test_auto_reports_a_missing_optional_dependency(self):
        matrix = np.random.default_rng(2).normal(size=(20, 6))
        with unittest.mock.patch.dict(sys.modules, {"umap": None}):
            with self.assertWarns(RuntimeWarning):
                coordinates, reducer = analyze.project_3d(matrix, reducer="auto")
        self.assertIn(reducer, ("tsne", "pca"))
        self.assertEqual(coordinates.shape, (20, 3))

    def test_quality_is_none_for_tiny_inputs(self):
        matrix = np.random.default_rng(1).normal(size=(3, 4))
        self.assertIsNone(analyze.projection_quality(matrix, matrix[:, :3]))


class NeighbourTests(unittest.TestCase):
    def test_neighbours_come_from_other_books_only(self):
        matrix = np.array([
            [1.0, 0.0],
            [0.9, 0.1],
            [0.0, 1.0],
            [0.1, 0.9],
        ])
        paragraphs = [
            {"id": "a1", "book": "alice"},
            {"id": "a2", "book": "alice"},
            {"id": "o1", "book": "orwell"},
            {"id": "o2", "book": "orwell"},
        ]
        neighbours = analyze.cross_book_neighbors(matrix, paragraphs, per_book_k=1)
        self.assertEqual(neighbours["a1"][0]["id"], "o2")
        self.assertEqual(neighbours["o1"][0]["id"], "a2")

    def test_single_book_has_no_neighbours(self):
        matrix = np.eye(3)
        paragraphs = [{"id": f"a{i}", "book": "alice"} for i in range(3)]
        neighbours = analyze.cross_book_neighbors(matrix, paragraphs)
        self.assertTrue(all(not matches for matches in neighbours.values()))


if __name__ == "__main__":
    unittest.main()
