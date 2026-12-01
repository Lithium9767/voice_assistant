import unittest
import torch
from .compact_seq2seq import share_equal_embedding


class EmbeddingStorageTests(unittest.TestCase):
    def test_preserves_independent_matching_values(self):
        weight = torch.tensor([[1., 2.], [3., 4.]])
        cp = {"en": {"embedding.weight": weight}, "de": {"embedding.weight": weight.clone()}}
        share_equal_embedding(cp)
        self.assertIs(cp["en"]["embedding.weight"], cp["de"]["embedding.weight"])

    def test_never_merge_separately_trained_embeddings(self):
        cp = {"en": {"embedding.weight": torch.tensor([1.])}, "de": {"embedding.weight": torch.tensor([2.])}}
        with self.assertRaises(ValueError):
            share_equal_embedding(cp)
        self.assertEqual(cp["de"]["embedding.weight"].tolist(), [2.])


if __name__ == "__main__":
    unittest.main()
