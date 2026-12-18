"""Small CPU checks of TP slicing, LoRA order and token locality, no checkpoint."""
from importlib.util import find_spec
import unittest

import tp_layer as layer


class LayerTest(unittest.TestCase):
    def test_reject_invalid_block_and_rank_before_reading_weights(self):
        for tp, sp, block in [(2, 0, 0), (0, -1, 0), (0, 0, -1), (1, 1, 50)]:
            with self.assertRaisesRegex(ValueError, 'TP2'):
                layer.build('cpu', tp, sp, layer=block)


@unittest.skipUnless(find_spec('torch'), 'requires CPU tensors')
class ProjectionTest(unittest.TestCase):
    def setUp(self):
        import torch
        self.torch = torch
        gen = torch.Generator(device='cpu').manual_seed(1209)
        def matrix(*shape):
            return torch.randint(-4, 5, shape, generator=gen, device='cpu').double()
        self.x = matrix(5, 12)
        self.w, self.a, self.b = matrix(16, 12), matrix(2, 12), matrix(16, 2)
        self.reference = self.x @ self.w.T + (self.x @ self.a.T) @ self.b.T

    def projection(self, tp, packed):
        return layer.Projection(*layer.partition(self.w, self.a, self.b, tp, packed))

    def test_row_parallel_local_lora_then_reduce(self):
        torch = self.torch
        local = [self.projection(i, False)(part) for i, part in enumerate(self.x.chunk(2, 1))]
        self.assertTrue(torch.equal(sum(local), self.reference))

    def test_packed_gate_up_and_token_slicing(self):
        torch = self.torch
        gate, up = self.reference.chunk(2, 1)
        for i in (0, 1):
            proj = self.projection(i, True)
            expected = torch.cat([t.chunk(2, 1)[i] for t in (gate, up)], 1)
            self.assertEqual(len(proj.bs), 2)
            self.assertTrue(torch.equal(proj(self.x), expected))
            self.assertTrue(torch.equal(torch.cat([proj(x) for x in self.x.split([2, 3])]), expected))

    def test_reject_incompatible_factors_and_splits(self):
        for w, a, b, packed in [(self.w, self.a, self.b[:, :1], True),
                                 (self.w[:14], self.a, self.b[:14], True),
                                 (self.w[:, :7], self.a[:, :7], self.b, False)]:
            with self.assertRaisesRegex(ValueError, 'TP2'):
                layer.partition(w, a, b, 1, packed)


if __name__ == '__main__':
    unittest.main()
