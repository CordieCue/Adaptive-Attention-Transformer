import unittest

import torch
from torch import nn

from attention import Attention
from lr_scheduler import NoamScheduler
from positional_encoding import SinEncoding
from train import train_copy_task
from transformer import Transformer
from utils import construct_future_mask
from vocabulary import Vocabulary


class AttentionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)

    def test_causal_and_padding_masks(self):
        layer = Attention(16, 4, dropout_p=0.0)
        x = torch.randn(2, 4, 16)
        allowed = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]], dtype=torch.bool)
        output, weights = layer(x, mask=allowed, causal=True, return_attention=True)
        self.assertEqual(tuple(output.shape), (2, 4, 16))
        self.assertEqual(tuple(weights.shape), (2, 4, 4, 4))
        self.assertTrue(torch.isfinite(output).all())
        self.assertEqual(weights[0, :, 0, 1:].count_nonzero().item(), 0)
        self.assertEqual(weights[0, :, :, 3].count_nonzero().item(), 0)
        self.assertEqual(weights[1, :, :, 2:].count_nonzero().item(), 0)

    def test_adaptive_scale_starts_as_standard_attention_then_changes_it(self):
        layer = Attention(16, 4, dropout_p=0.0, adaptive=True)
        x = torch.randn(2, 3, 16)
        baseline, plain_weights = layer(x, adaptive=False, return_attention=True)
        initial, initial_weights = layer(x, return_attention=True)
        torch.testing.assert_close(initial, baseline)
        torch.testing.assert_close(initial_weights, plain_weights)
        with torch.no_grad():
            layer.scale_weight.fill_(0.4)
        changed, adaptive_weights = layer(x, return_attention=True)
        self.assertGreater((adaptive_weights - plain_weights).abs().max().item(), 1e-4)
        self.assertGreater((changed - baseline).abs().max().item(), 1e-4)

    def test_cross_attention_and_gradients(self):
        layer = Attention(16, 4)
        query = torch.randn(2, 3, 16, requires_grad=True)
        memory = torch.randn(2, 5, 16, requires_grad=True)
        output, weights = layer(query, context=memory, mask=torch.ones(2, 5, dtype=torch.bool),
                                return_attention=True)
        self.assertEqual(tuple(weights.shape), (2, 4, 3, 5))
        output.square().mean().backward()
        self.assertIsNotNone(query.grad)
        self.assertIsNotNone(memory.grad)
        self.assertIsNotNone(layer.scale_weight.grad)

    def test_all_masked_keys_have_finite_zero_output_and_gradients(self):
        layer = Attention(8, 2)
        x = torch.randn(1, 2, 8, requires_grad=True)
        output, weights = layer(x, mask=torch.zeros(1, 2, dtype=torch.bool),
                                return_attention=True)
        self.assertEqual(weights.count_nonzero().item(), 0)
        self.assertEqual(output.count_nonzero().item(), 0)
        output.sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())


class TransformerTests(unittest.TestCase):
    def test_future_mask_and_positions(self):
        self.assertEqual(construct_future_mask(3).tolist(),
                         [[True, False, False], [True, True, False], [True, True, True]])
        positions = SinEncoding(5, max_len=4)
        x = torch.zeros(2, 4, 5)
        self.assertEqual(tuple(positions(x).shape), (2, 4, 5))
        self.assertFalse(torch.equal(positions(x)[:, 0], positions(x)[:, 1]))

    def test_vocabulary_round_trip_and_padding(self):
        vocab = Vocabulary(["hello world", "hello attention"])
        ids = vocab.encode("hello world")
        self.assertEqual(vocab.decode(ids), "hello world")
        batch = vocab.encode_batch(["hello", "hello world"])
        self.assertEqual(len(batch[0]), len(batch[1]))
        self.assertEqual(batch[0][-1], vocab.token2index[vocab.PAD])

    def test_full_forward_backward_and_generation(self):
        model = Transformer(hidden_dim=16, ff_dim=32, num_heads=4, num_layers=1,
                            max_decoding_len=8, vocab_size=12, padding_idx=2, bos_idx=0,
                            dropout_p=0.0)
        src = torch.tensor([[0, 4, 5, 1, 2], [0, 6, 1, 2, 2]])
        tgt_in = torch.tensor([[0, 4, 5], [0, 6, 2]])
        logits = model(src, tgt_in)
        self.assertEqual(tuple(logits.shape), (2, 3, 12))
        nn.functional.cross_entropy(logits.reshape(-1, 12),
                                    torch.tensor([[4, 5, 1], [6, 1, 2]]).reshape(-1),
                                    ignore_index=2).backward()
        self.assertIsNotNone(model.encoder.encoder_blocks[0].attention.scale_weight.grad)
        generated = model.greedy_decode(src, max_len=5)
        self.assertEqual(tuple(generated[:, 0].tolist()), (0, 0))
        self.assertLessEqual(generated.shape[1], 5)

    def test_copy_task_reduces_loss(self):
        result = train_copy_task(steps=25, device="cpu", verbose=False)
        self.assertLess(result["final_loss"], result["initial_loss"])
        self.assertEqual(len(result["examples"]), 3)
        for example in result["examples"]:
            self.assertEqual(example["source"][0], 0)
            self.assertEqual(example["prediction"][0], 0)

    def test_transformer_starts_at_standard_attention(self):
        torch.manual_seed(10)
        model = Transformer(hidden_dim=16, ff_dim=32, num_heads=4, num_layers=1,
                            max_decoding_len=6, vocab_size=12, padding_idx=2, bos_idx=0,
                            dropout_p=0.0, adaptive=True)
        model.eval()
        src = torch.tensor([[0, 4, 5, 1]])
        tgt = torch.tensor([[0, 4, 5]])
        adaptive_logits = model(src, tgt)
        for layer in model.modules():
            if isinstance(layer, Attention):
                layer.adaptive = False
        torch.testing.assert_close(adaptive_logits, model(src, tgt))

    def test_noam_schedule_warms_up_then_decays(self):
        parameter = nn.Parameter(torch.zeros(1))
        optimizer = torch.optim.Adam([parameter], lr=0.0)
        schedule = NoamScheduler(optimizer, hidden_dim=16, warmup_steps=4)
        rates = [schedule.rate(i) for i in range(1, 9)]
        self.assertGreater(rates[3], rates[0])
        self.assertLess(rates[-1], rates[3])


if __name__ == "__main__":
    unittest.main()
