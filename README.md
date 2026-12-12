# Adaptive Attention Transformer

A compact encoder-decoder Transformer built from PyTorch layers. It implements the usual masked self-attention and encoder-decoder cross-attention, then adds one controlled change: **each attention head learns how sharply each query should attend to its keys**. The same code can run with that adaptive scale enabled or with ordinary scaled dot-product attention.

This is an educational implementation. It trains on a synthetic copy task and includes tests for masking, gradients, generation, and the adaptive/standard comparison. It is not a pretrained language model or a claim that adaptive attention outperforms standard attention on real datasets.

## How it works

```text
source tokens -> shared embedding + sinusoidal positions
              -> encoder blocks: self-attention + feed-forward
              -> encoder memory

target tokens -> shared embedding + sinusoidal positions
              -> decoder blocks: causal self-attention
                                 + cross-attention over encoder memory
                                 + feed-forward
              -> vocabulary logits -> greedy decoding
```

The decoder receives a shifted target during training. Its causal mask prevents a position from reading future target tokens. Padding masks hide padded keys in both self-attention and cross-attention. The source and target embeddings are shared, and the output projection can be tied to that embedding.

## Standard attention vs. adaptive attention

For one head, ordinary attention uses the same fixed scale for every query:

```text
standard(q, K, V) = softmax((q Kᵀ) / √d + mask) V
```

This implementation learns an extra **query-dependent scale for each head**:

```text
s(q, h) = 1 + tanh(wₕ · q + bₕ)             # 0 < s < 2
adaptive(q, K, V) = softmax(s(q, h) × (q Kᵀ / √d) + mask) V
```

A scale above `1` makes a head's distribution more concentrated; a scale below `1` makes it flatter. `wₕ` and `bₕ` are learned independently for each head, so two tokens can use different scales in the same layer. They start at zero, making `s = 1` and the initial adaptive model **exactly equivalent** to standard attention. Masks are applied after scaling, so future and padded tokens remain invisible. The change adds a small per-query computation but leaves the quadratic attention matrix and its asymptotic cost intact.

```mermaid
flowchart LR
    Q["Query token q"] --> DOT["Dot products with keys<br/>qKᵀ / √d"]
    K["Key tokens K"] --> DOT
    DOT --> FIXED["Standard: use scores as-is"]
    FIXED --> P1["Softmax → attention weights"]
    Q --> GATE["Adaptive gate<br/>1 + tanh(wₕ · q + bₕ)"]
    DOT --> SCALE["Multiply scores by query scale"]
    GATE --> SCALE
    SCALE --> P2["Softmax → attention weights"]
    P1 --> V["Weighted sum of values V"]
    P2 --> V
```

### Illustrative example (hand-calculated, not a trained result)

Suppose a query has attention scores `[2, 1, 0]` for three visible keys. The same score ranking produces different distributions when the query scale changes:

| Example query | Scale | Attention to keys 1, 2, 3 | Intuition |
| --- | ---: | --- | --- |
| Standard attention | `1.0` | `[0.665, 0.245, 0.090]` | Fixed sharpness for every query |
| A query that needs broader context | `0.5` | `[0.506, 0.307, 0.186]` | More weight reaches the other keys |
| A query with one strong match | `1.5` | `[0.786, 0.175, 0.039]` | More weight goes to the top key |

For intuition, a model might spread attention when a word such as “bank” needs several context words, and concentrate it when one token is especially informative. **These sentences are hypothetical:** this repo has not been trained on them. A positive scale changes sharpness, not which key has the highest raw score.

The difference lives in [attention.py](attention.py): `query_scale()` produces `s(q, h)`, and `forward(..., adaptive=False)` runs the fixed-scale baseline with the same projection weights. Encoder self-attention, decoder self-attention, and cross-attention all use this module. [The comparison example](examples/compare_attention.py) sets nonzero scale weights by hand to make the effect visible without training:

```bash
python examples/compare_attention.py
```

For one seeded run, head 1's first-query scale is about `1.89`, changing its key weights from `[0.293, 0.299, 0.409]` to `[0.255, 0.265, 0.480]`. Head 2's scale is about `0.08`, making its distribution nearly uniform. These are illustrative hand-set values; normal training learns the scales from the task loss.

| Property | Standard | Adaptive here |
| --- | --- | --- |
| Logit multiplier | Fixed `1/√d` | `s(q,h)/√d`, learned from each query/head |
| Initial behavior | Standard | Identical to standard (`s = 1`) |
| Padding/causal masks | Supported | Same masks |
| Attention memory | Quadratic in sequence length | Quadratic in sequence length |
| Demonstrated performance | Toy copy-task sanity check | Toy copy-task sanity check; no superiority claim |

## Install

Use Python 3.11 or newer and install a PyTorch build appropriate for your CPU or GPU. The project was checked with PyTorch 2.13. See the [PyTorch installation selector](https://pytorch.org/get-started/locally/) for platform-specific wheels.

```bash
git clone https://github.com/CordieCue/Adaptive-Attention-Transformer.git
cd Adaptive-Attention-Transformer
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
```

## Train the copy-task example

```bash
python train.py --steps 100                 # adaptive attention
python train.py --steps 100 --standard      # fixed-scale baseline
python train.py --steps 100 --device cuda   # optional CUDA run
```

The script overfits one fixed batch of short token sequences and prints loss plus three greedy predictions. This is the output of a seeded 100-step CPU run:

```text
attention: adaptive
loss: 3.788 -> 0.007
example 1: [0, 12, 7, 9, 4, 1] -> [0, 12, 7, 9, 4, 1]
example 2: [0, 11, 7, 11, 11, 1] -> [0, 11, 7, 11, 11, 1]
example 3: [0, 5, 7, 9, 6, 1] -> [0, 5, 7, 9, 6, 1]
```

Here `0` is `BOS` and `1` is `EOS`. Exact losses can vary by PyTorch version or device. Success on this batch verifies that forward, backward, and decoding connect; it does not measure generalization.

## Use the model in Python

```python
import torch
from transformer import Transformer
from vocabulary import Vocabulary

vocab = Vocabulary(["attention learns from context", "context guides output"])
source = torch.tensor(vocab.encode_batch(["attention learns from context"]))

model = Transformer(
    hidden_dim=32, ff_dim=64, num_heads=4, num_layers=2,
    max_decoding_len=20, vocab_size=len(vocab),
    padding_idx=vocab.token2index[vocab.PAD],
    bos_idx=vocab.token2index[vocab.BOS],
    eos_idx=vocab.token2index[vocab.EOS],
    dropout_p=0.1, adaptive=True,
)

# Training: target input is shifted right; compare logits with target[:, 1:].
target = source[:, :-1]
logits = model(source, target)              # [batch, target_length, vocabulary]

# Inference: this untrained model produces random tokens until trained.
generated = model.greedy_decode(source, max_len=12)
```

Set `adaptive=False` in the constructor for standard attention. `Attention.forward(..., return_attention=True)` returns both output and attention probabilities for inspection. Boolean masks use `True` for visible keys. [utils.py](utils.py) has padding and future-mask helpers.

## Files and checks

| File | Purpose |
| --- | --- |
| [attention.py](attention.py) | Multi-head self/cross-attention and adaptive query scale |
| [encoder.py](encoder.py), [decoder.py](decoder.py) | Transformer blocks and stacks |
| [positional_encoding.py](positional_encoding.py) | Batch-first sinusoidal positions |
| [transformer.py](transformer.py) | Model wiring, teacher-forced forward, greedy decoding |
| [vocabulary.py](vocabulary.py) | Small tokenizer/vocabulary for experiments |
| [train.py](train.py) | Synthetic copy task, adaptive or standard |
| [lr_scheduler.py](lr_scheduler.py) | Optional Noam warmup and inverse-square-root schedule |
| [tests/test_transformer.py](tests/test_transformer.py) | Mask, gradient, baseline equivalence, decoding, and training checks |

```bash
python -m unittest discover -s tests -v
python examples/compare_attention.py
python train.py --steps 100
```

CI runs the unit tests on the CPU. The training example uses a constant Adam learning rate for a short sanity check; `NoamScheduler` is available for longer experiments. For a real comparison, train both variants on the same task, data splits, compute budget, and seeds, then report task metrics and uncertainty.

## Inspiration and scope

The module-by-module learning approach was inspired by [jsbaan/transformer-from-scratch](https://github.com/jsbaan/transformer-from-scratch). This repository implements its own code and a specific query-scaled adaptive mechanism. It does not copy that project's implementation or provide pretrained weights. The base encoder-decoder design follows [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762).

No license file is included in this repository. Add one if you intend to grant reuse rights.
