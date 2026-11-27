# Mixture of Experts and decoding strategies

This project explores sparse expert routing for translation and decoding
strategies for text generation. The extensions have their own setup and
entry points alongside the base transformer implementations.

## Separate tasks

The base transformer models reconstruct English plaintext from ciphertext.
The MoE and decoding implementations below were developed for different tasks,
with different models and datasets:

| Addition | Task | Model and data |
| --- | --- | --- |
| Mixture of Experts | Translate Vietnamese and Japanese into English | Custom decoder-only transformer; `belumind/en-vi-ja-curated-500k-triplets`; `google/byt5-small` tokenizer |
| Decoding strategies | Generate story continuations | Pretrained `EleutherAI/pythia-160m`; `hamishivi/ROCStories` test split |

The decoding experiment uses the pretrained Pythia model, independently of the
MoE translation model. Results across these tasks should not be treated as
direct architecture or decoding comparisons. Checkpoints, caches, and generated
experiment outputs are created when the experiments run.

## Setup

Use Python 3.11 or newer. From the repository root, create a separate environment:

```bash
python3 -m venv extensions/.venv
source extensions/.venv/bin/activate
python -m pip install -r extensions/requirements.txt
```

This installs the extensions' dependencies independently of the root
`requirements.txt`. Running the experiments downloads their models, tokenizers,
and datasets from Hugging Face.

## Mixture of Experts

- [`moe/utils/moe.py`](moe/utils/moe.py): learned routing, top-k expert
  selection, sparse token dispatch, and optional always-active shared experts.
- [`moe/model.py`](moe/model.py): decoder-only transformer with dense or MoE
  feed-forward blocks.
- [`moe/train.py`](moe/train.py): training and evaluation of five variants.
- [`moe/evaluate.py`](moe/evaluate.py): English perplexity, translation BLEU,
  and source-language expert usage.

| Variant | Experts | Active routed experts per token | Shared experts | Expert hidden width |
| --- | --- | --- | --- | --- |
| Dense | Dense FFN | N/A | N/A | `4d` |
| MoE top-1 | 4 routed | 1 | 0 | `d` |
| MoE top-2 | 4 routed | 2 | 0 | `d` |
| MoE with shared expert | 3 routed + 1 shared | 1 | 1 | `d` |
| MoE active-parameter matched | 4 routed | 2 | 0 | `2d` |

Here `d` is the model dimension. The first four variants have equal total
parameter counts; the fifth matches the dense model's active parameter count.
Routed outputs are weighted by their original router softmax probabilities.

Train all five variants locally, with Hub publishing and W&B logging disabled:

```bash
python extensions/moe/train.py --no-hub --wandb-mode disabled
```

The default training budget is 20 million non-padding input tokens per variant.
For a smaller run, the CLI accepts dataset limits and model settings:

```bash
python extensions/moe/train.py \
  --no-hub --wandb-mode disabled --device cpu \
  --train-tokens 0 --epochs 1 --batch-size 2 \
  --context-size 32 --dimension-model 32 --attention-heads 4 --decoder-blocks 1 \
  --max-train-triplets 8 --max-validation-triplets 4 --max-test-triplets 4
```

Evaluate saved checkpoints:

```bash
python extensions/moe/evaluate.py
```

Checkpoints, downloaded data, and evaluation outputs are written under
`moe/checkpoints/`, `moe/cache/`, and `moe/output/`. Run either script with
`--help` for its options. The trainer defaults to online W&B
logging and Hub publishing when the local-run flags above are omitted.

## Decoding strategies

[`decoding/decoding_strategies.py`](decoding/decoding_strategies.py) implements greedy
decoding, top-k sampling, nucleus (top-p) sampling, and beam search. Beam search
uses a KV cache and reorders it to follow selected parent beams.

Run the decoding comparison:

```bash
python extensions/decoding/main.py
```

The script compares greedy decoding, beam widths 1/2/4, top-k with `k=20`, and
top-p with `p=0.9` on 1,000 test examples, with up to 50 generated tokens each.
It selects MPS when available and otherwise CPU. Experiment settings are the
constants at the top of [`decoding/main.py`](decoding/main.py).

Metrics include token accuracy, overlap precision/recall/F1, exact match,
generated-token perplexity, reference perplexity, and generation timing.
Outputs are written to `decoding/results/`, including metrics, generated stories,
matched examples, settings, and a beam-width timing plot.

Generated artifacts and the separate virtual environment are ignored by the
extensions' local `.gitignore`.
