# Transformer from Scratch

A PyTorch project exploring transformer architectures, sparse Mixture-of-Experts
(MoE) layers, and autoregressive decoding strategies. The base implementations
include multi-head attention, grouped-query attention, rotary positional
embeddings, RMSNorm, and a byte latent transformer.

## Experiments

The implementations were developed for **different tasks**:

| Component | Task | Location |
| --- | --- | --- |
| Base transformers | Ciphertext-to-English plaintext reconstruction | [`src/`](src/) |
| Mixture of Experts | Vietnamese/Japanese-to-English translation using a decoder-only transformer | [`extensions/moe/`](extensions/moe/) |
| Decoding strategies | Story continuation with pretrained Pythia-160M on ROCStories | [`extensions/decoding/`](extensions/decoding/) |

The [MoE and decoding extensions](extensions/README.md) have their own dependency
setup and run instructions. They use different models and datasets, so their
results should be interpreted within each task. The base training and inference
commands are below.

## Train

From this project directory:

```bash
PYTHONPATH=src python src/main.py --all-models --epochs 10 --wandb --push-to-hub
```

- `--force-retrain` to replace existing checkpoints. 
- To train specific model use `--simple`, `--use-gqa`, `--use-rope`, `--use-rmsnorm`, or `--use-blt`.

## Inference

```bash
PYTHONPATH=src python src/models/inference/inference.py --model simple
PYTHONPATH=src python src/models/inference/inference.py --model blt
```

## Results

- [W&B project](https://wandb.ai/walke-iiit-hyderabad/anlp-assignment1)
- [Simple W&B run](https://wandb.ai/walke-iiit-hyderabad/anlp-assignment1/runs/ar5wqrza)
- [GQA W&B run](https://wandb.ai/walke-iiit-hyderabad/anlp-assignment1/runs/8jv3g5i7)
- [RoPE W&B run](https://wandb.ai/walke-iiit-hyderabad/anlp-assignment1/runs/4r7xe4sj)
- [RMSNorm W&B run](https://wandb.ai/walke-iiit-hyderabad/anlp-assignment1/runs/83dqwh58)
- [BLT W&B run](https://wandb.ai/walke-iiit-hyderabad/anlp-assignment1/runs/tzrbijkm)
- [Simple HF model](https://huggingface.co/walke007/anlp-assignment1-simple)
- [GQA HF model](https://huggingface.co/walke007/anlp-assignment1-gqa)
- [RoPE HF model](https://huggingface.co/walke007/anlp-assignment1-rope)
- [RMSNorm HF model](https://huggingface.co/walke007/anlp-assignment1-rmsnorm)
- [BLT HF model](https://huggingface.co/walke007/anlp-assignment1-blt)



