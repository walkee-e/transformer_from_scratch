# Assignment 1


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



