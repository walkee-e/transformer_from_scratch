# Project Report

## 1. Experimental setup



- The training-val-tes split was 80-10-10, do 4,000 training, 500 validation, and 500 test examples.
- Epochs = 10
- Batch Size = 16
- Context Size = 256
- Attention Heads = 8
- Model Dimension = 256
- Learning rate = 3e-4
- C5 vocab size for both input and target = 259 (256 + 3 special tokens)
- C1-4 input vocab size = 200, target vocab_size = 2000

the input is the ciper text, and the target is plaintext.

my project structure is also different from what was asked in the assignment doc, this was done due to ease of testing single modules, and since it was built over a while, it was easier to build it part by part.

- blt/blt.py contains the BLT code architecture + different training loop
- dataset/dataset.py calls the BPE to build the input, target. 
- embedding/embedding.py contains the embedding and unembedding modules
- gqa/gqa.py has the gqa module and a gqa cross attenion
- inference/inference.py it is a utils script to view how model performs in plaintext
- mha/mha.py has the mha module and a mha cross attenion
- layernorm/layernorm.py has the layernorm module
- mlp/mlp.py has the FFN module
- positionalencoding/positionalencodeing.py has the absolute sinosodial postional encoding implementation
- rmsnorm/rmsnorm.py has the rmsnorm module
- rope/rope.py has the rope module
- tokenizer/BPE.py has the tokenize and building vocabulary in it, an implementaion of BPE
- train/train.py has the training loop for C1-4 , BLT has a different dataloader so its called in main.py when running all models in sequence
- transformer/transformer.py has the encode and decoder blocks brings all the previous modules together to replicate the transformer architecture from the paper

## 2. Results


![Test metrics for C1--C5.](outputs/graphs/metrics_table.png)

### Training and validation curves

![Training loss for C1--C5.](outputs/graphs/train_loss.png)

![Validation loss for C1--C5.](outputs/graphs/val_loss.png)


- C5(BLT) has a much lower optimization curve, likely due to a smaller target vocab size
  
- C2(Rope) has the lowest training loss among C1-4, so although it helps the model fit positional relationships better to the data, there isnt improvement in generalization  
  
- C3 have similar C1 in bit accuracy but worsens edit distance and BLEU/ROUGE scores. sharing may reduce the models ability to learn finer and more relationship imformation

- In this implementation, i did post-norm, so the RMSNorm, due to residual additions might get a non zero mean, and might be a reason for worsened bit accuracy, Levenshtein distance, and ROUGE scores.

- BLT trained faster, possibly due to lesser params. BLT has 3.88M parameters, Simple has 4.76M parameters.

- BLT inference was slower because of the byte by byte generation

- BLT has a smaller attention matrix due to there being patching(patch size = 4 attention matrix = 64, 64)

- The GPU usage rate of BLT decreases significantly at around 20 minutes when the testing starts, and since the testing is sequential (byte by byte)it take much less of the GPU, but it also takes a lot longer to get done.

## References and links

- [W&B project](https://wandb.ai/walke-iiit-hyderabad/anlp-assignment1)
- [Base W&B run](https://wandb.ai/walke-iiit-hyderabad/anlp-assignment1/runs/ar5wqrza) and [checkpoint](https://huggingface.co/walke007/anlp-assignment1-simple)
- [RoPE W&B run](https://wandb.ai/walke-iiit-hyderabad/anlp-assignment1/runs/4r7xe4sj) and [checkpoint](https://huggingface.co/walke007/anlp-assignment1-rope)
- [GQA W&B run](https://wandb.ai/walke-iiit-hyderabad/anlp-assignment1/runs/8jv3g5i7) and [checkpoint](https://huggingface.co/walke007/anlp-assignment1-gqa)
- [RMSNorm W&B run](https://wandb.ai/walke-iiit-hyderabad/anlp-assignment1/runs/83dqwh58) and [checkpoint](https://huggingface.co/walke007/anlp-assignment1-rmsnorm)
- [BLT W&B run](https://wandb.ai/walke-iiit-hyderabad/anlp-assignment1/runs/tzrbijkm) and [checkpoint](https://huggingface.co/walke007/anlp-assignment1-blt)
