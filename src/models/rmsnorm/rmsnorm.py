import torch
from torch import nn

EPSILON = 1e-5

# input dim = b, c, d
class RMSNorm(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(d))

    def forward(self, input):
        rms = torch.sqrt(torch.mean(input ** 2, dim=-1, keepdim=True) + EPSILON)
        x = (input) / rms

        logits = (x * self.gamma) 

        return logits

# input = torch.randn(2,3,4)
# print(input)
# RN = RMSNorm(input.shape[2])
# output = RN.forward(input)
# print(output)