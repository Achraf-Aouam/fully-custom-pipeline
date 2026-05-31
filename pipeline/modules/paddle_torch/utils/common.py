"""Common utility classes and functions for OCR models."""

import torch
import torch.nn.functional as F
from torch import nn


class Hswish(nn.Module):
    """Hard Swish activation function."""

    def __init__(self, inplace=True):
        super(Hswish, self).__init__()
        self.inplace = inplace

    def forward(self, x):
        return x * F.relu6(x + 3.0, inplace=self.inplace) / 6.0


class Hsigmoid(nn.Module):
    """Hard Sigmoid activation function."""

    def __init__(self, inplace=True):
        super(Hsigmoid, self).__init__()
        self.inplace = inplace

    def forward(self, x):
        return F.relu6(1.2 * x + 3.0, inplace=self.inplace) / 6.0


class GELU(nn.Module):
    """Gaussian Error Linear Unit activation."""

    def __init__(self, inplace=True):
        super(GELU, self).__init__()
        self.inplace = inplace

    def forward(self, x):
        return F.gelu(x)


class Swish(nn.Module):
    """Swish activation function."""

    def __init__(self, inplace=True):
        super(Swish, self).__init__()
        self.inplace = inplace

    def forward(self, x):
        if self.inplace:
            x.mul_(torch.sigmoid(x))
            return x
        else:
            return x * torch.sigmoid(x)


class Activation(nn.Module):
    """Generic activation function wrapper."""

    def __init__(self, act_type, inplace=True):
        super(Activation, self).__init__()
        act_type = act_type.lower()
        if act_type == "relu":
            self.act = nn.ReLU(inplace=inplace)
        elif act_type == "relu6":
            self.act = nn.ReLU6(inplace=inplace)
        elif act_type == "hard_sigmoid":
            self.act = Hsigmoid(inplace)
        elif act_type in ["hard_swish", "hswish"]:
            self.act = Hswish(inplace=inplace)
        elif act_type == "leakyrelu":
            self.act = nn.LeakyReLU(inplace=inplace)
        elif act_type == "gelu":
            self.act = GELU(inplace=inplace)
        elif act_type == "swish":
            self.act = Swish(inplace=inplace)
        else:
            raise NotImplementedError(f"Activation '{act_type}' not implemented")

    def forward(self, inputs):
        return self.act(inputs)


def get_act_fn(act_name, inplace=True):
    """Helper function to get activation function."""
    if act_name is None:
        return None
    return Activation(act_name, inplace=inplace)
