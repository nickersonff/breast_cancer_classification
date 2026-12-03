import torch
import torch.nn as nn
from torch.autograd import Function

class GradientReversalFunction(Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        # Inverte o gradiente multiplicando por -alpha
        output = grad_output.neg() * ctx.alpha
        return output, None

def reverse_gradient(x, alpha=1.0):
    return GradientReversalFunction.apply(x, alpha)