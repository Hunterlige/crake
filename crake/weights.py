"""How models' weights lie in memory."""

import torch


def store_by_column(model: torch.nn.Module) -> None:
    """Store the weight of every linear layer column by column, with its shape and values.

    PyTorch stores weights by row, and hands BLAS a product with their transpose, which
    Apple's then repacks on every call. For few rows that takes longer than the product.
    """
    for module in model.modules():
        if isinstance(module, torch.nn.Linear):
            weight = module.weight.detach().mT.contiguous().mT
            module.weight = torch.nn.Parameter(weight, requires_grad=False)
