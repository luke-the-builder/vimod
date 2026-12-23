import torch
from torch import nn
import torch.nn.functional as F


class ReLU(nn.Module):
    """
    max(0, x)
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(x)


class ReLU6(nn.Module):
    """
    min(max(0, x), 6)
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu6(x)


class SquaredReLU(nn.Module):
    """
    max(0, x)^2
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(x).square()


class LeakyReLU(nn.Module):
    """
    x for x >= 0, negative_slope * x otherwise

    Args:
        negative_slope: Slope of the negative part.
    """

    def __init__(self, negative_slope: float = 0.01) -> None:
        super().__init__()
        assert negative_slope >= 0.0
        self.negative_slope = negative_slope

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.leaky_relu(x, self.negative_slope)


class ELU(nn.Module):
    """
    x for x >= 0, alpha * (exp(x) - 1) otherwise

    Args:
        alpha: Magnitude of the value the negative part saturates to.
    """

    def __init__(self, alpha: float = 1.0) -> None:
        super().__init__()
        assert alpha > 0.0
        self.alpha = alpha

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.elu(x, self.alpha)


class CELU(nn.Module):
    """
    x for x >= 0, alpha * (exp(x / alpha) - 1) otherwise

    Args:
        alpha: Magnitude of the value the negative part saturates to.
    """

    def __init__(self, alpha: float = 1.0) -> None:
        super().__init__()
        assert alpha > 0.0
        self.alpha = alpha

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.celu(x, self.alpha)


class SELU(nn.Module):
    """
    1.0507 * x for x >= 0, 1.0507 * 1.6733 * (exp(x) - 1) otherwise
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.selu(x)


class GELU(nn.Module):
    """
    x * Phi(x), Phi being the standard normal CDF
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(x)


class GELUTanh(nn.Module):
    """
    0.5 * x * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * x^3)))
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(x, approximate="tanh")


class QuickGELU(nn.Module):
    """
    x * sigmoid(1.702 * x)
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(1.702 * x)


class SiLU(nn.Module):
    """
    x * sigmoid(x), also known as Swish
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(x)


class HardSwish(nn.Module):
    """
    x * min(max(0, x + 3), 6) / 6
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.hardswish(x)


class Mish(nn.Module):
    """
    x * tanh(log(1 + exp(x)))
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.mish(x)


class Sigmoid(nn.Module):
    """
    1 / (1 + exp(-x))
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(x)


class HardSigmoid(nn.Module):
    """
    min(max(0, x + 3), 6) / 6
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.hardsigmoid(x)


class LogSigmoid(nn.Module):
    """
    log(1 / (1 + exp(-x)))
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.logsigmoid(x)


class Tanh(nn.Module):
    """
    (exp(x) - exp(-x)) / (exp(x) + exp(-x))
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(x)


class HardTanh(nn.Module):
    """
    min(max(min_val, x), max_val)

    Args:
        min_val: Lower bound of the output.
        max_val: Upper bound of the output.
    """

    def __init__(self, min_val: float = -1.0, max_val: float = 1.0) -> None:
        super().__init__()
        assert min_val < max_val
        self.min_val = min_val
        self.max_val = max_val

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.hardtanh(x, self.min_val, self.max_val)


class Softplus(nn.Module):
    """
    log(1 + exp(beta * x)) / beta

    Args:
        beta: Sharpness of the bend. Larger values approach ReLU.
    """

    def __init__(self, beta: float = 1.0) -> None:
        super().__init__()
        assert beta > 0.0
        self.beta = beta

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.softplus(x, self.beta)


class Softsign(nn.Module):
    """
    x / (1 + |x|)
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.softsign(x)
