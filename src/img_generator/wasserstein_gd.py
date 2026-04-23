from typing import Optional

import torch
import torch.autograd as autograd


class WassersteinGD:
    def __init__(self, P, optimizer, scaling: float = 1.0) -> None:
        self.P = P
        self.optim = optimizer
        self.scaling = scaling

    @torch.compile(dynamic=True)
    def log_grad(self, X: torch.Tensor) -> torch.Tensor:
        r"""
        Args:
            X : torch.Tensor
                Has shape [B, Ch, H, W] where the batch dimension contains the samples, each consisting of 6 channels (3 for the original, 3 for the corresponding mask)

        Returns:
            Todo: check for correctness
            Log (Wasserstein?) Loss
            .. math:: \Phi(x) = \log p(x)
        """
        X = X.detach().requires_grad_(True)

        log_prob = self.scaling * self.P.log_prob(X)  # singleton float Tensor
        X_grad_log_prob = autograd.grad(log_prob.sum(), X)[0]  # [B, Ch, H, W]

        return X_grad_log_prob

    def step(
        self, X: torch.Tensor, ret_max_grad_val: bool = False
    ) -> Optional[torch.Tensor]:
        """
        Performs a gradient step of the given optimizer using the Wasserstein loss (?).

        Args:
            X : torch.Tensor
                Has shape [B, Ch, H, W] where the batch dimension contains the samples, each consisting of 6 channels (3 for the original, 3 for the corresponding mask)
        """
        self.optim.zero_grad()
        X.grad = -self.log_grad(X)
        # max_grad_val = torch.max(torch.abs(X.grad)) if ret_max_grad_val else None
        self.optim.step()

        # return max_grad_val

    # cleaner but not working yet
    # def step2(self, X: torch.Tensor) -> None:
    #     X = X.detach().requires_grad_(True)

    #     self.optim.zero_grad()

    #     log_prob = self.scaling * self.P.log_prob(X)
    #     loss = log_prob.sum()
    #     # loss = -log_prob.sum()

    #     loss.backward()
    #     self.optim.step()
