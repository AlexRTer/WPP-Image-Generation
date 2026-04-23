from collections.abc import Callable
from typing import Sequence

import torch
import torch.nn as nn
from torchvision.transforms import v2


class PDD(nn.Module):
    def __init__(
        self,
        img_reference: torch.Tensor,
        dist_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        patch_extractor: Callable[[torch.Tensor], torch.Tensor],
        scale_ls: Sequence[int | float] = [1, 2, 4],
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
    ) -> None:
        super().__init__()

        self.img_reference = img_reference.to(device)
        self.dist_fn = dist_fn
        self.patch_extractor = patch_extractor
        self.scale_ls = scale_ls
        self.device = device

        self.halfsizers_fn = [
            v2.Resize(
                (
                    int(self.img_reference.size(-2) / scale),
                    int(self.img_reference.size(-1) / scale),
                )
            )
            for scale in self.scale_ls
        ]
        self.resized_img_reference_patches = [
            self.patch_extractor(halfsizer(self.img_reference))
            for halfsizer in self.halfsizers_fn
        ]

    def forward(self, img_synthetic: torch.Tensor) -> torch.Tensor:
        reg = torch.zeros(1, device=self.device)

        for halfsizer_fn, resized_reference_patches in zip(
            self.halfsizers_fn, self.resized_img_reference_patches
        ):
            resized_synthetic_patches = self.patch_extractor(
                halfsizer_fn(img_synthetic)
            )

            batched_reference_patches = resized_reference_patches.unsqueeze(0).expand(
                resized_synthetic_patches.size(0), -1, -1
            )

            reg += torch.mean(
                self.dist_fn(
                    resized_synthetic_patches.permute(0, 2, 1),
                    batched_reference_patches.permute(0, 2, 1),
                )
            )

        return reg

    def log_prob(self, img_synthetic: torch.Tensor) -> torch.Tensor:
        return self.forward(img_synthetic)
