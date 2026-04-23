import matplotlib.pyplot as plt
import torch


def display_samples(imgs: torch.Tensor) -> None:
    """
    Creates a plot of the given images.

    Args:
        imgs : torch.Tensor
            Has shape [n_samples, Ch, H, W]
    """
    imgs_cpu = imgs.detach().cpu().clip(0, 1)

    # remove batch dim if it is 1
    if len(imgs_cpu.size()) == 4 and imgs_cpu.size(0) == 1:
        imgs_cpu = imgs_cpu.reshape(*imgs_cpu.shape[1:])

    if len(imgs_cpu.shape) == 4:  # is batched
        n_samples = imgs_cpu.shape[0]
        fig, ax = plt.subplots(2, n_samples, figsize=(2.5 * n_samples, 6))
        fig.suptitle("Generated Samples")
        ax[0, 0].set_ylabel("image")
        ax[0, 1].set_ylabel("mask")

        for i, sample in enumerate(imgs_cpu):
            ax[0, i].axis("off")
            ax[1, i].axis("off")
            ax[0, i].imshow(sample[:3].permute(1, 2, 0))
            ax[1, i].imshow(sample[3:].permute(1, 2, 0))
    else:
        fig, ax = plt.subplots(2, 1, figsize=(2.5, 6))
        fig.suptitle("Generated Samples")

        ax[0].set_ylabel("image")
        ax[1].set_ylabel("mask")
        ax[0].axis("off")
        ax[1].axis("off")
        ax[0].imshow(imgs_cpu[:3].permute(1, 2, 0))
        ax[1].imshow(imgs_cpu[3:].permute(1, 2, 0))

    plt.show()
