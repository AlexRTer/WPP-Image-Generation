import torch
import torch.nn as nn
import torch.nn.functional as F


def batched_swd_2d_mc_p2(
    x: torch.Tensor, y: torch.Tensor, n_projections: int = 100
) -> torch.Tensor:
    """
    Specialization of `sliced_wasserstein_2d_monte_carlo` for p = 2.

    Args:
        x : torch.Tensor
            [B, N, D]
        y : torch.Tensor
            [B, N, D]
        n_projections : int
            the number of uniformly sampled directions to use for approximation (higher = more accurate)

    Returns:
        torch.Tensor
    """
    # sample 2d unit sphere for directions
    # reusing the same directions across the entire batch
    directions = torch.randn((n_projections, x.size(2)), device=x.device)
    directions = F.normalize(directions, p=2, dim=1)
    directions = directions.unsqueeze(0).expand(x.size(0), -1, -1)

    # alternative: sample directions for each pair in the batch
    # directions = torch.randn((x.size(0), n_projections, x.size(2)), device=x.device)
    # directions = F.normalize(directions, p=2, dim=2)

    # each column is one projection
    x_projected = torch.bmm(x, directions.permute(0, 2, 1))
    y_projected = torch.bmm(y, directions.permute(0, 2, 1))

    # sort each projection (i.e. sort each column)
    x_projected, _ = torch.sort(x_projected, dim=1)
    y_projected, _ = torch.sort(y_projected, dim=1)

    diff = torch.abs(x_projected - y_projected)
    SW_pow = torch.mean(torch.square(diff), dim=(1, 2))

    return torch.sqrt(SW_pow)


class SlicedWassersteinDistance(nn.Module):
    def __init__(
        self, p: int = 2, n_projections: int = 100, max_sliced: bool = False
    ) -> None:
        """
        Computes the Sliced Wasserstein or Max-Sliced Wasserstein distance between two point clouds.

        Args:
            p : int
                Order of the Wasserstein distance (default: 2).
            n_projections : int
                Number of random projections (default: 100).
            max_sliced : bool
                Computes the max-sliced Wasserstein distance if set to True (default: False).
        """
        super().__init__()

        self.p = p
        self.n_projections = n_projections
        self.max_sliced = max_sliced

    @staticmethod
    def sliced_wasserstein_2d_monte_carlo(
        x: torch.Tensor, y: torch.Tensor, p: int = 2, n_projections: int = 100
    ) -> torch.Tensor:
        """
        Implementation of https://theses.hal.science/tel-03533097/file/106842_NADJAHI_2021_archivage.pdf (section 2.6, Algorithm 1)

        Args:
            x : torch.Tensor
                [N, D] where N: number of samples, D: dimension of single sample
            y : torch.Tensor
                [N, D]
            p : int
                order of sliced wasserstein distance
            n_projections : int
                the number of uniformly sampled directions to use for approximation (higher = more accurate)

        Returns:
            singleton torch.Tensor with sliced wasserstein distance.
        """
        # sample 2d unit sphere for directions
        directions = torch.randn((n_projections, x.size(1)), device=x.device)
        directions = F.normalize(directions, p=2, dim=1)

        # each column is one projection
        x_projected = x @ directions.T
        y_projected = y @ directions.T

        # sort each projection (i.e. sort each column)
        x_projected = torch.msort(x_projected)
        y_projected = torch.msort(y_projected)

        diff = torch.abs(x_projected - y_projected)
        SW_pow = torch.mean(diff**p)

        return SW_pow ** (1 / p)

    @staticmethod
    def batched_sliced_wasserstein_2d_monte_carlo(
        x: torch.Tensor, y: torch.Tensor, p: int = 2, n_projections: int = 100
    ) -> torch.Tensor:
        """
        Implementation of https://theses.hal.science/tel-03533097/file/106842_NADJAHI_2021_archivage.pdf (section 2.6, Algorithm 1)

        Args:
            x : torch.Tensor
                [B, N, D] where B: batch dimension, N: number of samples, D: dimension of single sample
            y : torch.Tensor
                [B, N, D]
            p : int
                order of sliced wasserstein distance
            n_projections : int
                the number of uniformly sampled directions to use for approximation (higher = more accurate)

        Returns:
            torch.Tensor with sliced wasserstein distances.
        """
        # sample 2d unit sphere for directions
        # reusing the same directions across the entire batch
        directions = torch.randn((n_projections, x.size(2)), device=x.device)
        directions = F.normalize(directions, p=2, dim=1)
        directions = directions.unsqueeze(0).expand(x.size(0), -1, -1)

        # alternative: sample directions for each pair in the batch
        # directions = torch.randn((x.size(0), n_projections, x.size(2)), device=x.device)
        # directions = F.normalize(directions, p=2, dim=2)

        # each column is one projection
        x_projected = torch.bmm(x, directions.permute(0, 2, 1))
        y_projected = torch.bmm(y, directions.permute(0, 2, 1))

        # sort each projection (i.e. sort each column)
        x_projected, _ = torch.sort(x_projected, dim=1)
        y_projected, _ = torch.sort(y_projected, dim=1)

        diff = torch.abs(x_projected - y_projected)
        SW_pow = torch.mean(diff**p, dim=(1, 2))

        return SW_pow ** (1 / p)

    @staticmethod
    def max_sliced_wasserstein_2d_monte_carlo(
        x: torch.Tensor, y: torch.Tensor, p: int = 2, n_projections: int = 100
    ) -> torch.Tensor:
        # Todo: implement max-sliced Wasserstein
        # see e.g. https://openaccess.thecvf.com/content_CVPR_2019/papers/Deshpande_Max-Sliced_Wasserstein_Distance_and_Its_Use_for_GANs_CVPR_2019_paper.pdf#page=5
        raise NotImplementedError

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """
        Computes the sliced or max-sliced Wasserstein distance between distributions represented by point clouds x and y.

        Args:
            x : torch.Tensor
                [N, D] where N: number of samples, D: dimension of single sample
            y : torch.Tensor
                [N, D]

        Returns:
            singleton torch.Tensor with sliced wasserstein distance.
        """
        if not self.max_sliced:
            if len(x.size()) == 3:
                # batched cases
                if self.p == 2:
                    return batched_swd_2d_mc_p2(x, y, self.n_projections)
                else:
                    return self.batched_sliced_wasserstein_2d_monte_carlo(
                        x, y, self.p, self.n_projections
                    )
            else:
                # not batched
                return self.sliced_wasserstein_2d_monte_carlo(
                    x, y, self.p, self.n_projections
                )
        else:
            return self.max_sliced_wasserstein_2d_monte_carlo(
                x, y, self.p, self.n_projections
            )
