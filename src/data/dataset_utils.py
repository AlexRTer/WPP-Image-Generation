from collections.abc import Sequence
from pathlib import Path
from typing import Callable, Tuple

import matplotlib.pyplot as plt
import torch
from torchvision.transforms import v2, Normalize


# ====------
# handling data paths
# ====------


def list_img_from_dir(directory: Path) -> list[Path]:
    """
    Returns a sorted list of all resolved valid image paths in the given directory.
    """
    return sorted(
        [
            img_path.resolve()
            for img_path in directory.glob("**/*")
            if img_path.suffix in (".png", ".jpg", ".jpeg")
        ]
    )


def validate_imgs_match_masks(
    img_paths: Sequence[Path], mask_paths: Sequence[Path]
) -> None:
    """
    Checks whether for every image path there exists a mask path with a matching name and the same index.
    Throws an exception if there is no match.
    """
    for img_path, mask_path in zip(img_paths, mask_paths):
        if img_path.stem != mask_path.stem:
            raise Exception(
                f"validate_imgs_match_masks: mask directory contains additional files or none that match {img_path.name}"
            )


def directory_to_dict_list(directory: Path) -> Sequence[dict[str, Path]]:
    # validate directories exist
    for dir in (
        directory,
        img_dir := directory / "image",
        mask_dir := directory / "mask",
    ):
        if not dir.exists():
            raise Exception(
                f"directory_to_dict_list: directory '{dir}' does not exist or does not contain 'image' and 'mask' subfolders"
            )

    img_paths = list_img_from_dir(img_dir)
    mask_paths = list_img_from_dir(mask_dir)
    validate_imgs_match_masks(img_paths, mask_paths)

    return [
        {"image": img_path, "mask": mask_path}
        for img_path, mask_path in zip(img_paths, mask_paths)
    ]


def adjust_lists_to_ratio(
    x: Sequence, y: Sequence, ratio: float
) -> Tuple[Sequence, Sequence]:
    """
    Returns random subsets of x and y, such that the amount of items in x to the amount of items in y correspond to `ratio`.
    """
    if not x or not y:
        raise Exception("adjust_lists_to_ratio: can't adjust ratio for 0-length list")

    x_len, y_len = len(x), len(y)
    # ratio = x.len / (x.len + y.len)
    if ratio < x_len / (x_len + y_len):
        cutoff = round(ratio * y_len / (1 - ratio))
        return x[:cutoff], y
    else:
        cutoff = round(x_len / ratio - x_len)
        return x, y[:cutoff]


def split_list_random(x: Sequence, length: int) -> Tuple[Sequence, Sequence]:
    """
    Returns a Tuple of 2 disjoint sequences that are randomly drawn from `x` while preserving its order.
    The returned sequences have lengths `length` and `len(x) - length`.
    """
    random_choice = torch.msort(torch.randperm(len(x))[:length])
    chosen_elems, remainder = [], []
    # select the chosen elements and add the slices between chosen elements to the remainder
    last_idx = 0
    for elem in random_choice:
        current_idx = int(elem)
        chosen_elems.append(x[current_idx])
        remainder.extend(x[last_idx:current_idx])
        # can become `len(x)` but will return an empty slice instead of accessing out of bounds
        last_idx = current_idx + 1
    remainder.extend(x[last_idx:])

    return chosen_elems, remainder


def split_lists_random(
    x: Sequence, y: Sequence, length: int
) -> Tuple[Sequence, Sequence, Sequence, Sequence]:
    """
    Like `split_list_random` but uses the same randomized split for both `x` and `y`.
    """
    assert len(x) == len(y)
    random_choice = torch.msort(torch.randperm(len(x))[:length])
    chosen_elems_x, remainder_x = [], []
    chosen_elems_y, remainder_y = [], []
    # select the chosen elements and add the slices between chosen elements to the remainder
    last_idx = 0
    for elem in random_choice:
        current_idx = int(elem)
        chosen_elems_x.append(x[current_idx])
        remainder_x.extend(x[last_idx:current_idx])
        chosen_elems_y.append(y[current_idx])
        remainder_y.extend(y[last_idx:current_idx])
        # can become `len(x)` but will return an empty slice instead of accessing out of bounds
        last_idx = current_idx + 1
    remainder_x.extend(x[last_idx:])
    remainder_y.extend(y[last_idx:])

    return chosen_elems_x, remainder_x, chosen_elems_y, remainder_y


# ====------
# pre/post-processing and transformations
# ====------


def binary_identity(x, y):
    return x, y


def fn_standard_pre_processing(
    img: torch.Tensor,
    mask: torch.Tensor,
    mask_labels: Sequence[int] = [0, 1],
    mask_label_cutoffs: Sequence[int] = [30],
) -> Tuple[torch.Tensor, torch.Tensor]:
    mask_out = compute_mask_labels(mask, mask_labels, mask_label_cutoffs)
    if (max_label := max(mask_labels)) != 1:
        mask_out /= max_label
    return img, mask_out


def fn_standard_post_processing(
    mean: torch.Tensor, std: torch.Tensor
) -> Callable[[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]:
    fn_normalize = Normalize(mean, std)
    return lambda img, mask: (fn_normalize(img), mask)


def fn_resize_type_transform(image_size: int) -> v2.Compose:
    return v2.Compose(
        [
            v2.Resize((image_size, image_size)),
            v2.ToDtype(torch.float32, scale=True),
        ]
    )


def fn_standard_transform(
    image_size: int, prob_flip: float = 0.5, limit_rotation_deg: int = 10
) -> v2.Compose:
    """
    Standard example of transformation pipeline.
    To be preferred over `fn_standard_transform_rdm_crop` when using the full image.
    """
    return v2.Compose(
        [
            v2.Resize((image_size, image_size)),
            v2.RandomHorizontalFlip(p=prob_flip),
            v2.RandomRotation(degrees=limit_rotation_deg),  # type: ignore
            v2.ToDtype(torch.float32, scale=True),
        ]
    )


def fn_standard_transform_rdm_crop(
    image_size: int, prob_flip: float = 0.5, limit_rotation_deg: int = 10
) -> v2.Compose:
    return v2.Compose(
        [
            v2.Resize((image_size + 30, image_size + 30)),
            v2.RandomCrop((image_size, image_size)),
            v2.RandomHorizontalFlip(p=prob_flip),
            v2.RandomRotation(degrees=limit_rotation_deg),  # type: ignore
            v2.ToDtype(torch.float32, scale=True),
        ]
    )


def normalize_range(x: torch.Tensor) -> torch.Tensor:
    """
    Scales a tensor so all values lie in the range [0, 1]
    """
    x_min, x_max = torch.aminmax(x)
    return (x - x_min) / (x_max - x_min)


def compute_mask_labels(
    mask: torch.Tensor,
    mask_labels: Sequence[int],
    mask_label_cutoffs: Sequence[int | float],
) -> torch.Tensor:
    out = torch.full_like(mask, mask_labels[0])
    for i in range(1, len(mask_label_cutoffs) - 1):
        # computes for each label which elements are within its corresponding range
        cond_mask = (mask_label_cutoffs[i] < mask) * (mask <= mask_label_cutoffs[i + 1])
        out[cond_mask] = mask_labels[i]
    out[mask_label_cutoffs[-1] < mask] = mask_labels[-1]

    return out


# ====------
# visualize data/mask pair
# ====------


def display_img_and_mask(
    img: torch.Tensor,
    mask: torch.Tensor,
    title: str = "",
    sub_titles: Sequence[str] = ["image", "mask"],
) -> None:
    """
    Displays a single image/mask pair.

    Args:
        img : torch.Tensor
            Shape (Ch, H, W)
        mask : torch.Tensor
            Shape (Ch, H, W)
    """
    img = img.clip(0, 1)
    if mask.dtype == torch.float:
        mask = mask.clip(0, 1)
    else:
        mask = mask.clip(0, 255)

    fig, ax = plt.subplots(1, 2, figsize=(8, 4))
    fig.suptitle(title)

    ax[0].set_title(sub_titles[0])
    ax[0].axis("off")
    ax[0].imshow(img.permute(1, 2, 0))

    ax[1].set_title(sub_titles[1])
    ax[1].axis("off")
    ax[1].imshow(mask.permute(1, 2, 0))

    plt.show()
