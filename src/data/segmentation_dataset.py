from collections.abc import Sequence
from pathlib import Path
from typing import Callable, Literal, Optional, Tuple

import src.data.dataset_utils as dataset_utils
import torch
from torch.utils.data import Dataset
from torchvision import tv_tensors
import torchvision.io
from torchvision.transforms import v2


class SegmentationDataset(Dataset):
    def __init__(
        self,
        data_org: Sequence[dict[str, Path]],
        data_gen: Sequence[dict[str, Path]],
        image_size: int,
        fn_transforms: Optional[v2.Compose] = None,
        fn_pre_proc: Optional[
            Callable[[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]
        ] = None,
        fn_post_proc: Optional[
            Callable[[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]
        ] = None,
    ) -> None:
        self.data_org = data_org
        self.data_gen = data_gen
        self.image_size = image_size

        self.fn_pre_proc = (
            fn_pre_proc if fn_pre_proc is not None else dataset_utils.binary_identity
        )
        self.fn_post_proc = (
            fn_post_proc if fn_post_proc is not None else dataset_utils.binary_identity
        )
        self.fn_transforms = (
            fn_transforms
            if fn_transforms is not None
            else dataset_utils.binary_identity
        )

    def get_data_by_idx(self, idx: int) -> dict[str, Path]:
        """
        Returns the datapoint at `idx` if `self.data_org` and `self.data_gen` were one sequence.
        I.e. `self.data_org[idx]` if idx < len(self.data_org[idx]), otherwise `self.data_gen[idx - len(self.data_org)]`
        """
        if idx < len(self.data_org):
            return self.data_org[idx]
        else:
            return self.data_gen[idx - len(self.data_org)]

    def __len__(self) -> int:
        return len(self.data_org) + len(self.data_gen)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        datapoint = self.get_data_by_idx(idx)

        img = self.load_img(datapoint["image"])
        mask = self.load_mask(datapoint["mask"])

        img, mask = self.fn_pre_proc(img, mask)
        img, mask = self.fn_transforms(img, tv_tensors.Mask(mask))
        img, mask = self.fn_post_proc(img, mask)

        return img, mask

    def __str__(self) -> str:
        return f"total images: {len(self)} (real data: {len(self.data_org)}, generated data: {len(self.data_gen)}), image size: {self.image_size}"

    def get_mean_std(self) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Computes the mean and standard deviation of the dataset along each image channel.
        Data is loaded through entire augmentation pipeline! (pre-proc, transform, post-proc)

        Returns:
            Tuple (mean, std) with values for each image channel (3)
        """
        # could cause issues for very large datasets, no problem for 'retina blood vessels'
        img_cache = torch.empty(len(self), 3, self.image_size, self.image_size)

        for i in range(len(self)):
            img_cache[i], _ = self[i]

        return torch.mean(img_cache, dim=(0, 2, 3)), torch.std(img_cache, dim=(0, 2, 3))

    def get_name(self, idx: int) -> str:
        """
        Returns the filename of the datapoint at `idx` in the sequence `self.data_org + self.data_gen`.
        """
        datapoint = self.get_data_by_idx(idx)
        return datapoint["image"].name

    @staticmethod
    def load_img(img_path: Path) -> torch.Tensor:
        return torchvision.io.decode_image(
            str(img_path),
            torchvision.io.ImageReadMode.RGB,
        )

    @staticmethod
    def load_mask(mask_path: Path) -> torch.Tensor:
        return torchvision.io.decode_image(
            str(mask_path),
            torchvision.io.ImageReadMode.GRAY,
        )


# ====------
# handling data paths
# ====------


def init_normalized_dataset(
    data_train: Sequence[dict[str, Path]],
    data_gen: Sequence[dict[str, Path]],
    data_test: Sequence[dict[str, Path]],
    img_size: int,
    fn_pre_proc: Callable[
        [torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]
    ],
    fn_transform: Optional[v2.Compose],
    mode: Literal["full", "data only", "gen only"] = "full",
) -> Tuple[
    SegmentationDataset,
    SegmentationDataset,
    SegmentationDataset,
]:

    data_train_split, data_val_split, data_gen_split, data_gen_val_split = (
        dataset_utils.split_lists_random(
            data_train, data_gen, length=int(len(data_train) * 0.8)
        )
    )

    # data_train_split, data_val_split = dataset_utils.split_list_random(
    #     data_train, length=int(len(data_train) * 0.8)
    # )
    # data_gen_split, data_gen_val_split = dataset_utils.split_list_random(
    #     data_gen, length=int(len(data_gen) * 0.8)
    # )

    dataset_train = SegmentationDataset(
        data_org=data_train_split if mode in ("full", "data only") else [],
        data_gen=data_gen_split if mode in ("full", "gen only") else [],
        image_size=img_size,
        fn_pre_proc=fn_pre_proc,
        fn_transforms=fn_transform,
    )

    mean, std = dataset_train.get_mean_std()
    fn_post_proc = dataset_utils.fn_standard_post_processing(mean, std)
    dataset_train.fn_post_proc = fn_post_proc

    dataset_val = SegmentationDataset(
        data_org=data_val_split if mode in ("full", "data only") else [],
        data_gen=data_gen_val_split if mode in ("full", "gen only") else [],
        image_size=img_size,
        fn_pre_proc=fn_pre_proc,
        fn_post_proc=fn_post_proc,
        fn_transforms=fn_transform,
    )

    # transform pipeline computes correct mask labels and resizes / type converts the image
    # and applies same normalization as used before
    dataset_test = SegmentationDataset(
        data_org=data_test,
        data_gen=[],
        image_size=img_size,
        fn_pre_proc=fn_pre_proc,
        fn_post_proc=fn_post_proc,
        fn_transforms=dataset_utils.fn_resize_type_transform(img_size),
    )

    return dataset_train, dataset_val, dataset_test
