import src.data.segmentation_dataset as segmentation_dataset

import torch


class BaseDataloaderPolicy:
    def __init__(
        self,
        dataset: segmentation_dataset.SegmentationDataset,
        batch_size: int,
        num_workers: int,
    ) -> None:
        self.dataset = dataset
        self.batch_size = batch_size
        self.num_workers = num_workers

    def initialize_dataloader(self) -> torch.utils.data.DataLoader:
        return torch.utils.data.DataLoader(
            self.dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
        )

    def step(self, epoch: int):
        raise NotImplementedError


class DataloaderPolicyIdentity(BaseDataloaderPolicy):
    def __init__(
        self,
        dataset: segmentation_dataset.SegmentationDataset,
        batch_size: int,
        num_workers: int,
    ) -> None:
        self.dataset = dataset
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.last_dataloader = None

    def initialize_dataloader(self) -> torch.utils.data.DataLoader:
        if self.last_dataloader is None:
            self.last_dataloader = torch.utils.data.DataLoader(
                self.dataset,
                batch_size=self.batch_size,
                shuffle=True,
                num_workers=self.num_workers,
            )
        return self.last_dataloader

    def step(self, epoch: int):
        return self.last_dataloader
