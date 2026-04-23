from collections.abc import Callable
from pathlib import Path
from typing import Optional

from src.data import segmentation_dataset, dataloader_utils
from src.models import loss_functions
import matplotlib.pyplot as plt
import torch
from tqdm import tqdm


def eval_validation_loss(
    model,
    dataloader,
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> torch.Tensor:
    model.eval()
    loss = torch.zeros(1, dtype=torch.float32, device=device)

    with torch.no_grad():
        for img, target in dataloader:
            assert len(img.shape) == 4
            batch_size = img.size(0)

            # Todo: is dtype for target really correct?
            img = img.to(device, dtype=torch.float32)
            target = target.to(device, dtype=torch.float32)

            logits = model(img)
            loss += loss_fn(logits, target) * batch_size

        loss /= len(dataloader.dataset)

    return loss.detach().cpu()


def train_one_epoch(
    model,
    train_loader,
    optimizer,
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> torch.Tensor:
    model.train()
    epoch_loss = torch.zeros(1, dtype=torch.float32, device=device)

    for img, target in train_loader:
        assert len(img.shape) == 4
        batch_size = img.size(0)

        # Todo: is dtype for target really correct?
        img = img.to(device, dtype=torch.float32)
        target = target.to(device, dtype=torch.float32)

        optimizer.zero_grad()
        logits = model(img)
        loss = loss_fn(logits, target)
        loss.backward()
        optimizer.step()
        epoch_loss += loss * batch_size

    epoch_loss /= len(train_loader.dataset)

    return epoch_loss.detach().cpu()


def train_model(
    model,
    train_dataset: segmentation_dataset.SegmentationDataset,
    val_dataset: segmentation_dataset.SegmentationDataset,
    train_dataloader_policy: Optional[dataloader_utils.BaseDataloaderPolicy] = None,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None,
    loss_fn: Callable[
        [torch.Tensor, torch.Tensor], torch.Tensor
    ] = loss_functions.binary_dice_loss,
    model_weights_save_path: Optional[Path | str] = None,
    num_epochs: int = 50,
    lr: float = 1e-4,
    batch_size: int = 2,
    patience: int = 40,
    num_workers: int = 2,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> dict:
    train_dataloader_policy = (
        dataloader_utils.DataloaderPolicyIdentity(
            train_dataset, batch_size, num_workers
        )
        if train_dataloader_policy is None
        else train_dataloader_policy
    )

    optimizer = (
        torch.optim.Adam(model.parameters(), lr=lr) if optimizer is None else optimizer
    )
    # Todo: find good choice for scheduler class
    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer)
        if scheduler is None
        else scheduler
    )

    train_dataloader = train_dataloader_policy.initialize_dataloader()
    val_dataloader = torch.utils.data.DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )

    train_loss = torch.empty(num_epochs, dtype=torch.float32)
    val_loss = torch.empty(num_epochs, dtype=torch.float32)
    min_valid_loss = float("inf")
    epoch_since_last_improv = 0

    for epoch in (
        progress_bar := tqdm(
            range(num_epochs), desc="training progress: ", unit="epoch"
        )
    ):
        train_loss[epoch] = train_one_epoch(
            model, train_dataloader, optimizer, loss_fn, device
        )
        current_val_loss = eval_validation_loss(model, val_dataloader, loss_fn, device)
        val_loss[epoch] = current_val_loss

        # Todo: save best model parameters and stop early if `patience` is reached
        if current_val_loss < min_valid_loss - 1e-6:
            if model_weights_save_path is not None:
                torch.save(model.state_dict(), model_weights_save_path)
            min_valid_loss = current_val_loss.item()
            epoch_since_last_improv = 0
        else:
            epoch_since_last_improv += 1
            if epoch_since_last_improv >= patience:
                train_loss = train_loss[:epoch]
                val_loss = val_loss[:epoch]
                progress_bar.close()
                print(
                    f"early stoppage on epoch {epoch}, validation loss hasn't improved in {patience} epochs"
                )
                break

        # adjust the dataloader if necessary
        train_dataloader = train_dataloader_policy.step(epoch)
        scheduler.step(current_val_loss)  # type: ignore
        progress_bar.set_postfix_str(
            f"best val loss: {min_valid_loss:.2f}, last val loss: {current_val_loss.item():.2f}, since last improv: {epoch_since_last_improv}"
        )

    return {
        "training loss": train_loss,
        "validation loss": val_loss,
        "min validation loss": min_valid_loss,
    }


def display_losses(
    losses_dict: dict,
    x_limit: Optional[float] = None,
    y_limit: Optional[float] = None,
    y_label: Optional[str] = None,
    save_path: Optional[Path] = None,
) -> None:

    x_axis_ticks = torch.arange(1, len(losses_dict["training loss"]) + 1)

    plt.xlabel("epochs")
    plt.ylabel(y_label if y_label is not None else "binary dice loss")
    plt.plot(x_axis_ticks, losses_dict["training loss"], label="train loss")
    plt.plot(x_axis_ticks, losses_dict["validation loss"], label="validation loss")
    plt.xlim(left=0, right=x_limit if x_limit is not None else 0)
    plt.ylim(bottom=0, top=y_limit if y_limit is not None else 0)
    # plt.xticks(x_axis_ticks)
    plt.legend()

    if save_path is not None:
        plt.savefig(save_path, bbox_inches="tight")

    plt.show()


def evaluate_model(
    model,
    model_weights_path: Path | str,
    test_dataset: segmentation_dataset.SegmentationDataset,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    threshold: float = 0.5,
) -> dict:
    model.load_state_dict(
        torch.load(model_weights_path, weights_only=True, map_location=device)
    )
    model = model.to(device)
    model.eval()

    f1_score = torch.zeros(1, dtype=torch.float32, device=device)
    jaccard_index = torch.zeros(1, dtype=torch.float32, device=device)

    test_dataloader = torch.utils.data.DataLoader(
        test_dataset, batch_size=2, shuffle=False, num_workers=2
    )

    with torch.no_grad():
        for img, target in test_dataloader:
            img = img.to(device, dtype=torch.float32)
            target = target.to(device, dtype=torch.float32)

            # convert model prediction to true binary labels
            logits = model(img)
            prediction = (torch.sigmoid(logits) > threshold).to(dtype=torch.float32)

            # get metrics for each individual image in batch
            assert len(img.shape) == 4
            for single_pred, single_target in zip(prediction, target):
                single_pred = single_pred.reshape(-1)
                single_target = single_target.reshape(-1)

                intersection = torch.sum(single_pred * single_target)
                combined_total = torch.sum(single_pred) + torch.sum(single_target)

                f1_score += (2 * intersection) / (combined_total + 1e-6)
                jaccard_index += intersection / (combined_total - intersection + 1e-6)

        f1_score /= len(test_dataset)
        jaccard_index /= len(test_dataset)

    return {"F1": f1_score.cpu().item(), "Jaccard": jaccard_index.cpu().item()}
