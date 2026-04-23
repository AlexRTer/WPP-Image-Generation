import torch
import torch.nn.functional as F
import torchvision


def binary_dice_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    smooth: float = 1e-6,
    apply_sigmoid: bool = True,
) -> torch.Tensor:
    """
    Todo: fix documentation after casting `.to(torch.dtype)` has been removed, fix apply_sigmoid default value

    Computes the binary dice loss for a model prediction and a mask/target.
    For both tensors only the values 0 and 1 are considered.

    Args:
        logits : torch.Tensor
            output of the model. If no prior sigmoid-like layer is present ('apply_sigmoid = False') in the model,
            binary_dice_loss converts probabilities to 0, 1 labels by casting the result of `exp(logsigmoid(logits))`.
        target : torch.Tensor
            target or mask with ground truth labels 0, 1.
        smooth : float
            a smoothing scalar (default: 1e-6)
        apply_sigmoid : bool
            indicates whether to convert the model prediction to labels by using a `exp(logsigmoid(model_prediction))` call or not

    Returns:
        singleton tensor with the computed binary dice loss
    """
    logits = logits.reshape(-1)
    target = target.reshape(-1)

    if apply_sigmoid:
        logits = torch.sigmoid(logits)

    intersection = torch.sum(logits * target)
    combined_total = torch.sum(logits) + torch.sum(target)

    return 1 - (2 * intersection + smooth) / (combined_total + smooth)


def binary_dice_cross_entropy_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    smooth: float = 1e-6,
) -> torch.Tensor:
    """
    Todo: fix documentation after casting `.to(torch.dtype)` has been removed, fix apply_sigmoid default value

    Computes the sum of binary dice loss and binary cross entropy for a model prediction and a mask/target.
    For both tensors only the values 0 and 1 are considered.

    Args:
        logits : torch.Tensor
            output of the model. If no prior sigmoid-like layer is present ('apply_sigmoid = False') in the model,
            binary_dice_loss converts probabilities to 0, 1 labels by casting the result of `exp(logsigmoid(logits))`.
        target : torch.Tensor
            target or mask with ground truth labels 0, 1.
        smooth : float
            a smoothing scalar (default: 1e-6)
        apply_sigmoid : bool
            indicates whether to convert the model prediction to labels by using a `exp(logsigmoid(model_prediction))` call or not

    Returns:
        singleton tensor with the sum of binary dice loss and binary crossentropy loss
    """
    logits = logits.reshape(-1)
    target = target.reshape(-1)

    # if apply_sigmoid:
    #     prediction = torch.sigmoid(prediction)

    # dice_loss = binary_dice_loss(prediction, target, smooth, apply_sigmoid=False)
    # cross_entropy_loss = F.binary_cross_entropy(
    #     prediction, target.to(dtype=torch.float32), reduction="mean"
    # )

    dice_loss = binary_dice_loss(logits, target, smooth)
    cross_entropy_loss = F.binary_cross_entropy_with_logits(
        logits, target.to(dtype=torch.float32)
    )

    return dice_loss + cross_entropy_loss


def focal_dice_loss(
    logits: torch.Tensor, target: torch.Tensor, smooth: float = 1e-6
) -> torch.Tensor:

    logits = logits.reshape(-1)
    target = target.reshape(-1)

    dice_loss = binary_dice_loss(logits, target, smooth)

    focal_loss = torchvision.ops.sigmoid_focal_loss(logits, target, reduction="mean")

    return dice_loss + 0.5 * focal_loss
