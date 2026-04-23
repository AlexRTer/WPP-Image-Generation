from pathlib import Path
from typing import Optional, Sequence, Union

from src.img_generator import wasserstein_gd
from src.img_generator.sliced_wasserstein_distance import SlicedWassersteinDistance
import torch
import torchvision.utils
from tqdm import tqdm


def generate_samples(
    img: torch.Tensor,
    loss,
    optimizer_class,
    learning_rate: float = 1e-1,
    scaling: float = -1,
    n_samples: int = 4,
    steps: int = 5000,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    show_progress: bool = False,
    nested_progress: bool = False,
) -> torch.Tensor:
    """
    Generates `n` samples using #`steps` of the chosen generator with reference to the initial `img` data.

    Args:
        img : torch.Tensor
            has shape [Ch, H, W]
        loss :
            callable callable function
        optimizer : torch.optim
            function (supports `zero_grad` and `step` calls)
        learning_rate : float
            learning rate the optimizer is initialized with (default: 0.1)
        scaling : int
            balances diversity and quality of samples (higher absolute value -> more diversity, less quality) (default: -1)
        n_samples : int
            number of samples to generate (default: 4)
        steps : int
            number of steps SVGD takes (default: 5000)
        device : str
            device to run generator on (default: 'cuda' if available)
        show_progress : bool
            flags whether to print generation progress to console or not (default: False)
        nested_progress : bool
            whether the progress bar is nested or not, set to true if called from a function that also uses tqdm (default: False)

        Todo: quit algorithm if it converges earlier than `steps`

    Returns:
        Tensor [n_samples, Ch, H, W]
    """
    if device == "":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    gen_shape = (n_samples, img.shape[0], img.shape[1], img.shape[2])
    # Todo: remove legacy if no difference
    # X = 0.5 + 0.5 * torch.randn(gen_shape, device=device)
    # X = torch.clip(X, 0, 1)
    X = torch.rand(gen_shape, device=device)
    optimizer = optimizer_class([X], lr=torch.tensor(learning_rate))

    img_generator = wasserstein_gd.WassersteinGD(loss, optimizer, scaling)

    for i in tqdm(
        range(steps),
        desc="WassersteinGD training steps:",
        disable=(not show_progress),
        position=1 if nested_progress else None,
        leave=not nested_progress,
    ):
        # Todo: find good threshold for early stop (detect convergence if possible)
        # if i%250 == 0:
        #     print(img_generator.step(X, ret_max_grad_val=True))
        # else:
        #     img_generator.step(X)
        img_generator.step(X)

    return X


def create_sample_db(
    img_dataset,
    save_path: Union[str, Path],
    loss,
    optimizer_class,
    num_imgs_to_use: Optional[int] = None,
    patch_size: int = 8,
    scale_ls: Sequence[float] = [1.0, 2.0, 4.0],
    learning_rate: float = 1e-1,
    scaling: float = -1,
    n_samples: int = 4,
    steps: int = 5000,
    n_projections: int = 100,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    show_progress: bool = False,
) -> None:
    """
    Generates `n` samples using #`steps` of the chosen generator with reference to the initial `img` data.
    Data is then scaled and saved to the specified directory in a subfolder named after the hyperparameters used for generation.

    Args:
        img_dataset : dataset
            must support indexing, have image_size variable and return (img, mask) tuples
        save_path : Union[str, Path]
            specifies where to create the folder in which the samples are saved
        loss :
            class, initialized with image and callable instance
        optimizer : torch.optim
            function (supports `zero_grad` and `step` calls)
        num_imgs_to_use : int
            number of images from the database to use for generation (default: len(img_dataset))
            Todo: implement random selection
        patch_size : int
            size of patches used to calculate loss (default: 8)
        scale_ls : Sequence[float]
            steps and size ratios used to compare samples during generation (default: [1.0, 2.0, 4.0])
        learning_rate : float
            learning rate the optimizer is initialized with (default: 0.1)
        scaling : int
            balances diversity and quality of samples (higher absolute value -> more diversity, less quality) (default: -1)
        n_samples : int
            number of samples to generate (default: 4)
        steps : int
            number of steps SVGD takes (default: 5000)
        n_projections : int
            number of directions to sample for sliced wasserstein distance computation (default: 100)
        device : str
            device to run generator on (default: 'cuda' if available)
        show_progress : bool
            flags whether to print generation progress to console or not (default: False)
    """

    if num_imgs_to_use is None:
        num_imgs_to_use = len(img_dataset)

    save_path_root = Path(save_path) if isinstance(save_path, str) else save_path

    save_path_root = (
        save_path_root
        / f"gen wgd - size {img_dataset.image_size} - lr {learning_rate} - scaling {scaling} - steps {steps} - projections: {n_projections}"
    )
    save_path_imgs = save_path_root / "image"
    save_path_masks = save_path_root / "mask"
    save_path_root.mkdir(parents=True)
    save_path_imgs.mkdir()
    save_path_masks.mkdir()

    # needed to initialize loss class
    swd = SlicedWassersteinDistance(n_projections=n_projections).to(device)
    # swd = torch.compile(swd, mode="max-autotune-no-cudagraphs")
    patch_extractor = torch.nn.Unfold(patch_size, padding=patch_size - 1)

    # Todo: make nested progress bar in `generate_samples` display progress too (requires more than setting it to True)
    for i in tqdm(
        range(num_imgs_to_use),
        "processed images:",
        position=0,
        disable=(not show_progress),
    ):
        img, mask = img_dataset[i]
        concat_img = torch.concat((img, mask)).to(device)
        # strip the file extension from the filename
        # Todo: change implementation to use `.stem`
        filename_org = img_dataset.get_name(i).rsplit(".", 1)[0]

        # the loss function is dependant on the image's patch distribution
        # Todo: refactor class to allow passing the original image as input instead?
        loss_fn = loss(concat_img, swd, patch_extractor, scale_ls=scale_ls)
        # loss_fn = torch.compile(loss_fn, mode="max-autotune-no-cudagraphs")

        samples = generate_samples(
            concat_img,
            loss=loss_fn,
            optimizer_class=optimizer_class,
            learning_rate=learning_rate,
            scaling=scaling,
            n_samples=n_samples,
            steps=steps,
            device=device,
            show_progress=show_progress,
            nested_progress=True,
        )

        for j, sample in enumerate(samples):
            # scale both to fit RGB format [0, 1] (preserve the ratios of channels in the image)
            sample_img, sample_mask = sample[:3], sample[3:]

            # Todo: scale instead of clipping? simple scaling seems to introduce lots of artifacts
            # sample_img_min = torch.amin(sample_img, keepdim=True)
            # sample_img_max = torch.amax(sample_img, keepdim=True)
            # sample_mask_min = torch.amin(sample_mask, keepdim=True)
            # sample_mask_max = torch.amax(sample_mask, keepdim=True)

            # sample_img = (sample_img - sample_img_min) / (sample_img_max - sample_img_min)
            # sample_mask = (sample_mask - sample_mask_min) / (sample_mask_max - sample_mask_min)

            sample_img = sample_img.clip(0, 1)
            sample_mask = sample_mask.clip(0, 1)

            name_sample_idx = "" if n_samples < 2 else f" - sample {j + 1}"
            torchvision.utils.save_image(
                sample_img,
                save_path_imgs / (filename_org + name_sample_idx + ".png"),
                format="PNG",
            )
            torchvision.utils.save_image(
                sample_mask,
                save_path_masks / (filename_org + name_sample_idx + ".png"),
                format="PNG",
            )
