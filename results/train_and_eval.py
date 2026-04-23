from pathlib import Path
from typing import Literal

from src.data import segmentation_dataset, dataset_utils
from src.models import unet, loss_functions, train_utils
import torch

# shared hyperparameters
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMG_SIZE = 256
BATCH_SIZE = 8
PATIENCE = 30
NUM_WORKERS = 4
LR = 1e-4

NUM_RUNS = 5
SEEDS = [2849, 9274, 983295, 23479, 42]

RESULTS_ROOT_DIR = Path.cwd() / "results/training_results"
DATASET_ROOT_DIR = Path.cwd() / "data"

RETINA_DATASET_ROOT_DIR = DATASET_ROOT_DIR / "retina_blood_vessels"
NUM_EPOCHS_RETINA = 350
RETINA_LOSS_FN = loss_functions.focal_dice_loss

CRACKFOREST_DATASET_ROOT_DIR = DATASET_ROOT_DIR / "crackforest"
NUM_EPOCHS_CRACK = 360
CRACKFOREST_LOSS_FN = loss_functions.focal_dice_loss

WHU_CITIES_DATASET_ROOT_DIR = DATASET_ROOT_DIR / "WHU_global_cities"
NUM_EPOCHS_WHU = 200
WHU_LOSS_FN = loss_functions.binary_dice_cross_entropy_loss


def save_results(
    training_loss, evaluation_score, save_path: Path, mode: str, run_idx: int
) -> None:
    with open(save_path.parent / f"metrics ({mode}).txt", mode="a") as f:
        f.write(f"run: {run_idx}\n")
        f.write(f"F1 score: {evaluation_score['F1']:.5f}\n")
        f.write(f"Jaccard index: {evaluation_score['Jaccard']:.5f}\n")
        f.write(
            f"lowest validation loss: {training_loss['min validation loss']:.5f}\n\n"
        )

    torch.save(training_loss["training loss"], save_path / f"training loss ({mode}).pt")
    torch.save(
        training_loss["validation loss"], save_path / f"validation loss ({mode}).pt"
    )


def train_single_model(
    data_train_list,
    data_gen_list,
    data_test_list,
    mode: Literal["full", "data only", "gen only"],
    loss_fn,
    results_dir: Path,
    num_epochs: int = 200,
):
    dataset_train, dataset_val, dataset_test = (
        segmentation_dataset.init_normalized_dataset(
            data_train=data_train_list,
            data_gen=data_gen_list,
            data_test=data_test_list,
            img_size=IMG_SIZE,
            fn_pre_proc=dataset_utils.fn_standard_pre_processing,
            fn_transform=dataset_utils.fn_standard_transform_rdm_crop(IMG_SIZE),
            mode=mode,
        )
    )

    # model compilation is slow and causes issue with saving/loading model weights
    UNet_train = unet.UNet(IMG_SIZE, num_classes=1).to(DEVICE)
    # UNet_train = torch.compile(UNet_train, mode="max-autotune-no-cudagraphs")

    train_losses = train_utils.train_model(
        model=UNet_train,
        train_dataset=dataset_train,
        val_dataset=dataset_val,
        loss_fn=loss_fn,
        model_weights_save_path=results_dir / f"best_weights_({mode}).pt",
        num_epochs=num_epochs,
        lr=LR,
        batch_size=BATCH_SIZE,
        patience=PATIENCE,
        num_workers=NUM_WORKERS,
        device=DEVICE,
    )

    # find optimal threshold on validation dataset
    optimal_threshold = 0.5
    best_val_score = 0.0

    for threshold in torch.arange(0, 1, 0.05):
        validation_f1_score = train_utils.evaluate_model(
            model=unet.UNet(IMG_SIZE, num_classes=1),
            model_weights_path=results_dir / f"best_weights_({mode}).pt",
            test_dataset=dataset_val,
            device=DEVICE,
            threshold=threshold.item(),
        )["F1"]
        if validation_f1_score > best_val_score:
            best_val_score = validation_f1_score
            optimal_threshold = threshold.item()
    print(f"best threshold found: {optimal_threshold:.2f}")

    # evaluate model on test dataset
    evaluation_scores = train_utils.evaluate_model(
        model=unet.UNet(IMG_SIZE, num_classes=1),
        model_weights_path=results_dir / f"best_weights_({mode}).pt",
        test_dataset=dataset_test,
        device=DEVICE,
        threshold=optimal_threshold,
    )

    return train_losses, evaluation_scores


def train_models(
    dataset_root_dir: Path,
    gen_img_subdir: Path,
    results_dir: Path,
    run_idx: int,
    loss_fn=loss_functions.binary_dice_cross_entropy_loss,
    num_epochs: int = 200,
) -> None:
    """
    Returns three datasets
    """
    results_dir.mkdir(parents=True, exist_ok=True)

    data_train_list = dataset_utils.directory_to_dict_list(dataset_root_dir / "train")
    data_test_list = dataset_utils.directory_to_dict_list(dataset_root_dir / "test")
    data_gen_list = dataset_utils.directory_to_dict_list(
        dataset_root_dir / gen_img_subdir
    )

    # First model, using only original data
    train_loss_data_only, eval_scores_data_only = train_single_model(
        data_train_list=data_train_list,
        data_gen_list=data_gen_list,
        data_test_list=data_test_list,
        mode="data only",
        loss_fn=loss_fn,
        results_dir=results_dir,
        num_epochs=num_epochs,
    )
    save_results(
        train_loss_data_only,
        eval_scores_data_only,
        results_dir,
        mode="data only",
        run_idx=run_idx,
    )

    # Seconds model, using only synthetic data
    train_loss_gen_only, eval_scores_gen_only = train_single_model(
        data_train_list=data_train_list,
        data_gen_list=data_gen_list,
        data_test_list=data_test_list,
        mode="gen only",
        loss_fn=loss_fn,
        results_dir=results_dir,
        num_epochs=num_epochs,
    )
    save_results(
        train_loss_gen_only,
        eval_scores_gen_only,
        results_dir,
        mode="gen only",
        run_idx=run_idx,
    )

    # Third model, using all data (original and synthetic)
    train_loss_all_data, eval_scores_all_data = train_single_model(
        data_train_list=data_train_list,
        data_gen_list=data_gen_list,
        data_test_list=data_test_list,
        mode="full",
        loss_fn=loss_fn,
        results_dir=results_dir,
        num_epochs=num_epochs,
    )
    save_results(
        train_loss_all_data,
        eval_scores_all_data,
        results_dir,
        mode="full",
        run_idx=run_idx,
    )

    print(
        f"training on original data:      F1 score: {eval_scores_data_only['F1']:.3f},   Jaccard index: {eval_scores_data_only['Jaccard']:.3f}"
    )
    print(
        f"training on synthetic data:     F1 score: {eval_scores_gen_only['F1']:.3f},   Jaccard index: {eval_scores_gen_only['Jaccard']:.3f}"
    )
    print(
        f"training on all data:           F1 score: {eval_scores_all_data['F1']:.3f},   Jaccard index: {eval_scores_all_data['Jaccard']:.3f}"
    )


def main() -> None:
    # Seed is set before each image generation to allow commenting out any number of them while retaining reproducability

    # eye retina blood vessels
    # for i, seed in zip(range(NUM_RUNS), SEEDS):
    #     torch.manual_seed(seed)
    #     print(f"training on retina blood vessels, run {i} (seed: {seed})")
    #     train_models(
    #         dataset_root_dir=RETINA_DATASET_ROOT_DIR,
    #         gen_img_subdir=Path(
    #             "gen_db/gen wgd - size 256 - lr 0.1 - scaling -1 - steps 1100 - projections: 800"
    #         ),
    #         results_dir=RESULTS_ROOT_DIR / f"retina_blood_vessels/run_{i}",
    #         run_idx=i,
    #         loss_fn=RETINA_LOSS_FN,
    #         num_epochs=NUM_EPOCHS_RETINA,
    #     )

    # crackforest
    for i, seed in zip(range(NUM_RUNS), SEEDS):
        torch.manual_seed(seed)
        print(f"training on crackforest, run {i} (seed: {seed})")
        train_models(
            dataset_root_dir=CRACKFOREST_DATASET_ROOT_DIR,
            gen_img_subdir=Path(
                "gen_db/gen wgd - size 256 - lr 0.1 - scaling -1 - steps 1200 - projections: 650"
            ),
            results_dir=RESULTS_ROOT_DIR / f"crackforest/run_{i}",
            run_idx=i,
            loss_fn=CRACKFOREST_LOSS_FN,
            num_epochs=NUM_EPOCHS_CRACK,
        )

    # WHU building dataset - global cities
    for i, seed in zip(range(NUM_RUNS), SEEDS):
        torch.manual_seed(seed)
        print(f"training on WHU building global cities, run {i} (seed: {seed})")
        train_models(
            dataset_root_dir=WHU_CITIES_DATASET_ROOT_DIR,
            gen_img_subdir=Path(
                "gen_db/gen wgd - size 256 - lr 0.1 - scaling -1 - steps 1300 - projections: 400"
            ),
            results_dir=RESULTS_ROOT_DIR / f"WHU_global_cities/run_{i}",
            run_idx=i,
            loss_fn=WHU_LOSS_FN,
            num_epochs=NUM_EPOCHS_WHU,
        )


if __name__ == "__main__":
    # from root dir: python -m results.train_and_eval

    RESULTS_ROOT_DIR.mkdir(exist_ok=True)
    main()
