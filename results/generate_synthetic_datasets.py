from pathlib import Path

from src.data import dataset_utils, segmentation_dataset
from src.img_generator import img_generator, pdd
import torch

# allows more recompilations to keep speed up for later examples
# Todo: reduce need for recompilations if possible
# import logging
# torch._logging.set_logs(recompiles=True)
torch._dynamo.config.cache_size_limit = 20

# shared hyperparameters
DATASET_ROOT_DIR = Path.cwd() / "data"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMG_SIZE = 256
NUM_SAMPLES = 1
SCALE_LS = [1.0, 2.0, 4.0]
PATCH_SIZE = 6
SCALING = -1


def main() -> None:
    # Seed is set before each image generation to allow commenting out any number of them while retaining reproducability

    # eye retina blood vessels
    torch.manual_seed(42)

    dataset_retina_blood_vessels = segmentation_dataset.SegmentationDataset(
        data_org=dataset_utils.directory_to_dict_list(
            DATASET_ROOT_DIR / "retina_blood_vessels/train"
        ),
        data_gen=[],
        image_size=IMG_SIZE,
        fn_pre_proc=dataset_utils.fn_standard_pre_processing,
        fn_transforms=dataset_utils.fn_resize_type_transform(IMG_SIZE),
    )

    img_generator.create_sample_db(
        img_dataset=dataset_retina_blood_vessels,
        save_path=DATASET_ROOT_DIR / "retina_blood_vessels/gen_db",
        loss=pdd.PDD,
        optimizer_class=torch.optim.Adam,
        patch_size=PATCH_SIZE,
        scale_ls=SCALE_LS,
        scaling=SCALING,
        n_samples=NUM_SAMPLES,
        steps=1_100,
        n_projections=800,
        device=DEVICE,
        show_progress=True,
    )

    # crackforest
    torch.manual_seed(42)

    dataset_crackforest = segmentation_dataset.SegmentationDataset(
        data_org=dataset_utils.directory_to_dict_list(
            DATASET_ROOT_DIR / "crackforest/train"
        ),
        data_gen=[],
        image_size=IMG_SIZE,
        fn_pre_proc=dataset_utils.fn_standard_pre_processing,
        fn_transforms=dataset_utils.fn_resize_type_transform(IMG_SIZE),
    )

    img_generator.create_sample_db(
        img_dataset=dataset_crackforest,
        save_path=DATASET_ROOT_DIR / "crackforest/gen_db",
        loss=pdd.PDD,
        optimizer_class=torch.optim.Adam,
        patch_size=PATCH_SIZE,
        scale_ls=SCALE_LS,
        scaling=SCALING,
        n_samples=NUM_SAMPLES,
        steps=1_200,
        n_projections=650,
        device=DEVICE,
        show_progress=True,
    )

    # WHU building dataset - global cities
    torch.manual_seed(42)

    dataset_WHU_global_cities = segmentation_dataset.SegmentationDataset(
        data_org=dataset_utils.directory_to_dict_list(
            DATASET_ROOT_DIR / "WHU_global_cities/train"
        ),
        data_gen=[],
        image_size=IMG_SIZE,
        fn_pre_proc=dataset_utils.fn_standard_pre_processing,
        fn_transforms=dataset_utils.fn_resize_type_transform(IMG_SIZE),
    )

    img_generator.create_sample_db(
        img_dataset=dataset_WHU_global_cities,
        save_path=DATASET_ROOT_DIR / "WHU_global_cities/gen_db",
        loss=pdd.PDD,
        optimizer_class=torch.optim.Adam,
        patch_size=PATCH_SIZE,
        scale_ls=SCALE_LS,
        scaling=SCALING,
        n_samples=NUM_SAMPLES,
        steps=1_300,
        n_projections=400,
        device=DEVICE,
        show_progress=True,
    )


if __name__ == "__main__":
    # from root dir: python -m results.generate_synthetic_dataset
    main()
