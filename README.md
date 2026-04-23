This repository contains the code used for Image Generation using the [Wasserstein Patch Prior](https://arxiv.org/abs/2109.12880), as well as a U-Net implementation in Torch to compare model performance when training on datasets with and without synthetic data.
It is based on Elnekave and Weiss's generative patch distribution matching ([paper](https://arxiv.org/abs/2203.11862), [repository](https://github.com/ariel415el/GPDM)) and builds upon an earlier implementation by [Moritz Piening](https://scholar.google.de/citations?user=2TTrhm0AAAAJ&hl=de&oi=ao).

Some examples showcasing the functionality of the codebase can be found in `/examples`.  
All results are based on the following three publicly available datasets which should be downloaded into `/data`
- DRIVE (available e.g. at [Kaggle](https://www.kaggle.com/datasets/zionfuo/drive2004))
- CrackForest (available e.g. at [Kaggle](https://www.kaggle.com/datasets/zionfuo/drive2004))
- WHU Building Dataset - Satellite dataset I (available on their [website](https://gpcv.whu.edu.cn/data/building_dataset.html))

To cut on data preparation and image generation time, feel free to contact me for the dataset folder and synthetic images I prepared.