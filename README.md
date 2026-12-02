# Cat vs. Dog Classification and Pet Segmentation with a Two-Headed CNN

PyTorch project on the [Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/) dataset:

- **Part 1:** a small CNN (`ClassifierCNN`, my own design within fixed limits on blocks, layers and parameters)
  trained from scratch to classify cats vs. dogs.
- **Part 2:** the same network extended with a **UNet** segmentation head that predicts a pixel mask of the pet;
  both heads are trained together ($\mathcal{L} = \mathcal{L}_{cls} + \alpha\,\mathcal{L}_{seg}$) to study whether
  segmentation helps classification.

No pretrained weights or segmentation libraries are used.

## Getting started (Google Colab)

1. Unzip the template and upload the whole `DL_P2_colab` folder to the top level of your Google Drive, so that it is
   `MyDrive/DL_P2_colab` (or change `PROJECT_ROOT` in the first code cell of every notebook).
2. Open the notebooks from Drive with Colab and choose **Runtime → Change runtime type → GPU**.
3. Run the notebooks in order:
   1. `notebooks/data_exploration.ipynb` — downloads the dataset into Drive and creates `data/splits/`
   2. `notebooks/classification.ipynb` — Part 1
   3. `notebooks/multitask_learning.ipynb` — Part 2 (finished runs are saved, so a disconnect does not lose them)

## Project layout

```text
DL_P2_colab/
├── data/                      # dataset (downloaded) and splits/ (generated)
├── notebooks/
│   ├── data_exploration.ipynb
│   ├── classification.ipynb
│   └── multitask_learning.ipynb
├── src/
│   ├── dataset.py             # datasets and preprocessing (provided)
│   ├── classification_models.py   # ClassifierCNN
│   ├── multitask_models.py    # ConvBlock, MultiTaskCNN (UNet head)
│   ├── training_config.py     # optimizer, scheduler, batch size, epochs (shared by both parts)
│   └── utils.py               # seeding, saving/loading runs, plotting helpers
├── results/                   # metrics, curves and figures (written by the notebooks)
└── checkpoints/               # best model weights (not committed)
```
