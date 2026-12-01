# Why Invariance is Not Enough for Biomedical Domain Generalization and How to Fix It

<p align="center">
  <a href="https://arxiv.org/abs/2604.02564"><img src="https://img.shields.io/badge/arXiv-2604.02564-b31b1b.svg" alt="arXiv"></a>
  <a href="https://github.com/sebodiaz/MaskGen/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT"></a>
</p>

<p align="center">
  <img src="media/teaser.png" alt="Teaser figure"/>
</p>

**MaskGen** is a simple, theoretically grounded approach to domain generalization in 3D biomedical image segmentation: it concatenates frozen, domain-stable foundation-model features ([anatomix](https://github.com/neel-dey/anatomix)) to the scan and randomly masks input channels during training, so the network cannot ignore the stable features. It needs no domain labels and no test-time adaptation.

This is the reference implementation for our NeurIPS 2026 paper. It can be used on its own (`main.py`) or as a trainer for [nnU-Net](#nnu-net).

### MaskGen in a nutshell

Given a standard PyTorch training loop, MaskGen only adds the highlighted lines: load a frozen feature extractor, concatenate its features to the image, and randomly mask whole input channels during training (Fig. 2 of the paper).

<p align="center">
  <img src="media/pseudocode.png" alt="MaskGen pseudocode: a frozen feature extractor's features are concatenated to the images and input channels are masked with dropout3d before the trainable network" width="640"/>
</p>

In this repository, these lines are in `main.py` (training loop) and `nnunet_trainers/nnUNetTrainerMaskGen.py` (nnU-Net).

If you have any questions about the paper, please contact `sdd@mit.edu`. If you encounter issues with the repo, please open an issue. Thanks!

## Table of Contents
- [Citation](#citation)
- [Requirements](#requirements)
- [Setup](#setup)
- [Dataset Setup](#dataset-setup)
- [Usage](#usage)
- [nnU-Net](#nnu-net)
- [Code Organization](#code-organization)
- [File Structure](#file-structure)


## Citation
If you find this work useful, please cite:
```bibtex
@inproceedings{diaz2026maskgen,
  title     = {Why Invariance is Not Enough for Biomedical Domain
               Generalization and How to Fix It},
  author    = {Diaz, Sebo and Golland, Polina and
               Adalsteinsson, Elfar and Dey, Neel},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026},
  url       = {https://arxiv.org/abs/2604.02564}
}
```


## Requirements
- Python 3.10+ and PyTorch 2.11+; see `pyproject.toml` for the full list. (Avoid PyTorch 2.9.0, which has slow 3D convolutions.)
- Training runs on CUDA (recommended), Apple-silicon (MPS) or CPU; `--device auto` picks the best available.
- [Weights & Biases](https://wandb.ai) logging is optional (see Setup).

## Setup

We use [`uv`](https://docs.astral.sh/uv/) to manage dependencies. To get started:

1. **Install `uv`** (if you don't have it already):
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

2. **Clone the repository and install dependencies:**
   ```bash
   git clone https://github.com/sebodiaz/MaskGen.git && cd MaskGen
   uv sync
   ```

   This will create a virtual environment and install all dependencies specified in `pyproject.toml`.

3. **Feature extractor**: the pretrained [anatomix](https://github.com/neel-dey/anatomix) weights ship with this repository at `pretrained/anatomix.pth`. If they are missing, download them from the repository's main folder:
    ```bash
    wget -O pretrained/anatomix.pth https://raw.githubusercontent.com/neel-dey/anatomix/main/model-weights/anatomix.pth
    ```
    Use `--anatomix_path` to point to another location.

4. (*Optional*) **Weights & Biases logging**: install the extra and log in. Runs are then logged automatically; pass `--no_wandb` to turn logging off for a run.
   ```bash
   uv sync --extra wandb
   uv run wandb login
   ```

You can now launch training runs with `uv run main.py` (see [Usage](#usage)).

## Dataset Setup

Organize your dataset in the following [nnUNet-style](https://github.com/MIC-DKFZ/nnUNet/blob/master/documentation/dataset_format.md) directory structure and pass the root path via `--data_dir`:

```
/path/to/your/dataset/
├── imagesTr/
│   ├── subject001_0000.nii.gz
│   ├── subject002_0000.nii.gz
│   └── ...
├── labelsTr/
│   ├── subject001.nii.gz
│   ├── subject002.nii.gz
│   └── ...
├── imagesVal/         # optional
│   ├── subject050_0000.nii.gz
│   └── ...
├── labelsVal/         # optional
│   ├── subject050.nii.gz
│   └── ...
├── imagesTs/          # optional
│   └── ...
├── labelsTs/          # optional
│   └── ...
└── dataset.json       # optional, nnUNet-style; provides the class labels
```

**Naming convention:**
- **Images** use the nnUNet channel suffix: `<subject>_0000.nii.gz` (use `_0000` for single-channel volumes).
- **Labels** match by subject name without the channel suffix: `<subject>.nii.gz`.
- Only single-channel inputs are currently supported; if `_0001`, `_0002`, ... files are present, only `_0000` is used.
- Subject names can be arbitrary but must be consistent between images and labels.

**Classes:** labels must be the integers `0..N-1`, with `0` as background. Class names come from, in order of precedence:
1. `--class_mapping`, as a JSON string (`'{"background": 0, "tumor": 1}'`) or a path to a JSON file;
2. the preset of a paper dataset selected with `--dataset` (`brats`, `amos`, `hvsmr`, `cow`, `prostate`, `pancreas`);
3. the `labels` entry of `dataset.json` in `--data_dir`, as in an [nnUNet raw dataset](https://github.com/MIC-DKFZ/nnUNet/blob/master/documentation/dataset_format.md#datasetjson).

**Notes:**
- An existing nnUNet raw dataset (`imagesTr/`, `labelsTr/`, `imagesTs/`, `dataset.json`) works as-is.
- If `imagesVal/` is not present, a random `--val_fraction` (default 0.2) of the training subjects is held out for validation.
- If `imagesTs/` and `labelsTs/` are not present, the test split is skipped.
- `--spacing` and `--crop_size` default to the dataset preset, or to `1 1 1` mm and `128 128 128` for custom datasets.
- Data is automatically resampled to the target spacing specified by `--spacing` (or the dataset default). Resampled volumes are cached on disk so this only happens once.

### Custom Splits via CSV

Instead of relying on the directory structure for splits, you can provide a CSV file via `--split_csv` to explicitly assign subjects to train/val/test with their image and label paths:

```csv
image,label,split
/path/to/subject001_0000.nii.gz,/path/to/subject001.nii.gz,train
/path/to/subject002_0000.nii.gz,/path/to/subject002.nii.gz,train
/path/to/subject050_0000.nii.gz,/path/to/subject050.nii.gz,val
/path/to/subject060_0000.nii.gz,/path/to/subject060.nii.gz,test
```

This requires `--data_dir` to be set (used for storing resampled volumes).

## Usage
Below are some examples on how to launch a training run using `uv`. The specific arguments are examples of what you _could_ run. See `options.py` for more flexibility / customizability.

```bash
uv run main.py \
    --run_name maskgen_hvsmr \
    --data_dir /path/to/your/dataset \
    --dataset hvsmr \
    --method maskgen \
    --masking_rate 0.75 \
    --max_steps 250_000 \
    --eval_interval 1_000
```

To train on your own data, leave out `--dataset` and describe the classes in `dataset.json` or with `--class_mapping`:

```bash
uv run main.py \
    --run_name maskgen_mydata \
    --data_dir /path/to/your/dataset \
    --method maskgen \
    --spacing 1.0 1.0 1.0 \
    --crop_size 128 128 128
```

Use `--method erm` for the baseline without MaskGen. To continue an interrupted run, repeat the command with `--resume`; the experiment settings are restored from `latest.pth`, while machine-specific options such as `--device` and `--data_dir` are taken from the new command.

Additionally, if you want to train in the "few-shot" regime, use the `--num_subjects` and `--max_steps` flags:

```bash
uv run main.py \
    --run_name maskgen_hvsmr_fewshot \
    --data_dir /path/to/your/dataset \
    --dataset hvsmr \
    --method maskgen \
    --masking_rate 0.75 \
    --num_subjects 5 \
    --max_steps 40_000
```

The `--num_subjects` flag limits training to only N randomly selected subjects. You can also provide a CSV for explicit split control:

```bash
uv run main.py \
    --run_name maskgen_hvsmr_fewshot \
    --data_dir /path/to/your/dataset \
    --dataset hvsmr \
    --method maskgen \
    --masking_rate 0.75 \
    --num_subjects 5 \
    --max_steps 40_000 \
    --split_csv /path/to/splits.csv
```

## nnU-Net

MaskGen is also available as an [nnU-Net v2](https://github.com/MIC-DKFZ/nnUNet) trainer, so it can be used with nnU-Net's automatic planning, preprocessing, training and inference. The trainer only changes the network: the frozen anatomix features are concatenated to the image and channels are masked during training, before nnU-Net's standard U-Net.

1. **Install nnU-Net** (version 2.8 or later) alongside this repository, and set up nnU-Net's [paths](https://github.com/MIC-DKFZ/nnUNet/blob/master/documentation/setting_up_paths.md) as usual:
   ```bash
   uv sync --extra nnunet
   ```

2. **Point nnU-Net to the MaskGen trainer**:
   ```bash
   export nnUNet_extTrainer=/path/to/MaskGen/nnunet_trainers
   ```

3. **Plan, preprocess and train** with `-tr nnUNetTrainerMaskGen`:
   ```bash
   uv run nnUNetv2_plan_and_preprocess -d DATASET_ID -c 3d_fullres --verify_dataset_integrity
   uv run nnUNetv2_train DATASET_ID 3d_fullres FOLD -tr nnUNetTrainerMaskGen
   ```

4. **Predict** exactly as with any nnU-Net model:
   ```bash
   uv run nnUNetv2_predict -i INPUT_FOLDER -o OUTPUT_FOLDER -d DATASET_ID -c 3d_fullres -f FOLD -tr nnUNetTrainerMaskGen
   ```

**Trainers:** `nnUNetTrainerMaskGen` uses the paper's masking rate of 0.75. `nnUNetTrainerMaskGen_mr50` and `nnUNetTrainerMaskGen_mr90` use 0.5 and 0.9, and `nnUNetTrainerMaskGen_mr0` uses the anatomix features without masking.

**Notes:**
- Only 3D configurations are supported (`3d_fullres`, `3d_lowres`, `3d_cascade_fullres`), since anatomix is a 3D network.
- anatomix is applied to the first input channel; any other channels are passed to the U-Net unchanged.
- Each patch is rescaled to [0, 1] before anatomix, because nnU-Net's inputs are z-scored (MR) or normalized HU (CT).
- The anatomix weights are read from `pretrained/anatomix.pth`; set `MASKGEN_ANATOMIX_PATH` to use another location.

## Code Organization
When a training run is launched, a folder is created in a `./runs/` directory (change it with `--save_dir`). For example, if you launch a run with the name `maskgen_hvsmr`, the run directory would be `./runs/maskgen_hvsmr`. In this directory, three files are created throughout training: `best.pth`, `latest.pth`, and `val_history.json`. After training, the checkpoint with the best validation Dice (`best.pth`) is evaluated on the test split, and the results are written to `test_results.csv` (per class) and `test_per_subject.csv`.

## File Structure
```
MaskGen/
├── README.md
├── LICENSE
├── pyproject.toml          # project dependencies (uv.lock pins exact versions)
├── media/                  # teaser and pseudocode figures
├── pretrained/
│   └── anatomix.pth        # frozen anatomix feature extractor weights
├── main.py                 # entry point — training, validation, and testing
├── options.py              # argument parsing and run configuration
├── nnunet_trainers/
│   └── nnUNetTrainerMaskGen.py  # MaskGen trainers for nnU-Net v2
├── src/
│   ├── augmentations.py    # MONAI-based augmentation pipeline
│   ├── data.py             # data processing: train, val, test splits
│   ├── losses.py           # loss function definitions
│   ├── misc.py             # utility functions (checkpointing, logging, etc.)
│   └── network.py          # U-Net architecture
└── runs/
    └── <run_name>/
        ├── best.pth
        ├── latest.pth
        ├── val_history.json
        ├── test_results.csv
        └── test_per_subject.csv
```
