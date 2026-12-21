# Setting up CamoShift

This guide covers **DroneVehicle + COMO**. For a full run, prepare [DroneVehicle](../README.md#datasets), [COMO](#como) and [Big LaMa](#lama). The CPU checks use synthetic inputs.
Run commands from the repository root. Paths below match [config.yaml](../config.yaml).
If you already have the data or models elsewhere, edit those paths in a local copy
and pass `--config` to each command that reads it.

| Goal | Inputs to prepare | Check |
| --- | --- | --- |
| CPU tests | Python packages only | `--stage core` |
| Fit the RGB-to-IR adapter | CDUPatch gradients or paired DroneVehicle train and validation images | `--stage adapter` |
| [Train the full model](PROTOCOL.md#training-and-ablations) | Train data, COMO, adapter, LaMa and style image | `--stage train` |
| [Evaluate the full model](PROTOCOL.md#evaluation-protocol) | Selected split, COMO, adapter, LaMa and a trained CamoShift checkpoint | `--stage eval --checkpoint FILE` |

## 1. Install the core packages

Create a fresh Python 3.11 environment. The examples use Bash.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

**For full experiments**, install the PyTorch pair before the other requirements.
The [CUDA 11.8 wheels](https://pytorch.org/get-started/previous-versions/#v200)
below match the Linux x86-64 extensions described by COMO. For CPU tests or
adapter fitting alone, skip this block.

```bash
python -m pip install torch==2.0.0 torchvision==0.15.1 --index-url https://download.pytorch.org/whl/cu118
```

Install the [core requirements](../requirements.txt) and run the tests.

```bash
python -m pip install -r requirements.txt
python scripts/check_setup.py --stage core
python -m unittest discover -s tests -v
```

The core check imports the Python dependencies and runs small CPU examples of
NMS and RoIAlign. Errors involving missing operators usually mean the installed
PyTorch and torchvision binaries need matching versions and CPU or CUDA builds.

## 2. Prepare paired data

Download the [DroneVehicle archive prepared by the COMO authors](https://pan.baidu.com/s/1V4A8cqIOd2-srhixmzo6Rg?pwd=1234) (code `1234`) for the layout below. Follow the provider's access and citation instructions.

The [original DroneVehicle release](https://github.com/VisDrone/DroneVehicle#dataset) also provides [train](https://pan.baidu.com/s/1ptZCJ1mKYqFnMnsgqEyoGg) (`ngar`), [validation](https://pan.baidu.com/s/1e6e9mESZecpME4IEdU8t3Q) (`jnj6`) and [test](https://pan.baidu.com/s/1JlXO4jEUQgkR1Vco1hfKhg) (`tqwc`) separately. If you start from these splits, convert the oriented annotations to axis-aligned YOLO labels before building manifests. If you crop the white border, adjust the box coordinates before normalization. The manifest builder checks prepared labels and image pairs.

### Paired layout

CamoShift reads one YOLO text file per RGB/IR pair. Preserve the original training,
validation and test splits and keep both views aligned.

For each required split (`train`, `val`, `test`), match filenames by stem as in
this training example.

```text
data/DroneVehicle/
├── visible/train/00001.jpg
├── infrared/train/00001.jpg
└── labels/train/00001.txt
```

Each nonempty label line has five fields, `class_id cx cy width height`, with
coordinates normalized to the image in the pair. The default IDs are 0 car,
1 freight car, 2 truck, 3 bus and 4 van. Verify this order against the label
files, especially when using a different conversion of the dataset.

### Verify the pairs

Build the three manifests once from the repository root and inspect the counts and exclusions.

```bash
python scripts/build_manifests.py --config config.yaml --splits train val test
```

The default `data.manifests` block in `config.yaml` reads these files. Edit the paths if you chose a different output directory.

```yaml
  manifests:
    train: manifests/train.json
    val: manifests/val.json
    test: manifests/test.json
```

A `null` entry enables direct directory scanning for that split. The evaluation flag
`--manifest` overrides the configured path. Manifests contain local paths, so
regenerate them after moving the dataset.

## 3. Supply or fit the adapter

CamoShift uses the pixelwise RGB-to-IR mapping from [CDUPatch](https://doi.org/10.1145/3746027.3755188) (Long et al., ACM MM 2025). Our [adapter](../camoshift/models/adapter.py) maps three RGB values through two hidden layers of width 16 to a single infrared intensity. The [upstream implementation](https://github.com/Jiahuan-Long/CDUpatch/blob/main/vis2infra/RGB2infra_trainingwithtorch.py) uses width 64 and has a different state dictionary. Train a compatible adapter locally with **one** of the following options.

### CDUPatch gradients

Download only the `vis/` and `infra/` folders from the authors’ [gradient images](https://github.com/Jiahuan-Long/CDUpatch/tree/main/vis2infra/datasets/gradient_images). Keep the images in `data/CDUPatch/gradient_images/{vis,infra}/`. No detection labels or DroneVehicle manifests are needed for this step. The Bash commands below fetch just the ten pairs at a fixed revision.

```bash
(
  set -eu
  dest=data/CDUPatch/gradient_images
  url=https://raw.githubusercontent.com/Jiahuan-Long/CDUpatch/0418d7d967ba0d1b73203d3882aa725a2debb187/vis2infra/datasets/gradient_images
  mkdir -p "$dest/vis" "$dest/infra"
  for id in {1..10}; do
    ext=png
    if [ "$id" = 10 ]; then ext=jpg; fi
    curl -fLsS --retry 3 "$url/vis/$id.$ext" -o "$dest/vis/$id.$ext"
    curl -fLsS --retry 3 "$url/infra/$id.png" -o "$dest/infra/$id.png"
  done
)
python scripts/check_setup.py --stage adapter --cdupatch-dir data/CDUPatch/gradient_images
python train_adapter.py --config config.yaml --cdupatch-dir data/CDUPatch/gradient_images
```

The loader pairs files by stem, including `vis/10.jpg` with `infra/10.png`. It resizes each view to 500 × 500 and splits aligned **pixels** 80/20 with split seed 42. Both splits therefore contain pixels from the same images. The fit uses mean squared error, Adam at 0.0001, 2,048 pixels per batch and 20 epochs. These defaults can be adjusted with `--lr`, `--batch-size` and `--epochs`.

### DroneVehicle pairs

The DroneVehicle adapter uses the training split for fitting and the validation split for checkpoint selection. Follow [Verify the pairs](#verify-the-pairs) first.

```bash
python scripts/check_setup.py --stage adapter
python train_adapter.py --config config.yaml
```

This route uses Adam at 0.01 for 20 epochs, 16 pairs per batch and up to 5,000 aligned pixels per batch. It uses the existing image-level train and validation splits.

### Local checkpoints

Both routes write the lowest-validation-MSE model to `adapter.save_path` (default `weights/adapter.pth`), plus `adapter_last.pth` and `adapter_history.json` alongside it. The history records the data source. Keep separate output directories when comparing fits, for example `--save-path weights/gradients/adapter.pth`. Set `adapter.weights_path` to the chosen file for both training and evaluation. If you already have a compatible local state dictionary, you can skip fitting. All weights stay outside version control.

## 4. Set up the external models

COMO and LaMa run in the same Python process as CamoShift. Obtain their code
and weights separately from trusted sources. For the default paths, start with
the [COMO](https://github.com/luluyuu/COMO) and [LaMa](https://github.com/advimman/lama)
source trees.

```bash
git clone https://github.com/luluyuu/COMO.git external/como
git clone https://github.com/advimman/lama.git external/lama
```

Install the additional Python packages in the active environment. The following
commands give a starting point for Python 3.11 on Linux. The
[COMO dependency list](https://github.com/luluyuu/COMO/blob/main/requirements.txt)
provides the Transformers version. Check for conflicts before installing the
CUDA extensions.

```bash
python -m pip install -c requirements.txt einops==0.8.1 transformers==4.41.2 \
  matplotlib==3.7.5 pandas==2.3.3 seaborn==0.13.2
python -m pip install -c requirements.txt pytorch-lightning==2.3.3 webdataset==1.0.2 \
  albumentations==0.5.2 imgaug==0.4.0 scikit-image==0.26.0 scikit-learn==1.8.0 \
  easydict==1.13 hydra-core==1.3.2 opencv-python-headless==4.11.0.86
python -m pip check
```

### COMO

The [COMO instructions](https://github.com/luluyuu/COMO#-requirements) require
two compiled extensions and three changes to the installed Mamba package.
For **Linux x86-64, Python 3.11, PyTorch 2.0.0+cu118 and C++11 ABI off**, run the
following commands in the active virtual environment. The wheel hashes come from
[COMO's dependency list](https://github.com/luluyuu/COMO/blob/1b8ef3ba4e22e60c374de2ba603fe59fb5e819d4/requirements.txt).
COMO stores the causal convolution wheel in Git LFS. The Mamba wheel comes from
[the upstream release](https://github.com/state-spaces/mamba/releases/tag/v1.2.0.post1).

```bash
(
  set -eu
  python - <<'PYTHON'
import platform
import sys
import torch

assert sys.prefix != sys.base_prefix and sys.version_info[:2] == (3, 11)
assert platform.system() == "Linux" and platform.machine() == "x86_64"
assert torch.__version__ == "2.0.0+cu118" and not torch._C._GLIBCXX_USE_CXX11_ABI
PYTHON
  mkdir -p external/wheels
  cd external/wheels
  suffix=cu118torch2.0cxx11abiFALSE-cp311-cp311-linux_x86_64.whl
  conv="causal_conv1d-1.1.1+$suffix"
  mamba="mamba_ssm-1.2.0.post1+$suffix"
  curl -fLsS --retry 3 "https://media.githubusercontent.com/media/luluyuu/COMO/1b8ef3ba4e22e60c374de2ba603fe59fb5e819d4/causal_conv1d-1.1.1%2B$suffix" -o "$conv"
  curl -fLsS --retry 3 "https://github.com/state-spaces/mamba/releases/download/v1.2.0.post1/mamba_ssm-1.2.0.post1%2B$suffix" -o "$mamba"
  echo "3694e0488722773c1158d6ebe804c3f743e557f3ccf8db3aada0d5d212c3c303  $conv" | sha256sum -c -
  echo "d590637276530fd5a39782b23921e9ee8c3332b819cdb3fd51ca42b90f1086c6  $mamba" | sha256sum -c -
  python -m pip install "./$conv" "./$mamba"
  target=$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')/mamba_ssm
  cp ../como/ssm/{mamba_simple.py,local_scan.py} "$target/modules/"
  cp ../como/ssm/selective_scan_interface.py "$target/ops/"
  python -m pip check
)
```

On other platforms, use compatible builds of both extensions. Reapply the three
source replacements after reinstalling Mamba. CamoShift imports the modified
`ultralytics` package directly from `victim.root`.

Set `victim.weights_path` to the [DroneVehicle detector checkpoint](https://github.com/luluyuu/COMO/blob/main/checkpoints/DroneVehicle-best.pt)
or copy it to the default location. The public detector is already trained.
The [upstream detector training instructions](https://github.com/luluyuu/COMO#-train)
are available for reference.

```bash
mkdir -p weights
cp external/como/checkpoints/DroneVehicle-best.pt weights/como.pt
```

### LaMa

Keep the full source tree, including `saicinpainting/` and `models/`.
Download [big-lama.zip](https://huggingface.co/smartywu/big-lama/resolve/main/big-lama.zip)
or use the [model folder linked by the authors](https://drive.google.com/drive/folders/1B2x7eQDgecTL0oh3LSIBDGj0fTxs6Ips?usp=sharing).
Extract the matching configuration and checkpoint
together. The expected paths are `weights/big-lama/config.yaml` and
`weights/big-lama/models/best.ckpt`. Adjust `osdm.lama_config` and
`osdm.lama_weights` if the archive adds another directory level.

The wrapper imports `saicinpainting.training.trainers.load_checkpoint` even
for inference. This imports some of LaMa's training dependencies. The
[original LaMa requirements](https://github.com/advimman/lama/blob/main/requirements.txt)
pin older versions of shared packages, including Kornia. Use the environment
below as a compatibility reference when installing the extra dependencies.

### Reference environment

This Linux environment was used for CDUPatch adapter fitting and joint training
on an RTX 4090 with [COMO at 1b8ef3b](https://github.com/luluyuu/COMO/tree/1b8ef3ba4e22e60c374de2ba603fe59fb5e819d4)
and [LaMa at 786f593](https://github.com/advimman/lama/tree/786f5936b27fb3dacd2b1ad799e4de968ea697e7).
The core requirements also support CPU tests.

| Component | Recorded versions |
| --- | --- |
| Runtime | Python 3.11.14, torch 2.0.0+cu118, torchvision 0.15.1+cu118, NumPy 1.26.4 |
| Vision and metrics | Pillow 13.0.0, Kornia 0.8.2, LPIPS 0.1.4, TorchMetrics 1.8.2, pycocotools 2.0.11 |
| Detector extensions | causal-conv1d 1.1.1, mamba-ssm 1.2.0.post1, einops 0.8.1 |
| Inpainting and configuration | pytorch-lightning 2.3.3, webdataset 1.0.2, albumentations 0.5.2, imgaug 0.4.0, scikit-image 0.26.0, easydict 1.13, hydra-core 1.3.2, OmegaConf 2.3.1 |
| Other libraries | pandas 2.3.3, seaborn 0.13.2, matplotlib 3.7.5, SciPy 1.17.1, scikit-learn 1.8.0 |

For a new experiment, record the two source revisions, the installed package
versions and the exact weights and manifests used.

## 5. Check the inputs for a run

Run the training check before starting joint optimization. After 50 epochs,
check the final checkpoint before evaluation.

```bash
python scripts/check_setup.py --stage train --config config.yaml
python scripts/check_setup.py --stage eval --config config.yaml --split test \
  --checkpoint runs/paper_full/checkpoints/camoshift_epoch_050.pth
```

Both checks import the external projects, exercise torchvision on the configured
device and read the first image pair of each selected split. The training check
also verifies `patch.style_path` and any local `attack.init_patch` file specified
in the configuration. The evaluation check expects a unified
checkpoint containing `patch_rgba` and `generator_state_dict`. A fresh checkout
does not contain trained weights. The checks catch missing files, empty files
and Git LFS pointers. They leave checkpoint deserialization and model inference
to the [training and evaluation commands](../README.md).

Training uses VGG-19 for feature losses and the default LPIPS settings use
VGG-16. Allow torchvision to download those weights on first use or prepare
the PyTorch cache in advance for offline runs. Evaluation with `--no-stealth`
skips the SSIM and LPIPS measurements.

## Additional paper resources

The following resources are for reference. The DroneVehicle + COMO workflow above requires none of them.

- **M3FD** · [TarDAL dataset downloads](https://github.com/JinyuanLiu-CV/TarDAL#download)
- **LLVIP** · [Terms](https://bupt-ai-cz.github.io/LLVIP/#license) · [Access form](https://bupt-ai-cz.github.io/LLVIP/#rsvp) · [Author links](https://github.com/bupt-ai-cz/LLVIP/blob/main/download_dataset.md)
- **VEDAI** · [GREYC image parts and devkit](https://downloads.greyc.fr/vedai/) · [512 labels](https://downloads.greyc.fr/vedai/Annotations512.tar) · [1024 labels](https://downloads.greyc.fr/vedai/Annotations1024.tar)
- **YOLOv8 and C²Former** · [Source code and pretrained models](../README.md#models)
