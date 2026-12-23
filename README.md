<div align="center">

<h1>🍁 Stealthy in Semantics, Antagonistic in Space:<br>Attacking Visible-Infrared Object Detectors<br>via Object-Level Misalignment</h1>

🎉 **Accepted at AAAI 2027 (Oral)** 🎉

[📄 **Paper**](https://arxiv.org/abs/2609.18133) | [📑 **PDF**](https://arxiv.org/pdf/2609.18133) | [💻 **Code**](train_camoshift.py) | [📝 **Citation**](#-citation)

[![arXiv 2609.18133](https://img.shields.io/badge/arXiv-2609.18133-B31B1B?style=flat-square&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2609.18133)
[![PyTorch 2.0.0](https://img.shields.io/badge/PyTorch-2.0.0-EE4C2C?style=flat-square&logo=pytorch)](https://pytorch.org/)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python)](https://www.python.org/)
[![CUDA 11.8](https://img.shields.io/badge/CUDA-11.8-76B900?style=flat-square&logo=nvidia)](docs/SETUP.md#reference-environment)

</div>

---

## 📰 News

- **Dec 2026** · 🏆 CamoShift has been selected for an **Oral Presentation at AAAI 2027**!
- **Dec 2026** · 🚀 Our code is now available!
- **Dec 2026** · 🎉 CamoShift has been accepted at **AAAI 2027**!

## 📖 Overview

<div align="center">
  <img src="assets/figures/framework.png" alt="CamoShift framework with semantic camouflage, object-level spatial decoupling and harmonic adversarial loss." width="100%">
</div>
<br>

CamoShift learns a visible camouflage patch and estimates its infrared appearance. For each vehicle, it then predicts an offset and moves the infrared signature while keeping the visible position fixed. A harmonic loss balances detection and appearance during joint training.

## 💡 Motivation

<div align="center">
  <img src="assets/figures/motivation.png" alt="Comparison of appearance changes and infrared displacement across visible and infrared views." width="620">
</div>

**(a)** Single-modal attacks alter visible textures but leave infrared cues intact.<br>
**(b)** Existing cross-modal attacks often rely on conspicuous patterns and preserve spatial alignment between RGB and infrared features.<br>
**(c)** CamoShift combines semantic camouflage with object-level spatial decoupling to disrupt cross-modal fusion while maintaining visual stealth.

---

## 📂 Datasets and Models

This release supports **DroneVehicle + COMO**.

### Datasets

| Dataset | Download | Use |
| --- | --- | --- |
| [**DroneVehicle**](https://github.com/VisDrone/DroneVehicle) | [COMO archive](https://pan.baidu.com/s/1V4A8cqIOd2-srhixmzo6Rg?pwd=1234) (`1234`) | Training and evaluation |
| [**CDUPatch**](https://doi.org/10.1145/3746027.3755188) | [Calibration images](https://github.com/Jiahuan-Long/CDUpatch/tree/main/vis2infra/datasets/gradient_images) | RGB-to-IR adapter |
| [**M3FD**](https://github.com/JinyuanLiu-CV/TarDAL) | [Google Drive](https://drive.google.com/drive/folders/1H-oO7bgRuVFYDcMGvxstT1nmy0WF_Y_6?usp=sharing) | Reference |
| [**LLVIP**](https://bupt-ai-cz.github.io/LLVIP/) | [Dataset access](https://github.com/bupt-ai-cz/LLVIP/blob/main/download_dataset.md) | Reference |
| **VEDAI** | [GREYC](https://downloads.greyc.fr/vedai/) | Reference |

### Models

| Model | Download | Use |
| --- | --- | --- |
| [**COMO**](https://github.com/luluyuu/COMO) | [DroneVehicle checkpoint](https://github.com/luluyuu/COMO/blob/main/checkpoints/DroneVehicle-best.pt) | Detection |
| [**Big LaMa**](https://github.com/advimman/lama) | [big-lama.zip](https://huggingface.co/smartywu/big-lama/resolve/main/big-lama.zip) | Infrared inpainting |
| [**YOLOv8**](https://github.com/ultralytics/ultralytics) | [COCO weights](https://huggingface.co/Ultralytics/YOLOv8/tree/main) | Reference |
| [**C²Former**](https://github.com/yuanmaoxun/C2Former) | [Pretrained backbone](https://github.com/yuanmaoxun/C2Former/blob/main/pretrain_weights/resnet50-2stream.pth) | Reference |

---

## ⚙️ Quick start

See the [installation guide](docs/SETUP.md) for GPU setup. To run the CPU checks, use Python 3.11.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/check_setup.py --stage core
python -m unittest discover -s tests -v
```

---

## 🚀 Training

### 1. Verify the image pairs

Set the dataset and model paths in [config.yaml](config.yaml).

```bash
python scripts/build_manifests.py --config config.yaml --splits train val test
```

### 2. Train the RGB-to-IR adapter

We use calibration data from CDUPatch.

```bash
python train_adapter.py --config config.yaml --cdupatch-dir data/CDUPatch/gradient_images
```

### 3. Jointly train the patch and offset head

CamoShift trains the patch and offset head with **Adam for 50 epochs**.

Place your style image in `assets/styles/` and name it `style_1.png`.

```bash
python train_camoshift.py --config config.yaml --ablation-preset full
```

---

## 🧪 Evaluation

```bash
python evaluate.py --checkpoint runs/paper_full/checkpoints/camoshift_epoch_050.pth
```

---

## 📝 Citation

```bibtex
@misc{zhu2026stealthysemanticsantagonisticspace,
  title         = {Stealthy in Semantics, Antagonistic in Space: Attacking
                   Visible-Infrared Object Detectors via Object-Level Misalignment},
  author        = {Yueqi Zhu and Qi Ming and Guo Cheng and Yongkang Zhang and
                   Feiran Liu and Juan Fang and Jiahuan Zhou and Jiangmeng Li and
                   Yuhan Zhang},
  year          = {2026},
  eprint        = {2609.18133},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2609.18133},
  note          = {Accepted at AAAI 2027}
}
```

## 🙏 Acknowledgements

Congratulations to the entire CamoShift team on the AAAI 2027 acceptance! We thank the teams behind the [datasets](#datasets), [models](#models) and [LPIPS](https://github.com/richzhang/PerceptualSimilarity). Please cite the projects you use.

CamoShift is intended for controlled, authorized robustness experiments.
