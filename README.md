# SCBS-Net: A Spatiotemporal Complex Background Suppression Network for Multi-Frame Infrared Small Target Detection

PyTorch implementation of **SCBS-Net** for pixel-level small target detection in infrared image sequences. The network takes five consecutive grayscale frames and predicts a target probability map for the final frame.

## Overview

![SCBS-Net architecture](assets/architecture.png)

- **Temporal Contrast Background Suppression (TCBS).** Confidence gating adjusts the contribution of temporal median contrast using local background residuals and preserves information from the original frames.
- **Three-Scale Temporal Variation-Guided Fusion (TVGF).** Parallel local temporal convolution and recurrent accumulation branches capture adjacent-frame variations and integrate temporal information across the input window, respectively. At each scale, normalized temporal variance guides a learnable gate that adjusts the contribution of each branch at each spatial location.
- **Gated Final-Frame Detail Compensation (GFDC).** Gated skip connections fuse same-scale temporal features during upsampling. Features from the original final frame compensate for target details, and gradients from that frame guide residual refinement of the prediction.
- **Background-Aware Training.** The objective combines balanced pixel classification, region overlap, and boundary supervision with two auxiliary prediction heads.

---

## Main Results

| Dataset | Evaluation sequences | Evaluated frames | Precision ↑ | Recall ↑ | IoU ↑ | F₁ ↑ |
|---|---:|---:|---:|---:|---:|---:|
| TSIRMT | 60 | 5,760 | 0.7685 | 0.7185 | 0.5907 | 0.7427 |
| NUDT-MIRSDT | 36 | 3,456 | 0.8224 | 0.8921 | 0.7480 | 0.8558 |

Evaluation uses five-frame windows with stride 1 on the `val` split. The first four frames in each sequence provide temporal context. Predictions are converted to 8-bit probability maps and thresholded at 128. Precision, Recall, IoU, and F₁ are computed from pixel counts accumulated across the entire split.

---

## Pretrained Checkpoints

| Checkpoint | Training dataset | Selected epoch |
|---|---|---:|
| [`checkpoints/scbs_net_tsirmt.pt`](checkpoints/scbs_net_tsirmt.pt) | TSIRMT | 42 |
| [`checkpoints/scbs_net_nudt_mirsdt.pt`](checkpoints/scbs_net_nudt_mirsdt.pt) | NUDT-MIRSDT | 46 |

Both checkpoints use a base width of 16 and five input frames at 256 × 256 pixels. Checkpoints are selected by mean validation IoU.

---

## Installation

From the repository directory:

```bash
conda create -n scbs-net python=3.12 -y
conda activate scbs-net
python -m pip install -r requirements.txt
```

The experiments use Python 3.12, PyTorch 2.6.0 with CUDA 12.4, and an NVIDIA GeForce RTX 4060. For the matching CUDA build, install PyTorch with `python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124` before installing the requirements.

---

## Dataset Preparation

Use [TSIRMT](https://doi.org/10.1109/tgrs.2024.3502663) and [NUDT-MIRSDT](https://doi.org/10.1109/tnnls.2023.3331004). Pass the dataset root to the training and evaluation scripts with `--data`.

**TSIRMT**

```text
dataset/TSIRMT/<split>/
├── images/<sequence>/<frame>.png
└── masks/<sequence>/<frame>.png
```

**NUDT-MIRSDT**

```text
dataset/NUDT-MIRSDT/<split>/Sequence*/
├── images/<frame>.png
└── masks/<frame>.png
```

Match each image and mask by frame stem. Frames are read in numeric order, resized to 256 × 256 pixels, and normalized to [0, 1]. Each window uses the mask of its final frame as the target.

---

## Evaluation

```bash
python evaluate.py --data dataset/TSIRMT --checkpoint checkpoints/scbs_net_tsirmt.pt
python evaluate.py --data dataset/NUDT-MIRSDT --checkpoint checkpoints/scbs_net_nudt_mirsdt.pt
```

Use `--save-dir outputs/tsirmt` to export the probability PNGs alongside a metrics report. To evaluate a checkpoint trained below, set `--checkpoint` to the corresponding `runs/<dataset>/best.pt`.

---

## Training

```bash
python train.py --dataset tsirmt --data dataset/TSIRMT --epochs 100 --batch-size 4 --frames 5 --resize 256 --stride 5 --base 16 --amp --out runs/tsirmt
python train.py --dataset nudt --data dataset/NUDT-MIRSDT --epochs 100 --batch-size 4 --frames 5 --resize 256 --stride 5 --base 16 --amp --out runs/nudt_mirsdt
```

Training writes `best.pt`, `last.pt`, and `history.json` under the run directory. The classification, region, and boundary weights are 0.45, 0.50, and 0.05. The first and second auxiliary loss weights are 0.20 and 0.10, respectively. Use `--bce-weight`, `--tversky-weight`, `--boundary-weight`, `--aux-weight`, and `--aux2-weight` to test other weight combinations.

---

## Single-Sequence Demo

Give the script a directory of consecutive grayscale frames. It writes one probability PNG per input window, named after that window's final frame.

```bash
python demo.py --sequence-dir dataset/TSIRMT/val/images/00002 --checkpoint checkpoints/scbs_net_tsirmt.pt --output-dir outputs/demo
```

---

## Verification

```bash
python tests/test_smoke.py
```

## Repository Structure

```text
SCBS-Net/
├── assets/
│   └── architecture.png
├── checkpoints/
│   ├── scbs_net_tsirmt.pt
│   └── scbs_net_nudt_mirsdt.pt
├── splits/
│   ├── TSIRMT/
│   └── NUDT-MIRSDT/
├── tests/
│   └── test_smoke.py
├── data.py
├── demo.py
├── evaluate.py
├── inference.py
├── losses.py
├── model.py
├── train.py
├── README.md
└── requirements.txt
```

---

## Citation

**SCBS-Net: A Spatiotemporal Complex Background Suppression Network for Multi-Frame Infrared Small Target Detection.**
