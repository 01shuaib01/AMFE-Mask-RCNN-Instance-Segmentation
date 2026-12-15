# AMFE-Enhanced Mask R-CNN for COCO Instance Segmentation

This repository contains the implementation scaffold for the AMFE-enhanced
Mask R-CNN experiments described in the associated research paper.

## Method

- Detector/segmenter: Mask R-CNN
- Backbone: ResNet-50 with Feature Pyramid Network (FPN)
- Classes: 80 COCO categories plus background (81 model outputs)
- AMFE: depthwise local 3x3 branch, depthwise dilated 3x3 context branch
  (dilation 2), 1x1 fusion + BatchNorm + ReLU, and a learnable residual scale
  (`gamma`).
- AMFE is applied to FPN feature levels `"0"` and `"1"`.

## Dataset

Download COCO 2017 separately. This repository does not redistribute COCO.

Expected layout:

```text
coco2017/
├── train2017/
├── val2017/
└── annotations/
    ├── instances_train2017.json
    └── instances_val2017.json
```

The reported full validation evaluation used 5,000 validation images.
The dataset loader excludes `iscrowd=1` annotations for training targets.

## Environment

The experiments were run with PyTorch 2.7.0a0, torchvision 0.22.0a0,
CUDA 12.8, and an NVIDIA B200 MIG 1g.45gb environment. Exact package
availability may depend on the target CUDA environment.

Install dependencies:

```bash
pip install -r requirements.txt
```

Install a PyTorch/torchvision build compatible with your CUDA version
according to the official PyTorch installation instructions.

## Training

Both matched experiments continued from the same original 10-epoch
Mask R-CNN checkpoint. Supply that checkpoint as `--initial-checkpoint`.

Baseline:

```bash
python -m training.train \
  --mode baseline \
  --train-images /path/to/coco2017/train2017 \
  --train-annotations /path/to/coco2017/annotations/instances_train2017.json \
  --initial-checkpoint /path/to/original_baseline_checkpoint.pth \
  --output-dir checkpoints/matched_baseline \
  --epochs 12 --batch-size 2 --workers 2
```

AMFE:

```bash
python -m training.train \
  --mode amfe \
  --train-images /path/to/coco2017/train2017 \
  --train-annotations /path/to/coco2017/annotations/instances_train2017.json \
  --initial-checkpoint /path/to/original_baseline_checkpoint.pth \
  --output-dir checkpoints/amfe \
  --epochs 12 --batch-size 2 --workers 2
```

Training settings used: SGD, learning rate 0.005, momentum 0.9,
weight decay 0.0001, StepLR step size 3, gamma 0.1.

**Reproducibility note:** The code in this repository is organized from the
research notebooks. Before claiming exact end-to-end reproduction, verify
the installed library versions, checkpoint initialization, and all command
arguments against the archived experiment environment.

## Evaluation

Baseline:

```bash
python -m evaluation.evaluate_coco \
  --mode baseline \
  --images /path/to/coco2017/val2017 \
  --annotations /path/to/coco2017/annotations/instances_val2017.json \
  --checkpoint /path/to/matched_baseline/best_model.pth \
  --output-dir results/baseline
```

AMFE:

```bash
python -m evaluation.evaluate_coco \
  --mode amfe \
  --images /path/to/coco2017/val2017 \
  --annotations /path/to/coco2017/annotations/instances_val2017.json \
  --checkpoint /path/to/amfe/best_model.pth \
  --output-dir results/amfe
```

Evaluation uses official `pycocotools.COCOeval` for bounding boxes and
instance masks.

## Reported results

The archived matched comparison reported:

| Metric | Matched baseline | AMFE (P0 + P1) |
|---|---:|---:|
| Mask AP | 30.7648 | 31.0345 |
| Mask AP50 | 50.5822 | 50.7671 |
| Mask AP75 | 32.2533 | 32.7576 |
| BBox AP | 34.0877 | 34.4597 |

Values are percentages. The AMFE gains are modest; small-object mask AP
decreased slightly in the reported full validation evaluation.

## Repository contents

- `models/`: AMFE module and model constructors
- `datasets/`: COCO instance-segmentation dataset
- `training/`: training entry point
- `evaluation/`: official COCO evaluation entry point

## Citation

Add the final paper citation to `CITATION.cff` after the paper is accepted
or published. Do not cite this repository as an archival release until a
versioned release has been created.
