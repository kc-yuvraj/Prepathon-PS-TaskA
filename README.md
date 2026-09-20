# Prepathon-PS-TaskA
This repository contains my solution(code file, report, readme file) for Task A of Inter IIT Prepathon PS for Computer Vision Domain, IIT BHU

Task A — Solar Filament Segmentation (MAGFiLO v1.0)
Binary semantic segmentation of solar filaments in 2048×2048 H-alpha ground-based solar images. Given an input image, the model outputs a pixel-level mask identifying filament locations. Full methodology, architecture reasoning, and results are in `report.pdf`.
Final architecture: FilamentNet — a single GlobalBranch UNet (ResBlock encoder, Flash Attention bottleneck, skip-connected decoder) with heliocentric coordinate channels as additional input. A dual-branch (Global + Detail) design was the original goal but was reduced to a single branch for the baseline run due to GPU memory/time constraints — see `report.pdf` Section 5 for details.
Repo Structure
```
├── taskA\\\_final.ipynb          # Full pipeline: data loading, preprocessing, model, training, evaluation, inference
├── config.py             # Hyperparameters and settings (tile size, epochs, loss weights, etc.)
├── report.pdf            # Full technical report (architecture, experiments, results, analysis)
├── checkpoints/           # Saved model weights
└── outputs/               # Example predictions / visualisations
```
(Adjust the above to match your actual file/folder names before committing.)
How to Run
Dependencies: install requirements (PyTorch, OpenCV, NumPy — see Dependencies & Credits below for versions).
Dataset: download MAGFiLO v1.0 (COCO-style JSON annotations + H-alpha JPEG images) and set the dataset path in `config.py`.
Preprocessing: annotator polygons are merged per observation into a unified binary mask automatically at data-loading time (matched via observation stem, e.g. `20110203082634Lh`).
Training: run the training cells/script in `taska.ipynb` (or `python train.py` if extracted as a script). All hyperparameters are read from `config.py`.
Inference: load a saved checkpoint from `checkpoints/` and run the inference cells to generate a full-disk prediction from a 2048×2048 input image (tiled internally, stitched back together).
Evaluation: metrics (IoU, MultiScale IoU) are computed on the validation set as part of the training/evaluation cells — see `report.pdf` Section 7 for final numbers.
Results Summary
Metric	Value
Best Validation IoU (tile-level)	0.5702
Pixel IoU (full-disk, val set)	0.4731
MultiScale IoU (full-disk, val set)	0.4845
Model Parameters	11.75M
Training Time (20 epochs)	5.46 hours
Full breakdown, ablations, and qualitative examples: see `report.pdf`.
Dependencies & Credits
Dataset:
MAGFiLO v1.0 (Manually Annotated Ground-Based Filament Observations) — 704 H-alpha images, 8,212 annotated filaments, COCO-style JSON format (polygons, bounding boxes, spines, chirality labels).
Libraries:
PyTorch (BSD-3-Clause) — model implementation, training, `F.scaled\\\_dot\\\_product\\\_attention` (Flash Attention)
OpenCV (Apache 2.0) — image preprocessing
NumPy (BSD-3-Clause) — array operations
Pretrained checkpoints: None — all model components (encoder, bottleneck, decoder) were trained from scratch on MAGFiLO v1.0.
Key techniques referenced:
U-Net (Ronneberger et al., 2015) — encoder-decoder with skip connections
FlashAttention (Dao et al., 2022) — memory-efficient bottleneck attention via `F.scaled\\\_dot\\\_product\\\_attention`
Group Normalization (Wu & He, 2018) — used in place of BatchNorm due to small batch size
Full reference list in `report.pdf`, Section 10.
