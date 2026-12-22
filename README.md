# Solar Filament Segmentation using FilamentNet

A deep learning approach to binary semantic segmentation of solar filaments in H-alpha solar observations using the MAGFiLO v1.0 dataset.

**Inter IIT Prepathon | Computer Vision | Task A**

## Project Overview

Solar filaments are elongated, relatively thin structures visible in H-alpha observations of the Sun. Their segmentation is challenging because they often have low contrast, irregular boundaries and occupy a very small fraction of the image.

The objective of this project is to develop a deep learning model that performs pixel-level binary segmentation of solar filaments in 2048 × 2048 ground-based solar observations.

The solution uses a custom architecture named **FilamentNet**, combining hierarchical feature extraction, residual learning and global spatial attention.

## Dataset: MAGFiLO v1.0

The project uses MAGFiLO (Manually Annotated Ground-Based Filament Observations) v1.0.

Key dataset characteristics:

- 704 H-alpha images of size 2048 × 2048 pixels.
- 8,212 annotated solar filaments.
- Images sourced from GONG network observatories worldwide.
- COCO-style JSON annotations containing polygon segmentations, bounding boxes, spine paths and chirality labels.
- Multiple annotations for the same observation are merged into a unified binary segmentation mask during preprocessing.

Annotation matching is performed using observation identifiers extracted from image filenames.

## Architecture: FilamentNet

The final trained model uses a single-branch U-Net-style encoder-decoder architecture.

### 1. Input Construction

Each 512 × 512 grayscale image tile is augmented with two heliocentric coordinate channels.

The three input channels are:

- Normalised grayscale image.
- Normalised heliocentric X-coordinate.
- Normalised heliocentric Y-coordinate.

These coordinate channels provide spatial information about each tile's position relative to the solar disk centre.

### 2. Encoder

The encoder progressively extracts hierarchical image features using:

- Convolutional blocks.
- Group Normalisation.
- GELU activation.
- Inverted bottleneck residual blocks.

Residual blocks use a 1 × 1 expansion convolution, a 3 × 3 depthwise convolution and a 1 × 1 compression convolution with a residual connection.

### 3. Attention Bottleneck

At the deepest encoder level (32 × 32), the feature map is flattened into 1,024 tokens.

Multi-Head Self-Attention is applied using PyTorch's scaled dot-product attention API:

`torch.nn.functional.scaled_dot_product_attention`

This enables memory-efficient attention implementations, including FlashAttention where supported.

### 4. Decoder

The decoder progressively upsamples the extracted features.

Encoder features are integrated through skip connections to preserve spatial information and fine-grained structures.

### 5. Segmentation Head

A final 1 × 1 convolution projects the decoder features into a single-channel output containing pixel-level segmentation logits.

## Architecture Evolution

The initial design explored a dual-branch architecture:

- **GlobalBranch:** Intended to capture large-scale spatial context and filament structures across the solar disk.
- **DetailBranch:** Intended to preserve fine local details, including thin barbs and filament boundaries.

However, the dual-branch design increased GPU memory consumption and training time considerably.

For the final baseline experiment, the architecture was simplified to a single GlobalBranch.

The DetailBranch and cross-branch attention remain part of the original architectural exploration rather than the final trained model.

## Training Methodology

### Image Tiling

Original 2048 × 2048 images are divided into overlapping 512 × 512 tiles.

Tiling helps preserve thin filament structures that could otherwise disappear during aggressive image downsampling, while overlapping regions reduce discontinuities at tile boundaries.

### Loss Function

The final training objective combines Binary Cross-Entropy and Soft Dice Loss:

`L_total = L_BCE + 1.5 × L_Dice`

This combines pixel-wise classification supervision with an overlap-oriented objective.

The initial multi-component loss design, which included clDice and support loss, was simplified for the final training run.

## Evaluation Metrics

The project evaluates segmentation quality using:

**Intersection over Union (IoU)**

Measures the overlap between predicted and ground-truth segmentation masks.

**MultiScale IoU (mIoU)**

Evaluates mask overlap at multiple spatial scales using progressively dilated masks with 1 × 1, 3 × 3 and 5 × 5 elliptical kernels.

This provides additional tolerance to small boundary misalignments.

## Recorded Results

The following results are from the final baseline experiment documented in the project report.

| Metric | Result |
|---|---:|
| Best validation IoU (tile-level, Epoch 12) | 0.5702 |
| Pixel IoU (full-disk validation) | 0.4731 |
| MultiScale IoU (full-disk validation) | 0.4845 |
| Best decision threshold | 0.55 |
| Model parameters | 11.75M |
| Training duration | 5.46 hours |

### Observations

- MultiScale IoU is slightly higher than pixel IoU, indicating sensitivity to minor boundary misalignments.
- Validation precision was generally higher than recall.
- The model demonstrated conservative predictions, with some thin and low-contrast filaments remaining difficult to detect.
- Improving recall and fine-boundary accuracy remains an important direction for future development.

## Repository Structure

| File | Description |
|---|---|
| `solar_filament_segmentation.ipynb` | Complete implementation covering preprocessing, architecture, training, evaluation and inference |
| `project_report.pdf` | Detailed technical report covering methodology, architectural decisions, experiments and results |

## Tech Stack

- Python
- PyTorch
- NumPy
- OpenCV
- Jupyter Notebook

## Running the Project

1. Clone this repository.
2. Install the required Python dependencies.
3. Obtain the MAGFiLO v1.0 dataset separately.
4. Configure the image and annotation paths in the notebook for your local environment.
5. Open `solar_filament_segmentation.ipynb` in Jupyter Notebook and execute the required cells.

**Note:** The dataset is not included in this repository.

## Future Directions

- Reintroducing the DetailBranch for improved fine-grained feature extraction.
- Implementing cross-branch attention for global-local feature interaction.
- Exploring spine-aware and topology-preserving loss functions.
- Improving recall for thin and low-contrast filaments.

## References

1. Ronneberger, O., Fischer, P. and Brox, T. (2015). U-Net: Convolutional Networks for Biomedical Image Segmentation. MICCAI.
2. Chen, J. et al. (2021). TransUNet: Transformers Make Strong Encoders for Medical Image Segmentation.
3. Dao, T. et al. (2022). FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness. NeurIPS.
4. Wu, Y. and He, K. (2018). Group Normalization. ECCV.

---
**Project:** Inter IIT Prepathon – Computer Vision Task A  
**Dataset:** MAGFiLO v1.0
