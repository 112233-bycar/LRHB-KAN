# LRHB-KAN
**Locally Routed Heterogeneous Dual-Basis Kolmogorov–Arnold Network for Infrared Small Target Detection**

[Architecture](#architecture) · [Results](#results) · [Setup](#setup) · [Data](#data) · [Training and evaluation](#training-and-evaluation) · [Scoring](#scoring)

LRHB-KAN detects small infrared targets by adapting the nonlinear mapping at each location to its neighborhood. A local gate combines sine-window and cubic B-spline residuals after both branches evaluate the same feature vector.

## Architecture

![Encoder, two-scale LRHB bridge and decoder](Fig/architecture.svg)

For a 512 × 512 input, the bridge processes 16 × 16 and 32 × 32 feature grids. Each block applies three dual-basis mappings with depthwise spatial refinement. Dashed lines connect encoder and decoder features at the same resolution.

### Locally routed mapping

![Four local statistics control complementary weights on the two residual outputs](Fig/routing.svg)

Magnitude, variance, gradient and center deviation within a 3 × 3 neighborhood determine one gate per position. The gate is shared across output channels. The shared base projection bypasses the gate.

## Results

Table 1 of the manuscript reports the following scores for LRHB-KAN. Each dataset uses a separately trained model. The original runs used `--monitor-test` to select weights by the highest pooled test IoU.

| Dataset | IoU (%) ↑ | nIoU (%) ↑ | F1 (%) ↑ | Pd (%) ↑ | Fa (×10⁻⁶) ↓ |
|:---|---:|---:|---:|---:|---:|
| NUAA-SIRST | 76.73 | 77.96 | 86.84 | 95.04 | 20.34 |
| NUDT-SIRST | 95.40 | 95.24 | 97.65 | 98.94 | 1.38 |
| IRSTD-1K | 68.40 | 63.70 | 81.24 | 88.89 | 13.85 |

Pretrained weights are not included. The example below evaluates the final training weights, which can yield different scores.

## Setup
Use a clean Python 3.12 environment. Install the matching PyTorch 2.6.0 and torchvision 0.21.0 builds for your hardware. Run the following commands from this directory.

~~~bash
python -m pip install -r requirements.txt
python smoke_test.py
~~~

The CPU check uses synthetic data to verify six mappings, 14,237,766 trainable parameters, the six-head loss, backpropagation and a known mask match. Use a CUDA device for full training.

## Data
Obtain each dataset under its original terms. The repository includes split lists only. Keep the provided split lists. Place each grayscale image and its aligned binary mask (0 or 255) under the same ID, using PNG or BMP.

~~~text
datasets/
  NUDT-SIRST/
    images/<id>.png
    masks/<id>.png
    img_idx/train_NUDT-SIRST.txt
    img_idx/test_NUDT-SIRST.txt
~~~

| Dataset directory | Train | Test |
|---|---:|---:|
| NUAA-SIRST | 213 | 213 |
| NUDT-SIRST | 663 | 664 |
| IRSTD-1K | 800 | 201 |

The NUAA-SIRST test list excludes Misc_111 because the image and annotation dimensions differ. If masks have a suffix such as `_pixels0`, set `mask_suffix` for that dataset in configs/data.json. The directory setting can point to an alternative image folder name. The split files remain under the canonical dataset names.

## Training and evaluation
Use a new output directory for each run. For the other benchmarks, replace `NUDT-SIRST` with `NUAA-SIRST` or `IRSTD-1K` and adjust the output path.

~~~bash
python train.py --dataset NUDT-SIRST --output runs/nudt
python test.py --dataset NUDT-SIRST --weights runs/nudt/last.pt
~~~

By default, training uses Adam with a batch size of 8 for 600 epochs. The learning rate warms up to 0.001 over 10 epochs, then follows a cosine schedule down to 0.00001. Each of the six prediction heads combines binary cross-entropy with logits and a batch-pooled soft IoU loss.

The training script saves model weights to `last.pt` and logs metrics to `history.jsonl`. For the fixed random seeds used in training and branch initialization, see [train.py](train.py#L38) and [model/LRHB_KAN.py](model/LRHB_KAN.py#L20-L25).

## Scoring
The loader normalizes each image, scales its longer side to 512 and pads to a square. Evaluation crops padding from the final head probability map and resizes to the original mask dimensions before thresholding at probability > 0.5. IoU and F1 pool counts across images. nIoU averages per-image IoU with empty unions scored as zero. Pd uses one-to-one matching of eight-connected components with centroid distance below three pixels in traversal order. Fa counts unmatched predicted area per million image pixels. The other four scores are percentages.

## Code guide

| File | Purpose |
|---|---|
| [Model builder](model/LRHB_KAN.py) | Network construction and branch initialization |
| [Backbone](model/backbone.py) | Encoder, feature bridge, decoder and supervision heads |
| [Local routing](model/adaptive_kan.py) | Neighborhood statistics and residual fusion |
| [Sine windows](model/Sin_KAN.py) and [basis functions](model/basis_experts.py) | Nonlinear expansions |
| [Mapping installation](model/ablation_factory.py) | Integration of the six mappings |
| [Metrics](util/metrics.py) | Pixel and target scoring |

## Acknowledgments

The backbone, sine-window implementation and parts of the training and data utilities are adapted from the code of [Yuan et al. (2026)](https://www.sciencedirect.com/science/article/pii/S0924271626000705).

Original authors retain rights to their respective contributions. This package does not grant additional rights to third-party code or data.

## Contact

Please [open an issue](https://github.com/112233-bycar/LRHB-KAN/issues) with the dataset name, command and software versions for reproducibility questions.
