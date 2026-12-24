# LRHB-KAN
**Locally Routed Heterogeneous Dual-Basis Kolmogorov–Arnold Network for Infrared Small Target Detection**

This research package implements the main LRHB-KAN model. Six mappings in a two-scale bridge combine sine-window and cubic B-spline residuals with a shared base projection. Local feature statistics determine complementary weights applied after expansion. Both branches receive the same input.

## Setup
Use a clean Python 3.12 environment. Install the matching PyTorch 2.6.0 and torchvision 0.21.0 builds for your hardware. Run the following commands from this directory.

~~~bash
python -m pip install -r requirements.txt
python smoke_test.py
~~~

The CPU check uses synthetic data to verify six mappings, 14,237,766 trainable parameters, the six-head loss, backpropagation and a known mask match. Use a CUDA device for full training.

## Data
Obtain each dataset under its original terms. Images and trained weights are not distributed here. Keep the provided split lists. Place each grayscale image and its aligned binary mask (0 or 255) under the same ID, using PNG or BMP.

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

The NUAA-SIRST test list excludes Misc_111 because the image and annotation dimensions differ. If masks have a suffix such as _pixels0, set mask_suffix for that dataset in configs/data.json. The directory setting can point to an alternative image folder name. The split files remain under the canonical dataset names.

## Training and evaluation
Use a new output directory for each run. For the other benchmarks, replace `NUDT-SIRST` with `NUAA-SIRST` or `IRSTD-1K` and adjust the output path.

~~~bash
python train.py --dataset NUDT-SIRST --output runs/nudt
python test.py --dataset NUDT-SIRST --weights runs/nudt/last.pt
~~~

By default, training uses Adam with a batch size of 8 for 600 epochs. The learning rate warms up to 0.001 over 10 epochs, then follows a cosine schedule down to 0.00001. Each of the six prediction heads combines binary cross-entropy with logits and a batch-pooled soft IoU loss.

The training script saves model weights to `last.pt` and logs metrics to `history.jsonl`. For the fixed random seeds used in training and branch initialization, see [train.py](train.py#L38) and [model/LRHB_KAN.py](model/LRHB_KAN.py#L20-L25).

### Checkpoint selection

The example above evaluates the final checkpoint (`last.pt`). To reproduce the original runs, `--monitor-test` selects `test_best.pt` by the highest pooled test IoU, evaluated every two epochs starting at epoch 100. Scores selected this way are not independent test estimates.

~~~bash
python train.py --dataset NUDT-SIRST --output runs/nudt_monitor --monitor-test
python test.py --dataset NUDT-SIRST --weights runs/nudt_monitor/test_best.pt
~~~

## Scoring
The loader normalizes each image, scales its longer side to 512 and pads to a square. Evaluation crops padding from the final head probability map and resizes to the original mask dimensions before thresholding at probability > 0.5. IoU and F1 pool counts across images. nIoU averages per-image IoU with empty unions scored as zero. Pd uses one-to-one matching of eight-connected components with centroid distance below three pixels in traversal order. Fa counts unmatched predicted area per million image pixels. The other four scores are percentages.

## Source guide
- model/LRHB_KAN.py constructs the network and initializes the two branches.
- model/adaptive_kan.py defines the local router and residual fusion.
- model/basis_experts.py and model/Sin_KAN.py implement the basis functions.
- model/ablation_factory.py installs the local dual-basis mappings (internal code B4).
- util/ contains data preparation, scheduling and evaluation utilities.

## Architecture and implementation

LRHB-KAN uses a multiscale encoder-decoder with CViT blocks, channel-wise spatial refinement and deep supervision. The backbone, sine-window implementation and parts of the training and data utilities are adapted from the code of [Yuan et al. (2026)](https://www.sciencedirect.com/science/article/pii/S0924271626000705). The two-scale bridge uses neighborhood statistics to combine sine-window and cubic B-spline residuals after basis expansion.

Original authors retain rights to their respective contributions. This package does not grant additional rights to third-party code or data.
