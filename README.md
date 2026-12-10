# IMUNNE: Computationally Efficient Implicit Training Strategy for Unrolled Networks

This repository contains the implementation of IMUNNE, a novel implicit training strategy for unrolled networks applied to highly-undersampled, multi-coil dynamic MRI reconstruction.

## Overview

IMUNNE (IMplicit UNrolled NEtwork) is designed to address the computational and memory limitations of traditional unrolled networks while maintaining high performance in dynamic cardiac MRI reconstruction. By leveraging implicit network theory and Jacobian-free backpropagation, IMUNNE reduces GPU memory requirements and training times significantly.

This implementation accompanies the paper "Computationally Efficient Implicit Training Strategy for Unrolled Networks: A Preliminary Analysis Using Accelerated Real-Time Cardiac Cine MRI", published in IEEE Transactions on Biomedical Engineering.

## Quick start

No scanner data or GPU is needed: the repository ships small synthetic 2D+t phantoms for every modality. Python 3.12 or newer is required.

```bash
git clone https://github.com/ajlok3/IMUNNE.git
cd IMUNNE
pip install -e ".[dev]"

imunne-train --modality radial --model imunne --sample --accelerator cpu
```

This trains for 100 epochs, which takes about a minute or two on a laptop CPU. Metrics and checkpoints go to `lightning_logs/version_N/`. A checkpoint is saved after each validation, which runs every 10 epochs, so a run of fewer than 10 epochs saves none.

To reconstruct a scan with a trained model:

```python
from imunne.config import sample_config
from imunne.data.dataset import MRIDataset
from imunne.models import IMUNNE

model = IMUNNE.load_from_checkpoint("lightning_logs/version_0/checkpoints/epoch=99-step=200.ckpt", map_location="cpu")
model.eval()
item = MRIDataset.from_config(sample_config("radial"), "sample_data", "testing")[0]
batch = {key: item[key][None] for key in ("kspace", "smaps", "traj")}
reconstruction = model(batch)  # [frames, 1, x, y], complex
```

## What you can train

| `--modality` | Acquisition | Forward model | Image size | Unrolled iterations |
|---|---|---|---|---|
| `gre` | Radial GRE | NUFFT with view sharing | 384 | 4 |
| `radial` | Radial cine | NUFFT | 320 | 5 |
| `perfusion` | Cartesian first-pass perfusion | FFT | 384 | 4 |

`--model` selects `imunne` or `cunet`, the single forward pass baseline. All differences between modalities live in [imunne/config.py](imunne/config.py).

## Training on your own data

```bash
imunne-train --modality radial --model imunne --data-root /path/to/data --devices 0
```

Each scan is a set of `.pt` tensors, found through its `cs_recon` file name:

```
<data-root>/<dataset>/<training|validation|testing>/
    kspace/<scan>_kspace.pt
    smaps/<scan>_smaps.pt
    traj/<scan>_traj.pt          radial only
    cs_recon/<scan>_cs_recon.pt  the reconstruction target
```

`<dataset>` is the `dataset` field of the modality's configuration, such as `Rad_crossvalidation`.

| Tensor | Radial shape | Cartesian shape |
|---|---|---|
| `kspace` | `[samples, coils, frames, spokes]` | `[frames, coils, x, y]` |
| `smaps` | `[coils, x, y]` | `[coils, x, y]` |
| `traj` | `[frames, 2, spokes * samples]`, in radians | none |
| `cs_recon` | `[frames, 1, x, y]` | `[frames, x, y]` |

Requirements of the current code:

- Scans need at least 8 frames, because the U-Net pools three times.
- Cartesian data should have an even number of coils and frames (see [Known limitations](#known-limitations)).
- Training uses one scan per batch.

By default, the perceptual loss downloads ImageNet VGG weights of about 500 MB on first use. `--vgg-weights none` skips this but makes the perceptual loss numbers arbitrary; `--sample` uses it by default. Fine-tune from an earlier run with `--pretrained path/to/model.ckpt`, including checkpoints from before the package was consolidated.

## Synthetic data

[imunne/data/phantom.py](imunne/data/phantom.py) simulates a beating-heart phantom and a first-pass perfusion phantom, with coil sensitivities, golden-angle radial or randomly undersampled Cartesian sampling, and noise. It writes the same layout as real data, at any size:

```bash
imunne-make-phantoms --out my_data --size 128 --frames 24
imunne-train --modality radial --data-root my_data --image-size 128 --accelerator cpu
```

`sample_data/` was generated with the defaults. `--image-size` selects a demo configuration at that size, with step sizes that are stable on the phantoms; without it, `--data-root` uses the paper configuration.

On the shipped phantoms, after 100 epochs, summed squared error on a validation scan that was not used for training:

| Modality | Initial reconstruction | CU-Net | IMUNNE |
|---|---|---|---|
| `gre` | 346 | 160 | 89 |
| `radial` | 109 | 58 | 33 |
| `perfusion` | 81 | 107 | 25 |

These are a demonstration on two training scans of a simple phantom, not a performance claim. The paper's results came from real data, and this package has not been checked against them.

## Tests

```bash
pytest -m "not slow"   # about a minute
pytest                 # about six minutes, includes everything below
```

Tests run on CPU and need no downloads. Slow tests include:

- **Regression against the original code.** `tests/test_golden.py` compares losses, logged metrics, CNN outputs and per-parameter gradients with a recording of the per-modality scripts this package replaced. See `tests/golden/record_legacy.py` for how the recording was made.
- **Learning.** IMUNNE has to beat both the baseline and the initial reconstruction on unseen phantoms.

## Repository layout

```
imunne/
    config.py        everything that differs between modalities
    operators.py     NUFFT and Cartesian forward models
    solver.py        the unrolled compressed sensing solver
    regularizers.py  temporal TV, PCA and the learned regularizer
    models.py        Lightning modules: IMUNNE and CU-Net
    losses.py        L2 and perceptual losses
    train.py         command line training
    cu_net/          the complex-valued 2D+t U-Net
    data/            datasets and the phantom generator
    util/            blur metric and display helpers
sample_data/         small phantoms for every modality
tests/
```

## Known limitations

The configurations match the per-modality scripts this package replaced, so these are documented rather than changed. Any fix would alter results.

- **Odd coil or frame counts on Cartesian data.** `DynFFT` shifts all axes, including coils and frames. This cancels for even counts but misaligns them by one for odd counts. See the expected failure in `tests/test_operators.py`.
- **U-Net kernel axes.** Images reach the network as `[frames, x, y]`, while its kernels assume time comes last. The "spatial" `(3, 3, 1)` kernels therefore act on time and `x`, and the "temporal" `(1, 1, 3)` kernels act on `y`.
- **Step sizes.** On the phantoms, the configured `t` exceeds the stability limit of the data-consistency step (`2/L`) by about 5x for `gre`, 2.7x for `radial` and 1.3x for `perfusion`. Reconstructions stay bounded over a few unrolled iterations but not over many. The sample configuration uses stable values instead.
- **Update rule.** `gre` and `perfusion` use the blending update, `radial` the later "lambda-free" residual update. For `radial`, the configured `lmbda` has no effect.
- **Trainable step for `radial`.** Its `t` and `t_decay` are in the optimizer but frozen with `requires_grad=False`, so they stay at their configured values.
- **Losses are not comparable across phases.** Validation adds a perceptual term and often crops the image, so `val_combined_loss` and `combined_loss` differ in scale.
- **Evaluation scripts** used for the paper's figures and metrics are not part of this repository yet.

## License

MIT, see [LICENSE](LICENSE).
