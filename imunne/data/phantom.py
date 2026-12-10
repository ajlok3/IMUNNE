"""Synthetic 2D+t cardiac phantoms and the multi-coil MRI data they produce.

Everything here is seeded, needs no scanner data and writes the same on-disk layout as real
datasets, so it can drive the tests, the shipped ``sample_data/`` and quick experiments::

    python -m imunne.data.phantom --out my_data --size 128 --frames 24
"""
import argparse
import math
from pathlib import Path

import torch
import torchkbnufft as tkbn

from imunne.operators import DynFFT

GOLDEN_ANGLE = math.pi * (3 - math.sqrt(5))  # consecutive spokes never coincide


def _soft_ellipse(y, x, cy, cx, ry, rx, edge):
    """Smooth ellipse mask in [0, 1]; the soft edge limits Gibbs ringing."""
    r = torch.sqrt(((y - cy) / ry) ** 2 + ((x - cx) / rx) ** 2 + 1e-12)
    return torch.sigmoid((1 - r) / edge)


def _smooth_phase(y, x, generator):
    """Slowly varying background phase, as seen in real complex-valued MR images."""
    a = (torch.rand(4, generator=generator) - 0.5) * 2
    return torch.exp(1j * (a[0] * x + a[1] * y + a[2] * x * y + a[3] * (x**2 - y**2)))


def _anatomy(size, generator):
    """Static background tissue and randomised heart geometry shared by both phantom kinds."""
    axis = torch.linspace(-1, 1, size)
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    edge = 2.0 / size
    jitter = (torch.rand(5, generator=generator) - 0.5) * 2
    body = _soft_ellipse(y, x, 0.0, 0.0, 0.82 + 0.04 * jitter[0], 0.92 + 0.04 * jitter[1], edge)
    lung_l = _soft_ellipse(y, x, -0.08, -0.58, 0.46, 0.24, edge)
    lung_r = _soft_ellipse(y, x, -0.08, 0.58, 0.46, 0.24, edge)
    background = 0.30 * body * (1 - lung_l) * (1 - lung_r) + 0.03 * body
    heart = dict(
        cy=0.05 + 0.05 * jitter[2],
        cx=0.03 + 0.05 * jitter[3],
        radius=0.27 + 0.02 * jitter[4],
    )
    return y, x, edge, background, heart


def cine_phantom(size=64, n_frames=16, seed=0, n_cycles=1.0):
    """Beating-heart phantom: a contracting ring of myocardium around a bright blood pool.

    Returns:
        ``[frames, size, size]`` complex64 tensor with magnitude in roughly [0, 1].
    """
    generator = torch.Generator().manual_seed(seed)
    y, x, edge, background, heart = _anatomy(size, generator)
    cy, cx, radius = heart["cy"], heart["cx"], heart["radius"]
    phase = _smooth_phase(y, x, generator)

    frames = []
    for t in torch.arange(n_frames) / n_frames:
        beat = 0.5 * (1 - torch.cos(2 * math.pi * n_cycles * t))  # 0 = diastole, 1 = systole
        outer = radius * (1 - 0.12 * beat)
        inner = 0.72 * radius * (1 - 0.42 * beat)
        rv_width = 0.20 * (1 - 0.30 * beat)
        epicardium = _soft_ellipse(y, x, cy, cx, outer, outer, edge)
        blood = _soft_ellipse(y, x, cy, cx, inner, inner, edge)
        rv = _soft_ellipse(y, x, cy, cx - radius - rv_width * 0.7, radius * 0.95, rv_width, edge)
        rv = rv * (1 - epicardium)

        image = background * (1 - epicardium) * (1 - rv)
        image = image + 0.45 * (epicardium - blood) + 1.0 * blood + 0.85 * rv
        frames.append(image)
    return torch.stack(frames).to(torch.complex64) * phase


def _gamma_variate(t, onset, peak_delay, amplitude):
    """Contrast-agent bolus curve: zero before ``onset``, then rise and slow wash-out."""
    s = torch.clamp((t - onset) / peak_delay, min=0)
    return amplitude * (s * torch.exp(1 - s)) ** 2


def perfusion_phantom(size=64, n_frames=16, seed=0):
    """First-pass perfusion phantom: a contrast bolus reaches RV, then LV, then myocardium.

    Returns:
        ``[frames, size, size]`` complex64 tensor with magnitude in roughly [0, 1].
    """
    generator = torch.Generator().manual_seed(seed)
    y, x, edge, background, heart = _anatomy(size, generator)
    cy, cx, radius = heart["cy"], heart["cx"], heart["radius"]
    phase = _smooth_phase(y, x, generator)

    inner = 0.70 * radius
    rv_width = 0.20
    epicardium = _soft_ellipse(y, x, cy, cx, radius, radius, edge)
    lv = _soft_ellipse(y, x, cy, cx, inner, inner, edge)
    rv = _soft_ellipse(y, x, cy, cx - radius - rv_width * 0.7, radius * 0.95, rv_width, edge)
    rv = rv * (1 - epicardium)
    myocardium = epicardium - lv
    static = background * (1 - epicardium) * (1 - rv)

    frames = []
    for t in torch.arange(n_frames) / max(n_frames - 1, 1):
        image = (
            static
            + (0.12 + _gamma_variate(t, 0.05, 0.18, 0.85)) * rv
            + (0.12 + _gamma_variate(t, 0.20, 0.20, 0.85)) * lv
            + (0.10 + _gamma_variate(t, 0.35, 0.30, 0.30)) * myocardium
        )
        frames.append(image)
    return torch.stack(frames).to(torch.complex64) * phase


def coil_maps(size, n_coils):
    """Smooth sensitivity maps of coils on a ring, normalised so ``sum |s|^2 == 1`` per pixel.

    Returns:
        ``[coils, size, size]`` complex64 tensor.
    """
    axis = torch.linspace(-1, 1, size)
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    maps = []
    for c in range(n_coils):
        angle = 2 * math.pi * c / n_coils
        distance2 = (x - 1.4 * math.cos(angle)) ** 2 + (y - 1.4 * math.sin(angle)) ** 2
        phase = torch.exp(1j * (x * math.cos(angle) - y * math.sin(angle)))
        maps.append(torch.exp(-distance2 / 2.0) * phase)
    maps = torch.stack(maps)
    return (maps / maps.abs().pow(2).sum(dim=0, keepdim=True).sqrt()).to(torch.complex64)


def radial_trajectory(n_samples, n_spokes, n_frames):
    """Golden-angle radial trajectory in radians.

    Returns:
        ``[frames, 2, n_spokes * n_samples]`` float32 tensor.
    """
    k = torch.arange(-n_samples // 2, n_samples // 2, dtype=torch.float32) * (2 * math.pi / n_samples)
    angles = torch.arange(n_frames * n_spokes, dtype=torch.float32) * GOLDEN_ANGLE
    spokes = torch.stack(
        [k[None] * torch.cos(angles)[:, None], k[None] * torch.sin(angles)[:, None]]
    )  # [2, frames * spokes, samples]
    spokes = spokes.reshape(2, n_frames, n_spokes, n_samples).permute(1, 0, 2, 3)
    return spokes.reshape(n_frames, 2, -1)


def cartesian_mask(size, n_frames, acceleration=4, n_center=4, seed=0):
    """Random column undersampling that always keeps the k-space centre.

    Returns:
        ``[frames, 1, size, size]`` boolean tensor.
    """
    generator = torch.Generator().manual_seed(seed)
    center = torch.arange(size // 2 - n_center // 2, size // 2 + n_center // 2)
    n_random = max(size // acceleration - n_center, 0)
    mask = torch.zeros(n_frames, 1, size, size, dtype=torch.bool)
    for t in range(n_frames):
        mask[t, :, :, center] = True
        mask[t, :, :, torch.randperm(size, generator=generator)[:n_random]] = True
    return mask


def _add_noise(kspace, level, generator):
    """Complex Gaussian noise on sampled locations only, relative to the peak signal."""
    if level <= 0:
        return kspace
    noise = torch.randn(kspace.shape, generator=generator, dtype=torch.complex64)
    return kspace + level * kspace.abs().max() * noise * (kspace != 0)


def radial_scan(size=64, n_frames=16, n_spokes=6, n_coils=4, seed=0, kind="cine", noise=1e-3):
    """Simulate a radial scan.

    The measurement uses a finer NUFFT than the reconstruction operators, so reconstruction
    does not simply invert its own forward model.

    Returns:
        dict with ``kspace [samples, coils, frames, spokes]``, ``smaps [coils, x, y]``,
        ``traj [frames, 2, spokes * samples]`` and ``target [frames, 1, x, y]``.
    """
    image = _phantom(kind, size, n_frames, seed).unsqueeze(1)
    smaps = coil_maps(size, n_coils)
    traj = radial_trajectory(size, n_spokes, n_frames)
    nufft = tkbn.KbNufft(im_size=(size, size), grid_size=(2 * size, 2 * size), numpoints=6)
    kdata = nufft(image, traj, smaps=smaps, norm="ortho")  # [frames, coils, spokes * samples]
    kspace = kdata.reshape(n_frames, n_coils, n_spokes, size).permute(3, 1, 0, 2)
    kspace = _add_noise(kspace, noise, torch.Generator().manual_seed(seed + 1))
    return dict(kspace=kspace.to(torch.complex64), smaps=smaps, traj=traj, target=image)


def cartesian_scan(size=64, n_frames=16, n_coils=4, seed=0, kind="perfusion", acceleration=4, noise=1e-3):
    """Simulate a Cartesian scan with per-frame random column undersampling.

    Returns:
        dict with ``kspace [frames, coils, x, y]``, ``smaps [coils, x, y]`` and
        ``target [frames, x, y]``.
    """
    image = _phantom(kind, size, n_frames, seed)
    smaps = coil_maps(size, n_coils)
    mask = cartesian_mask(size, n_frames, acceleration=acceleration, seed=seed)
    kspace = DynFFT(smaps=smaps, cs_mask=mask)(image)
    kspace = _add_noise(kspace, noise, torch.Generator().manual_seed(seed + 1))
    return dict(kspace=kspace.to(torch.complex64), smaps=smaps, target=image)


def _phantom(kind, size, n_frames, seed):
    if kind == "cine":
        return cine_phantom(size, n_frames, seed)
    if kind == "perfusion":
        return perfusion_phantom(size, n_frames, seed)
    raise ValueError(f"unknown phantom kind {kind!r}; expected 'cine' or 'perfusion'")


# Dataset folder -> how its scans are simulated. Folder names match imunne.config.
DATASETS = {
    "GRE": dict(trajectory="radial", kind="cine", n_spokes=6),
    "Rad_crossvalidation": dict(trajectory="radial", kind="cine", n_spokes=11),
    "Perfusion": dict(trajectory="cartesian", kind="perfusion"),
}
SPLITS = {"training": 2, "validation": 1, "testing": 1}


def write_dataset(root, size=48, n_frames=8, n_coils=4, splits=None, datasets=None, seed=0):
    """Write phantom datasets using the layout :class:`imunne.data.dataset.MRIDataset` reads::

        root/<dataset>/<split>/{kspace,smaps,traj,cs_recon}/phantom_000_<kind>.pt

    Coil and frame counts should stay even: see the note in tests/test_operators.py on the
    Cartesian FFT shifts.
    """
    root = Path(root)
    splits = SPLITS if splits is None else splits
    names = list(DATASETS) if datasets is None else list(datasets)
    index = seed
    for name in names:
        spec = dict(DATASETS[name])
        trajectory = spec.pop("trajectory")
        for split, count in splits.items():
            for i in range(count):
                index += 1
                if trajectory == "radial":
                    scan = radial_scan(size, n_frames, n_coils=n_coils, seed=index, **spec)
                else:
                    scan = cartesian_scan(size, n_frames, n_coils=n_coils, seed=index, **spec)
                folder = root / name / split
                files = dict(kspace=scan["kspace"], smaps=scan["smaps"], cs_recon=scan["target"])
                if "traj" in scan:
                    files["traj"] = scan["traj"]
                for kind, tensor in files.items():
                    (folder / kind).mkdir(parents=True, exist_ok=True)
                    torch.save(tensor.clone(), folder / kind / f"phantom_{i:03d}_{kind}.pt")
    return root


def main(argv=None):
    parser = argparse.ArgumentParser(description="Write synthetic 2D+t MRI datasets.")
    parser.add_argument("--out", required=True, help="output folder")
    parser.add_argument("--size", type=int, default=48, help="image and readout size")
    parser.add_argument("--frames", type=int, default=8, help="frames per scan (keep even)")
    parser.add_argument("--coils", type=int, default=4, help="coils per scan (keep even)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    root = write_dataset(args.out, args.size, args.frames, args.coils, seed=args.seed)
    print(f"wrote phantom datasets to {root}")


if __name__ == "__main__":
    main()
