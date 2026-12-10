"""Datasets. Nothing here touches the filesystem until a dataset is constructed.

Expected layout, with ``traj`` for radial data only::

    <root>/<dataset>/<split>/kspace/<scan>_kspace.pt
    <root>/<dataset>/<split>/smaps/<scan>_smaps.pt
    <root>/<dataset>/<split>/traj/<scan>_traj.pt
    <root>/<dataset>/<split>/cs_recon/<scan>_cs_recon.pt

Each scan is found through its ``cs_recon`` file name, with that word swapped for the others.
"""
from pathlib import Path

import torch
from torch.utils.data import Dataset

SPLITS = ("training", "validation", "testing")


def _load_tensor(path):
    return torch.load(path, map_location="cpu", weights_only=True)


class MRIDataset(Dataset):
    """One split of a dataset; items are dicts of tensors plus the scan name.

    Args:
        root: data root folder.
        dataset: dataset folder under the root.
        split: ``training``, ``validation`` or ``testing``.
        trajectory: ``radial`` items carry a ``traj``; ``cartesian`` items do not.
        frame_range: ``(first, last)`` frames to keep, or ``None`` for all.
        crop_readout: samples and pixels to remove on each side, for oversampled radial data.
        aux_suffix: text removed from file names when looking up ``smaps`` and ``traj``, for
            scan variants (such as added noise) that share them with the original scan.
    """

    def __init__(self, root, dataset, split, trajectory, frame_range=None, crop_readout=0, aux_suffix=""):
        if split not in SPLITS:
            raise ValueError(f"unknown split {split!r}; expected one of {SPLITS}")
        if trajectory not in ("radial", "cartesian"):
            raise ValueError(f"unknown trajectory {trajectory!r}; expected 'radial' or 'cartesian'")
        self.folder = Path(root) / dataset / split
        self.trajectory = trajectory
        self.frames = slice(*frame_range) if frame_range is not None else slice(None)
        self.crop_readout = crop_readout
        self.aux_suffix = aux_suffix
        targets = self.folder / "cs_recon"
        if not targets.is_dir():
            raise FileNotFoundError(f"no scans found: {targets} does not exist")
        self.names = sorted(p.name for p in targets.iterdir() if p.suffix == ".pt")

    @classmethod
    def from_config(cls, config, root, split, **kwargs):
        return cls(
            root, config.dataset, split, config.trajectory,
            frame_range=config.frame_range, crop_readout=config.crop_readout, **kwargs,
        )

    def __len__(self):
        return len(self.names)

    def _load(self, kind, name):
        if kind in ("smaps", "traj") and self.aux_suffix:
            name = name.replace(self.aux_suffix, "")
        return _load_tensor(self.folder / kind / name.replace("cs_recon", kind))

    def __getitem__(self, index):
        name = self.names[index]
        item = dict(
            smaps=self._load("smaps", name),
            target=self._load("cs_recon", name)[self.frames],
            name=name,
        )
        if self.trajectory == "radial":
            item["kspace"] = self._load("kspace", name)[:, :, self.frames]
            item["traj"] = self._load("traj", name)[self.frames]
            if self.crop_readout:
                item = _crop_radial(item, self.crop_readout)
        else:
            item["kspace"] = self._load("kspace", name)[self.frames]
        return item


class KspaceOnlyDataset(Dataset):
    """Unsupervised data, without reconstruction targets: ``<root>/{kspace,smaps}/<scan>.pt``."""

    def __init__(self, root, max_frames=80):
        self.root = Path(root)
        self.max_frames = max_frames
        kspace = self.root / "kspace"
        if not kspace.is_dir():
            raise FileNotFoundError(f"no scans found: {kspace} does not exist")
        self.names = sorted(p.name for p in kspace.iterdir() if p.is_file())

    def __len__(self):
        return len(self.names)

    def __getitem__(self, index):
        name = self.names[index]
        return dict(
            kspace=_load_tensor(self.root / "kspace" / name)[: self.max_frames],
            smaps=_load_tensor(self.root / "smaps" / name.replace("kspace", "smaps"))[: self.max_frames],
            name=name,
        )


def _crop_radial(item, c):
    """Remove readout oversampling, keeping k-space, trajectory and images consistent."""
    n_samples = item["kspace"].shape[0]
    traj = item["traj"]
    traj = traj.reshape(*traj.shape[:2], -1, n_samples)[..., c:-c]
    return dict(
        item,
        kspace=item["kspace"][c:-c],
        smaps=item["smaps"][:, c:-c, c:-c],
        target=item["target"][..., c:-c, c:-c],
        traj=traj.reshape(*traj.shape[:2], -1),
    )
