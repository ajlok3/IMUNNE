"""MRI forward models behind one interface, so the solver and training code stay generic.

Both operators follow the same life cycle::

    measurement = op.prepare(kspace, smaps, traj)   # strip batch dim, build sampling info
    x0 = op.adjoint(measurement)                    # initial image
    op.load(measurement)                            # bind the data for data_fidelity()
    loss = op.data_fidelity(image)
"""
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from typing import Optional

import torch
import torch.fft as fft
import torch.nn as nn
import torchkbnufft as tkbn

from imunne.view_sharing import construct_vs


def ramp_dcomp(n_samples, n_spokes, fact=0.3, device=None):
    """Clipped ramp density compensation for radial spokes.

    Weights grow with ``|k|`` and saturate at 1 beyond ``fact`` of the maximum.

    Returns:
        ``[1, 1, n_spokes * n_samples]`` complex64 tensor, repeated per spoke.
    """
    # Complex arithmetic on purpose: it keeps the weights bit-identical to the original recipe,
    # which real-valued division does not.
    w = torch.arange(-n_samples // 2, n_samples // 2, dtype=torch.float32, device=device).abs()
    w = w.to(torch.complex64) + 2
    w = w / w.abs().max()
    w = torch.clamp(w.real.repeat(n_spokes), max=fact).to(torch.complex64) / fact
    return w[None, None]


def calc_cs_mask(kspace):
    """Per-frame column sampling mask of ``[frames, coils, rows, cols]`` Cartesian k-space.

    Returns:
        ``[frames, 1, cols, cols]`` boolean mask; the sampling pattern is read from coil 0
        at one row just off the k-space centre.
    """
    cs_mask = (kspace != 0)[:, 0, kspace.shape[3] // 2 + 1].T
    cs_mask_3d = torch.stack([cs_mask for _ in range(cs_mask.shape[0])])
    return cs_mask_3d.permute(2, 0, 1).unsqueeze(1)


class DynFFT(nn.Module):
    """Forward Cartesian operator: ``[frames, x, y]`` image to ``[frames, coils, x, y]`` k-space."""

    def __init__(self, smaps=None, cs_mask=None):
        super().__init__()
        self.smaps = smaps
        self.cs_mask = cs_mask

    def load_data(self, smaps=None, cs_mask=None):
        if smaps is not None:
            self.smaps = smaps
        if cs_mask is not None:
            self.cs_mask = cs_mask

    def forward(self, image):
        image = image.unsqueeze(1) * self.smaps
        out = fft.ifftshift(fft.fft2(fft.ifftshift(image), norm="ortho"))
        out *= self.cs_mask
        return out


class DyniFFT(nn.Module):
    """Adjoint Cartesian operator: coil-combines ``[frames, coils, x, y]`` k-space into an image."""

    def __init__(self, smaps=None, cs_mask=None):
        super().__init__()
        self.smaps = smaps
        self.cs_mask = cs_mask

    def load_data(self, smaps=None, cs_mask=None):
        if smaps is not None:
            self.smaps = smaps
        if cs_mask is not None:
            self.cs_mask = cs_mask

    def forward(self, kspace):
        kspace *= self.cs_mask
        out = fft.fftshift(fft.ifft2(fft.fftshift(kspace), norm="ortho"))
        out = out * self.smaps.conj()
        return torch.sum(out, dim=1)


@contextmanager
def _single_threaded():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(threads)


@dataclass
class Measurement:
    """One scan, without batch dimension, in the layout its operator expects."""

    kdata: torch.Tensor
    smaps: torch.Tensor
    traj: Optional[torch.Tensor] = None
    dcomp: Optional[torch.Tensor] = None


class NufftOperator(nn.Module):
    """Radial forward model, optionally with view sharing."""

    def __init__(self, image_size, numpoints=3, view_sharing=False, spokes_per_frame=6):
        super().__init__()
        self.image_size = image_size
        self.view_sharing = view_sharing
        self.spokes_per_frame = spokes_per_frame
        size = (image_size, image_size)
        self.forward_op = tkbn.KbNufft(numpoints=numpoints, im_size=size, grid_size=size)
        self.adj_op = tkbn.KbNufftAdjoint(numpoints=numpoints, im_size=size, grid_size=size)
        self.measurement = None

    def prepare(self, kspace, smaps, traj=None):
        """Remove the batch dimension and flatten ``[samples, coils, frames, spokes]`` k-space."""
        if traj is None:
            raise ValueError("NufftOperator needs a trajectory")
        kspace, smaps, traj = _single_scan(kspace), _single_scan(smaps), _single_scan(traj)
        if smaps.shape[-1] != self.image_size:
            raise ValueError(
                f"the data has {smaps.shape[-1]} px images but the configuration expects "
                f"{self.image_size}; for phantoms, pass the size to --image-size"
            )
        if self.view_sharing:
            kspace, traj = construct_vs(kspace, traj, nspokes_p_frame=self.spokes_per_frame)
        n_samples, n_coils, n_frames, n_spokes = kspace.shape
        kdata = kspace.permute(2, 1, 3, 0).reshape(n_frames, n_coils, -1)
        dcomp = ramp_dcomp(n_samples, n_spokes, device=kspace.device)
        return Measurement(kdata=kdata, smaps=smaps, traj=traj, dcomp=dcomp)

    def adjoint(self, m):
        """Density-compensated gridding: ``[frames, 1, x, y]`` initial image."""
        return self.adj_op(m.dcomp * m.kdata, m.traj, smaps=m.smaps, norm="ortho")

    def load(self, m):
        self.measurement = m

    def gradient_context(self, create_graph):
        """Context for differentiating :meth:`data_fidelity`.

        torchkbnufft's adjoint accumulates in place from forked threads, into chunks of one
        tensor. Autograd cannot track that safely, so building a graph through it fails at
        random ("leaf Variable ... in-place operation") unless it runs on a single thread.
        """
        return _single_threaded() if create_graph else nullcontext()

    def data_fidelity(self, image):
        """Summed squared k-space error whose *gradient* is density-compensated.

        The value is the plain residual: ``dcomp`` is multiplied in with autograd on and
        divided back out with autograd off, so ``dcomp`` only preconditions the gradient,
        which becomes ``2 A^H W (A x - y)``. tests/test_operators.py pins this down.
        """
        m = self.measurement
        ksp_new = self.forward_op(image, m.traj, smaps=m.smaps, norm="ortho") * m.dcomp
        with torch.no_grad():
            ksp_new /= m.dcomp
        if self.view_sharing:
            ksp_new *= (m.kdata != 0)
        return nn.functional.mse_loss(
            torch.view_as_real(ksp_new), torch.view_as_real(m.kdata), reduction="sum"
        )


class CartesianOperator(nn.Module):
    """Cartesian forward model with per-frame column undersampling."""

    def __init__(self):
        super().__init__()
        self.forward_op = DynFFT()
        self.adj_op = DyniFFT()
        self.measurement = None

    def prepare(self, kspace, smaps, traj=None):
        return Measurement(kdata=_single_scan(kspace), smaps=_single_scan(smaps))

    def adjoint(self, m):
        """Zero-filled, coil-combined ``[frames, x, y]`` initial image."""
        self.adj_op.load_data(m.smaps, calc_cs_mask(m.kdata))
        return self.adj_op(m.kdata)

    def load(self, m):
        self.measurement = m
        self.forward_op.load_data(m.smaps, m.kdata != 0)

    def gradient_context(self, create_graph):
        """Context for differentiating :meth:`data_fidelity`; the FFT needs nothing special."""
        return nullcontext()

    def data_fidelity(self, image):
        ksp_new = self.forward_op(image)
        return nn.functional.mse_loss(
            torch.view_as_real(ksp_new), torch.view_as_real(self.measurement.kdata), reduction="sum"
        )


def _single_scan(tensor):
    """Drop the batch dimension; training works on one scan at a time."""
    if tensor.shape[0] != 1:
        raise ValueError(
            f"expected batch size 1 (a leading dimension of 1), got shape {tuple(tensor.shape)}"
        )
    return tensor[0]
