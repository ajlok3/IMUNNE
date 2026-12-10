import pytest
import torch
import torch.fft as fft

from imunne.data.phantom import cartesian_mask, cartesian_scan, coil_maps, radial_scan
from imunne.operators import (
    CartesianOperator,
    DynFFT,
    DyniFFT,
    NufftOperator,
    calc_cs_mask,
    ramp_dcomp,
)
from imunne.view_sharing import construct_vs

SIZE = 32


def inner(a, b):
    return (a.conj() * b).sum()


@pytest.fixture
def radial():
    scan = radial_scan(SIZE, 8, n_spokes=6, n_coils=2, seed=3)
    op = NufftOperator(SIZE)
    measurement = op.prepare(scan["kspace"][None], scan["smaps"][None], scan["traj"][None])
    op.load(measurement)
    return scan, op, measurement


@pytest.fixture
def cartesian():
    scan = cartesian_scan(SIZE, 8, n_coils=2, seed=3)
    op = CartesianOperator()
    measurement = op.prepare(scan["kspace"][None].clone(), scan["smaps"][None])
    return scan, op, measurement


# --- density compensation ---

def legacy_dcomp(side, n_spokes):
    """The recipe the original modules repeated ten times, kept here as the reference."""
    w = torch.Tensor(range(-side // 2, side // 2)).abs().to(dtype=torch.complex64)
    w += 2
    w /= w.abs().max()
    w = torch.concat([w for _ in range(n_spokes)])
    w = w.unsqueeze(0).unsqueeze(0)
    fact = 0.3
    w = torch.min(torch.Tensor([fact]), w.real).to(dtype=torch.complex64)
    w /= fact
    return w


@pytest.mark.parametrize("side,n_spokes", [(320, 11), (384, 6), (384, 24), (48, 6)])
def test_ramp_dcomp_is_bit_identical_to_the_original_recipe(side, n_spokes):
    assert torch.equal(ramp_dcomp(side, n_spokes), legacy_dcomp(side, n_spokes))


def test_ramp_dcomp_rises_with_frequency_and_saturates_at_one():
    w = ramp_dcomp(64, 1).real.squeeze()
    assert w.shape == (64,)
    assert w.argmin() == 32  # the k-space centre
    assert w.max() == pytest.approx(1.0)
    assert (w[0], w[-1]) == (pytest.approx(1.0), pytest.approx(1.0))
    assert (w[32:48].diff() >= 0).all()


# --- NUFFT ---

def test_nufft_adjoint_is_the_adjoint_of_forward(radial):
    scan, op, m = radial
    x = torch.randn(8, 1, SIZE, SIZE, dtype=torch.complex64)
    y = torch.randn(m.kdata.shape, dtype=torch.complex64)
    forward = op.forward_op(x, m.traj, smaps=m.smaps, norm="ortho")
    adjoint = op.adj_op(y, m.traj, smaps=m.smaps, norm="ortho")
    assert inner(forward, y).item() == pytest.approx(inner(x, adjoint).item(), rel=1e-3)


def test_nufft_initial_image_is_on_the_scale_of_the_target(radial):
    scan, op, m = radial
    ratio = op.adjoint(m).abs().mean() / scan["target"].abs().mean()
    assert 0.5 < ratio < 2


def test_data_fidelity_value_is_the_plain_residual_but_its_gradient_is_preconditioned(radial):
    """The non-obvious trick in NufftOperator: dcomp shapes the gradient and nothing else."""
    _, op, m = radial
    x = torch.randn(8, 1, SIZE, SIZE, dtype=torch.complex64).requires_grad_(True)
    loss = op.data_fidelity(x)
    grad, = torch.autograd.grad(loss, x)

    with torch.no_grad():
        residual = op.forward_op(x, m.traj, smaps=m.smaps, norm="ortho") - m.kdata
        plain_loss = residual.abs().pow(2).sum()
        preconditioned = 2 * op.adj_op(m.dcomp * residual, m.traj, smaps=m.smaps, norm="ortho")
        unweighted = 2 * op.adj_op(residual, m.traj, smaps=m.smaps, norm="ortho")

    assert loss.item() == pytest.approx(plain_loss.item(), rel=1e-5)
    assert (grad - preconditioned).norm() / preconditioned.norm() < 1e-3
    assert (grad - unweighted).norm() / unweighted.norm() > 0.1


def test_building_a_graph_through_the_nufft_is_safe_with_many_threads(radial):
    """torchkbnufft's forked adjoint randomly raised here before gradient_context existed."""
    _, op, m = radial
    previous = torch.get_num_threads()
    torch.set_num_threads(6)
    try:
        for _ in range(20):
            x = torch.randn(8, 1, SIZE, SIZE, dtype=torch.complex64).requires_grad_(True)
            with op.gradient_context(True):
                torch.autograd.grad(op.data_fidelity(x), x, create_graph=True)
        assert torch.get_num_threads() == 6  # and the setting is restored
    finally:
        torch.set_num_threads(previous)


def test_operators_reject_more_than_one_scan_per_batch():
    op = CartesianOperator()
    with pytest.raises(ValueError, match="batch size 1"):
        op.prepare(torch.zeros(2, 8, 2, 4, 4, dtype=torch.complex64), torch.zeros(2, 2, 4, 4))


def test_radial_operator_needs_a_trajectory():
    with pytest.raises(ValueError, match="trajectory"):
        NufftOperator(SIZE).prepare(torch.zeros(1, 4), torch.zeros(1, 4))


# --- Cartesian ---

def test_cartesian_adjoint_is_the_adjoint_of_forward():
    smaps = coil_maps(SIZE, 4)
    mask = cartesian_mask(SIZE, 8, seed=1)
    x = torch.randn(8, SIZE, SIZE, dtype=torch.complex64)
    y = torch.randn(8, 4, SIZE, SIZE, dtype=torch.complex64) * mask
    forward = DynFFT(smaps=smaps, cs_mask=mask)(x)
    adjoint = DyniFFT(smaps=smaps, cs_mask=mask)(y.clone())
    assert inner(forward, y).item() == pytest.approx(inner(x, adjoint).item(), rel=1e-4)


def expected_kspace_per_coil(image, smaps):
    """Each coil and frame keep their index; only the image axes are Fourier transformed."""
    coils = image.unsqueeze(1) * smaps
    return fft.fftshift(fft.fft2(fft.ifftshift(coils, dim=(-2, -1)), norm="ortho"), dim=(-2, -1))


def test_cartesian_forward_keeps_coils_and_frames_in_place_for_even_counts():
    image = torch.randn(8, SIZE, SIZE, dtype=torch.complex64)
    smaps = coil_maps(SIZE, 4)
    out = DynFFT(smaps=smaps, cs_mask=torch.ones(1, dtype=torch.bool))(image)
    assert torch.allclose(out, expected_kspace_per_coil(image, smaps), atol=1e-5)


@pytest.mark.xfail(strict=True, reason=(
    "Known issue kept to preserve behaviour: DynFFT shifts every axis, not only the image axes. "
    "Two shifts cancel for even counts but rotate the coil and frame axes by one for odd counts."
))
@pytest.mark.parametrize("frames,coils", [(8, 3), (7, 4)])
def test_cartesian_forward_keeps_coils_and_frames_in_place_for_odd_counts(frames, coils):
    image = torch.randn(frames, SIZE, SIZE, dtype=torch.complex64)
    smaps = coil_maps(SIZE, coils)
    out = DynFFT(smaps=smaps, cs_mask=torch.ones(1, dtype=torch.bool))(image)
    assert torch.allclose(out, expected_kspace_per_coil(image, smaps), atol=1e-5)


def test_calc_cs_mask_recovers_the_sampling_pattern(cartesian):
    scan, _, m = cartesian
    truth = (scan["kspace"] != 0)[:, :1]
    assert torch.equal(calc_cs_mask(m.kdata), truth)


def test_cartesian_initial_image_is_on_the_scale_of_the_target(cartesian):
    scan, op, m = cartesian
    ratio = op.adjoint(m).abs().mean() / scan["target"].abs().mean()
    assert 0.5 < ratio < 2


def test_cartesian_data_fidelity_vanishes_for_noiseless_data_at_the_truth():
    scan = cartesian_scan(SIZE, 8, n_coils=2, seed=3, noise=0)
    op = CartesianOperator()
    m = op.prepare(scan["kspace"][None].clone(), scan["smaps"][None])
    op.adjoint(m)
    op.load(m)
    assert op.data_fidelity(scan["target"]).item() < 1e-6


# --- view sharing ---

@pytest.fixture
def view_shared():
    n_samples, coils, frames, spokes = 32, 2, 4, 6
    kspace = torch.randn(n_samples, coils, frames, spokes, dtype=torch.complex64) + 3
    traj = torch.rand(frames, 2, spokes * n_samples) + 0.5
    return kspace, traj, *construct_vs(kspace, traj, nspokes_p_frame=spokes, adj=9, gap=12)


def test_view_sharing_output_shapes(view_shared):
    _, _, kspace_vs, traj_vs = view_shared
    assert kspace_vs.shape == (32, 2, 4, 24)
    assert traj_vs.shape == (4, 2, 24 * 32)


def test_view_sharing_keeps_each_frames_own_spokes_at_the_centre_of_its_window(view_shared):
    kspace, _, kspace_vs, _ = view_shared
    for frame in range(4):
        assert torch.equal(kspace_vs[:, :, frame, 9:15], kspace[:, :, frame])


def test_view_sharing_removes_the_kspace_centre_from_borrowed_spokes_only(view_shared):
    _, _, kspace_vs, _ = view_shared
    centre = kspace_vs[10:22, :, 2]
    assert (centre[:, :, :9] == 0).all() and (centre[:, :, 15:] == 0).all()
    assert (centre[:, :, 9:15] != 0).all()


def test_view_sharing_pads_frames_at_the_edge_of_the_scan(view_shared):
    _, _, kspace_vs, _ = view_shared
    first_frame_spokes = kspace_vs[0, 0, 0]
    assert (first_frame_spokes[:9] == 0).all()  # nothing to borrow before the first frame
    assert (first_frame_spokes[9:] != 0).all()


def test_nufft_operator_masks_missing_view_shared_samples():
    scan = radial_scan(SIZE, 8, n_spokes=6, n_coils=2, seed=3)
    op = NufftOperator(SIZE, view_sharing=True, spokes_per_frame=6)
    m = op.prepare(scan["kspace"][None], scan["smaps"][None], scan["traj"][None])
    op.load(m)
    assert m.kdata.shape == (8, 2, 24 * SIZE)
    assert m.dcomp.shape == (1, 1, 24 * SIZE)
    assert op.data_fidelity(torch.zeros(8, 1, SIZE, SIZE, dtype=torch.complex64)) > 0
