import pytest
import torch
import torch.nn as nn

import imunne.solver as solver_module
from imunne.data.phantom import cartesian_scan, radial_scan
from imunne.operators import CartesianOperator, NufftOperator
from imunne.regularizers import DL_Regularizer, TTV_Regularizer
from imunne.solver import CompressedSensing

SIZE = 24
FRAMES = 8


class Scale(nn.Module):
    """A tiny stand-in for the U-Net: one trainable scale, with every input it sees recorded."""

    def __init__(self, value=0.5):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(float(value)))
        self.seen = []

    def forward(self, x):
        self.seen.append(x.detach().clone())
        return self.scale * x


def cartesian_problem(noise=1e-3):
    scan = cartesian_scan(SIZE, FRAMES, n_coils=2, seed=2, noise=noise)
    op = CartesianOperator()
    m = op.prepare(scan["kspace"][None].clone(), scan["smaps"][None])
    x0 = op.adjoint(m)
    op.load(m)
    return scan, op, x0


def make_solver(op, cnn=None, **kwargs):
    regs = [DL_Regularizer(cnn=cnn or Scale(), lmbda=0.2, convert=False, mode="output")]
    defaults = dict(lmbda=0, truncate_comp_graph=True, update_t=False, t=0.3)
    defaults.update(kwargs)
    return CompressedSensing(op, regs=regs, **defaults)


def data_gradient(op, x0):
    x = x0.detach().clone().requires_grad_(True)
    return torch.autograd.grad(op.data_fidelity(x), x)[0]


# --- update rules ---

def test_blend_update_formula():
    _, op, x0 = cartesian_problem()
    solver = make_solver(op, update_rule="blend")
    out = solver(n_iter=1, x0=x0.clone())
    step = x0 + 0.3 * -data_gradient(op, x0)
    assert torch.allclose(out, (1 - 0.2) * step + 0.2 * (0.5 * x0), atol=1e-4)


def test_residual_update_formula_ignores_lambda():
    _, op, x0 = cartesian_problem()
    expected = x0 + 0.3 * (-data_gradient(op, x0) - 0.5 * x0)
    for lmbda in (0.2, 0.9):
        solver = CompressedSensing(
            op, regs=[DL_Regularizer(cnn=Scale(), lmbda=lmbda, convert=False, mode="output")],
            lmbda=0, truncate_comp_graph=True, update_t=False, t=0.3, update_rule="residual",
        )
        assert torch.allclose(solver(n_iter=1, x0=x0.clone()), expected, atol=1e-4)


def test_cnn_sees_the_image_from_before_the_data_consistency_step():
    """Pins current behaviour, which is easy to change by accident when touching the update."""
    _, op, x0 = cartesian_problem()
    cnn = Scale()
    make_solver(op, cnn)(n_iter=1, x0=x0.clone())
    assert torch.allclose(cnn.seen[0].squeeze(), x0)


def test_update_rule_is_validated():
    with pytest.raises(ValueError, match="update_rule"):
        CompressedSensing(CartesianOperator(), update_rule="newton")


@pytest.mark.parametrize("rule", ["blend", "residual"])
def test_data_consistency_alone_reduces_the_error(rule):
    """Without a learned regularizer both rules are plain gradient steps."""
    scan, op, x0 = cartesian_problem()
    solver = CompressedSensing(op, regs=[], lmbda=0, update_t=False, t=0.4, update_rule=rule)
    out = solver(n_iter=5, x0=x0.clone())
    assert op.data_fidelity(out).item() < op.data_fidelity(x0).item() / 2


# --- Jacobian-free backpropagation, the point of IMUNNE ---

def test_gradients_flow_only_through_the_last_call():
    _, op, x0 = cartesian_problem()
    cnn = Scale()
    solver = make_solver(op, cnn)
    early = solver(n_iter=1, x0=x0.clone(), differentiable=False)
    assert early.grad_fn is None
    last = solver(n_iter=1, x0=early, differentiable=True)
    assert last.grad_fn is not None
    last.abs().sum().backward()
    assert cnn.scale.grad is not None and cnn.scale.grad != 0


def test_untruncated_unrolling_backpropagates_through_all_iterations():
    _, op, x0 = cartesian_problem()

    def grad_of(truncate):
        cnn = Scale()
        solver = make_solver(op, cnn, truncate_comp_graph=truncate)
        solver(n_iter=3, x0=x0.clone(), differentiable=True).abs().sum().backward()
        return cnn.scale.grad.item()

    assert grad_of(True) != pytest.approx(grad_of(False), rel=1e-3)


# --- step size and lambda ---

def test_fixed_step_has_no_trainable_parameters_besides_the_network():
    _, op, _ = cartesian_problem()
    assert [name for name, _ in make_solver(op).named_parameters()] == ["cnn.scale"]


def test_trainable_step_and_lambda_receive_gradients():
    _, op, x0 = cartesian_problem()
    solver = make_solver(op, train_t_lmbda=True, t=0.3)
    solver(n_iter=1, x0=x0.clone(), differentiable=True).abs().sum().backward()
    assert solver.t.grad is not None and solver.t.grad != 0
    assert solver.lmbda_t.grad is not None and solver.lmbda_t.grad != 0
    assert solver.t.item() == pytest.approx(0.3)
    assert solver.lmbda_t.item() == pytest.approx(0.2)


def test_trainable_lambda_needs_a_learned_regularizer():
    with pytest.raises(ValueError, match="needs a regularizer"):
        CompressedSensing(CartesianOperator(), regs=[], train_t_lmbda=True)


def test_t_forward_overrides_the_configured_step():
    _, op, x0 = cartesian_problem()
    with_override = make_solver(op, t=0.1)(n_iter=1, x0=x0.clone(), t_forward=0.3)
    configured = make_solver(op, t=0.3)(n_iter=1, x0=x0.clone())
    assert torch.allclose(with_override, configured)


# --- classic compressed sensing paths ---

@pytest.mark.parametrize("trajectory", ["cartesian", "radial"])
def test_line_search_reconstruction_lowers_the_objective(trajectory):
    """Covers update_t=True, which crashed with a NameError in the original GRE solver."""
    if trajectory == "cartesian":
        _, op, x0 = cartesian_problem()
    else:
        scan = radial_scan(SIZE, FRAMES, n_spokes=6, n_coils=2, seed=2)
        op = NufftOperator(SIZE)
        m = op.prepare(scan["kspace"][None], scan["smaps"][None], scan["traj"][None])
        x0 = op.adjoint(m)
        op.load(m)
    solver = CompressedSensing(op, lmbda=0.001, update_t=True, t=1.0)
    start = solver.calculate_loss(x0.clone(), include_dc=True, update_weights=True).item()
    out = solver(n_iter=4, x0=x0.clone()).detach()
    assert solver.calculate_loss(out, include_dc=True).item() < start


def test_eps_stops_the_iteration_and_returns_the_image_before_the_step_that_met_it():
    """Original behaviour, pinned: a first step that meets eps leaves the start image unchanged."""
    _, op, x0 = cartesian_problem()
    start = op.data_fidelity(x0).item()
    solver = CompressedSensing(op, regs=[], lmbda=0, update_t=True, t=0.4)
    out = solver(n_iter=0, x0=x0.clone(), eps=start / 2).detach()
    assert torch.equal(out, x0)


def test_eps_without_line_search_is_rejected():
    _, op, x0 = cartesian_problem()
    with pytest.raises(ValueError, match="line search"):
        CompressedSensing(op, regs=[], update_t=False)(n_iter=0, x0=x0.clone(), eps=1.0)


def test_default_regularizer_is_not_shared_between_solvers():
    first = CompressedSensing(CartesianOperator())
    second = CompressedSensing(CartesianOperator())
    assert isinstance(first.regs[0], TTV_Regularizer)
    assert first.regs[0] is not second.regs[0]


def test_ttv_weight_scales_with_the_image_maximum():
    _, op, x0 = cartesian_problem()
    solver = CompressedSensing(op, lmbda=0.01)
    solver.calculate_loss(x0, include_dc=True, update_weights=True)
    assert solver.regs[0].lmbda.item() == pytest.approx(x0.abs().max().item() * 0.01)


def test_ttv_penalises_change_over_time_only():
    regularizer = TTV_Regularizer()
    static = torch.ones(4, 8, 8, dtype=torch.complex64)
    assert regularizer.loss_fct(static).item() < 1e-3
    moving = static.clone()
    moving[2:] = 2.0
    assert regularizer.loss_fct(moving).item() == pytest.approx(64.0, abs=1e-2)


def _param_gradients(solver, x0, **kwargs):
    solver.zero_grad()
    solver(n_iter=1, x0=x0.clone(), differentiable=True, **kwargs).abs().sum().backward()
    return {name: p.grad.clone() for name, p in solver.named_parameters() if p.grad is not None}


def radial_problem():
    scan = radial_scan(SIZE, FRAMES, n_spokes=6, n_coils=2, seed=2)
    op = NufftOperator(SIZE)
    m = op.prepare(scan["kspace"][None], scan["smaps"][None], scan["traj"][None])
    x0 = op.adjoint(m)
    op.load(m)
    return scan, op, x0


@pytest.mark.parametrize("problem", [cartesian_problem, radial_problem])
@pytest.mark.parametrize("rule", ["blend", "residual"])
@pytest.mark.parametrize("train_step", [False, True])
def test_skipping_the_graph_through_the_data_gradient_keeps_gradients_identical(
    monkeypatch, problem, rule, train_step
):
    torch.manual_seed(0)
    _, op, x0 = problem()
    if rule == "residual" and train_step:
        pytest.skip("the residual rule has no lambda to train")
    solver = make_solver(op, update_rule=rule, train_t_lmbda=train_step)

    seen = []
    real_grad = solver_module.auto_grad

    def spy(*args, create_graph=False, **kwargs):
        seen.append(create_graph)
        return real_grad(*args, create_graph=create_graph, **kwargs)

    monkeypatch.setattr(solver_module, "auto_grad", spy)
    without_graph = _param_gradients(solver, x0)
    assert seen == [False]

    monkeypatch.setattr(CompressedSensing, "_gradient_needs_graph", lambda self, image: True)
    with_graph = _param_gradients(solver, x0)
    assert seen == [False, True]

    assert without_graph
    assert without_graph.keys() == with_graph.keys()
    for name, gradient in without_graph.items():
        assert torch.equal(gradient, with_graph[name]), name


def test_a_network_inside_the_loss_still_gets_its_gradient_from_the_data_step():
    torch.manual_seed(0)
    _, op, x0 = cartesian_problem()
    cnn = Scale()
    solver = CompressedSensing(
        op, regs=[DL_Regularizer(cnn=cnn, lmbda=0.2, convert=False, mode="loss")],
        lmbda=0, truncate_comp_graph=True, update_t=False, t=0.3,
    )
    solver(n_iter=1, x0=x0.clone(), differentiable=True).abs().sum().backward()
    assert cnn.scale.grad is not None and cnn.scale.grad.abs().sum() > 0


def test_untruncated_gradient_includes_the_path_through_the_data_gradient():
    """The second-order term: earlier iterations change the data gradient of later ones."""
    torch.manual_seed(0)
    _, op, x0 = cartesian_problem()
    cnn = Scale()
    solver = make_solver(op, cnn, truncate_comp_graph=False)

    def output(value):
        cnn.scale.data.fill_(value)
        return solver(n_iter=3, x0=x0.clone(), differentiable=True).abs().sum()

    output(0.5).backward()
    exact = cnn.scale.grad.item()
    step = 1e-2
    numeric = (output(0.5 + step).item() - output(0.5 - step).item()) / (2 * step)
    assert exact == pytest.approx(numeric, rel=1e-2)
