"""Scenario shared by the legacy recorder and the regression test.

Both sides get identical phantom data and identically initialised weights, run the same
train / optimizer step / train / validate sequence, and report the same numbers.
"""
import torch

from imunne.data.phantom import cartesian_scan, radial_scan

N_FRAMES = 8  # the U-Net pools three times and needs at least 2**3 frames
N_COILS = 2

# The legacy classes hardcode their image sizes, so the scenarios must use them too.
# Cartesian code never reads the size, which allows a much faster scenario.
SCENARIOS = {
    "gre": dict(trajectory="radial", size=384, n_spokes=6),
    "radial": dict(trajectory="radial", size=320, n_spokes=11),
    "perfusion": dict(trajectory="cartesian", size=96),
}
MODELS = ("imunne", "cunet")


def scan_for(modality):
    spec = dict(SCENARIOS[modality])
    if spec.pop("trajectory") == "radial":
        return radial_scan(n_frames=N_FRAMES, n_coils=N_COILS, seed=7, **spec)
    return cartesian_scan(n_frames=N_FRAMES, n_coils=N_COILS, seed=7, **spec)


def seeded_init(module, seed=1234, std=0.15):
    """Reinitialise parameters from their sorted names, independent of construction order."""
    with torch.no_grad():
        for offset, (_, param) in enumerate(sorted(module.named_parameters())):
            generator = torch.Generator().manual_seed(seed + offset)
            param.copy_(torch.randn(param.shape, generator=generator) * std)


def _stats(tensor):
    tensor = tensor.detach().to(torch.complex64)
    return dict(
        shape=list(tensor.squeeze().shape),
        norm=tensor.abs().pow(2).sum().sqrt().item(),
        sum_real=tensor.real.sum().item(),
        sum_imag=tensor.imag.sum().item(),
        max_abs=tensor.abs().max().item(),
    )


def run_scenario(model, cnn, make_train_batch, make_val_batch):
    """Run the fixed sequence and return everything that must not change.

    Args:
        model: a LightningModule, used without a Trainer.
        cnn: the module whose output is captured and whose gradients are compared.
        make_train_batch, make_val_batch: callables giving fresh batches, because the
            Cartesian adjoint masks its input in place.
    """
    logged = {}
    model.log = lambda name, value, **_: logged.__setitem__(name, float(value))
    captured = {}
    cnn.register_forward_hook(lambda _m, _i, out: captured.__setitem__("cnn", out))
    optimizer = model.configure_optimizers()["optimizer"]

    model.train()
    loss_first = model.training_step(make_train_batch(), 0)
    train_logs = dict(logged)
    loss_first.backward()
    grads = {
        name: param.grad.abs().pow(2).sum().sqrt().item()
        for name, param in sorted(cnn.named_parameters())
    }
    extra_grads = {
        name.rsplit(".", 1)[-1]: None if param.grad is None else param.grad.abs().sum().item()
        for name, param in model.named_parameters()
        if name in ("cs.t", "cs.lmbda_t", "t", "t_decay")
    }
    cnn_out_train = _stats(captured["cnn"])
    optimizer.step()
    optimizer.zero_grad()

    logged.clear()
    loss_second = model.training_step(make_train_batch(), 0)

    logged.clear()
    model.eval()
    with torch.no_grad():
        model.validation_step(make_val_batch(), 0)
    val_logs = dict(logged)

    return dict(
        loss_first=loss_first.item(),
        loss_second=loss_second.item(),
        train_logs=train_logs,
        val_logs=val_logs,
        cnn_grads=grads,
        extra_grads=extra_grads,
        cnn_out_train=cnn_out_train,
        cnn_out_val=_stats(captured["cnn"]),
        optimizer_groups=[
            dict(n_params=len(g["params"]), lr=g["lr"]) for g in optimizer.param_groups
        ],
    )
