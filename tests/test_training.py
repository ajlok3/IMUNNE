"""End-to-end behaviour through a real Trainer, on the data shipped with the repository."""
import logging

import pytest
import torch

from imunne import train as train_module
from imunne.config import Perceptual, get_config, sample_config
from imunne.data.dataset import MRIDataset
from imunne.data.phantom import write_dataset
from imunne.losses import build_vgg, perceptual_loss
from imunne.models import IMUNNE, MODELS, CUNet, convert_legacy_state_dict, load_pretrained
from imunne.train import SAMPLE_DATA, make_loaders, make_trainer

CASES = [(m, n) for m in ("gre", "radial", "perfusion") for n in ("imunne", "cunet")]

logging.getLogger("pytorch_lightning").setLevel(logging.ERROR)


def trainer_for(config, name, epochs, root, **kwargs):
    return make_trainer(
        config, name, epochs, accelerator="cpu", devices=1, default_root_dir=root,
        enable_progress_bar=False, enable_model_summary=False, **kwargs,
    )


def fit(modality, name, epochs, root, seed=0, **trainer_kwargs):
    torch.manual_seed(seed)
    config = sample_config(modality)
    model = MODELS[name](config, vgg_weights=None)
    loaders = make_loaders(config, SAMPLE_DATA, num_workers=0)
    trainer = trainer_for(config, name, epochs, root, **trainer_kwargs)
    trainer.fit(model, *loaders)
    return model, trainer, loaders


def one_scan(modality, split="validation"):
    item = MRIDataset.from_config(sample_config(modality), SAMPLE_DATA, split)[0]
    return {key: value[None] if torch.is_tensor(value) else [value] for key, value in item.items()}


@pytest.mark.parametrize("modality,name", CASES)
def test_trains_and_validates_with_a_real_trainer(modality, name, tmp_path):
    model, trainer, _ = fit(modality, name, 2, tmp_path, check_val_every_n_epoch=1)
    assert trainer.global_step == 4  # two scans, two epochs
    metrics = trainer.callback_metrics
    assert torch.isfinite(metrics["combined_loss_epoch"])
    assert torch.isfinite(metrics["val_combined_loss_epoch"])
    assert (tmp_path / "lightning_logs").exists()


@pytest.mark.parametrize("modality,name", CASES)
def test_forward_reconstructs_a_scan_without_a_target(modality, name):
    """Perfusion's forward crashed on unpacking, and reshaped k-space as radial, in the original."""
    model = MODELS[name](sample_config(modality), vgg_weights=None)
    batch = one_scan(modality)
    target = batch.pop("target")[0]
    with torch.no_grad():
        out = model(batch)
    assert out.squeeze().shape == target.squeeze().shape
    assert out.is_complex()


def test_cunet_forward_accepts_an_initial_image_directly():
    model = CUNet(sample_config("radial"), vgg_weights=None)
    assert model(torch.randn(8, 48, 48, dtype=torch.complex64)).shape == (8, 48, 48)


@pytest.mark.parametrize("modality,expected", [
    ("gre", {"L2", "combined_loss", "lambda"}),
    ("radial", {"L2", "combined_loss", "t", "t_decay"}),
    ("perfusion", {"L2", "combined_loss", "t", "lambda"}),
])
def test_imunne_logs_the_solver_state_of_its_modality(modality, expected, tmp_path):
    _, trainer, _ = fit(modality, "imunne", 1, tmp_path)
    assert {key.removesuffix("_epoch") for key in trainer.callback_metrics} >= expected


def test_only_the_network_and_learned_step_are_optimised():
    def trainable(model):
        groups = model.configure_optimizers()["optimizer"].param_groups
        ids = {id(p) for group in groups for p in group["params"]}
        return {name for name, p in model.named_parameters() if id(p) in ids and p.requires_grad}

    perfusion = trainable(IMUNNE(sample_config("perfusion"), vgg_weights=None))
    assert {"cs.t", "cs.lmbda_t"} <= perfusion
    assert not any(name.startswith("vgg") for name in perfusion)
    cunet = trainable(CUNet(sample_config("radial"), vgg_weights=None))
    assert cunet and all(name.startswith("cnn.") for name in cunet)


def test_scheduled_step_is_not_trained_but_keeps_its_ten_times_learning_rate_group():
    model = IMUNNE(sample_config("radial"), vgg_weights=None)
    groups = model.configure_optimizers()["optimizer"].param_groups
    assert [g["lr"] for g in groups] == pytest.approx([1e-3, 1e-2, 1e-2])
    assert not model.t.requires_grad and not model.t_decay.requires_grad


def test_checkpoint_round_trip_restores_the_model(tmp_path):
    model, trainer, _ = fit("perfusion", "imunne", 1, tmp_path)
    path = tmp_path / "model.ckpt"
    trainer.save_checkpoint(path)
    restored = IMUNNE.load_from_checkpoint(path, map_location="cpu")
    assert restored.config == model.config
    batch = one_scan("perfusion")
    assert torch.allclose(model.cpu()(batch), restored(one_scan("perfusion")), atol=1e-5)


def test_perfusion_can_fine_tune_from_a_radial_checkpoint(tmp_path):
    """How perfusion was trained originally: radial weights, with lambda reset to 0.12."""
    radial, trainer, _ = fit("radial", "imunne", 1, tmp_path)
    path = tmp_path / "radial.ckpt"
    trainer.save_checkpoint(path)

    perfusion = IMUNNE(sample_config("perfusion"), vgg_weights=None)
    load_pretrained(perfusion, path)
    for key, value in radial.cs.cnn.state_dict().items():
        assert torch.equal(perfusion.cs.cnn.state_dict()[key], value.cpu()), key
    assert perfusion.cs.lmbda_t.item() == pytest.approx(0.12)


def legacy_state_dict(model, vgg_name):
    """A state dict as the original modules stored it."""
    state = {}
    for key, value in model.state_dict().items():
        if key.startswith("vgg."):
            key = vgg_name + key[3:]
        elif key.startswith("cs.operator."):
            key = "cs." + key[len("cs.operator."):]
        state[key] = value
    state["pre_transform.table_0"] = torch.zeros(1)
    return state


def test_legacy_checkpoint_weights_load(tmp_path):
    source = IMUNNE(get_config("gre", image_size=32), vgg_weights=None)
    state = legacy_state_dict(source, "vgg16")
    state["cs.t"] = torch.tensor([0.2])  # stored by the original GRE solver, never read
    path = tmp_path / "legacy.ckpt"
    torch.save({"state_dict": state}, path)

    model = IMUNNE(get_config("gre", image_size=32), vgg_weights=None)
    load_pretrained(model, path)
    for key, value in source.cs.cnn.state_dict().items():
        assert torch.equal(model.cs.cnn.state_dict()[key], value), key
    for key, value in source.vgg.state_dict().items():
        assert torch.equal(model.vgg.state_dict()[key], value), key


def test_mismatched_checkpoint_is_rejected(tmp_path):
    path = tmp_path / "other.ckpt"
    torch.save({"state_dict": {"something.else": torch.zeros(1)}}, path)
    with pytest.raises(ValueError, match="does not fit"):
        load_pretrained(IMUNNE(sample_config("gre"), vgg_weights=None), path)


def test_convert_renames_vgg_and_drops_buffers():
    converted = convert_legacy_state_dict({
        "vgg19.0.weight": 1, "cs.cnn.a": 2, "cs.forward_op.x": 3, "cs.adj_op.x": 4, "pre_transform.x": 5,
    })
    assert converted == {"vgg.0.weight": 1, "cs.cnn.a": 2}


# --- perceptual loss ---

def test_vgg_is_frozen_and_takes_one_channel():
    vgg = build_vgg("vgg16", None)
    assert not any(p.requires_grad for p in vgg.parameters())
    assert vgg(torch.zeros(1, 1, 16, 16)).shape[1] == 256


def test_imagenet_weights_are_what_pretrained_true_selected(monkeypatch):
    """Checked without the 500 MB download."""
    calls = []
    real = build_vgg.__globals__["torchvision"].models.vgg19

    def recording(weights=None):
        calls.append(weights)
        return real(weights=None)

    monkeypatch.setattr(build_vgg.__globals__["torchvision"].models, "vgg19", recording)
    build_vgg("vgg19", "imagenet")
    assert calls == ["IMAGENET1K_V1"]


def test_unknown_vgg_weights_are_rejected():
    with pytest.raises(ValueError, match="VGG weights"):
        build_vgg("vgg16", "places365")


def test_perceptual_modes():
    vgg = build_vgg("vgg16", None)
    x = torch.randn(2, 1, 16, 16, dtype=torch.complex64)
    assert perceptual_loss(vgg, x, x, Perceptual("complex", 1.0)).item() == 0
    assert perceptual_loss(vgg, x, x * 1j, Perceptual("magnitude", 1.0)).item() == 0  # phase-blind
    assert perceptual_loss(vgg, x, x * 1j, Perceptual("complex", 1.0)).item() > 0
    weighted = perceptual_loss(vgg, x, x * 2, Perceptual("complex", 2.0)).item()
    assert weighted == pytest.approx(2 * perceptual_loss(vgg, x, x * 2, Perceptual("complex", 1.0)).item())
    with pytest.raises(ValueError, match="perceptual mode"):
        perceptual_loss(vgg, x, x, Perceptual("ssim", 1.0))


# --- trainer and command line ---

def test_trainer_takes_its_settings_from_the_config(tmp_path):
    trainer = trainer_for(get_config("gre"), "cunet", None, tmp_path)
    assert trainer.max_epochs == 1000
    assert trainer.gradient_clip_val == 0.5
    assert trainer.accumulate_grad_batches == 7
    assert trainer.check_val_every_n_epoch == 10
    assert trainer_for(get_config("gre"), "imunne", None, tmp_path).gradient_clip_val is None


def test_command_line_trains_on_the_sample_data(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    train_module.main([
        "--modality", "radial", "--model", "cunet", "--sample", "--accelerator", "cpu",
        "--num-workers", "0", "--max-epochs", "1", "--lr", "0.0005",
    ])
    assert (tmp_path / "lightning_logs").exists()


def test_command_line_trains_on_generated_phantoms_of_any_size(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    write_dataset(tmp_path / "phantoms", size=32, n_frames=8, n_coils=2, datasets=["GRE"])
    train_module.main([
        "--modality", "gre", "--data-root", str(tmp_path / "phantoms"), "--image-size", "32",
        "--accelerator", "cpu", "--num-workers", "0", "--max-epochs", "1",
    ])
    assert (tmp_path / "lightning_logs").exists()


def test_data_of_the_wrong_size_gives_a_clear_error():
    model = IMUNNE(get_config("radial"), vgg_weights=None)  # the paper configuration expects 320
    with pytest.raises(ValueError, match="48 px images.*expects 320"):
        model(one_scan("radial"))


def test_image_size_does_not_apply_to_the_fixed_sample_data(capsys):
    with pytest.raises(SystemExit):
        train_module.main(["--modality", "gre", "--sample", "--image-size", "64"])
    assert "fixed size" in capsys.readouterr().err


def test_command_line_needs_a_data_source(capsys):
    with pytest.raises(SystemExit):
        train_module.main(["--modality", "radial"])
    assert "--data-root" in capsys.readouterr().err


def test_parse_devices():
    assert train_module._parse_devices("auto") == "auto"
    assert train_module._parse_devices("0,1") == [0, 1]


# --- does it actually learn? ---

@pytest.mark.slow
@pytest.mark.parametrize("modality", ["gre", "radial", "perfusion"])
def test_imunne_beats_the_baseline_on_an_unseen_scan(modality, tmp_path):
    """The method's central claim, reproduced on phantoms: it should beat CU-Net and gridding."""
    results = {}
    for name in ("imunne", "cunet"):
        _, trainer, _ = fit(modality, name, 100, tmp_path / name)
        results[name] = trainer.callback_metrics["val_L2_epoch"].item()

    config = sample_config(modality)
    model = IMUNNE(config, vgg_weights=None)
    batch = one_scan(modality)
    op = model.cs.operator
    x0 = op.adjoint(model._measure(batch, op))
    x0 = x0 if x0.ndim == 4 else x0.unsqueeze(1)
    target = batch["target"][0]
    target = target if target.ndim == 4 else target.unsqueeze(1)
    crop = config.imunne_val_crop
    if crop:
        x0, target = x0[..., crop:-crop, crop:-crop], target[..., crop:-crop, crop:-crop]
    gridding = (x0 - target).abs().pow(2).sum().item()

    assert results["imunne"] < gridding, results
    assert results["imunne"] < results["cunet"], results


def test_a_run_shorter_than_the_validation_interval_leaves_a_loadable_checkpoint(tmp_path):
    fit("radial", "imunne", 2, tmp_path)
    saved = list(tmp_path.rglob("*.ckpt"))
    assert [path.name for path in saved] == ["epoch=1-step=4.ckpt"]
    IMUNNE.load_from_checkpoint(saved[0], map_location="cpu")


def test_only_the_latest_checkpoint_is_kept_across_a_validation(tmp_path):
    fit("radial", "cunet", 11, tmp_path)
    assert [path.name for path in tmp_path.rglob("*.ckpt")] == ["epoch=10-step=22.ckpt"]


def test_checkpointing_can_be_turned_off(tmp_path):
    fit("radial", "cunet", 1, tmp_path, enable_checkpointing=False)
    assert not list(tmp_path.rglob("*.ckpt"))
