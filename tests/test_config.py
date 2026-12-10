"""Pins the values the original per-modality scripts used, so a change is always a decision."""
import pytest

from imunne.config import CONFIGS, ModalityConfig, Perceptual, get_config, sample_config


@pytest.mark.parametrize("name,expected", [
    ("gre", dict(image_size=384, n_iter=4, update_rule="blend", lmbda=0.11, t=1.3,
                 train_t_lmbda=False, t_schedule=None, view_sharing=True, ttv_lmbda=0.001,
                 imunne_val_crop=80, dataset="GRE", trajectory="radial")),
    ("radial", dict(image_size=320, n_iter=5, update_rule="residual", t_schedule=(0.8, 1.0),
                    view_sharing=False, ttv_lmbda=None, imunne_val_crop=80,
                    dataset="Rad_crossvalidation", trajectory="radial")),
    ("perfusion", dict(image_size=384, n_iter=4, update_rule="blend", lmbda=0.12, t=1.3,
                       train_t_lmbda=True, ttv_lmbda=0.001, imunne_val_crop=0,
                       dataset="Perfusion", trajectory="cartesian")),
])
def test_imunne_settings(name, expected):
    config = get_config(name)
    assert {key: getattr(config, key) for key in expected} == expected


@pytest.mark.parametrize("name,vgg,crop,max_frames,train,val", [
    ("gre", "vgg19", 96, None, Perceptual("complex", 2e-3), Perceptual("complex", 2e-3)),
    ("radial", "vgg16", 80, 40, Perceptual("magnitude", 1e-5), Perceptual("complex", 1e-4)),
    ("perfusion", "vgg16", 0, None, Perceptual("magnitude", 1e-5), Perceptual("complex", 1e-4)),
])
def test_cunet_settings(name, vgg, crop, max_frames, train, val):
    config = get_config(name)
    assert (config.vgg, config.cunet_crop, config.cunet_max_frames) == (vgg, crop, max_frames)
    assert (config.cunet_train_perceptual, config.cunet_val_perceptual) == (train, val)


@pytest.mark.parametrize("name,imunne,cunet,clip", [
    ("gre", (5e-4, 500), (5e-4, 1000), 0.5),
    ("radial", (5e-4, 500), (5e-4, 500), None),
    ("perfusion", (2e-4, 100), (2e-4, 100), None),
])
def test_training_schedule(name, imunne, cunet, clip):
    config = get_config(name)
    assert (config.imunne.lr, config.imunne.max_epochs) == imunne
    assert (config.cunet.lr, config.cunet.max_epochs) == cunet
    assert config.cunet.gradient_clip_val == clip
    assert config.imunne.gradient_clip_val is None
    assert (config.accumulate_grad_batches, config.check_val_every_n_epoch) == (7, 10)
    assert config.frame_range == (5, 45)


def test_overrides_do_not_touch_the_paper_configuration():
    assert get_config("gre", n_iter=9).n_iter == 9
    assert get_config("gre").n_iter == 4


def test_unknown_modality_lists_the_options():
    with pytest.raises(ValueError, match="gre.*perfusion.*radial"):
        get_config("flash")


@pytest.mark.parametrize("name", sorted(CONFIGS))
@pytest.mark.parametrize("build", [get_config, sample_config])
def test_config_survives_the_checkpoint_round_trip(name, build):
    config = build(name)
    assert ModalityConfig.from_dict(config.to_dict()) == config


@pytest.mark.parametrize("name", sorted(CONFIGS))
def test_sample_config_changes_only_what_the_demo_needs(name):
    paper, sample = get_config(name), sample_config(name)
    assert sample.image_size == 48 and sample.frame_range is None
    for field in ("update_rule", "n_iter", "lmbda", "train_t_lmbda", "view_sharing", "ttv_lmbda",
                  "vgg", "dataset", "trajectory", "cunet_train_perceptual", "cunet_val_perceptual"):
        assert getattr(sample, field) == getattr(paper, field), field
