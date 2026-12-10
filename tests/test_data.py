import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from imunne.config import SAMPLE_IMAGE_SIZE, get_config, sample_config
from imunne.data.dataset import KspaceOnlyDataset, MRIDataset
from imunne.data.phantom import (
    DATASETS,
    SPLITS,
    cartesian_scan,
    cine_phantom,
    coil_maps,
    perfusion_phantom,
    radial_scan,
    radial_trajectory,
    write_dataset,
)

REPO = Path(__file__).resolve().parents[1]
SAMPLE_DATA = REPO / "sample_data"
SIZE = 32


# --- phantoms ---

@pytest.mark.parametrize("build", [cine_phantom, perfusion_phantom])
def test_phantoms_are_seeded_complex_videos(build):
    video = build(SIZE, 8, seed=4)
    assert video.shape == (8, SIZE, SIZE) and video.dtype == torch.complex64
    assert torch.equal(video, build(SIZE, 8, seed=4))
    assert not torch.equal(video, build(SIZE, 8, seed=5))
    assert video.abs().max() < 1.5


def test_cine_phantom_beats():
    video = cine_phantom(64, 16).abs()
    centre_area = (video[:, 20:44, 20:44] > 0.8).sum(dim=(1, 2))
    assert centre_area[8] < 0.6 * centre_area[0]  # the blood pool shrinks in systole
    assert centre_area[15] > 0.8 * centre_area[0]  # and refills


def test_perfusion_bolus_reaches_right_ventricle_before_left():
    video = perfusion_phantom(64, 32, seed=1).abs()
    rv_curve = video[:, 34, 16:22].mean(dim=1)
    lv_curve = video[:, 34, 32:36].mean(dim=1)
    assert rv_curve.argmax() < lv_curve.argmax()


def test_coil_maps_are_normalised_per_pixel():
    maps = coil_maps(SIZE, 4)
    assert maps.shape == (4, SIZE, SIZE)
    assert torch.allclose(maps.abs().pow(2).sum(dim=0), torch.ones(SIZE, SIZE), atol=1e-5)


def test_radial_trajectory_layout_and_range():
    traj = radial_trajectory(SIZE, 6, 8)
    assert traj.shape == (8, 2, 6 * SIZE)
    assert traj.abs().max() <= torch.pi + 1e-5
    spokes = traj.reshape(8, 2, 6, SIZE)
    assert torch.allclose(spokes[..., SIZE // 2], torch.zeros(8, 2, 6))  # every spoke crosses k=0
    assert not torch.allclose(spokes[0, :, 0], spokes[0, :, 1])


def test_scan_shapes_follow_the_on_disk_conventions():
    radial = radial_scan(SIZE, 8, n_spokes=6, n_coils=2)
    assert radial["kspace"].shape == (SIZE, 2, 8, 6)
    assert radial["smaps"].shape == (2, SIZE, SIZE)
    assert radial["traj"].shape == (8, 2, 6 * SIZE)
    assert radial["target"].shape == (8, 1, SIZE, SIZE)
    cartesian = cartesian_scan(SIZE, 8, n_coils=2)
    assert cartesian["kspace"].shape == (8, 2, SIZE, SIZE)
    assert cartesian["target"].shape == (8, SIZE, SIZE)
    assert (cartesian["kspace"] == 0).float().mean() > 0.5  # really undersampled


def test_unknown_phantom_kind_is_rejected():
    with pytest.raises(ValueError, match="unknown phantom kind"):
        radial_scan(SIZE, 8, kind="brain")


# --- datasets ---

@pytest.fixture(scope="module")
def data_root(tmp_path_factory):
    return write_dataset(tmp_path_factory.mktemp("phantoms"), size=SIZE, n_frames=8, n_coils=2)


@pytest.mark.parametrize("name", ["gre", "radial", "perfusion"])
@pytest.mark.parametrize("split", SPLITS)
def test_dataset_finds_every_scan(data_root, name, split):
    config = sample_config(name, image_size=SIZE)
    dataset = MRIDataset.from_config(config, data_root, split)
    assert len(dataset) == SPLITS[split]
    item = dataset[0]
    assert item["name"].endswith("cs_recon.pt")
    assert item["kspace"].is_complex() and item["smaps"].is_complex() and item["target"].is_complex()
    assert ("traj" in item) == (config.trajectory == "radial")


def test_frame_range_selects_frames_in_all_tensors(data_root):
    full = MRIDataset(data_root, "GRE", "training", "radial")[0]
    part = MRIDataset(data_root, "GRE", "training", "radial", frame_range=(2, 6))[0]
    assert torch.equal(part["kspace"], full["kspace"][:, :, 2:6])
    assert torch.equal(part["traj"], full["traj"][2:6])
    assert torch.equal(part["target"], full["target"][2:6])
    assert torch.equal(part["smaps"], full["smaps"])  # maps have no frame axis


def test_cartesian_frame_range_uses_the_first_axis(data_root):
    full = MRIDataset(data_root, "Perfusion", "training", "cartesian")[0]
    part = MRIDataset(data_root, "Perfusion", "training", "cartesian", frame_range=(2, 6))[0]
    assert torch.equal(part["kspace"], full["kspace"][2:6])


def test_readout_crop_keeps_kspace_trajectory_and_images_consistent(data_root):
    full = MRIDataset(data_root, "GRE", "training", "radial")[0]
    item = MRIDataset(data_root, "GRE", "training", "radial", crop_readout=4)[0]
    assert item["kspace"].shape[0] == SIZE - 8
    assert item["smaps"].shape[-2:] == (SIZE - 8, SIZE - 8)
    assert item["target"].shape[-2:] == (SIZE - 8, SIZE - 8)
    assert item["traj"].shape[-1] == 6 * (SIZE - 8)
    spokes = full["traj"].reshape(8, 2, 6, SIZE)[..., 4:-4].reshape(8, 2, -1)
    assert torch.equal(item["traj"], spokes)


def test_aux_suffix_shares_maps_and_trajectory_between_scan_variants(tmp_path):
    root = write_dataset(tmp_path, size=SIZE, n_frames=8, n_coils=2, datasets=["GRE"],
                         splits={"testing": 1})
    folder = root / "GRE" / "testing"
    (folder / "kspace" / "phantom_000_kspace.pt").rename(folder / "kspace" / "phantom_000_noisy_kspace.pt")
    (folder / "cs_recon" / "phantom_000_cs_recon.pt").rename(folder / "cs_recon" / "phantom_000_noisy_cs_recon.pt")
    item = MRIDataset(root, "GRE", "testing", "radial", aux_suffix="_noisy")[0]
    assert item["name"] == "phantom_000_noisy_cs_recon.pt"
    assert item["smaps"].shape == (2, SIZE, SIZE)


def test_missing_data_gives_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="cs_recon"):
        MRIDataset(tmp_path, "GRE", "training", "radial")


@pytest.mark.parametrize("kwargs,message", [
    (dict(split="train", trajectory="radial"), "unknown split"),
    (dict(split="training", trajectory="spiral"), "unknown trajectory"),
])
def test_bad_arguments_are_rejected(tmp_path, kwargs, message):
    with pytest.raises(ValueError, match=message):
        MRIDataset(tmp_path, "GRE", **kwargs)


def test_kspace_only_dataset(tmp_path):
    (tmp_path / "kspace").mkdir()
    (tmp_path / "smaps").mkdir()
    torch.save(torch.ones(10, 2), tmp_path / "kspace" / "a_kspace.pt")
    torch.save(torch.ones(10, 2), tmp_path / "smaps" / "a_smaps.pt")
    item = KspaceOnlyDataset(tmp_path, max_frames=4)[0]
    assert item["kspace"].shape == (4, 2) and item["smaps"].shape == (4, 2)


def test_importing_the_package_needs_no_data_or_environment():
    """The old dataloaders read DATA_PATH and listed folders at import time."""
    env = {k: v for k, v in os.environ.items() if k != "DATA_PATH"}
    code = "import imunne.data.dataset, imunne.config, imunne.models, imunne.train"
    subprocess.run([sys.executable, "-W", "ignore", "-c", code], check=True, env=env, cwd=REPO)


# --- the data shipped with the repository ---

def test_every_modality_has_its_sample_data():
    for name in ("gre", "radial", "perfusion"):
        config = sample_config(name)
        for split, count in SPLITS.items():
            assert len(MRIDataset.from_config(config, SAMPLE_DATA, split)) == count


def test_sample_data_matches_the_sample_configuration():
    for name in ("gre", "radial", "perfusion"):
        item = MRIDataset.from_config(sample_config(name), SAMPLE_DATA, "training")[0]
        assert item["target"].shape[-1] == SAMPLE_IMAGE_SIZE
        assert item["target"].shape[0] >= 8  # the U-Net's minimum


def test_sample_data_stays_small():
    size = sum(f.stat().st_size for f in SAMPLE_DATA.rglob("*") if f.is_file())
    assert size < 8 * 1024 * 1024, "sample_data is meant to stay small enough to live in git"


def test_sample_data_can_be_regenerated(tmp_path):
    """The generator reproduces the shipped files, up to floating point differences."""
    write_dataset(tmp_path, size=SAMPLE_IMAGE_SIZE, n_frames=8, n_coils=4)
    shipped = sorted(p.relative_to(SAMPLE_DATA) for p in SAMPLE_DATA.rglob("*.pt"))
    assert shipped == sorted(p.relative_to(tmp_path) for p in tmp_path.rglob("*.pt"))
    for relative in shipped:
        a = torch.load(SAMPLE_DATA / relative, weights_only=True)
        b = torch.load(tmp_path / relative, weights_only=True)
        assert torch.allclose(a, b, atol=1e-4), relative


def test_dataset_table_covers_every_modality():
    assert {get_config(n).dataset for n in ("gre", "radial", "perfusion")} == set(DATASETS)
