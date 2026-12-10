"""Everything that differs between the supported acquisitions, in one place.

Values reproduce the original per-folder scripts; tests/test_golden.py checks the resulting
behaviour against a recording of that code. Where a value looks surprising it is usually
historical, and changing it may change results reproduced from the paper:

* ``gre`` and ``perfusion`` use the ``blend`` update, ``radial`` the newer ``residual`` update.
* Validation losses are computed differently from training losses in most modalities, so
  ``val_combined_loss`` and ``combined_loss`` are not directly comparable.
"""
from dataclasses import asdict, dataclass, replace
from typing import Optional, Tuple


@dataclass(frozen=True)
class Perceptual:
    """Perceptual loss: VGG features of the ``magnitude`` or of ``complex`` (real + imag) parts."""

    mode: str
    weight: float


@dataclass(frozen=True)
class ModelSettings:
    """Training settings that differ between IMUNNE and the CU-Net baseline."""

    lr: float
    max_epochs: int
    gradient_clip_val: Optional[float] = None


@dataclass(frozen=True)
class ModalityConfig:
    name: str

    # Data
    dataset: str  # folder under the data root
    trajectory: str  # "radial" or "cartesian"
    image_size: int
    frame_range: Optional[Tuple[int, int]] = (5, 45)  # frames kept from each scan
    crop_readout: int = 0  # readout samples and pixels removed per side when loading
    spokes_per_frame: int = 6  # only used by view sharing

    # IMUNNE
    imunne: ModelSettings = ModelSettings(lr=5e-4, max_epochs=500)
    n_iter: int = 4
    update_rule: str = "blend"
    lmbda: float = 0.11  # blending weight; the residual update ignores it
    t: float = 1.3  # step size
    train_t_lmbda: bool = False  # learn t and lambda
    t_schedule: Optional[Tuple[float, float]] = None  # (t, decay): iteration i uses t * decay**i
    view_sharing: bool = False  # IMUNNE only; CU-Net always sees the acquired spokes
    ttv_lmbda: Optional[float] = None  # temporal TV weight; None disables the regularizer
    imunne_val_crop: int = 0
    imunne_val_perceptual: Perceptual = Perceptual("complex", 1e-4)

    # CU-Net, the single forward pass baseline
    cunet: ModelSettings = ModelSettings(lr=5e-4, max_epochs=500)
    vgg: str = "vgg16"  # CU-Net losses and IMUNNE validation; see IMUNNE_VGG below
    cunet_crop: int = 0
    cunet_max_frames: Optional[int] = None
    cunet_train_perceptual: Perceptual = Perceptual("magnitude", 1e-5)
    cunet_val_perceptual: Perceptual = Perceptual("complex", 1e-4)

    # Trainer
    accumulate_grad_batches: int = 7
    check_val_every_n_epoch: int = 10

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, values):
        values = dict(values)
        for key in ("imunne", "cunet"):
            values[key] = ModelSettings(**values[key])
        for key in ("imunne_val_perceptual", "cunet_train_perceptual", "cunet_val_perceptual"):
            values[key] = Perceptual(**values[key])
        for key in ("frame_range", "t_schedule"):
            if values.get(key) is not None:
                values[key] = tuple(values[key])
        return cls(**values)


# IMUNNE validates with VGG16 in every modality; only the GRE CU-Net baseline uses VGG19.
IMUNNE_VGG = "vgg16"

GRE = ModalityConfig(
    name="gre",
    dataset="GRE",
    trajectory="radial",
    image_size=384,
    imunne=ModelSettings(lr=5e-4, max_epochs=500),
    n_iter=4,
    update_rule="blend",
    lmbda=0.11,
    t=1.3,
    view_sharing=True,
    ttv_lmbda=0.001,
    imunne_val_crop=80,
    cunet=ModelSettings(lr=5e-4, max_epochs=1000, gradient_clip_val=0.5),
    vgg="vgg19",
    cunet_crop=96,
    cunet_train_perceptual=Perceptual("complex", 2e-3),
    cunet_val_perceptual=Perceptual("complex", 2e-3),
)

RADIAL = ModalityConfig(
    name="radial",
    dataset="Rad_crossvalidation",
    trajectory="radial",
    image_size=320,
    imunne=ModelSettings(lr=5e-4, max_epochs=500),
    n_iter=5,
    update_rule="residual",
    lmbda=0.15,
    t_schedule=(0.8, 1.0),
    imunne_val_crop=80,
    cunet=ModelSettings(lr=5e-4, max_epochs=500),
    cunet_crop=80,
    cunet_max_frames=40,
)

PERFUSION = ModalityConfig(
    name="perfusion",
    dataset="Perfusion",
    trajectory="cartesian",
    image_size=384,
    imunne=ModelSettings(lr=2e-4, max_epochs=100),
    n_iter=4,
    update_rule="blend",
    lmbda=0.12,
    t=1.3,
    train_t_lmbda=True,
    ttv_lmbda=0.001,
    cunet=ModelSettings(lr=2e-4, max_epochs=100),
)

CONFIGS = {config.name: config for config in (GRE, RADIAL, PERFUSION)}


def get_config(name, **overrides):
    """Look up a modality by name and optionally override fields."""
    if name not in CONFIGS:
        raise ValueError(f"unknown modality {name!r}; expected one of {sorted(CONFIGS)}")
    return replace(CONFIGS[name], **overrides)


SAMPLE_IMAGE_SIZE = 48
SAMPLE_LR = 1e-3
SAMPLE_EPOCHS = 100
# Step sizes inside the stability limit of the data-consistency step on the phantoms (t < 2/L,
# with L about 10 for radial and 2 for Cartesian data). The paper configurations above are beyond
# that limit on the phantoms, which only stays bounded for a few unrolled iterations.
SAMPLE_STEP_SIZES = {"gre": 0.15, "radial": 0.15, "perfusion": 0.9}


def sample_config(name, image_size=SAMPLE_IMAGE_SIZE, **overrides):
    """Configuration for phantoms such as ``sample_data/``: a demo, not the paper's."""
    config = get_config(name)
    crop = image_size // 4
    t = SAMPLE_STEP_SIZES[name]
    settings = dict(
        image_size=image_size,
        frame_range=None,
        t=t,
        t_schedule=None if config.t_schedule is None else (t, config.t_schedule[1]),
        imunne_val_crop=crop if config.imunne_val_crop else 0,
        cunet_crop=crop if config.cunet_crop else 0,
        accumulate_grad_batches=1,
        check_val_every_n_epoch=10,
        imunne=replace(config.imunne, lr=SAMPLE_LR, max_epochs=SAMPLE_EPOCHS),
        cunet=replace(config.cunet, lr=SAMPLE_LR, max_epochs=SAMPLE_EPOCHS),
    )
    settings.update(overrides)
    return replace(config, **settings)
