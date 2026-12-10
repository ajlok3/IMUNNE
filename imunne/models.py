"""Lightning modules: IMUNNE and its single forward pass baseline, CU-Net."""
import logging

import pytorch_lightning as pl
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import StepLR

from imunne.config import IMUNNE_VGG, ModalityConfig
from imunne.cu_net.complex_unet import Complex2DtUNet
from imunne.losses import build_vgg, l2_loss, perceptual_loss
from imunne.operators import CartesianOperator, NufftOperator
from imunne.regularizers import DL_Regularizer, TTV_Regularizer
from imunne.solver import CompressedSensing

logger = logging.getLogger(__name__)


def build_cnn():
    """The network shared by every modality; it needs at least 8 frames (it pools 3 times)."""
    return Complex2DtUNet(dim=3, n_filters=4, n_enc_stages=3, res_connection=False, truncate_batch=True)


def build_operator(config, view_sharing=False):
    if config.trajectory == "radial":
        return NufftOperator(
            config.image_size, view_sharing=view_sharing, spokes_per_frame=config.spokes_per_frame
        )
    if config.trajectory == "cartesian":
        return CartesianOperator()
    raise ValueError(f"unknown trajectory {config.trajectory!r}")


def _crop(x, c):
    return x[..., c:-c, c:-c] if c else x


def _with_coil_axis(x):
    """Bring ``[frames, x, y]`` images to the ``[frames, 1, x, y]`` the losses use."""
    return x.unsqueeze(1) if x.ndim == 3 else x


def _target(batch):
    return _with_coil_axis(batch["target"][0])


class _ReconstructionModule(pl.LightningModule):
    """What IMUNNE and CU-Net share: configuration, step bookkeeping and logging."""

    def __init__(self, config, lr, vgg_weights):
        super().__init__()
        # A plain dict in the hyperparameters keeps checkpoints loadable without pickled classes.
        self.save_hyperparameters(dict(config=config.to_dict(), lr=lr, vgg_weights=vgg_weights))
        self.config = config
        self.learning_rate = lr

    def _measure(self, batch, operator):
        return operator.prepare(batch["kspace"], batch["smaps"], batch.get("traj"))

    def _log(self, name, value):
        self.log(name, value, on_step=True, on_epoch=True, batch_size=1)

    def _with_scheduler(self, optimizer):
        return {"optimizer": optimizer, "lr_scheduler": StepLR(optimizer, step_size=30, gamma=0.95)}


def _as_config(config):
    """Accept the plain dict that ``load_from_checkpoint`` passes back."""
    return ModalityConfig.from_dict(config) if isinstance(config, dict) else config


class IMUNNE(_ReconstructionModule):
    """Implicit unrolled network, trained with Jacobian-free backpropagation.

    Every iteration runs the solver and the shared CNN, but gradients only flow through the
    last one, so memory use does not grow with the number of unrolled iterations.
    """

    def __init__(self, config, lr=None, vgg_weights="imagenet"):
        config = _as_config(config)
        super().__init__(config, config.imunne.lr if lr is None else lr, vgg_weights)
        regs = [DL_Regularizer(cnn=build_cnn(), lmbda=config.lmbda, convert=False, mode="output")]
        if config.ttv_lmbda is not None:
            regs.append(TTV_Regularizer())
        self.cs = CompressedSensing(
            build_operator(config, view_sharing=config.view_sharing),
            regs=regs,
            lmbda=0,
            truncate_comp_graph=True,
            update_t=False,
            update_rule=config.update_rule,
            t=config.t,
            train_t_lmbda=config.train_t_lmbda,
        )
        self.cs.lmbda_ttv = config.ttv_lmbda or 0
        self.cs.lmbda_pca = 0
        if config.t_schedule is not None:
            t, decay = config.t_schedule
            self.t = nn.Parameter(torch.tensor([t], dtype=torch.float32), requires_grad=False)
            self.t_decay = nn.Parameter(torch.tensor([decay], dtype=torch.float32), requires_grad=False)
        self.vgg = build_vgg(IMUNNE_VGG, vgg_weights)

    def configure_optimizers(self):
        if self.config.t_schedule is None:
            groups = list(self.cs.parameters())
        else:
            groups = [
                {"params": self.cs.parameters()},
                {"params": self.t, "lr": 10 * self.learning_rate},
                {"params": self.t_decay, "lr": 10 * self.learning_rate},
            ]
        return self._with_scheduler(torch.optim.Adam(groups, lr=self.learning_rate))

    def _step_size(self, i):
        return None if self.config.t_schedule is None else self.t * (self.t_decay ** i)

    def _prepare(self, batch):
        operator = self.cs.operator
        with torch.no_grad():
            measurement = self._measure(batch, operator)
            x_hat = operator.adjoint(measurement)
            operator.load(measurement)
        return x_hat

    def _unroll(self, x_hat, n_iter, differentiable_last):
        for i in range(n_iter):
            x_hat = self.cs(
                n_iter=1,
                t_forward=self._step_size(i),
                x0=x_hat,
                differentiable=differentiable_last and i == n_iter - 1,
            )
        return x_hat

    def forward(self, batch, n_iter=None):
        """Reconstruct a batch holding one scan; no target is needed."""
        x_hat = self._prepare(batch)
        with torch.enable_grad():  # each solver iteration differentiates its data term
            x_hat = self._unroll(x_hat, n_iter or self.config.n_iter, differentiable_last=False)
        return x_hat.detach()

    def _log_solver_state(self, training):
        config = self.config
        if config.t_schedule is not None:
            self._log("t" if training else "val_t", self.t)
            self._log("t_decay", self.t_decay)
        elif config.train_t_lmbda:
            prefix = "" if training else "val_"
            self._log(prefix + "t", self.cs.t)
            self._log(prefix + "lambda", self.cs.lmbda_t)
        elif training:
            self._log("lambda", self.cs.lmbda_t)

    def training_step(self, batch, batch_idx):
        x_hat = self._prepare(batch)
        x_hat = self._unroll(x_hat, self.config.n_iter, differentiable_last=True)
        loss = l2_loss(_with_coil_axis(x_hat), _target(batch))
        self._log("L2", loss)
        self._log("combined_loss", loss)
        self._log_solver_state(training=True)
        return loss

    def validation_step(self, batch, batch_idx):
        x_hat = self._prepare(batch)
        with torch.enable_grad():
            x_hat = self._unroll(x_hat, self.config.n_iter, differentiable_last=False)
        crop = self.config.imunne_val_crop
        x_hat = _crop(_with_coil_axis(x_hat), crop)
        target = _crop(_target(batch), crop)
        l2 = l2_loss(x_hat, target)
        perceptual = perceptual_loss(self.vgg, x_hat, target, self.config.imunne_val_perceptual)
        self._log("val_L2", l2)
        self._log("val_Perc_loss", perceptual)
        self._log_solver_state(training=False)
        self._log("val_combined_loss", l2 + perceptual)


class CUNet(_ReconstructionModule):
    """Single forward pass baseline: the CNN applied once to the initial reconstruction."""

    def __init__(self, config, lr=None, vgg_weights="imagenet"):
        config = _as_config(config)
        super().__init__(config, config.cunet.lr if lr is None else lr, vgg_weights)
        self.operator = build_operator(config)
        self.cnn = build_cnn()
        self.vgg = build_vgg(config.vgg, vgg_weights)

    def configure_optimizers(self):
        return self._with_scheduler(torch.optim.Adam(self.cnn.parameters(), lr=self.learning_rate))

    def _initial_image(self, batch):
        """``[frames, x, y]`` adjoint reconstruction."""
        with torch.no_grad():
            x0 = self.operator.adjoint(self._measure(batch, self.operator))
        return x0[:, 0] if x0.ndim == 4 else x0

    def forward(self, batch):
        """Reconstruct a batch holding one scan, or a ``[frames, x, y]`` initial image."""
        return self.cnn(batch if torch.is_tensor(batch) else self._initial_image(batch))

    def _losses(self, batch, spec):
        config = self.config
        x0 = _crop(self._initial_image(batch)[: config.cunet_max_frames], config.cunet_crop)
        target = _crop(_target(batch)[: config.cunet_max_frames], config.cunet_crop)
        x_hat = self.cnn(x0).unsqueeze(1)
        return l2_loss(x_hat, target), perceptual_loss(self.vgg, x_hat, target, spec)

    def training_step(self, batch, batch_idx):
        l2, perceptual = self._losses(batch, self.config.cunet_train_perceptual)
        combined = l2 + perceptual
        self._log("L2", l2)
        self._log("Perc_loss", perceptual)
        self._log("combined_loss", combined)
        return combined

    def validation_step(self, batch, batch_idx):
        l2, perceptual = self._losses(batch, self.config.cunet_val_perceptual)
        self._log("val_L2", l2)
        self._log("val_Perc_loss", perceptual)
        self._log("val_combined_loss", l2 + perceptual)


MODELS = {"imunne": IMUNNE, "cunet": CUNet}

# Buffers the operators recompute from the image size, and names changed by the consolidation.
_DERIVED_PREFIXES = ("pre_transform.", "cs.forward_op.", "cs.adj_op.", "cs.operator.", "operator.")
_RENAMED_PREFIXES = {"vgg16.": "vgg.", "vgg19.": "vgg."}
_OPERATOR_BUFFERS = (".forward_op.", ".adj_op.")


def convert_legacy_state_dict(state_dict, model=None):
    """Translate a checkpoint from before the consolidation to the current names.

    Operator buffers are dropped because they are recomputed from the image size. If ``model``
    is given, step-size parameters it does not have are dropped too: modalities with a fixed
    step size stored ``cs.t`` but never read it, and fine-tuning crosses between modalities.
    """
    converted = {}
    for key, value in state_dict.items():
        if key.startswith(_DERIVED_PREFIXES):
            continue
        for old, new in _RENAMED_PREFIXES.items():
            if key.startswith(old):
                key = new + key[len(old):]
        converted[key] = value
    if model is not None:
        own = model.state_dict()
        for key in ("cs.t", "t", "t_decay"):  # step-size parameters of another modality
            if key not in own:
                converted.pop(key, None)
    return converted


def load_pretrained(model, checkpoint_path, reset_lmbda=True):
    """Start training from another run's weights, for example perfusion from radial.

    ``cs.lmbda_t`` keeps the model's configured value unless ``reset_lmbda`` is false, which is
    how perfusion was originally fine-tuned; a ``cs.t`` the checkpoint lacks also stays as
    configured. Only load checkpoints you trust: Lightning checkpoints are pickles.
    """
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = convert_legacy_state_dict(checkpoint.get("state_dict", checkpoint), model)
    if reset_lmbda:
        state.pop("cs.lmbda_t", None)
    result = model.load_state_dict(state, strict=False)
    missing = [
        key for key in result.missing_keys
        if not any(part in key for part in _OPERATOR_BUFFERS) and key not in ("cs.lmbda_t", "cs.t")
    ]
    if missing or result.unexpected_keys:
        raise ValueError(
            f"checkpoint does not fit this model: missing {missing[:5]}, "
            f"unexpected {result.unexpected_keys[:5]}"
        )
    logger.info("loaded weights from %s", checkpoint_path)
    return model
