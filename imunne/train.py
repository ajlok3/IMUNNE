"""Train IMUNNE or the CU-Net baseline from the command line.

    imunne-train --modality radial --model imunne --data-root /path/to/data
    imunne-train --modality gre --model imunne --sample    # the phantoms in sample_data/
    imunne-train --modality gre --data-root my_data --image-size 128    # your own phantoms
"""
import argparse
from pathlib import Path

import pytorch_lightning as pl
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from torch.utils.data import DataLoader

from imunne.config import CONFIGS, get_config, sample_config
from imunne.data.dataset import MRIDataset
from imunne.models import MODELS, load_pretrained

SAMPLE_DATA = Path(__file__).resolve().parents[1] / "sample_data"


def make_loaders(config, root, num_workers=2, pin_memory=False):
    """Training and validation loaders; training always uses one scan per batch."""
    common = dict(
        batch_size=1, num_workers=num_workers, pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
    )
    train = DataLoader(MRIDataset.from_config(config, root, "training"), shuffle=True, **common)
    val = DataLoader(MRIDataset.from_config(config, root, "validation"), shuffle=False, **common)
    return train, val


def make_trainer(config, model_name, max_epochs=None, accelerator="auto", devices="auto", **kwargs):
    """A Trainer with the modality's settings; ``kwargs`` override or extend them."""
    settings = getattr(config, model_name)
    callbacks = [LearningRateMonitor(logging_interval="step")]
    if kwargs.get("enable_checkpointing", True):
        # Lightning's default saves after validation, so shorter runs would save nothing.
        callbacks.append(ModelCheckpoint(save_on_train_epoch_end=True))
    arguments = dict(
        accelerator=accelerator,
        devices=devices,
        max_epochs=settings.max_epochs if max_epochs is None else max_epochs,
        gradient_clip_val=settings.gradient_clip_val,
        accumulate_grad_batches=config.accumulate_grad_batches,
        check_val_every_n_epoch=config.check_val_every_n_epoch,
        log_every_n_steps=1,
        callbacks=callbacks,
        inference_mode=False,  # validating IMUNNE differentiates inside the solver
    )
    arguments.update(kwargs)
    return pl.Trainer(**arguments)


def _parse_devices(value):
    return value if value == "auto" else [int(d) for d in value.split(",")]


def build_parser():
    parser = argparse.ArgumentParser(description="Train a reconstruction model.")
    parser.add_argument("--modality", required=True, choices=sorted(CONFIGS))
    parser.add_argument("--model", default="imunne", choices=sorted(MODELS))
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--data-root", type=Path, help="folder holding the dataset folders")
    source.add_argument("--sample", action="store_true", help="use the phantoms in sample_data/")
    parser.add_argument(
        "--image-size", type=int,
        help="use the demo configuration at this size, for phantoms from imunne-make-phantoms "
             "(default: the paper configuration)",
    )
    parser.add_argument("--lr", type=float, help="learning rate (default: from the modality)")
    parser.add_argument("--max-epochs", type=int, help="epochs (default: from the modality)")
    parser.add_argument("--accelerator", default="auto", help="auto, cpu or gpu")
    parser.add_argument("--devices", default="auto", help="auto, or GPU ids such as 0 or 0,1")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--pretrained", type=Path, help="checkpoint to start from, for fine-tuning")
    parser.add_argument(
        "--vgg-weights", choices=["imagenet", "none"],
        help="weights for the perceptual loss (default: imagenet; none for phantoms, "
             "which makes its perceptual numbers arbitrary but needs no download)",
    )
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.sample and args.image_size:
        parser.error("--image-size applies to --data-root; sample_data/ has a fixed size")
    if args.sample:
        config = sample_config(args.modality)
    elif args.image_size:
        config = sample_config(args.modality, image_size=args.image_size)
    else:
        config = get_config(args.modality)
    root = SAMPLE_DATA if args.sample else args.data_root
    demo = args.sample or args.image_size
    weights = args.vgg_weights or ("none" if demo else "imagenet")

    model = MODELS[args.model](config, lr=args.lr, vgg_weights=None if weights == "none" else weights)
    if args.pretrained:
        load_pretrained(model, args.pretrained)
    train, val = make_loaders(config, root, args.num_workers, pin_memory=args.accelerator != "cpu")
    trainer = make_trainer(
        config, args.model, args.max_epochs, args.accelerator, _parse_devices(args.devices)
    )
    trainer.fit(model, train, val)


if __name__ == "__main__":
    main()
