"""Record the behaviour of the pre-consolidation code as baseline.json.

Only needed to regenerate the baseline, which should stay as it is unless the phantom or the
scenario changes. It runs the original modules from commit d85ab26 unmodified, supplying the
modules that commit never contained from the ImplicitMRIAutoencoder repository::

    git archive d85ab26 | tar -x -C /some/legacy
    python -m tests.golden.record_legacy --legacy /some/legacy --deps ../ImplicitMRIAutoencoder
"""
import argparse
import contextlib
import importlib.util
import io
import json
import subprocess
import sys
import time
import types
from pathlib import Path

import torch
import torchvision

from imunne.operators import calc_cs_mask
from tests.golden.common import MODELS, SCENARIOS, run_scenario, scan_for, seeded_init

OUT = Path(__file__).with_name("baseline.json")
FILES = {
    ("gre", "imunne"): ("gre/imunne.py", "IMUNNE"),
    ("gre", "cunet"): ("gre/rad_cu_net_pl.py", "CUNet"),
    ("radial", "imunne"): ("radial/imunne.py", "IMUNNE"),
    ("radial", "cunet"): ("radial/rad_cu_net_pl.py", "CUNet"),
    ("perfusion", "imunne"): ("perfusion/imunne.py", "IMUNNE"),
    ("perfusion", "cunet"): ("perfusion/cu_net_pl.py", "CineNet"),
}


def _install_stubs():
    """Replace imports that only matter outside training and pull in heavy dependencies."""
    util = types.ModuleType("util")
    util.show = lambda *a, **k: None
    load_scan = types.ModuleType("load_scan")
    load_scan.calc_cs_mask = calc_cs_mask  # identical in all four copies of the original
    sympy = types.ModuleType("sympy")
    sympy.limit = None  # an unused auto-import in the legacy modules
    sys.modules.update(util=util, load_scan=load_scan, sympy=sympy)
    # perfusion/cu_net_pl.py still imports the module under its pre-rename name.
    sys.modules["cinenet"] = types.ModuleType("cinenet")

    original = {name: getattr(torchvision.models, name) for name in ("vgg16", "vgg19")}
    for name, build in original.items():
        setattr(torchvision.models, name, lambda pretrained=False, b=build: b(weights=None))


def _record_one(modality, model_name, legacy, deps):
    _install_stubs()
    relative, class_name = FILES[(modality, model_name)]
    source = legacy / relative
    # The package named imunne stays imported, so legacy imunne.py files load under other names.
    sys.path[:0] = [str(source.parent), str(legacy), str(legacy / "util"), str(deps)]
    import cu_net.complex_unet as complex_unet

    sys.modules["cinenet.complex_unet"] = complex_unet
    spec = importlib.util.spec_from_file_location(f"legacy_{modality}_{model_name}", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    torch.manual_seed(0)
    model = getattr(module, class_name)()
    cnn = model.cs.cnn if model_name == "imunne" else model.cnn
    vgg = model.vgg19 if hasattr(model, "vgg19") else model.vgg16
    seeded_init(cnn)
    seeded_init(vgg, seed=99, std=0.05)

    scan = scan_for(modality)

    def batch():
        tensors = [scan["kspace"], scan["smaps"]]
        if "traj" in scan:
            tensors.append(scan["traj"])
        tensors.append(scan["target"])
        out = [t.clone()[None] for t in tensors]
        if "traj" in scan:
            out.append(["phantom"])
        return out

    with contextlib.redirect_stdout(io.StringIO()):
        result = run_scenario(model, cnn, batch, batch)
    result["state_dict_keys"] = sorted(model.state_dict().keys())
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--legacy", required=True, type=Path)
    parser.add_argument("--deps", required=True, type=Path)
    parser.add_argument("--one", nargs=2, metavar=("MODALITY", "MODEL"))
    parser.add_argument("--only", nargs=2, metavar=("MODALITY", "MODEL"), help="run and print one case")
    args = parser.parse_args()

    if args.one:
        torch.set_num_threads(4)
        result = _record_one(*args.one, args.legacy.resolve(), args.deps.resolve())
        print("RESULT" + json.dumps(result))
        return

    cases = [(m, n) for m in SCENARIOS for n in MODELS]
    if args.only:
        cases = [tuple(args.only)]
    baseline = json.loads(OUT.read_text()) if OUT.exists() else {}
    for modality, model_name in cases:
        started = time.time()
        done = subprocess.run(
            [sys.executable, "-W", "ignore", "-m", "tests.golden.record_legacy",
             "--legacy", str(args.legacy), "--deps", str(args.deps), "--one", modality, model_name],
            capture_output=True, text=True,
        )
        if done.returncode != 0:
            print(done.stderr[-3000:])
            raise SystemExit(f"{modality}/{model_name} failed")
        line = next(row for row in done.stdout.splitlines() if row.startswith("RESULT"))
        baseline[f"{modality}/{model_name}"] = json.loads(line[len("RESULT"):])
        entry = baseline[f"{modality}/{model_name}"]
        print(f"{modality}/{model_name}: loss {entry['loss_first']:.6g} -> {entry['loss_second']:.6g} "
              f"({time.time() - started:.0f}s)", flush=True)
        OUT.write_text(json.dumps(baseline, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
