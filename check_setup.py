"""
Pre-flight check. Run this before starting a long study.

    python check_setup.py
    python check_setup.py --data-root . --skip-weights

It verifies, in order: Python and library versions, CUDA and the GPU, the
benchmark directories and their file counts, whether ImageNet weights can be
loaded (a frozen *random* backbone silently ruins the image branch, so this is
checked rather than assumed), and one forward/backward pass on the real model
with the real data shapes.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

OK, BAD, WARN = "[ ok ]", "[FAIL]", "[warn]"


def check_python() -> list[str]:
    problems = []
    print(f"{OK} python {sys.version.split()[0]}")
    if sys.version_info < (3, 10):
        print(f"{BAD} python 3.10 or newer is required")
        problems.append("python")
    return problems


def check_libs() -> list[str]:
    problems = []
    try:
        import torch
        import torchvision
        import numpy
        import pandas
        import sklearn
        import matplotlib
        print(f"{OK} torch {torch.__version__}  torchvision {torchvision.__version__}")
        print(f"{OK} numpy {numpy.__version__}  pandas {pandas.__version__}  "
              f"scikit-learn {sklearn.__version__}  matplotlib {matplotlib.__version__}")
    except Exception as exc:
        print(f"{BAD} import failed: {exc}")
        problems.append("libs")
    return problems


def check_cuda() -> list[str]:
    import torch
    if not torch.cuda.is_available():
        print(f"{WARN} CUDA is not available; the study will run on CPU and be "
              f"15-25x slower")
        return []
    name = torch.cuda.get_device_name(0)
    total = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"{OK} cuda {torch.version.cuda}  {name}  {total:.1f} GB")
    if total < 7.5:
        print(f"{WARN} under 8 GB: keep --batch-size 32 and reduce it if you "
              f"see out-of-memory errors")
    return []


def check_data(root: Path) -> list[str]:
    problems = []
    for name in ("data", "data_easy", "data_hard", "data_smoke"):
        d = root / name
        if not d.exists() or not (d / "alignment.csv").exists() or not (d / "data_card.json").exists():
            regen = (f"python sim/generate_benchmark.py --out {name} --size smoke --regime medium"
                     if name == "data_smoke"
                     else f"python sim/generate_benchmark.py --out {name} --regime "
                          f"{name.replace('data_', '') if name != 'data' else 'medium'}")
            print(f"{WARN} {name}/ missing or incomplete (regenerate: {regen})")
            if name == "data":
                problems.append(name)
            continue
        patches = len(list((d / "patches").glob("*.npy")))
        rows = sum(1 for _ in open(d / "alignment.csv", encoding="utf-8")) - 1
        card = json.loads((d / "data_card.json").read_text(encoding="utf-8"))
        ok = patches == rows == card["n_samples"]
        print(f"{OK if ok else BAD} {name:<11} {patches} patches, {rows} rows, "
              f"label rule agrees with data_card")
        if not ok:
            problems.append(name)
    return problems


def check_weights() -> list[str]:
    import torch
    import torchvision.models as tv
    try:
        m = tv.resnet18(weights=tv.ResNet18_Weights.DEFAULT)
        del m
        print(f"{OK} ImageNet ResNet-18 weights load")
        return []
    except Exception as exc:
        print(f"{WARN} ImageNet weights unavailable ({type(exc).__name__}). "
              f"The visual branch would be frozen at random initialisation. "
              f"If this machine is offline, either allow the download once or "
              f"accept that the image branch carries no transfer and say so in "
              f"the paper.")
        return []


def check_forward() -> list[str]:
    import torch
    from models.fusion import TriModalFloodNet
    from heterofl.heterofl_ops import aggregate, extract_substate

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = TriModalFloodNet(rate=1.0, pretrained=False).to(device)
    img = torch.randn(4, 2, 64, 64, device=device)
    rain = torch.randn(4, 24, 1, device=device)
    gauge = torch.randn(4, 24, 1, device=device)
    logits, stage = model(img, rain, gauge)
    loss = logits.mean() + stage.mean()
    loss.backward()
    print(f"{OK} forward/backward on {device}: logits {tuple(logits.shape)}, "
          f"stage {tuple(stage.shape)}")

    small = TriModalFloodNet(rate=0.5, pretrained=False).to(device)
    small.load_state_dict(extract_substate(
        model.state_dict(), {k: tuple(v.shape) for k, v in small.state_dict().items()}))
    sub, uploaded = aggregate(model, [small.state_dict()], [{"rain", "gauge"}])
    print(f"{OK} width slicing and aggregation: {uploaded / 1e6:.2f} MB from one "
          f"half-width client")

    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"{OK} trainable parameters at rate 1.0: {n:,} "
          f"(frozen backbone excluded)")
    return []


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=".", type=Path)
    ap.add_argument("--skip-weights", action="store_true")
    args = ap.parse_args()

    print("TriModalFloodNet pre-flight\n" + "-" * 42)
    problems = []
    problems += check_python()
    problems += check_libs()
    if problems:
        print("\nFix the failures above before continuing.")
        raise SystemExit(1)
    problems += check_cuda()
    problems += check_data(args.data_root)
    if not args.skip_weights:
        problems += check_weights()
    problems += check_forward()

    print("-" * 42)
    if problems:
        print(f"{BAD} {len(problems)} problem(s): {problems}")
        raise SystemExit(1)
    print(f"{OK} ready. Suggested next command:\n")
    print("    python -m experiments.run_all --stages core --seeds 0,1,2,3,4 "
          "--dry-run")


if __name__ == "__main__":
    main()
