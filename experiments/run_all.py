"""
Run the whole study as named stages, resumably.

Each stage is an explicit list of configurations. A stage is safe to interrupt:
`run_one` writes `metrics.json` last, and any run that already has one is
skipped, so repeating the same command resumes rather than restarts.

    python -m experiments.run_all --stages core --seeds 0,1,2,3,4
    python -m experiments.run_all --stages ablations,dropout --seeds 0,1,2
    python -m experiments.run_all --stages all --seeds 0,1,2,3,4 --skip-existing

Stages and what they answer:

    core            main comparison against all baselines      (C9)
    ablations       CBAM, static BN, loss, BN aggregation       (C10)
    dropout         modality-dropout rate and masking scheme    (C7)
    heterogeneity   Dirichlet alpha sweep                       (C11)
    participation   partial client participation per round      (C28)
    regimes         easy and hard noise regimes                 (C20/C28)
    clients         client-count sweep                          (C11/C28)
"""

from __future__ import annotations

import argparse
import time
from dataclasses import replace
from pathlib import Path

from heterofl.config import Config
from experiments.run_suite import run_one

MAIN_SETTINGS = [
    "centralized", "local_only", "fedavg_full", "fedavg_half",
    "fedprox", "heterofl", "heterofl_moddrop", "fjord", "fedrolex",
    "fl_img", "fl_rain", "fl_gauge",
]


def _fmt(seeds: list[int]) -> str:
    return f"s{min(seeds)}-s{max(seeds)}" if len(seeds) > 1 else f"s{seeds[0]}"


def core(base: Config, seeds: list[int]) -> list[Config]:
    out = []
    for s in MAIN_SETTINGS:
        for sd in seeds:
            overrides = {"setting": s, "seed": sd, "run_name": f"core_{s}"}
            if s in ("heterofl_moddrop", "fjord"):
                overrides["modality_dropout"] = 0.5
            out.append(replace(base, **overrides))
    return out


def ablations(base: Config, seeds: list[int]) -> list[Config]:
    variants = [
        ("no_cbam", dict(cbam=False)),
        ("no_cons", dict(consistency_weight=0.0)),
        ("no_fedlc", dict(fedlc_tau=0.0)),
        ("batchnorm", dict(fusion_norm="batchnorm")),
        ("aggregate_bn", dict(fusion_norm="batchnorm", aggregate_bn=True)),
        ("wce", dict(loss="wce")),
        ("ce", dict(loss="ce")),
    ]
    out = []
    for tag, over in variants:
        for sd in seeds:
            out.append(replace(base, setting="heterofl_moddrop", seed=sd,
                               run_name=f"abl_{tag}", modality_dropout=0.5,
                               **over))
    return out


def dropout(base: Config, seeds: list[int]) -> list[Config]:
    out = []
    for rate in (0.0, 0.25, 0.5, 0.75):
        for sd in seeds:
            out.append(replace(base, setting="heterofl_moddrop", seed=sd,
                               modality_dropout=rate,
                               run_name=f"drop_{rate:.2f}"))
    for sd in seeds:
        out.append(replace(base, setting="heterofl_moddrop", seed=sd,
                           modality_dropout=0.5, masking="independent",
                           run_name="drop_indep_0.50"))
    return out


def heterogeneity(base: Config, seeds: list[int]) -> list[Config]:
    out = []
    for alpha in (0.1, 0.3, 1.0, -1.0):
        tag = "iid" if alpha < 0 else f"a{alpha}"
        for sd in seeds:
            out.append(replace(base, setting="heterofl_moddrop", seed=sd,
                               alpha=alpha, modality_dropout=0.5,
                               run_name=f"het_{tag}"))
    return out


def participation(base: Config, seeds: list[int]) -> list[Config]:
    out = []
    for p in (0.3, 0.5, 1.0):
        for sd in seeds:
            out.append(replace(base, setting="heterofl_moddrop", seed=sd,
                               participation=p, modality_dropout=0.5,
                               run_name=f"part_{p:.1f}"))
    return out


def regimes(base: Config, seeds: list[int]) -> list[Config]:
    out = []
    for regime in ("easy", "hard"):
        for setting in ("heterofl_moddrop", "fedavg_full", "fedavg_half"):
            for sd in seeds:
                overrides = {"setting": setting, "seed": sd,
                             "data_dir": f"data_{regime}", "regime": regime,
                             "run_name": f"{regime}_{setting}"}
                if setting in ("heterofl_moddrop", "fjord"):
                    overrides["modality_dropout"] = 0.5
                out.append(replace(base, **overrides))
    return out


def clients(base: Config, seeds: list[int]) -> list[Config]:
    out = []
    for n in (10, 20, 40):
        for sd in seeds:
            out.append(replace(base, setting="heterofl_moddrop", seed=sd,
                               n_clients=n, modality_dropout=0.5,
                               run_name=f"clients_{n}"))
    return out


STAGES = {
    "core": core, "ablations": ablations, "dropout": dropout,
    "heterogeneity": heterogeneity, "participation": participation,
    "regimes": regimes, "clients": clients,
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", default="core",
                    help="comma separated, or 'all'")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--rounds", type=int, default=50)
    ap.add_argument("--local-epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--clients", type=int, default=20)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out-dir", default="runs")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--minutes-per-run", type=float, default=9.0,
                    help="for the printed estimate only")
    ap.add_argument("--dry-run", action="store_true",
                    help="list the configurations and stop")
    args = ap.parse_args()

    names = list(STAGES) if args.stages == "all" else \
        [s.strip() for s in args.stages.split(",") if s.strip()]
    unknown = [n for n in names if n not in STAGES]
    if unknown:
        ap.error(f"unknown stage(s) {unknown}; choose from {sorted(STAGES)}")

    seeds = [int(s) for s in args.seeds.split(",") if s != ""]
    base = Config(data_dir=args.data_dir, regime="medium", rounds=args.rounds,
                  local_epochs=args.local_epochs, batch_size=args.batch_size,
                  n_clients=args.clients,
                  pretrained=not args.no_pretrained, out_dir=args.out_dir,
                  skip_existing=True, setting="heterofl_moddrop")

    configs: list[Config] = []
    for name in names:
        stage_seeds = seeds if name == "core" else seeds[:3]
        configs.extend(STAGES[name](base, stage_seeds))

    if args.dry_run:
        print(f"{'stage':<16}{'runs':>6}{'hours':>8}")
        print("-" * 30)
        for name in names:
            stage_seeds = seeds if name == "core" else seeds[:3]
            n = len(STAGES[name](base, stage_seeds))
            print(f"{name:<16}{n:>6}{n * args.minutes_per_run / 60:>8.1f}")
        print("-" * 30)
        print(f"{'total':<16}{len(configs):>6}"
              f"{len(configs) * args.minutes_per_run / 60:>8.1f}")
        print(f"\nEstimated at {args.minutes_per_run} min per run on one GPU.")
        print("Finished runs are skipped, so the same command resumes.")
        return

    t0 = time.time()
    for i, cfg in enumerate(configs, 1):
        print(f"\n=== [{i}/{len(configs)}] {cfg.run_name} "
              f"{cfg.setting} seed={cfg.seed}")
        run_one(cfg)
    print(f"\n[done] {len(configs)} configurations in "
          f"{(time.time() - t0) / 3600:.2f} h -> {Path(args.out_dir)}")


if __name__ == "__main__":
    main()
