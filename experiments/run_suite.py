"""
Single entry point for every reported experiment.

Each run writes a self-describing directory:

    runs/<name>/config.json         exact configuration, device, versions
    runs/<name>/clients.csv         client id, tier, modalities, sample count
    runs/<name>/rounds.csv          per-round global metrics and bytes uploaded
    runs/<name>/predictions.csv     per-sample test predictions of the best model
    runs/<name>/subsets.csv         missing-modality matrix
    runs/<name>/uncertainty.csv     MC-dropout mean/variance per sample
    runs/<name>/metrics.json        everything the paper reports

Every number in the manuscript is regenerated from these files by
`make_figures.py` / `aggregate_results.py`; nothing is typed in by hand.

Examples
--------
    python -m experiments.run_suite --setting heterofl_moddrop --rounds 50 --seed 0
    python -m experiments.run_suite --suite smoke
    python -m experiments.run_suite --suite main
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from heterofl.config import Config, DEVICE
from heterofl.data_loader import (FloodBenchmark, build_clients,
                                  load_splits)
from heterofl.heterofl_ops import aggregate, extract_substate
from heterofl.metrics import (bootstrap_ci, expected_calibration_error,
                              full_report, choose_threshold, binary_metrics,
                              nse)
from heterofl.seeding import set_seed
from heterofl.training import (MODALITIES, loader_for, local_train, predict,
                               predict_mc)
from models.fusion import TriModalFloodNet

ALL_SUBSETS = [
    ("img",), ("rain",), ("gauge",),
    ("img", "rain"), ("img", "gauge"), ("rain", "gauge"),
    ("img", "rain", "gauge"),
]


# --------------------------------------------------------------------------
def build_model(cfg: Config, rate: float) -> TriModalFloodNet:
    return TriModalFloodNet(
        rate=rate, seq_len=24, fusion_norm=cfg.fusion_norm,
        use_cbam=cfg.cbam, pretrained=cfg.pretrained,
        backbone_trainable=cfg.backbone_trainable).to(DEVICE)


def prepare(cfg: Config):
    train_ds = FloodBenchmark(cfg.data_dir, "train")
    stats = train_ds.stats
    cfg.target_mean = stats["target_mean"]
    cfg.target_std = stats["target_std"]
    val_ds = FloodBenchmark(cfg.data_dir, "val", stats=stats)
    test_ds = FloodBenchmark(cfg.data_dir, "test", stats=stats)

    # Precompute frozen CNN features if backbone is not trainable to saturate GPU heads
    if not cfg.backbone_trainable:
        ref = build_model(cfg, 1.0)
        cnn = ref.cnn.eval()
        train_ds.precompute_cnn_features(cnn, device=DEVICE)
        val_ds.precompute_cnn_features(cnn, device=DEVICE)
        test_ds.precompute_cnn_features(cnn, device=DEVICE)
        del ref, cnn
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    eval_bs = max(cfg.batch_size, 256)
    val_loader = loader_for(val_ds, np.arange(len(val_ds)), eval_bs, False)
    test_loader = loader_for(test_ds, np.arange(len(test_ds)), eval_bs, False)
    clients = build_clients(cfg, train_ds)
    return train_ds, val_ds, test_ds, val_loader, test_loader, clients


def _effective_rate(cfg: Config, client: dict, rng: np.random.Generator) -> float:
    if cfg.setting == "fedavg_full":
        return 1.0
    if cfg.setting == "fedavg_half":
        return 0.5
    if cfg.setting == "fjord":
        return float(rng.choice([0.25, 0.5, 0.75, 1.0]))
    return float(client["rate"])


def _client_modalities(cfg: Config, client: dict) -> tuple[str, ...]:
    if cfg.setting in ("fedavg_full", "fedavg_half"):
        return MODALITIES
    if cfg.setting == "fl_img":
        return ("img",)
    if cfg.setting == "fl_rain":
        return ("rain",)
    if cfg.setting == "fl_gauge":
        return ("gauge",)
    return tuple(client["modalities"])


def _eval_modalities(cfg: Config) -> tuple[str, ...]:
    if cfg.setting == "fl_img":
        return ("img",)
    if cfg.setting == "fl_rain":
        return ("rain",)
    if cfg.setting == "fl_gauge":
        return ("gauge",)
    return MODALITIES


def _dropout(cfg: Config) -> float:
    return cfg.modality_dropout if cfg.setting in ("heterofl_moddrop", "fjord") else 0.0


def _max_rate(cfg: Config, clients: list[dict]) -> float:
    """Width of the global model: the widest sub-network a client can host."""
    if cfg.setting == "fedavg_half":
        return 0.5
    if cfg.setting in ("fedavg_full", "fjord", "centralized", "fl_img"):
        return 1.0
    if cfg.setting in ("fl_rain", "fl_gauge"):
        target_mod = cfg.setting.split("_", 1)[1]
        eligible = [c for c in clients if target_mod in c["modalities"]]
        return float(max(c["rate"] for c in eligible)) if eligible else 1.0
    return float(max(c["rate"] for c in clients))


# --------------------------------------------------------------------------
def run_federated(cfg: Config, out: Path):
    train_ds, _, _, val_loader, _, clients = prepare(cfg)
    pd.DataFrame([{k: v for k, v in c.items() if k != "indices"}
                  for c in clients]).to_csv(out / "clients.csv", index=False)

    loaders = {c["client_id"]: loader_for(train_ds, c["indices"],
                                          cfg.batch_size, shuffle=True)
               for c in clients}

    cfg.modality_dropout = _dropout(cfg)
    rng = np.random.default_rng(cfg.seed)

    # Filter eligible clients for unimodal baselines (clients holding that sensor)
    if cfg.setting in ("fl_img", "fl_rain", "fl_gauge"):
        target_mod = cfg.setting.split("_", 1)[1]
        pool = [c for c in clients if target_mod in c["modalities"]]
    else:
        pool = clients

    # FedLC client label-prior logit debiasing offsets
    tau = float(getattr(cfg, "fedlc_tau", 0.0))
    if tau > 0.0:
        y_all = train_ds.labels.numpy()
        pi_ref = float(np.clip(y_all.mean(), 0.02, 0.98))
        ref_log_odds = float(np.log(pi_ref / (1.0 - pi_ref)))
        client_bias = {}
        for c in pool:
            pi_k = float(np.clip(y_all[c["indices"]].mean(), 0.02, 0.98))
            client_bias[c["client_id"]] = float(
                tau * (np.log(pi_k / (1.0 - pi_k)) - ref_log_odds))
    else:
        client_bias = {c["client_id"]: 0.0 for c in pool}

    # The global model is the widest sub-network any client can instantiate.
    # Building it at rate 1.0 for an all-half-width run would leave the trailing
    # parameters untrained and silently degrade the evaluation model.
    max_rate = _max_rate(cfg, clients)
    global_model = build_model(cfg, max_rate)
    submodels: dict[float, TriModalFloodNet] = {}
    eval_mods = _eval_modalities(cfg)

    history, best = [], {"f1": -1.0}
    momentum_buf: dict[str, torch.Tensor] = {}
    total_bytes = 0
    n_active = max(1, int(round(cfg.participation * len(pool))))

    for rnd in range(1, cfg.rounds + 1):
        t0 = time.time()
        active = list(rng.choice(len(pool), size=n_active, replace=False))
        roll_offset = (rnd - 1) if cfg.setting == "fedrolex" else 0
        states, modalities, rates, client_sizes = [], [], [], []

        for i in active:
            client = pool[i]
            rate = _effective_rate(cfg, client, rng)
            if rate not in submodels:
                submodels[rate] = build_model(cfg, rate)
            sub = submodels[rate]
            sub.load_state_dict(extract_substate(
                global_model.state_dict(),
                {k: tuple(v.shape) for k, v in sub.state_dict().items()},
                roll_offset=roll_offset))
            mods = _client_modalities(cfg, client)
            proximal = None
            if cfg.setting == "fedprox":
                proximal = {n: p.detach().clone() for n, p in
                            sub.named_parameters() if p.requires_grad}
            loss = local_train(sub, loaders[client["client_id"]], cfg, rng, mods,
                               proximal=proximal,
                               logit_bias=client_bias[client["client_id"]])
            states.append(sub.state_dict())
            modalities.append(set(mods))
            rates.append(rate)
            client_sizes.append(int(client["n_samples"]))

        global_model, uploaded = aggregate(
            global_model, states, modalities,
            aggregate_bn=cfg.aggregate_bn,
            client_sizes=client_sizes,
            bn_min_samples=cfg.bn_min_samples,
            momentum_buf=momentum_buf,
            server_momentum=cfg.server_momentum,
            stage_momentum=cfg.stage_momentum,
            roll_offset=roll_offset,
        )
        total_bytes += uploaded

        val = predict(global_model, val_loader, eval_mods)
        th = choose_threshold(val["label"], val["prob"], cfg.threshold_metric)
        row = full_report(val["label"], val["prob"], th)
        row.update(round=rnd, bytes_uploaded=uploaded,
                   seconds=time.time() - t0, mean_rate=float(np.mean(rates)))
        history.append(row)

        if row["f1"] > best["f1"]:
            best = {"f1": row["f1"], "round": rnd, "threshold": th,
                    "state": {k: v.detach().clone()
                              for k, v in global_model.state_dict().items()}}
            print(f"  round {rnd:3d}  val F1 {row['f1']:.4f}  "
                  f"recall {row['recall']:.4f}  *")

    pd.DataFrame(history).to_csv(out / "rounds.csv", index=False)
    global_model.load_state_dict(best["state"])
    return global_model, best, history, total_bytes


def run_centralized(cfg: Config, out: Path):
    train_ds, _, _, val_loader, _, _ = prepare(cfg)
    loader = loader_for(train_ds, np.arange(len(train_ds)), cfg.batch_size, True)
    model = build_model(cfg, 1.0)
    rng = np.random.default_rng(cfg.seed)

    history, best = [], {"f1": -1.0}
    epochs = cfg.rounds
    for ep in range(1, epochs + 1):
        t0 = time.time()
        local_train(model, loader, cfg, rng, MODALITIES)
        val = predict(model, val_loader)
        th = choose_threshold(val["label"], val["prob"], cfg.threshold_metric)
        row = full_report(val["label"], val["prob"], th)
        row.update(round=ep, bytes_uploaded=0, seconds=time.time() - t0,
                   mean_rate=1.0)
        history.append(row)
        if row["f1"] > best["f1"]:
            best = {"f1": row["f1"], "round": ep, "threshold": th,
                    "state": {k: v.detach().clone()
                              for k, v in model.state_dict().items()}}
            print(f"  epoch {ep:3d}  val F1 {row['f1']:.4f}  *")
        if ep % 10 == 0:
            pd.DataFrame(history).to_csv(out / "rounds.csv", index=False)

    pd.DataFrame(history).to_csv(out / "rounds.csv", index=False)
    model.load_state_dict(best["state"])
    return model, best, history, 0


def run_local_only(cfg: Config, out: Path):
    """Each client trains alone; the shared test set scores every local model."""
    train_ds, _, test_ds, val_loader, test_loader, clients = prepare(cfg)
    test_idx = np.arange(len(test_ds))
    rng = np.random.default_rng(cfg.seed)

    rows, per_client = [], []
    for client in clients:
        model = build_model(cfg, float(client["rate"]))
        loader = loader_for(train_ds, client["indices"], cfg.batch_size, True)
        for _ in range(cfg.rounds):
            local_train(model, loader, cfg, rng, tuple(client["modalities"]))
        pred = predict(model, test_loader, tuple(client["modalities"]))
        val = predict(model, val_loader, tuple(client["modalities"]))
        th = choose_threshold(val["label"], val["prob"], cfg.threshold_metric)
        row = full_report(pred["label"], pred["prob"], th)
        row.update(client_id=client["client_id"], rate=client["rate"],
                   modalities="+".join(client["modalities"]))
        per_client.append(row)

    df = pd.DataFrame(per_client)
    df.to_csv(out / "clients.csv", index=False)
    agg = {k: float(df[k].mean()) for k in
           ("accuracy", "precision", "recall", "f1", "auroc", "auprc",
            "ece", "brier", "nll", "csi", "far")}
    lo, hi = bootstrap_ci(df["f1"].to_numpy())
    best = {"f1": agg["f1"], "round": cfg.rounds * cfg.local_epochs,
            "threshold": float(df.threshold.mean()), "state": None,
            "aggregate": agg}
    return None, best, [dict(round=0, **agg, ci_low=lo, ci_high=hi)], 0


# --------------------------------------------------------------------------
def evaluate_final(cfg: Config, model, val_loader, test_loader,
                   threshold: float, out: Path) -> dict:
    eval_mods = _eval_modalities(cfg)
    val = predict(model, val_loader, eval_mods)
    test = predict(model, test_loader, eval_mods)

    # the stage head is trained on standardised targets; convert back to metres
    # before computing any hydrological metric
    stage_m = test["stage"] * cfg.target_std + cfg.target_mean
    report = full_report(test["label"], test["prob"], threshold,
                         test["target"], stage_m)

    # Pooled NSE over catchments of very different size is dominated by the
    # largest stages, so the median of per-catchment NSE is reported too. Only
    # catchments with at least five test samples contribute to the median.
    per_catch = pd.DataFrame(dict(catchment=test["catchment"],
                                  obs=test["target"], pred=stage_m))
    per_catch_nse = [nse(g.obs.to_numpy(), g.pred.to_numpy())
                     for _, g in per_catch.groupby("catchment") if len(g) >= 5]
    report["nse_median_catchment"] = (float(np.median(per_catch_nse))
                                      if per_catch_nse else float("nan"))
    report["n_catchments_test"] = int(per_catch.catchment.nunique())
    report["n_test"] = int(len(test["label"]))

    pd.DataFrame(dict(prob=test["prob"], stage_norm=test["stage"],
                      stage_m=stage_m, label=test["label"],
                      target=test["target"], sample_id=test["sample_id"],
                      catchment=test["catchment"])
                 ).to_csv(out / "predictions.csv", index=False)

    lo, hi = bootstrap_ci(
        (test["prob"] >= threshold).astype(float) == test["label"].astype(float))
    report.update(accuracy_ci_low=lo, accuracy_ci_high=hi)

    # ---- missing-modality matrix ----
    # Two thresholds are reported per subset. `f1_frozen` applies the threshold
    # chosen once on validation with all three modalities, which shows what a
    # single operating point costs when a sensor disappears. `f1` re-selects the
    # threshold on validation for that subset, which is what a deployment that
    # knows its own sensor set would do. AUROC is threshold-free.
    subsets = []
    for mods in ALL_SUBSETS:
        pv = predict(model, val_loader, mods)
        pt = predict(model, test_loader, mods)
        th_subset = choose_threshold(pv["label"], pv["prob"], cfg.threshold_metric)
        rep = full_report(pt["label"], pt["prob"], th_subset)
        rep_frozen = binary_metrics(pt["label"], pt["prob"], threshold)
        subsets.append(dict(
            subset="+".join(mods) if mods else "none",
            n_modalities=len(mods),
            threshold_global=float(threshold),
            threshold_subset=float(th_subset),
            f1=rep["f1"], f1_frozen=rep_frozen["f1"],
            recall=rep["recall"], precision=rep["precision"],
            auroc=rep["auroc"], n=int(len(pt["label"])),
        ))
    pd.DataFrame(subsets).to_csv(out / "subsets.csv", index=False)

    # ---- MC dropout uncertainty ----
    mc = predict_mc(model, test_loader, passes=30, modalities=eval_mods)
    pd.DataFrame({"prob": mc["prob"], "var": mc["var"],
                  "label": mc["label"], "catchment": mc["catchment"],
                  "sample_id": mc["sample_id"]}
                 ).to_csv(out / "uncertainty.csv", index=False)
    err = ((mc["prob"] >= threshold).astype(int) != mc["label"].astype(int)).astype(int)
    from heterofl.metrics import auroc as _auroc, brier as _brier, nll as _nll
    err_unc_auc = _auroc(err, mc["var"]) if len(np.unique(err)) == 2 else float("nan")
    report.update(
        ece_mc=expected_calibration_error(mc["label"], mc["prob"]),
        mean_var=float(mc["var"].mean()),
        uncertainty_error_auroc=float(err_unc_auc),
    )
    if eval_mods == MODALITIES:
        mc2 = predict_mc(model, test_loader, passes=15, modalities=("rain", "gauge"))
        mc1 = predict_mc(model, test_loader, passes=15, modalities=("rain",))
        report.update(
            mean_var_3mod=float(mc["var"].mean()),
            mean_var_2mod=float(mc2["var"].mean()),
            mean_var_1mod=float(mc1["var"].mean()),
        )

    # ---- calibration: temperature scaling + Platt affine scaling on validation ----
    logit = np.log(np.clip(val["prob"], 1e-6, 1 - 1e-6)
                   / np.clip(1 - val["prob"], 1e-6, 1))
    best_t, best_nll = 1.0, float("inf")
    for t in np.logspace(-1.3, 1.0, 60):        # 0.05 .. 10
        p = 1.0 / (1.0 + np.exp(-logit / t))
        nll = -np.mean(val["label"] * np.log(np.clip(p, 1e-6, 1))
                       + (1 - val["label"]) * np.log(np.clip(1 - p, 1e-6, 1)))
        if nll < best_nll:
            best_t, best_nll = float(t), float(nll)
    test_logit = np.log(np.clip(test["prob"], 1e-6, 1 - 1e-6)
                        / np.clip(1 - test["prob"], 1e-6, 1))
    p_cal = 1.0 / (1.0 + np.exp(-test_logit / best_t))
    report.update(temperature=best_t,
                  ece_temperature=expected_calibration_error(test["label"], p_cal),
                  nll_temperature=float(-np.mean(
                      test["label"] * np.log(np.clip(p_cal, 1e-6, 1))
                      + (1 - test["label"]) * np.log(np.clip(1 - p_cal, 1e-6, 1)))))
    try:
        from sklearn.linear_model import LogisticRegression
        lr_cal = LogisticRegression(C=1e4).fit(logit.reshape(-1, 1), val["label"].astype(int))
        p_platt = lr_cal.predict_proba(test_logit.reshape(-1, 1))[:, 1]
        report.update(
            ece_calibrated=expected_calibration_error(test["label"], p_platt),
            brier_calibrated=_brier(test["label"], p_platt),
            nll_calibrated=_nll(test["label"], p_platt),
        )
    except Exception:
        pass

    # ---- size and speed ----
    report["n_params_total"] = int(sum(p.numel() for p in model.parameters()))
    report["n_params_trainable"] = int(sum(p.numel() for p in model.parameters()
                                           if p.requires_grad))
    report["backbone_pretrained"] = bool(getattr(model, "pretrained_loaded", False))
    report.update(measure_latency(model, test_loader))
    return report


@torch.no_grad()
def measure_latency(model, loader, repeats: int = 20) -> dict:
    model.eval()
    batch = next(iter(loader))
    dev = next(model.parameters()).device
    img = batch["img"].to(dev)
    rain = batch["rain"].to(dev)
    gauge = batch["gauge"].to(dev)
    for _ in range(3):
        model(img, rain, gauge)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for _ in range(repeats):
        model(img, rain, gauge)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = (time.perf_counter() - t0) / repeats
    out = dict(latency_ms_per_batch=elapsed * 1e3,
               latency_ms_per_sample=elapsed * 1e3 / batch["img"].size(0),
               batch_size=int(batch["img"].size(0)), device=str(DEVICE))
    if torch.cuda.is_available():
        out["peak_gpu_mb"] = torch.cuda.max_memory_allocated() / 1e6
    return out


# --------------------------------------------------------------------------
def run_one(cfg: Config) -> Path:
    set_seed(cfg.seed)
    out = Path(cfg.out_dir) / cfg.key()
    if cfg.skip_existing and (out / "metrics.json").exists():
        print(f"[skip] {out.name} already has metrics.json")
        return out
    out.mkdir(parents=True, exist_ok=True)
    cfg.save(out / "config.json")

    print(f"[run] {cfg.setting} | seed {cfg.seed} | regime {cfg.regime} "
          f"| {cfg.n_clients} clients | alpha {cfg.alpha}")

    if cfg.setting == "centralized":
        model, best, history, total_bytes = run_centralized(cfg, out)
    elif cfg.setting == "local_only":
        model, best, history, total_bytes = run_local_only(cfg, out)
    else:
        model, best, history, total_bytes = run_federated(cfg, out)

    metrics = {
        "setting": cfg.setting, "seed": cfg.seed, "regime": cfg.regime,
        "n_clients": cfg.n_clients, "alpha": cfg.alpha,
        "modality_dropout": _dropout(cfg), "rounds": cfg.rounds,
        "best_round": best["round"], "best_val_f1": best["f1"],
        "threshold": best["threshold"],
        "total_bytes_uploaded": int(total_bytes),
        "rounds_to_90pct_final": _rounds_to_target(history, 0.9),
    }

    if model is not None:
        _, _, _, val_loader, test_loader, _ = prepare(cfg)
        metrics.update(evaluate_final(cfg, model, val_loader, test_loader,
                                      best["threshold"], out))
    elif "aggregate" in best:
        metrics.update(best["aggregate"])

    (out / "metrics.json").write_text(json.dumps(metrics, indent=2,
                                                default=str), encoding="utf-8")
    print(f"[ok] {out}")
    print(f"     F1 {metrics.get('f1', float('nan')):.4f} | "
          f"AUROC {metrics.get('auroc', float('nan')):.4f} | "
          f"recall {metrics.get('recall', float('nan')):.4f} | "
          f"ECE {metrics.get('ece', float('nan')):.4f}")
    return out


def _rounds_to_target(history, frac: float) -> int | None:
    if not history:
        return None
    final = max(h["f1"] for h in history)
    for h in history:
        if h["f1"] >= frac * final:
            return int(h["round"])
    return None


# --------------------------------------------------------------------------
SUITES: dict[str, list[dict]] = {
    "smoke": [
        dict(setting="heterofl_moddrop", rounds=3, local_epochs=1,
             n_clients=6, modality_dropout=0.5),
        dict(setting="centralized", rounds=3, local_epochs=1),
    ],
    "main": [
        dict(setting=s) for s in
        ["centralized", "fedavg_full", "fedavg_half", "fedprox",
         "heterofl", "heterofl_moddrop"]
    ],
}


def build_suite(name: str, seeds: list[int], base: dict) -> list[Config]:
    runs = []
    for spec in SUITES[name]:
        for seed in seeds:
            kwargs = {**base, **spec, "seed": seed,
                      "run_name": f"{name}_{spec['setting']}"}
            runs.append(Config(**kwargs))
    return runs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", default=None)
    ap.add_argument("--suite", default=None, choices=sorted(SUITES))
    ap.add_argument("--seeds", default="0", help="comma separated, e.g. 0,1,2")
    ap.add_argument("--rounds", type=int, default=50)
    ap.add_argument("--local-epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--clients", type=int, default=20)
    ap.add_argument("--alpha", type=float, default=0.2)
    ap.add_argument("--dropout", type=float, default=0.5)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--regime", default="medium")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--fusion-norm", default="layernorm")
    ap.add_argument("--loss", default="focal")
    ap.add_argument("--no-cbam", action="store_true")
    ap.add_argument("--out-dir", default="runs")
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.backends.cudnn.benchmark = True

    base = dict(data_dir=args.data_dir, regime=args.regime, rounds=args.rounds,
                local_epochs=args.local_epochs, batch_size=args.batch_size,
                n_clients=args.clients,
                alpha=args.alpha, modality_dropout=args.dropout,
                pretrained=not args.no_pretrained, fusion_norm=args.fusion_norm,
                loss=args.loss, cbam=not args.no_cbam, out_dir=args.out_dir,
                skip_existing=args.skip_existing)
    seeds = [int(s) for s in args.seeds.split(",") if s != ""]

    if args.suite:
        for cfg in build_suite(args.suite, seeds, base):
            run_one(cfg)
    elif args.setting:
        for seed in seeds:
            run_one(Config(**{**base, "setting": args.setting, "seed": seed,
                              "run_name": args.setting}))
    else:
        ap.error("pass --setting or --suite")


if __name__ == "__main__":
    main()
