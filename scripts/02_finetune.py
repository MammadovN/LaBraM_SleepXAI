"""Step 2 – fine-tune LaBraM for 5-class sleep staging on one experiment of splits.json (validation only).

Design (thesis plan, stage 1):
  * pretrained LaBraM-Base weights via load_pretrained_labram() (219/223 tensors: everything except the new
    classification head and its fc_norm); --from_scratch initialises every weight randomly instead;
  * qkv_bias=False and the spatial (electrode) embedding switched on, as in pretraining; the electrode slots
    (input_chans) are passed to the model in training and in evaluation;
  * no auto-resume: every run writes into its own new, empty output folder;
  * the test set is never touched here - scripts/03_evaluate_test.py evaluates the chosen checkpoint once;
  * checkpoint-best.pth = best validation macro-F1 (accuracy hides N1);
  * config.json: all arguments, seed, date, git commit, dataset version, software versions;
  * class balance is an explicit choice: --balance none | oversample | weighted_loss.

Variants (thesis experiments A-D): default = A (pretrained, full fine-tuning); --from_scratch = B;
--lora = C (LoRA r=8 on qkv, head trainable); --linear_probe = D (only fc_norm + head trainable).

Example
  python scripts/02_finetune.py --data_path data/sleepedf --split_key edf78 --output_dir runs/A_edf78_seed0 --seed 0
"""
import argparse
import datetime
import hashlib
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

import _common
from labram_sleep.constants import NUM_CLASSES, STAGE_NAMES
from labram_sleep.data import SleepEDFDataset, build_sampler
from labram_sleep.data.integrity import assert_disjoint, subjects_of_files
from labram_sleep.data.sleepedf import load_split
from labram_sleep.models import build_model, load_pretrained_labram
from labram_sleep.models.electrodes import input_chans as electrode_slots
from labram_sleep.models.lora import inject_lora
from labram_sleep.training import (classification_metrics, cosine_schedule, create_optimizer, predict,
                                   seed_everything, train_one_epoch)
from labram_sleep.training.losses import inverse_frequency_weights

MODEL_NAME = "labram_base_patch200_200"


def get_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # data / io
    p.add_argument("--data_path", required=True, help="dataset folder written by scripts/01_build_dataset.py")
    p.add_argument("--split_key", required=True, help="experiment in <data_path>/splits.json, e.g. edf78, edf20_fold0")
    p.add_argument("--output_dir", required=True, help="new or empty folder for this run")
    p.add_argument("--normalization", default="uv100", choices=list(SleepEDFDataset.NORMALIZATIONS),
                   help="uv100 = µV/100 (0.1 mV), the unit LaBraM was pretrained with")
    p.add_argument("--channels", type=int, nargs="+", default=None, help="channel indices to keep (default: all)")
    p.add_argument("--electrodes", nargs="+", default=["FPZ", "PZ"],
                   help="LaBraM electrode for each kept channel (Fpz-Cz -> FPZ, Pz-Oz -> PZ: first electrode "
                        "of the bipolar pair)")
    # model
    p.add_argument("--finetune", default="checkpoints/labram-base.pth", help="pretrained LaBraM weights")
    p.add_argument("--from_scratch", action="store_true", help="random initialisation of every weight (B)")
    p.add_argument("--time_embed", default="interpolate", choices=["copy", "interpolate"],
                   help="16 pretrained 1-s positions -> 30 patches: copy to slots 0-15 or interpolate over all 30")
    p.add_argument("--lora", action="store_true", help="freeze the backbone, train LoRA adapters on qkv + head (C)")
    p.add_argument("--lora_r", type=int, default=8)
    p.add_argument("--lora_alpha", type=int, default=16)
    p.add_argument("--linear_probe", action="store_true", help="freeze everything except fc_norm + head (D)")
    p.add_argument("--layer_scale_init_value", type=float, default=0.1)
    p.add_argument("--drop", type=float, default=0.0)
    p.add_argument("--attn_drop_rate", type=float, default=0.0)
    p.add_argument("--drop_path", type=float, default=0.1)
    # objective
    p.add_argument("--balance", default="none", choices=["none", "oversample", "weighted_loss"],
                   help="none: data as is; oversample: inverse-frequency sampling of training epochs; "
                        "weighted_loss: cross-entropy with inverse-frequency class weights")
    p.add_argument("--smoothing", type=float, default=0.1, help="label smoothing")
    # optimisation
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--min_lr", type=float, default=1e-6)
    p.add_argument("--warmup_epochs", type=int, default=5)
    p.add_argument("--weight_decay", type=float, default=0.05)
    p.add_argument("--layer_decay", type=float, default=0.65)
    p.add_argument("--clip_grad", type=float, default=None)
    # misc
    p.add_argument("--max_train_samples", type=int, default=None,
                   help="use only the first N training epochs (overfit sanity check)")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    if a.lora and a.linear_probe:
        p.error("--lora and --linear_probe are different experiments")
    if a.from_scratch and (a.lora or a.linear_probe):
        p.error("LoRA / linear probe only make sense on pretrained weights")
    return a


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def dataset_version(root):
    with open(os.path.join(root, "build_report.json"), encoding="utf-8") as f:
        prov = json.load(f)["provenance"]
    return {"path": os.path.abspath(root), "build_git_commit": prov.get("git_commit"),
            "build_git_dirty": prov.get("git_dirty"), "splits_sha256": sha256(os.path.join(root, "splits.json")),
            "metadata_sha256": sha256(os.path.join(root, "metadata.csv"))}


def freeze_for_linear_probe(model):
    for name, p in model.named_parameters():
        p.requires_grad = name.startswith(("head.", "fc_norm."))
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"--> linear probe: {n:,} trainable parameters (fc_norm + head)")


def main():
    args = get_args()
    out = Path(args.output_dir)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty - every run needs its own new folder (no resume)")
    out.mkdir(parents=True, exist_ok=True)
    device = _common.get_device(args.device)
    seed_everything(args.seed)
    torch.backends.cudnn.benchmark = True

    ds = {s: SleepEDFDataset(args.data_path, args.split_key, s, normalization=args.normalization,
                             channels=args.channels) for s in ("train", "val")}
    subjects = {s: subjects_of_files(d.files) for s, d in ds.items()}
    subjects["test"] = set(load_split(args.data_path, args.split_key)["test"])   # subject list only, no data
    assert_disjoint(subjects)
    n_chans = ds["train"][0][0].shape[0]
    if len(args.electrodes) != n_chans:
        raise SystemExit(f"--electrodes needs one name per channel ({n_chans}), got {args.electrodes}")
    chans = electrode_slots(args.electrodes)

    train_labels = ds["train"].labels
    if args.max_train_samples:
        train_set = torch.utils.data.Subset(ds["train"], range(args.max_train_samples))
        train_labels = train_labels[:args.max_train_samples]
    else:
        train_set = ds["train"]
    counts = np.bincount(train_labels, minlength=NUM_CLASSES)
    print(f"--> train class counts ({', '.join(STAGE_NAMES)}): {counts.tolist()}")

    sampler = build_sampler("inverse_frequency" if args.balance == "oversample" else "random", train_labels)
    weight = inverse_frequency_weights(counts) if args.balance == "weighted_loss" else None
    criterion = torch.nn.CrossEntropyLoss(weight=weight, label_smoothing=args.smoothing).to(device)
    batch_size = min(args.batch_size, len(train_set))
    loader_kw = dict(batch_size=batch_size, num_workers=args.num_workers, pin_memory=True)
    train_loader = DataLoader(train_set, sampler=sampler, drop_last=True, **loader_kw)
    val_loader = DataLoader(ds["val"], shuffle=False, **loader_kw)

    model = build_model(MODEL_NAME, qkv_bias=False, abs_pos_emb=True,
                        layer_scale_init_value=args.layer_scale_init_value, drop=args.drop,
                        attn_drop=args.attn_drop_rate, drop_path=args.drop_path)
    if args.from_scratch:
        loaded = []
        print("--> --from_scratch: every weight randomly initialised")
    else:
        loaded, missing = load_pretrained_labram(model, args.finetune, time_patches=ds["train"].n_patches,
                                                 time_embed=args.time_embed)
        if set(missing) != {"fc_norm.weight", "fc_norm.bias", "head.weight", "head.bias"}:
            raise SystemExit(f"unexpected tensors without pretrained weights: {missing}")
    if args.lora:
        inject_lora(model, r=args.lora_r, alpha=args.lora_alpha)
    if args.linear_probe:
        freeze_for_linear_probe(model)
    model.to(device)

    steps_per_epoch = len(train_set) // batch_size
    optimizer = create_optimizer(model, args.lr, args.weight_decay, args.layer_decay)
    lr_values = cosine_schedule(args.lr, args.min_lr, args.epochs, steps_per_epoch, args.warmup_epochs)
    wd_values = cosine_schedule(args.weight_decay, args.weight_decay, args.epochs, steps_per_epoch)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    config = {"args": vars(args), "seed": args.seed, "started": datetime.datetime.now().isoformat(timespec="seconds"),
              **_common.git_info(), "dataset": dataset_version(args.data_path), "model": MODEL_NAME,
              "qkv_bias": False, "abs_pos_emb": True, "input_chans": chans, "n_patches": ds["train"].n_patches,
              "pretrained_tensors_loaded": len(loaded),
              "train_subjects": sorted(subjects["train"]), "val_subjects": sorted(subjects["val"]),
              "train_class_counts": counts.tolist(), "trainable_parameters":
                  sum(p.numel() for p in model.parameters() if p.requires_grad),
              "software": {"python": platform.python_version(), "torch": torch.__version__,
                           "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"}}
    _common.save_json(config, out / "config.json")
    if config["git_dirty"]:
        print("[warning] uncommitted code changes: config.json records the last commit only")
    ckpt_args = {**vars(args), "model": MODEL_NAME, "nb_classes": NUM_CLASSES, "input_chans": chans,
                 "train_subjects": config["train_subjects"], "val_subjects": config["val_subjects"],
                 "git_commit": config["git_commit"], "git_dirty": config["git_dirty"]}

    history, best, t0 = [], -1.0, time.time()
    for epoch in range(args.epochs):
        tr = train_one_epoch(model, criterion, train_loader, optimizer, scaler, device, epoch, lr_values, wd_values,
                             steps_per_epoch, args.clip_grad, input_chans=chans)
        _, vp, vy = predict(model, val_loader, device, input_chans=chans)
        val = classification_metrics(vy, vp)
        history.append({"epoch": epoch, **{f"train_{k}": v for k, v in tr.items()},
                        **{f"val_{k}": v for k, v in val.items()}})
        print(f"--> epoch {epoch}: val macro-F1 {val['macro_f1']:.4f} kappa {val['kappa']:.4f} "
              f"acc {val['accuracy']:.4f} N1-F1 {val['f1_N1']:.4f}")
        if val["macro_f1"] > best:
            best = val["macro_f1"]
            torch.save({"model": model.state_dict(), "epoch": epoch, "args": ckpt_args, "val": val},
                       out / "checkpoint-best.pth")
            print(f"    new best validation macro-F1 = {best:.4f} -> checkpoint-best.pth")
        _common.save_json(history, out / "history.json")

    best_row = max(history, key=lambda r: r["val_macro_f1"])
    summary = {"best_epoch": best_row["epoch"], "minutes": round((time.time() - t0) / 60, 1),
               **{k: v for k, v in best_row.items() if k.startswith("val_")}}
    _common.save_json(summary, out / "val_summary.json")
    print(f"--> done in {summary['minutes']} min; best epoch {summary['best_epoch']}: "
          f"val macro-F1 {summary['val_macro_f1']:.4f}, kappa {summary['val_kappa']:.4f}")


if __name__ == "__main__":
    main()
