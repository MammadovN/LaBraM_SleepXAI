"""Step 4 – attention -> connectivity graphs for every test epoch (XAI core).

Outputs in --output_dir:
  connectomics.csv                      one row per (epoch, layer, graph mode): graph metrics + regional attention
  stage_matrices/L{layer}_{mode}_stage{s}.npy   stage-averaged, un-thresholded 77x77 matrices (for step 6)

Examples
  # thesis analysis: last block, all heads, W=(A+Aᵀ)/2, keep the strongest 15 % of edges
  python scripts/04_extract_connectomics.py --checkpoint runs/edf78_seed7/checkpoint-best.pth \
      --data_path data/sleepedf --output_dir runs/edf78_seed7/xai
  # Phase 2 (layer-wise; modularity/small-world skipped for speed)
  python scripts/04_extract_connectomics.py ... --layers 0 1 2 3 4 5 6 7 8 9 10 11 --fast
  # Phase 7 (graph-construction methods)
  python scripts/04_extract_connectomics.py ... --modes symmetrized directed gram hidden_gram
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from torch.utils.data import DataLoader

import _common
from labram_sleep.data import SleepEDFDataset, to_patches
from labram_sleep.models import load_finetuned_model
from labram_sleep.xai import GRAPH_MODES, AttentionExtractor, build_graph, graph_metrics, regional_attention
from labram_sleep.xai.graph_metrics import threshold_keep_top


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data_path", required=True)
    p.add_argument("--split", default="test")
    p.add_argument("--split_key", default=None,
                   help="experiment in <data_path>/splits.json; default: the one the checkpoint was trained on")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--layers", type=int, nargs="+", default=[11])
    p.add_argument("--heads", type=int, nargs=2, default=None, metavar=("START", "END"),
                   help="average heads START..END-1 (default: all 10). The Sep-2026 CSVs used 0 8.")
    p.add_argument("--modes", nargs="+", default=["symmetrized"], choices=GRAPH_MODES)
    p.add_argument("--density", type=float, default=0.15, help="fraction of strongest edges kept per epoch")
    p.add_argument("--fast", action="store_true", help="skip modularity and small-world sigma")
    p.add_argument("--drop_cls", action="store_true",
                   help="compute graph metrics on the patch tokens only (CLS removed); stage matrices stay 77x77")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()

    out = Path(a.output_dir)
    (out / "stage_matrices").mkdir(parents=True, exist_ok=True)
    device = _common.get_device(a.device)
    model, train_args = load_finetuned_model(a.checkpoint, device)
    ds = SleepEDFDataset(a.data_path, a.split_key or train_args["split_key"], a.split,
                         normalization=train_args["normalization"],
                         channels=train_args.get("channels"))
    subjects = ds.subject_ids()
    loader = DataLoader(ds, batch_size=a.batch_size, shuffle=False, num_workers=4)
    n_channels = ds[0][0].shape[0]
    extractor = AttentionExtractor(model, layers=a.layers, heads=a.heads, need_hidden="hidden_gram" in a.modes,
                                   input_chans=train_args.get("input_chans"))

    sums, counts, rows, idx = {}, np.zeros(5, int), [], 0
    for x, y in loader:
        A_by_layer, H_by_layer = extractor(to_patches(x.to(device)))
        for b, stage in enumerate(y.tolist()):
            counts[stage] += 1
            for L in a.layers:
                A = A_by_layer[L][b]
                regional = regional_attention(A, n_channels, ds.n_patches)
                for mode in a.modes:
                    W = build_graph(A, mode, H_by_layer.get(L, [None] * len(y))[b])
                    key = (L, mode, stage)
                    sums[key] = sums.get(key, 0) + W
                    Wm = W[1:, 1:] if a.drop_cls else W
                    m = graph_metrics(threshold_keep_top(Wm, a.density), with_modularity=not a.fast,
                                      with_small_world=not a.fast)
                    rows.append({"epoch_id": idx, "subject_id": subjects[idx], "sleep_stage": stage,
                                 "layer": L, "graph_mode": mode, **m, **regional})
            idx += 1
        if idx % 1000 < a.batch_size:
            print(f"   {idx}/{len(ds)} epochs")
    extractor.close()

    df = pd.DataFrame(rows)
    df.to_csv(out / "connectomics.csv", index=False)
    for (L, mode, stage), S in sums.items():
        np.save(out / "stage_matrices" / f"L{L}_{mode}_stage{stage}.npy", S / counts[stage])
    _common.save_json({"checkpoint": a.checkpoint, "data_path": a.data_path, "split": a.split, "layers": a.layers,
                       "heads": a.heads or "all", "modes": a.modes, "density": a.density, "drop_cls": a.drop_cls,
                       "epochs_per_stage": counts}, out / "extraction_config.json")
    print(f"--> {len(df)} rows -> {out / 'connectomics.csv'}; stage matrices -> {out / 'stage_matrices'}")


if __name__ == "__main__":
    main()
