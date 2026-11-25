"""Step 5 – statistics on the per-epoch graph metrics (Chapter 5 tables + Phase 1 robustness checks).

For each (layer, graph mode) in the CSV: descriptive stats per stage, ANOVA (+eta²), Kruskal-Wallis
(+epsilon²), Levene, and Welch t-tests for the hypothesis pairs with Benjamini-Hochberg FDR correction.
If the CSV holds several layers, a layer-wise effect-size table (Phase 2) is added.

Also accepts the original thesis CSVs (connectomics_epoch_database_v4.csv etc.).

Example
  python scripts/05_graph_statistics.py --csv runs/edf78_seed7/xai/connectomics.csv --output_dir runs/edf78_seed7/stats
"""
import argparse
from pathlib import Path

import pandas as pd

import _common
from labram_sleep.analysis import METRIC_LABELS, descriptive_table, omnibus_table, pairwise_table


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", required=True)
    p.add_argument("--output_dir", required=True)
    a = p.parse_args()
    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(a.csv)
    if "layer" not in df:
        df["layer"] = -1
    if "graph_mode" not in df:
        df["graph_mode"] = "symmetrized"
    metrics = [m for m in METRIC_LABELS if m in df]
    pd.set_option("display.width", 200, "display.max_columns", 20, "display.float_format", "{:.4g}".format)

    report, layerwise = [f"Graph statistics for {a.csv} ({len(df)} rows)"], []
    for (layer, mode), sub in df.groupby(["layer", "graph_mode"]):
        tag = f"L{layer}_{mode}" if layer >= 0 else mode
        desc, omni, pair = descriptive_table(sub, metrics), omnibus_table(sub, metrics), pairwise_table(sub, metrics)
        for name, t in (("descriptive", desc), ("omnibus", omni), ("pairwise_welch_fdr", pair)):
            t.to_csv(out / f"{tag}_{name}.csv", index=False)
        report += ["", "#" * 90, f"Layer {layer} | graph {mode} | {len(sub)} epochs", "#" * 90,
                   "\nMean ± SD per stage:", desc.pivot(index="metric", columns="stage", values="mean")
                   .reindex(columns=["Wake", "N1", "N2", "N3", "REM"]).to_string(),
                   "\nOmnibus tests:", omni.to_string(index=False),
                   "\nWelch t-tests (BH-FDR over all rows):", pair.to_string(index=False)]
        layerwise.append(omni.assign(layer=layer, graph_mode=mode))

    if df.layer.nunique() > 1:
        lw = pd.concat(layerwise)
        lw.to_csv(out / "layerwise_effect_sizes.csv", index=False)
        report += ["", "#" * 90, "Layer-wise eta² (ANOVA effect size) per metric", "#" * 90,
                   lw.pivot_table(index="layer", columns="metric", values="eta2").to_string()]

    _common.write_text("\n".join(str(r) for r in report), out / "graph_statistics_report.txt")


if __name__ == "__main__":
    main()
