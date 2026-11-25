"""Step 7 – Phase 3: does the frontal/occipital attention asymmetry follow the electrodes when the
channels are swapped? Compares normal vs. swapped runs for several split seeds.

Input: connectomics.csv files from step 4 (they contain frontal_to_occipital / occipital_to_frontal),
given as  --pair SEED NORMAL_CSV SWAPPED_CSV.  "Frontal" always means the first channel block of the input,
so in a swapped run the first block is Pz-Oz.

Example
  python scripts/07_regional_asymmetry.py --output_dir runs/phase3 \
      --pair 7 runs/s7/xai/connectomics.csv runs/s7_swap/xai/connectomics.csv \
      --pair 13 runs/s13/xai/connectomics.csv runs/s13_swap/xai/connectomics.csv
"""
import argparse
from pathlib import Path

import pandas as pd
from scipy import stats

import _common
from labram_sleep.constants import STAGE_NAMES


def load(csv, layer):
    df = pd.read_csv(csv)
    if "layer" in df:
        df = df[df.layer == layer]
    if "graph_mode" in df:
        df = df[df.graph_mode == df.graph_mode.iloc[0]]
    if "asymmetry_index" not in df:
        df["asymmetry_index"] = (df.frontal_to_occipital - df.occipital_to_frontal) / (
            df.frontal_to_occipital + df.occipital_to_frontal + 1e-10)
    return df


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pair", action="append", nargs=3, required=True, metavar=("SEED", "NORMAL_CSV", "SWAPPED_CSV"))
    p.add_argument("--layer", type=int, default=11)
    p.add_argument("--output_dir", required=True)
    a = p.parse_args()

    rows = []
    for seed, normal_csv, swapped_csv in a.pair:
        n, s = load(normal_csv, a.layer), load(swapped_csv, a.layer)
        for st, name in enumerate(STAGE_NAMES):
            an, as_ = n.loc[n.sleep_stage == st, "asymmetry_index"], s.loc[s.sleep_stage == st, "asymmetry_index"]
            if len(an) < 2 or len(as_) < 2:
                continue
            t, pv = stats.ttest_ind(an, as_, equal_var=False)
            rows.append({"seed": int(seed), "stage": name, "normal_AI": an.mean(), "swapped_AI": as_.mean(),
                         "sign_flipped": (an.mean() > 0) != (as_.mean() > 0), "welch_t": t, "p": pv})

    df = pd.DataFrame(rows)
    summary = df.groupby("stage", sort=False).agg(n_seeds=("seed", "count"), flipped=("sign_flipped", "sum"),
                                                  significant=("p", lambda x: int((x < 0.05).sum())),
                                                  normal_AI=("normal_AI", "mean"), swapped_AI=("swapped_AI", "mean"))
    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "asymmetry_per_seed.csv", index=False)
    summary.to_csv(out / "asymmetry_summary.csv")
    _common.write_text(
        "Asymmetry index AI = (F->O - O->F) / (F->O + O->F); 'F' = first input channel block.\n"
        "A sign flip after swapping means the asymmetry is tied to the electrode, not to the token position.\n\n"
        + df.to_string(index=False, float_format="%.4g") + "\n\n" + summary.to_string(float_format="%.4g"),
        out / "asymmetry_report.txt")


if __name__ == "__main__":
    main()
