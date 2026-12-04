import argparse
import os

import numpy as np
import pandas as pd

DIRECTORY = os.path.dirname(os.path.abspath(__file__))
MASE = "eval_metrics/MASE[0.5]"
CRPS = "eval_metrics/mean_weighted_sum_quantile_loss"


def read_board(board, model):
    df = pd.read_csv(os.path.join(board, model, "all_results.csv")).set_index("dataset")
    return df[[MASE, CRPS]].rename(columns={MASE: "mase", CRPS: "crps"})


def compute_geometric_mean(x):
    return float(np.exp(np.log(np.clip(x, 1e-10, None)).mean()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--board", required=True)
    parser.add_argument("--input", default=os.path.join(DIRECTORY, "flair_rs.tsv"))
    parser.add_argument("--output", default=os.path.join(DIRECTORY, "comparison.tsv"))
    args = parser.parse_args()
    rs = pd.read_csv(args.input, sep="\t").set_index("config")
    py = read_board(args.board, "FLAIR").loc[rs.index]
    sn = read_board(args.board, "Seasonal_Naive").loc[rs.index]
    table = pd.DataFrame(
        {
            "mase_rs": rs["mase"],
            "mase_py": py["mase"],
            "mase_ratio": rs["mase"] / py["mase"],
            "crps_rs": rs["crps"],
            "crps_py": py["crps"],
            "crps_ratio": rs["crps"] / py["crps"],
        }
    )
    table.index.name = "config"
    table.to_csv(args.output, sep="\t")
    gm = compute_geometric_mean
    print(f"configs: {len(table)}")
    print(f"relMASE rs={gm(rs['mase'] / sn['mase']):.4f} py={gm(py['mase'] / sn['mase']):.4f}")
    print(f"relCRPS rs={gm(rs['crps'] / sn['crps']):.4f} py={gm(py['crps'] / sn['crps']):.4f}")
    for column in ["mase_ratio", "crps_ratio"]:
        r = table[column]
        print(
            f"{column}: gm={gm(r):.4f} median={r.median():.4f} min={r.min():.4f} max={r.max():.4f} "
            f"within1%={(abs(r - 1) <= 0.01).sum()} within5%={(abs(r - 1) <= 0.05).sum()}"
        )


if __name__ == "__main__":
    main()
