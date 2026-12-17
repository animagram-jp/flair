# SPDX-FileCopyrightText: 2026 Andyou <andyou@animagram.jp>
# SPDX-FileCopyrightText: 2026 Takato Honda
# SPDX-License-Identifier: Apache-2.0

import argparse
import hashlib
import os
import shlex
import subprocess
import sys
import tempfile
import time

import numpy as np
import pandas as pd
from gift_eval.data import Dataset
from gluonts.ev.metrics import MASE, MeanWeightedSumQuantileLoss
from gluonts.model import evaluate_model
from gluonts.model.forecast import SampleForecast
from gluonts.model.predictor import Predictor

DIRECTORY = os.path.dirname(os.path.abspath(__file__))
RUNNER = shlex.split(os.environ.get("RUNNER", os.path.join(DIRECTORY, "runner", "target", "release", "runner")))
N_SAMPLES = 200
THREADS = os.cpu_count() or 1
METRICS = [
    MASE(forecast_type=0.5),
    MeanWeightedSumQuantileLoss(quantile_levels=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]),
]
NAME_MAP = {
    "kdd_cup_2018": "kdd_cup_2018_with_missing",
    "car_parts": "car_parts_with_missing",
    "temperature_rain": "temperature_rain_with_missing",
    "loop_seattle": "LOOP_SEATTLE",
    "m_dense": "M_DENSE",
    "sz_taxi": "SZ_TAXI",
    "saugeen": "saugeenday",
}


def resolve_freq(freq):
    f = freq.upper().replace("MIN", "T")
    if "-" in f:
        f = f.split("-")[0]
    for suffix, base in (
        ("ME", "M"),
        ("QE", "Q"),
        ("YE", "Y"),
        ("MS", "M"),
        ("QS", "Q"),
        ("YS", "Y"),
        ("AS", "A"),
    ):
        if f == suffix:
            return base
        if len(f) > len(suffix) and f.endswith(suffix):
            f = f[: -len(suffix)] + base
            break
    return f


class CommandPredictor(Predictor):
    def __init__(self, prediction_length, freq):
        super().__init__(prediction_length=prediction_length)
        self.freq = resolve_freq(freq)
        self.errors = 0
        self.chunk = max(1, int(4e8 // (prediction_length * N_SAMPLES * 8)))

    def forecast_batch(self, items):
        requests = []
        for item in items:
            target = np.asarray(item["target"], dtype=float)
            seed = int(hashlib.md5(str(item.get("item_id", "")).encode()).hexdigest()[:8], 16)
            rows = [target] if target.ndim == 1 else list(target)
            for v, row in enumerate(rows):
                values = " ".join(repr(x) for x in row.tolist())
                requests.append(f"{self.freq} {self.prediction_length} {N_SAMPLES} {seed + v} {values}")
        with tempfile.TemporaryDirectory() as tmp:
            source = os.path.join(tmp, "in.txt")
            destination = os.path.join(tmp, "out.bin")
            with open(source, "w") as f:
                f.write("\n".join(requests))
            proc = subprocess.run(
                [*RUNNER, source, destination, str(THREADS)], capture_output=True, text=True, check=True
            )
            if proc.stderr:
                self.errors += sum(1 for line in proc.stderr.splitlines() if line.startswith("item "))
                sys.stderr.write(proc.stderr)
            out = np.fromfile(destination, dtype="<f8").reshape(len(requests), N_SAMPLES, self.prediction_length)
        k = 0
        for item in items:
            target = np.asarray(item["target"])
            if target.ndim == 1:
                samples = out[k]
                k += 1
                length = target.shape[0]
            else:
                nv, length = target.shape
                samples = np.transpose(out[k : k + nv], (1, 2, 0))
                k += nv
            yield SampleForecast(
                samples=samples, start_date=item["start"] + length, item_id=item.get("item_id", "unknown")
            )

    def predict(self, dataset, **kwargs):
        batch = []
        values = 0
        for item in dataset:
            batch.append(item)
            values += np.asarray(item["target"]).size
            if len(batch) >= self.chunk or values >= 2e7:
                yield from self.forecast_batch(batch)
                batch = []
                values = 0
        if batch:
            yield from self.forecast_batch(batch)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--board", required=True)
    parser.add_argument("--output", default=os.path.join(DIRECTORY, "flair_rs.tsv"))
    parser.add_argument("--only", default=None)
    args = parser.parse_args()
    configs = pd.read_csv(os.path.join(args.board, "FLAIR", "all_results.csv"))["dataset"].tolist()
    if args.only:
        configs = [c for c in configs if args.only in c]
    done = set(pd.read_csv(args.output, sep="\t")["config"]) if os.path.exists(args.output) else set()
    for i, config in enumerate(configs, 1):
        if config in done:
            continue
        name, freq, term = config.split("/")
        load_name = NAME_MAP.get(name, name)
        if os.path.isdir(os.path.join(os.environ["GIFT_EVAL"], load_name, freq)):
            load_name = f"{load_name}/{freq}"
        dataset = Dataset(name=load_name, term=term, to_univariate=False)
        predictor = CommandPredictor(dataset.prediction_length, dataset.freq)
        start = time.perf_counter()
        res = evaluate_model(
            predictor,
            test_data=dataset.test_data,
            metrics=METRICS,
            batch_size=500,
            axis=None,
            mask_invalid_label=True,
            allow_nan_forecast=False,
            seasonality=None,
        )
        row = {
            "config": config,
            "mase": float(res["MASE[0.5]"].iloc[0]),
            "crps": float(res["mean_weighted_sum_quantile_loss"].iloc[0]),
            "errors": predictor.errors,
        }
        pd.DataFrame([row]).to_csv(args.output, sep="\t", mode="a", header=not os.path.exists(args.output), index=False)
        elapsed = time.perf_counter() - start
        print(
            f"[{i:>3}/{len(configs)}] {config:45s} MASE={row['mase']:.4f} CRPS={row['crps']:.4f} "
            f"errors={row['errors']} ({elapsed:.0f}s)",
            flush=True,
        )


if __name__ == "__main__":
    sys.exit(main())
