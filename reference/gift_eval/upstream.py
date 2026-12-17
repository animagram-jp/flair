import sys
from multiprocessing import Pool

import numpy as np
from flaircast import forecast


def run(line):
    parts = line.split(" ")
    freq, horizon, n_samples, seed = parts[0], int(parts[1]), int(parts[2]), int(parts[3])
    y = np.array([float(v) for v in parts[4:]], dtype=float)
    samples = forecast(y, horizon, freq, n_samples, seed=seed % (2**32))
    return np.asarray(samples, dtype="<f8").reshape(n_samples, horizon)


def main():
    source, destination, threads = sys.argv[1], sys.argv[2], int(sys.argv[3])
    with open(source) as f:
        lines = [line for line in f.read().splitlines() if line]
    with Pool(threads) as pool:
        out = pool.map(run, lines, chunksize=8)
    with open(destination, "wb") as f:
        f.writelines(samples.tobytes() for samples in out)


if __name__ == "__main__":
    main()
