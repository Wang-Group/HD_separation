"""Run with Python, NumPy and SciPy in Figure4/curated or pass file229.csv as argument."""
from pathlib import Path
import csv
from datetime import datetime, timedelta
import sys
import numpy as np
from scipy.signal import find_peaks


def replay(path):
    with path.open(encoding="utf-8-sig", errors="replace") as stream:
        header = list(csv.reader([next(stream) for _ in range(3)]))[2]
    start = datetime.strptime(header[1] + " " + header[3], "%Y/%m/%d %H:%M:%S")
    seconds, h2, hd = np.loadtxt(path, delimiter=",", skiprows=27, usecols=(1, 2, 3)).T
    seconds /= 1000

    def integrate(y, threshold, lo, hi, pre):
        keep = (seconds > lo) & (seconds < hi)
        t, y = seconds[keep], y[keep]
        peaks = find_peaks(np.diff(y), distance=20, height=threshold)[0]
        signals = []
        for peak in t[peaks]:
            endpoints = np.flatnonzero((t > peak - pre) & (t < peak + 280))[[0, -1]]
            window = (t > peak + 50) & (t < peak + 100)
            signals.append(np.mean(y[window] - np.interp(t[window], t[endpoints], y[endpoints])))
        return t[peaks], np.array(signals)

    # Extend the historical notebook's acquisition window through the end of this run.
    levels = np.arange(9, 2, -1) / 3
    results = []
    for trace, ref, standard, sample in ((h2, levels*.06, 2e-9, 5e-9),
                                         (hd, (4-levels)*.002*.96, 1e-11, 3e-11)):
        _, signals = integrate(trace, standard, 800, 5000, 40)
        slope, intercept = np.polyfit(ref, signals, 1)
        t, y = integrate(trace, sample, 5000, 138000, 45)
        stamps = np.array([start + timedelta(seconds=float(x)) for x in t])
        indices = np.flatnonzero((stamps >= datetime(2025, 4, 14, 9, 10, 7)) &
                                 (stamps <= datetime(2025, 4, 14, 9, 40, 59)))
        assert indices.tolist() == [39, 40, 41]
        results.append((stamps[indices], (y[indices] - intercept) / slope))
    (times, h), (_, d) = results
    ratios = (2*h/d + 1) / 9
    for t, ratio in zip(times, ratios):
        print(t, f"{ratio:.8f}")
    mean = float(np.mean(ratios[1:]))
    print("Co-Ni12, mean of injections 2 and 3:", mean)
    return mean


if __name__ == "__main__":
    replay(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("file229.csv"))
