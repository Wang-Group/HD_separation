"""Check the 28 indexed screening measurements in Figure1.zip (NumPy only)."""
import argparse
import csv
import io
from pathlib import Path
from zipfile import ZipFile

import numpy as np


def read_signal(archive, path):
    with archive.open('Figure1/' + path) as f:
        return np.loadtxt(f, delimiter=',', skiprows=27, usecols=(1, 2, 3)).T


def net(t, y, k, baseline=45):
    edges = np.flatnonzero((t > t[k] - baseline) & (t < t[k] + 280))[[0, -1]]
    sample = (t > t[k] + 50) & (t < t[k] + 100)
    return np.mean(y[sample] - np.interp(t[sample], t[edges], y[edges]))


def standards(archive):
    ms, h2, hd = read_signal(archive, 'data/Raw_data/MS_data/0-initial/mass_calibration/file232.csv')
    t = ms / 1000
    mask = (t > 1200) & (t < 5000)
    v = np.arange(9, 2, -1) / 3
    for y, threshold, levels in [(h2, 2e-9, v * .06), (hd, 1e-11, (4 - v) * .002 * .96)]:
        dy = np.diff(y[mask])
        peaks = []
        for k in np.argsort(dy)[::-1]:
            if dy[k] < threshold:
                break
            if (0 < k < len(dy) - 1 and dy[k-1] < dy[k] > dy[k+1]
                    and all(abs(k - j) >= 20 for j in peaks)):
                peaks.append(k)
        signals = [net(t[mask], y[mask], k, 40) for k in sorted(peaks)]
        yield np.polyfit(levels, signals, 1)


def check(archive, targets):
    calib = list(standards(archive))
    index = archive.read('Figure1/screening_injections.csv').decode('utf-8-sig')
    rows = list(csv.DictReader(io.StringIO(index)))
    if len(rows) != 28 or len({r['sample'] for r in rows}) != 28:
        raise ValueError('Expected 28 distinct screening samples')
    for row in rows:
        ms, *signals = read_signal(archive, row['record'])
        t = ms / 1000
        concentrations = []
        for mass, (slope, intercept), y in zip((2, 3), calib, signals):
            # One-based physical CSV row, including 27 header lines.
            indices = [int(row[f'mz{mass}_row_{i}']) - 28 for i in (1, 2, 3)]
            concentrations.append([(net(t, y, k) - intercept) / slope for k in indices])
        h2, hd = np.array(concentrations)
        values = (2 * h2 / hd + 1) / 9
        adopted = [int(x) - 1 for x in row['injections_used'].split('+')]
        sample = row['sample']
        np.testing.assert_allclose(values, [float(row[f'coefficient_{i}']) for i in (1, 2, 3)],
                                   rtol=1e-9, err_msg=sample)
        tolerance = .5 * 10 ** -{'Ga-Pt': 4, 'Cd-Zn': 5}.get(sample, 8) + 1e-9
        np.testing.assert_allclose(np.mean(values[adopted]), float(row['separation_coefficient']),
                                   atol=tolerance, rtol=0, err_msg=sample)
        if targets is not None:
            np.testing.assert_allclose(float(row['separation_coefficient']), targets[sample],
                                       atol=1e-8, rtol=0, err_msg=sample)
    print(f"Verified {len(rows)} records including {sum(r['review'] == 'updated' for r in rows)} updates.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path, help='Path to Figure1.zip including screening_injections.csv')
    parser.add_argument('--targets', type=Path, help='Optional screening or ML sample/target CSV')
    args = parser.parse_args()
    targets = None
    if args.targets:
        with args.targets.open(encoding='utf-8-sig', newline='') as f:
            targets = {r['sample']: float(r['separation_coefficient']) for r in csv.DictReader(f)}
    with ZipFile(args.archive) as archive:
        check(archive, targets)
