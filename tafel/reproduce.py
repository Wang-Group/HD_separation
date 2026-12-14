"""Recompute the local Tafel fits from the archived LSV exports. See README.md."""

import argparse
import csv
import hashlib
import io
from contextlib import ExitStack
from pathlib import Path
from zipfile import ZipFile

import numpy as np

ELECTRODES = {"Ni": 2, "Co": 1, "CoMo": 1, "CoV": 1}
MEDIA = ("H2O", "D2O", "H2O_D2O")
COLUMNS = (
    "panel",
    "metal",
    "medium",
    "area_cm2",
    "j_mA_cm2",
    "slope_mV_dec",
    "intercept_mV",
    "anchor_mV",
    "from_mV",
    "to_mV",
    "points",
    "log10_j_min",
    "log10_j_max",
)


def fits(e_rhe, j, targets, left, right, step=1):
    """Select the first rounded bin in scan order, then fit overpotential vs log current."""
    eta = np.abs(e_rhe * 1000)
    bins = np.rint(j / step)
    for target in targets:
        indices = np.flatnonzero(bins == target)
        if not indices.size:
            raise ValueError(f"No observations in bin {target * step} mA/cm2")
        anchor = eta[indices[0]]
        select = (eta >= anchor - left) & (eta <= anchor + right) & (j < 0)
        x = np.log10(-j[select])
        if np.unique(x).size < 2:
            raise ValueError(
                f"Insufficient distinct currents at {target * step} mA/cm2"
            )
        slope, intercept = np.polyfit(x, eta[select], 1)
        yield (
            target * step,
            slope,
            intercept,
            anchor,
            anchor - left,
            anchor + right,
            len(x),
            x.min(),
            x.max(),
        )


def read_curve(archive, metal, medium):
    prefix = f"1-SI_data/Section 6/LSV/{medium}/{metal}-"
    candidates = [
        s for s in archive.namelist() if s.startswith(prefix) and s.endswith(".txt")
    ]
    if len(candidates) != 1:
        raise ValueError(f"Expected one trace for {prefix}: {candidates}")
    name = candidates[0]
    raw = archive.read(name)
    data = np.loadtxt(io.BytesIO(raw), skiprows=2, usecols=(0, 1))
    if not np.isfinite(data).all():
        raise ValueError(f"Nonfinite data: {name}")
    e, current = data.T
    # Preserve the conversion order: differences at inclusive window boundaries matter.
    e_rhe = e + 0.098 + 0.0592 * 14
    # Select before binning so positive RHE potentials cannot anchor or enter a fit.
    keep = e_rhe <= 0
    return (
        e_rhe[keep],
        1000 * current[keep],
        name,
        hashlib.sha256(raw).hexdigest(),
    )


def display_fits(e, current, metal, medium):
    area = ELECTRODES[metal]
    j = current / area
    if medium == "H2O_D2O":
        # S65: keep the measured fit anchors. The displayed Ni spacing is 0.5 mA/cm2.
        which = current[(current < -3) & (current > -50)]
        return list(fits(e, j, np.unique(np.rint(which)), 0, 5, step=1 / area))
    # S74: plot the selected range, not necessarily the S73 averaging range.
    if medium == "H2O":
        lo, hi, width = 10, 46 if metal == "Ni" else 50, 20
    else:
        lo, hi, width = 5, 30 if metal == "Ni" else 50, 10
    which = j[(j < -lo) & (j > -hi)]
    return list(fits(e, j, np.unique(np.rint(which)), 0, width))


def reproduce(path):
    local, means, inputs = [], [], []
    with ExitStack() as stack:
        archive = stack.enter_context(ZipFile(path))
        if "1-SI_data.zip" in archive.namelist():
            nested = stack.enter_context(archive.open("1-SI_data.zip"))
            archive = stack.enter_context(ZipFile(nested))
        for m, (metal, area) in enumerate(ELECTRODES.items()):
            for k, medium in enumerate(MEDIA):
                e, current, fname, digest = read_curve(archive, metal, medium)
                inputs.append((metal, medium, area, fname, digest))
                panel = (
                    ("S65" + "ABCD"[m]) if k == 2 else ("S74" + "ABCDEFGH"[2 * m + k])
                )
                if k < 2:
                    # S73 uses a forward 20 mV interval in BOTH electrolytes.
                    summary = list(fits(e, current / area, range(-30, -9), 0, 20))
                    avg = float(np.mean([row[1] for row in summary]))
                    means.append((metal, medium, area, len(summary), avg, round(avg)))
                    local.extend(("S73", metal, medium, area, *row) for row in summary)
                points = display_fits(e, current, metal, medium)
                if not points:
                    raise ValueError(f"No fit points: {panel}")
                local.extend((panel, metal, medium, area, *row) for row in points)
    return local, means, inputs


def save(folder, name, header, rows):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / name).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        for row in rows:
            writer.writerow(
                [f"{v:.10g}" if isinstance(v, (float, np.floating)) else v for v in row]
            )


def screening(path):
    """Methods reconstruction only. No automatic choice of a plateau."""
    data = np.genfromtxt(path, delimiter=",", names=True, ndmin=1)
    e, j = data["E_RHE_V"], data["j_mA_cm2"]
    if not (np.isfinite(e).all() and np.isfinite(j).all()):
        raise ValueError(
            "Expected finite E_RHE_V,j_mA_cm2 columns, one scan in acquisition order"
        )
    targets = sorted(set(np.rint(j).astype(int)) & set(range(-40, -1)))
    if not targets:
        raise ValueError("No current bins within -40 to -2 mA/cm2")
    return list(fits(e, j, targets, 5, 5))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inp = parser.add_mutually_exclusive_group(required=True)
    inp.add_argument(
        "--archive", type=Path, help="Figshare: 1-SI_data.zip or full download"
    )
    inp.add_argument("--screening", type=Path, help="One scan CSV: E_RHE_V,j_mA_cm2")
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("Use a new or empty output directory")
    if args.screening:
        save(args.out, "screening_local.csv", COLUMNS[4:], screening(args.screening))
        return
    local, means, traces = reproduce(args.archive)
    save(args.out, "local_fits.csv", COLUMNS, local)
    save(
        args.out,
        "S73.csv",
        ("metal", "medium", "area_cm2", "bins", "mean_mV_dec", "reported_mV_dec"),
        means,
    )
    save(
        args.out,
        "inputs.csv",
        ("metal", "medium", "area_cm2", "file", "sha256"),
        traces,
    )
    print(f"{len(traces)} scans, {len(local)} local fits; S73 H2O/D2O (mV/dec):")
    for h, d in zip(means[::2], means[1::2]):
        print(f"{h[0]:4s} {h[-1]:3d} / {d[-1]:3d}")


if __name__ == "__main__":
    main()
