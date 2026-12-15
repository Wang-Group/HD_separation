"""Rebuild the three Figure 4C fields and the matched-cohort frequency grids."""
import itertools
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsRegressor, NearestNeighbors

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'ml_revision'))
from plot_weighted_trio_letter import BASES, OUT, Y, padded
from weighted_descriptor_helpers import weighted
from workflow.data import load_data

LIMITS = {'work_function': (4.4, 4.8), 'FE_ads_avg': (-.60, -.30),
          'electronegativity': (1.65, 2.05)}


def field(path, initial, mode, x, y, bounds, scales):
    # The neighbor metric is fixed across views. Only the support mask
    # depends on the displayed range. BO overlays never enter either fit.
    points = initial[[mode+'_'+b for b in (x, y)]].to_numpy()
    origin, span = np.array([scales[x], scales[y]]).T
    model = KNeighborsRegressor(n_neighbors=36, weights='distance')
    model.fit((points-origin)/span, initial[Y])
    xx, yy = np.meshgrid(np.linspace(*bounds[x], 220), np.linspace(*bounds[y], 220))
    q = np.c_[xx.ravel(), yy.ravel()]
    values = model.predict((q-origin)/span)
    viewspan = np.array([np.ptp(bounds[x]), np.ptp(bounds[y])])
    distance = NearestNeighbors(n_neighbors=1).fit(points/viewspan).kneighbors(q/viewspan)[0][:, 0]
    np.savez_compressed(path, x=xx, y=yy, mean=values.reshape(xx.shape),
                        shown=(distance <= .055).reshape(xx.shape))


def main():
    data, _ = load_data()
    props = BASES + ['Frequency_H']
    columns = {b: ['precursor_'+b, 'icp_'+b] for b in props}
    for b in props:
        for mode in ('precursor', 'icp'):
            data[mode+'_'+b] = weighted(data, b, mode)
    data = data.dropna(subset=[Y] + [c for b in props for c in columns[b]])
    initial = data.loc[data.cohort.eq('initial')]
    bo = data.loc[data.cohort.eq('BO')]
    assert len(initial) == 232 and len(bo) == 111
    scales = {}
    for b, cols in columns.items():
        v = initial[cols].to_numpy()
        scales[b] = (v.min(), np.ptp(v))

    recipes = pd.read_csv(HERE/'curated/figure4_bo_complete_112.csv')
    reference = recipes[['volume1', 'volume2', 'volume3', 'volume4']].eq([15, 2.5, 2.5, 0]).all(axis=1)
    selected = recipes.loc[~reference]
    assert selected.groupby('system').size().to_dict() == {
        'Co-Mo': 21, 'Co-Ni': 21, 'Co-V': 21, 'Fe-Ni': 21}
    overlay = bo.loc[selected.system + selected.row_id.astype(str)]
    np.testing.assert_allclose(overlay[Y], selected[Y], rtol=0, atol=1e-7)
    # The published local panels used the exported composition coordinates.
    points = pd.read_csv(OUT/'points.csv', index_col='sample')
    assert points.index.equals(data.index)
    keys = [Y] + ['icp_'+b for b in BASES]
    np.testing.assert_allclose(points[keys], data[keys], atol=1e-13, rtol=0)
    screening = points.loc[initial.index]
    folder = HERE/'figures'
    folder.mkdir(exist_ok=True)
    for (x, y), count in zip(itertools.combinations(BASES, 2), [62, 93, 68]):
        def visible(frame):
            return frame['icp_'+x].between(*LIMITS[x]) & frame['icp_'+y].between(*LIMITS[y])
        assert visible(screening).sum() == count and visible(overlay).all()
        field(folder/f'local_si_{x}_{y}.npz', screening, 'icp', x, y, LIMITS, scales)

    # These eight companion grids use the same 232 initial samples as S29,
    # not the pairwise-complete cohorts of the separate six-property atlas.
    OUT.mkdir(parents=True, exist_ok=True)
    for view, frame in [('global', data), ('local', bo)]:
        bounds = {b: padded(frame[cols].to_numpy()) for b, cols in columns.items()}
        for mode in ('precursor', 'icp'):
            for x in ('work_function', 'FE_ads_avg'):
                path = OUT/f'{mode}_{view}_weighted_{x}_weighted_Frequency_H.npz'
                field(path, initial, mode, x, 'Frequency_H', bounds, scales)


if __name__ == '__main__':
    main()
