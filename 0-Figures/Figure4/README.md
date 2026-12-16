# Figure 4 Panel Sources

**Assembled figure:** [PNG](../manuscript/Figure4.png), [PDF](../manuscript/Figure4.pdf).

## Recorded BO Performance

[curated/figure4_bo_complete_112.csv](curated/figure4_bo_complete_112.csv)
contains 28 recorded experiments each for Co-Mo, Co-V, Co-Ni and Fe-Ni.
The BO objectives are not replaced by retrospective repeatability averages.

Run `pareto_polygon_enclosure_code.ipynb` with this directory as the working
directory to plot the batch-performance panels. It reads the curated CSV and
writes `eight_panels_2x4_batch1_7_lg.png`; that file is a panel source, not the
complete Figure 4. The notebook requires NumPy, pandas, Matplotlib and Shapely.

`BO.ipynb`, the BO workbooks, initial-sampling JSON files and individual
comparison TIFFs retain formulation and experimental provenance. Platform
optimization details are in [BO provenance](../../EC_tool_sys/BO_PROVENANCE.md).

## Descriptor Maps and Companion Data

Run [plot_weighted_trio_letter.py](../../ml_revision/plot_weighted_trio_letter.py)
from `ml_revision`, then run `python figure4c.py` from this directory. The
[S29 maps and points](../../ml_revision/figures/weighted_descriptor_maps/)
use 232 initial samples and 111 BO overlays. The [editable Figure 4C
panel](figures/Figure4C.svg) uses the same 232 screening observations but
only the 84 non-reference BO formulations (21 per system). The three fixed
windows contain 62, 93 and 68 screening observations, respectively.

The three `figures/local_si_*.npz` files contain coordinates `x`, `y`, the
36-neighbor inverse-distance screening mean `mean`, and support mask `shown`.
Only supported nodes are plotted. BO outcomes do not enter the field.
The script also refreshes the eight matched-cohort frequency grids in the S29
directory. These auxiliary grids are distinct from the pairwise-complete
[S30-44 atlas](../../ml_revision/figures/si_candidates/six_weighted_descriptor_pairs/).
The SVG retains the publication layout; the scripts regenerate numerical
fields without replacing assembled artwork.

Figure 4C shows the local descriptor maps. The separate literature comparison
is reported in Supplementary Table 12. For the companion activity/separation
plot, the experimental values use mean and sample SD for both axes.
Use the [plotted source tables](../manuscript/source_data/) and
[joint repeatability analysis](../../others_revision/reproducibility_overview/README.md).
These experimental summaries include same-recipe reference measurements;
the averaged ML targets exclude those BO references.

See the [manuscript panel source map](../manuscript/README.md) for the assembly.

Co-Ni12 (fourth batch, zero-based row 12) is a repeated reference. Its H/D
coefficient is the mean of injections 2 and 3 in group 14 of file229.csv.
The distributed JSON and table contain the analyzed coefficient. They are
not a log of the inputs available to the optimizer during acquisition.
The original instrument export and replay script are in Figure4.zip, curated/.
