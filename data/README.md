# Data

This directory contains the dataset for the PpEST functional landscape study,
organised into the canonical reference dataset, quality-control and
reproducibility assets, feature-importance attribution assets, and
iterative-sampling simulation assets.

## Reference data

The **[Reference dataset](reference/README.md)** is the canonical source for
analysis across all figure notebooks. It converts raw source files and schemas
into a unified, consistent interface. All CSV files in `data/reference/` are
indexed by NCBI accession number for seamless joining.

Detailed documentation for the reference data files, including sequence-derived
features (embeddings, clusters) and experimental assay results, can be found in
[`data/reference/README.md`](reference/README.md).

## Quality-control & reproducibility assets

The **[Quality-control & reproducibility assets](quality_control/README.md)**
directory contains the individual post-quality-control replicate well
measurements for plate controls (`Blank`, `eGFP`, `Commercial Esterase`,
`Purified N169`, `PpEST`, `N169`, `Commercial 230`, `PpEST 230`, and `N169 230`)
and the three-campaign inter-plate repeat screens (`original`, `repeats-1`, and
`repeats-2`) needed to reproduce **Supplementary Figure 3** in
[`notebooks/visualise_control_data.ipynb`](../notebooks/visualise_control_data.ipynb)
and **Supplementary Figure 4** in
[`notebooks/validate_plate_reproducibility.ipynb`](../notebooks/validate_plate_reproducibility.ipynb).

Detailed documentation for these files is provided in
[`data/quality_control/README.md`](quality_control/README.md).

## Feature importance assets

The **[Feature importance assets](feature_importance/README.md)** directory
contains the trained PyTorch ensemble model checkpoints, the AlphaFold 3
structure of the Cluster 2 medoid, and external bioinformatics annotations
(JPred4, Scorecons, MEME) needed to reproduce **Figure 4** and **Supplementary
Figure 16** in
[`notebooks/feature_importance_cluster_02.ipynb`](../notebooks/feature_importance_cluster_02.ipynb).

Detailed documentation for these assets is provided in
[`data/feature_importance/README.md`](feature_importance/README.md).

## Simulation assets

The **[Simulation assets](simulation/README.md)** directory contains the
pre-computed per-round trajectory metrics table needed to reproduce **Figure 5**
in
[`notebooks/plot_simulated_sequential_experiment.ipynb`](../notebooks/plot_simulated_sequential_experiment.ipynb),
along with the CD-HIT 40% starting seed FASTA and static pre-trained baseline
ranks used by
[`scripts/ISR_B010_R100_S010.sh`](../scripts/ISR_B010_R100_S010.sh).

Detailed documentation for these assets is provided in
[`data/simulation/README.md`](simulation/README.md).

## Licence

All datasets in this directory are released under the **Creative Commons
Attribution 4.0 International Licence (CC BY 4.0)** (see
[`LICENCE.txt`](LICENCE.txt)).
