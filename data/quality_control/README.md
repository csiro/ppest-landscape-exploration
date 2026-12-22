# Assay Quality-Control & Reproducibility Assets

This directory contains the individual replicate well measurements required to
reproduce **Supplementary Figure 3** (*Performance of assay controls across
screening and validation campaigns*) in
[`notebooks/visualise_control_data.ipynb`](../../notebooks/visualise_control_data.ipynb)
and **Supplementary Figure 4** (*Reproducibility of enzyme activity measurements
across screening plates*) in
[`notebooks/validate_plate_reproducibility.ipynb`](../../notebooks/validate_plate_reproducibility.ipynb).

## Directory Structure

```
data/quality_control
├── PpEST_control_replicates.csv    # Control well replicates (Supplementary Figure 3)
└── PpEST_repeat_replicates.csv     # Multi-campaign repeat replicates (Supplementary Figure 4)
```

## File Descriptions

- **[`PpEST_control_replicates.csv`](PpEST_control_replicates.csv):**
  Post-quality-control individual well measurements (`4,058 rows × 7 columns`)
  for all nine control groups across the five esterase assay conditions (`pNP`
  acetate, octanoate, butyrate, and butyrate following `60 °C` or `90 °C`
  pre-incubation) spanning the initial `1,513`-sequence screen (`346` plates)
  and the prospective `230`-sequence validation campaign (`45` plates). Loaded
  directly by
  [`visualise_control_data.ipynb`](../../notebooks/visualise_control_data.ipynb).

- **[`PpEST_repeat_replicates.csv`](PpEST_repeat_replicates.csv):**
  Post-quality-control individual well measurements (`4,349 rows × 7 columns`)
  across three physically independent plate campaigns (`original`, `repeats-1`,
  and `repeats-2`; zero shared plate barcodes) for reaction blanks, three active
  reference controls (`Commercial Esterase`, `PpEST`, and `N169`), and `40`
  wild-type PpEST-clade homologues across all five assay conditions. Loaded
  directly by
  [`validate_plate_reproducibility.ipynb`](../../notebooks/validate_plate_reproducibility.ipynb).
