# Reference data

This directory contains the canonical processed datasets for the PpEST
functional landscape study. These files are designed to provide a unified and
consistent interface for analysis, distinct from the raw source files.

For the full scientific context, including study design and experimental
cohorts, please refer to the [main repository
README](../../README.md#study-design).

## Structure

Unless otherwise stated, all files have 2123 rows representing the set of
sequences within the curated PpEST-like clade of SGNH-hydrolases. This includes
the primary PpEST-like family and a functionally uncharacterised sister clade.

The rows share the same order and are indexed (first column) by the enzyme NCBI
accession. **Note:** `PpEST_replicates.csv` (multiple rows per accession for
individual assay replicates) and `PpEST_experiment_selection_methods.csv` (226
rows covering candidates nominated for the second cohort) are the only
exceptions to the 2,123-row structure.

The data is conceptually divided into two categories:

- **Sequence-derived data**: Information derived solely from the amino acid
  sequence (e.g., taxonomy, clusters, embeddings).

- **Experimental data**: Results from wet-lab assays, experimental cohort
  definitions, and derived modelling tasks.

## Sequence-derived data

This section describes data generated computationally from the amino acid
sequences, including alignments, taxonomic annotations, and machine learning
features. These features are derived independently of wet-lab analysis and can
be computed for any sequence in the clade.

### Sequences & alignments

- **[`PpEST_sequences.csv`][PpEST_sequences.csv]**: The master list of 2123
  **unaligned** sequences of bacterial polyesterases homologous to PpEST from
  *Pseudomonas oleovorans*. This includes both native wild-type sequences and
  the specific engineered N-terminal truncation constructs used for
  experimental characterisation and modelling. This file defines the canonical
  indexing and row order used by all other reference datasets.

- **[`PpEST_sequences_aligned.csv`][PpEST_sequences_aligned.csv]**: Multiple
  sequence alignments (MSA) for the clade, derived from the master list using
  MUSCLE and MAFFT. This dataset supports the phylogenetic analysis of
  potential thermostable polyesterases.

### Taxonomy

- **[`PpEST_taxonomy.csv`][PpEST_taxonomy.csv]**: Taxonomic classifications for
  each accession fetched from the NCBI database and manually curated. The
  biological classification for the source organism of each sequence is
  provided to support phylogenetic and evolutionary analysis.

### Sequence clustering (CD-HIT)

- **[`PpEST_clusters_CDHIT_40.csv`][PpEST_clusters_CDHIT_40.csv]**:
  Sequence-identity based clusters calculated using CD-HIT at a 40% identity
  threshold. Clustering is provided to group homologous sequences, facilitating
  stratified sampling and analysis of sequence diversity.

### ESM embeddings

- **[`ppEST_embeddings.csv`][ppEST_embeddings.csv]**:
  High-dimensional (1280) protein embeddings generated from the **unaligned**
  sequences using the ESM2 (`esm2_t33_650M_UR50D`) model. Numerical embeddings
  of the variable-length protein sequences are provided to serve as fixed-length
  feature representations for downstream machine learning tasks.

#### Embedding clustering (UMAP)

- **[`PpEST_clusters_UMAP.csv`][PpEST_clusters_UMAP.csv]**: Spectral clustering
  labels (identifying **15 clusters**) computed from a 50-dimensional UMAP
  projection of the ESM2 embeddings. Also includes 2D UMAP coordinates (`x`,
  `y`) for visualisation.

## Experimental data

This section contains data resulting from the BioFoundry screening campaigns,
including experimental design, raw assay results, and derived modelling
targets.

### Assay results

- **[`PpEST_replicates.csv`][PpEST_replicates.csv]**: Raw replicate
  measurements for all BioFoundry assays. Unlike other datasets, this file is
  **not indexed** by NCBI accession in the first column; instead, it uses
  `plate id` and `well` as primary identifiers, with accessions provided in the
  third column.

- **Per-assay summary statistics**: Individual files for each substrate and
  temperature condition containing descriptive statistics (mean, std, min,
  median, max) across replicates:

    - [`PpEST_activity_acetate.csv`][PpEST_activity_acetate.csv]
    - [`PpEST_activity_butyrate_60.csv`][PpEST_activity_butyrate_60.csv]
    - [`PpEST_activity_butyrate_90.csv`][PpEST_activity_butyrate_90.csv]
    - [`PpEST_activity_butyrate.csv`][PpEST_activity_butyrate.csv]
    - [`PpEST_activity_octanoate.csv`][PpEST_activity_octanoate.csv]

- **Collated descriptive statistics**: Aggregate files that consolidate a
  single statistic across all five assay conditions:

    - [`PpEST_collated_activity_max.csv`][PpEST_collated_activity_max.csv]
    - [`PpEST_collated_activity_mean.csv`][PpEST_collated_activity_mean.csv]
    - [`PpEST_collated_activity_median.csv`][PpEST_collated_activity_median.csv]
    - [`PpEST_collated_activity_min.csv`][PpEST_collated_activity_min.csv]
    - [`PpEST_collated_activity_replicates.csv`][PpEST_collated_activity_replicates.csv]
    - [`PpEST_collated_activity_std.csv`][PpEST_collated_activity_std.csv]

### Experimental metadata

- **[`PpEST_experiment_cohorts.csv`][PpEST_experiment_cohorts.csv]**: Identifies
  whether a sequence was unobserved (0), part of the initial screen (1), or the
  second screen (2).

- **[`PpEST_experiment_selection_methods.csv`][PpEST_experiment_selection_methods.csv]**:
  Detailed tracking of which selection methods (e.g., Random, Pre-trained
  models, Single CNN, Ensemble CNN) proposed each sequence for the second
  screen.

### Modelling tasks

Curated targets for the three primary machine learning tasks:

- **[`PpEST_task_mean_activity.csv`][PpEST_task_mean_activity.csv]**: Average
  activity across Acetate, Butyrate, and Octanoate substrates.

- **[`PpEST_task_thermostability.csv`][PpEST_task_thermostability.csv]**:
  Log-ratio of activity retention (90°C vs. room temperature).

- **[`PpEST_task_octanoate_preference.csv`][PpEST_task_octanoate_preference.csv]**:
  Substrate preference (long-chain Octanoate vs. short-chain Acetate).

### Model predictions

- **[`PpEST_prediction_values.csv`][PpEST_prediction_values.csv]**: Raw
  predicted values from all models for unobserved sequences.

- **[`PpEST_prediction_ranks.csv`][PpEST_prediction_ranks.csv]**: Collated
  prediction ranks used for benchmarking and selection.


[PpEST_sequences.csv]: ./PpEST_sequences.csv
[PpEST_sequences_aligned.csv]: ./PpEST_sequences_aligned.csv

[PpEST_taxonomy.csv]: ./PpEST_taxonomy.csv
[PpEST_clusters_CDHIT_40.csv]: ./PpEST_clusters_CDHIT_40.csv

[ppEST_embeddings.csv]: ./ppEST_embeddings.csv

[PpEST_clusters_UMAP.csv]: ./PpEST_clusters_UMAP.csv

[PpEST_experiment_cohorts.csv]: ./PpEST_experiment_cohorts.csv
[PpEST_experiment_selection_methods.csv]: ./PpEST_experiment_selection_methods.csv
[PpEST_replicates.csv]: ./PpEST_replicates.csv

[PpEST_activity_acetate.csv]: ./PpEST_activity_acetate.csv
[PpEST_activity_butyrate_60.csv]: ./PpEST_activity_butyrate_60.csv
[PpEST_activity_butyrate_90.csv]: ./PpEST_activity_butyrate_90.csv
[PpEST_activity_butyrate.csv]: ./PpEST_activity_butyrate.csv
[PpEST_activity_octanoate.csv]: ./PpEST_activity_octanoate.csv

[PpEST_collated_activity_max.csv]: ./PpEST_collated_activity_max.csv
[PpEST_collated_activity_mean.csv]: ./PpEST_collated_activity_mean.csv
[PpEST_collated_activity_median.csv]: ./PpEST_collated_activity_median.csv
[PpEST_collated_activity_min.csv]: ./PpEST_collated_activity_min.csv
[PpEST_collated_activity_replicates.csv]: ./PpEST_collated_activity_replicates.csv
[PpEST_collated_activity_std.csv]: ./PpEST_collated_activity_std.csv

[PpEST_task_mean_activity.csv]: ./PpEST_task_mean_activity.csv
[PpEST_task_thermostability.csv]: ./PpEST_task_thermostability.csv
[PpEST_task_octanoate_preference.csv]: ./PpEST_task_octanoate_preference.csv

[PpEST_prediction_values.csv]: ./PpEST_prediction_values.csv
[PpEST_prediction_ranks.csv]: ./PpEST_prediction_ranks.csv
