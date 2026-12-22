# Data-Efficient Exploration of Enzyme Function Using Family-Specific Machine Learning

## Overview

This repository provides custom Python code, trained attribution checkpoints,
and analysis notebooks accompanying the study *"Data-Efficient Exploration of
Enzyme Function Using Family-Specific Machine Learning"*. It implements
sequence-only convolutional neural networks (CNNs), residue-level Integrated
Gradients attribution, batched active-learning simulations, and visualisation
pipelines for exploring functional diversity across the PpEST-like clade of
SGNH-hydrolase polyesterases.

## Study Design

The data and analyses in this repository characterise 2,123 natural wild-type
homologues from the PpEST-like clade within the SGNH-hydrolase superfamily.

### Sequence Space

Homologous sequences to the polyesterase PpEST (*Pseudomonas oleovorans*) were
curated from NCBI RefSeq using sequence similarity networks to define a clade of
2,123 sequences: 1,987 main-clade sequences clustering tightly with PpEST and
136 sequences forming a related, initially uncharacterised sister clade. From
the 1,987 main-clade sequences, 1,518 non-redundant representatives were
selected via CD-HIT (89.5% sequence identity threshold) for initial experimental
screening, yielding valid kinetic measurements for 1,513 sequences after quality
control.

### High-Throughput Assays

Clarified *Escherichia coli* cell lysates were screened spectrophotometrically
(410 nm) against three *p*-nitrophenyl (pNP) esters at 750 µM:

- **pNP-acetate** ($\text{C}_2$)
- **pNP-butyrate** ($\text{C}_4$)
- **pNP-octanoate** ($\text{C}_8$)

Residual activity on pNP-butyrate was also measured following 10 min heat
incubation at 60 °C and 90 °C.

### Prediction Tasks

Three quantitative biochemical properties were derived as supervised regression
targets:

- **Overall activity** *(expressed activity in E. coli)*: Geometric
  rank-aggregation score across pNP-acetate, pNP-butyrate, and pNP-octanoate
  maximum velocities ($\text{MaxV}$), providing an integrated readout of
  catalytic performance and *E. coli* protein expression.
- **Thermostability** *(residual activity retention)*: Log-ratio of residual
  pNP-butyrate activity after 90 °C heat treatment relative to untreated
  room-temperature activity.
- **Octanoate preference** *(substrate specificity)*: Log-ratio of activity on
  long-chain pNP-octanoate ($\text{C}_8$) relative to short-chain pNP-acetate
  ($\text{C}_2$).

### Experimental Cohorts & Selection Policies

The experimental landscape spans two screening cohorts (1,743 characterised
homologues total):

1. **Initial Screen (1,513 sequences):** Diversity-selected representatives from
   the main PpEST clade used to establish baseline functional distributions and
   train family-specific predictors.
2. **Prospective Validation Cohort (230 sequences):** Previously untested
   candidates nominated from the remaining 605 uncharacterised sequences
   (including the sister clade) across four competing selection policies:
   - **Random:** Stratified random baseline (CD-HIT 46% identity clusters).
   - **Pre-trained zero-shot baselines:** Rank-aggregated predictions from
     published generalist ML and molecular docking tools.
   - **CNN-HEV:** Exploitative selection ranking candidates by highest expected
     value from a single weighted-MSE 1D CNN.
   - **CNN-UCB:** Exploration–exploitation selection ranking candidates by the
     empirical 90th percentile across a 10-member unweighted-MSE 1D CNN ensemble
     with Monte Carlo dropout.

Prospective validation demonstrated statistically significant positive
distributional shifts in median performance across all three tasks for both
supervised CNN policies (Supplementary Table 7), multi-fold enrichment of
top-10% hits on overall activity that persisted across evolutionary distance
within the clade (Supplementary Tables 8–9), and cross-lineage predictive
transferability to the sister clade for thermostability (Supplementary Table
10).

## Data Architecture

Data within [`data/`](data/) (documented in [`data/README.md`](data/README.md))
is organised into self-contained tiers:

- **Canonical Reference Dataset
  ([`data/reference/`](data/reference/README.md)):** 25 standardised CSV tables
  indexed by NCBI accession number covering primary/aligned sequences, taxonomy,
  ESM-2 embeddings, UMAP/CD-HIT cluster assignments, assay replicates and
  summary statistics, cohort labels, derived task targets, and model
  predictions.
- **Quality-Control & Reproducibility Assets
  ([`data/quality_control/`](data/quality_control/README.md)):** Individual
  post-quality-control well measurements for screening and validation assay
  controls (`PpEST_control_replicates.csv`) and multi-campaign inter-plate
  repeat screens (`PpEST_repeat_replicates.csv`) required to reproduce
  Supplementary Figures 3 and 4.
- **Feature Importance Assets
  ([`data/feature_importance/`](data/feature_importance/README.md)):** Trained
  PyTorch CNN-ensemble checkpoints, the AlphaFold 3 structural model of the
  Cluster 2 medoid (`WP_015364100.1`), and external bioinformatics annotations
  (JPred4, Scorecons, MEME) required to reproduce Figure 4 and Supplementary
  Figure 16.
- **Simulation Assets
  ([`data/simulation/`](data/simulation/README.md)):** Pre-computed per-round
  trajectory metrics (`ISR_B010_R100_S010_metrics.csv`) for reproducing Figure
  5, alongside the CD-HIT 40% starting seed sequences and static pre-trained
  baseline ranks used by [`scripts/ISR_B010_R100_S010.sh`](scripts/ISR_B010_R100_S010.sh).

## System Requirements & Installation

- **Operating systems:** Linux, macOS, or Windows (tested on macOS and Ubuntu
  Linux / Code Ocean).
- **Python:** `>=3.12.0, <3.13` (pinned in `.python-version` and
  `pyproject.toml`).
- **Hardware:** Standard desktop CPU is sufficient for all analysis notebooks
  (typical notebook runtime: < 1–3 minutes each). A CUDA or Apple Silicon
  (`mps`) GPU is recommended if re-running full 10-seed active-learning
  simulations via [`scripts/run_simulation.py`](scripts/run_simulation.py).

Install the locked environment and editable `ppest` package using
[uv](https://docs.astral.sh/uv/) (typical install time: ~1–2 minutes):

```bash
uv sync --all-groups
```

*(Alternatively, in an existing virtual environment: `uv pip install --group all
--editable .`)*

## Reproducing Manuscript Figures & Tables

Launch Jupyter from the locked environment:

```bash
uv run --group notebook jupyter notebook
```

> **Note:** Notebooks set `SAVE_FIGURE = False` by default for interactive
> inspection. Set `SAVE_FIGURE = True` in a notebook's configuration cell to
> export publication PNG (300 dpi) and SVG files into
> `notebooks/figures/`. For Figure 5,
> [`plot_simulated_sequential_experiment.ipynb`](notebooks/plot_simulated_sequential_experiment.ipynb)
> loads pre-computed trajectory metrics from
> [`data/simulation/ISR_B010_R100_S010_metrics.csv`](data/simulation/ISR_B010_R100_S010_metrics.csv)
> by default; re-running the full 10-seed simulation from scratch writes raw
> round archives to `experiments/ISR_B010_R100_S010/` via
> [`scripts/ISR_B010_R100_S010.sh`](scripts/ISR_B010_R100_S010.sh).

### Main Manuscript Display Items

| Display Item | Title / Content | Notebook | Primary Output Artefacts |
| :--- | :--- | :--- | :--- |
| **Figure 2** | Sequence diversity, phylogeny, and functional landscape of the PpEST-like polyesterase family | Panels A & B: [`activity_analysis_cluster.ipynb`](notebooks/activity_analysis_cluster.ipynb), [`activity_analysis_taxonomy.ipynb`](notebooks/activity_analysis_taxonomy.ipynb) | `notebooks/figures/figure_02_diversity_phylogeny_landscape/`<br>`figure_02a.{png,svg}`, `figure_02b.{png,svg}` |
| **Figure 3** | Sequence-function landscape of initial and prospective cohorts | [`task_scatter_plots.ipynb`](notebooks/task_scatter_plots.ipynb) | `notebooks/figures/figure_03_sequence_function_landscape/`<br>`figure_03a_overall_activity.{png,svg}`<br>`figure_03b_thermostability.{png,svg}`<br>`figure_03c_octanoate_preference.{png,svg}` |
| **Figure 4** | Prediction of residue importance by the CNN-UCB ensemble model | [`feature_importance_cluster_02.ipynb`](notebooks/feature_importance_cluster_02.ipynb) | `notebooks/figures/figure_04_residue_importance/`<br>`figure_04a_importance_*.{png,svg}`<br>`figure_04b_importance_secondary_structure.{png,svg}`<br>`figure_04c_importance_conservation.{png,svg}` |
| **Figure 5** | Simulated iterative sampling and experimental budget compression across the PpEST functional landscape | [`plot_simulated_sequential_experiment.ipynb`](notebooks/plot_simulated_sequential_experiment.ipynb) | `notebooks/figures/figure_05_simulation/`<br>`ISR_B010_R100_S010_{metric}_{task}.svg` |

### Supplementary Figures

| Supplementary Item | Title / Content | Notebook | Primary Output Artefacts |
| :--- | :--- | :--- | :--- |
| **Supplementary Figure 1** | Pairwise and nearest-neighbour sequence identity distribution within the PpEST clade | [`sequence_identity_distributions.ipynb`](notebooks/sequence_identity_distributions.ipynb) | `notebooks/figures/figure_S01_sequence_identity/figure_S01.{png,svg}` |
| **Supplementary Figure 3** | Performance of assay controls across screening and validation campaigns | [`visualise_control_data.ipynb`](notebooks/visualise_control_data.ipynb) | `notebooks/figures/figure_S03_control_data/figure_S03.{png,svg}` |
| **Supplementary Figure 4** | Reproducibility of enzyme activity measurements across screening plates | [`validate_plate_reproducibility.ipynb`](notebooks/validate_plate_reproducibility.ipynb) | `notebooks/figures/figure_S04_plate_reproducibility/`<br>`figure_S04{a..e}_*.{png,svg}`, `figure_S04_combined.{png,svg}` |
| **Supplementary Figure 5** | Mean-variance relationship of high-throughput lysate assays | [`assay_exploration.ipynb`](notebooks/assay_exploration.ipynb) | `notebooks/figures/figure_S05_mean_variance_maxV/figure_S05_mean_vs_std.{png,svg}` |
| **Supplementary Figure 6** | Distribution of functional properties across sequence clusters | [`activity_analysis_cluster.ipynb`](notebooks/activity_analysis_cluster.ipynb) | `notebooks/figures/figure_S06_function_sequence_cluster/`<br>`figure_S06{a,b,c}_*_per_cluster_violin.{png,svg}` |
| **Supplementary Figure 7** | Distribution of functional properties across taxonomic groups | [`activity_analysis_taxonomy.ipynb`](notebooks/activity_analysis_taxonomy.ipynb) | `notebooks/figures/figure_S07_function_taxonomy/`<br>`figure_S07{a,b,c}_*_per_class_violin.{png,svg}` |
| **Supplementary Figure 8** | Pairwise comparisons of experimental activity | [`assay_exploration.ipynb`](notebooks/assay_exploration.ipynb) | `notebooks/figures/figure_S08_pairwise_maxV/figure_S08_pairwise_maxV.{png,svg}` |
| **Supplementary Figure 9** | Pairwise experimental activity correlation | [`assay_exploration.ipynb`](notebooks/assay_exploration.ipynb) | `notebooks/figures/figure_S09_pairwise_correlation/figure_S09_pairwise_correlation.{png,svg}` |
| **Supplementary Figure 10** | Pairwise comparisons of experimental activity ranks | [`assay_exploration.ipynb`](notebooks/assay_exploration.ipynb) | `notebooks/figures/figure_S10_pairwise_ranks/figure_S10_pairwise_ranks.{png,svg}` |
| **Supplementary Figure 12** | Relationship between thermal stability and substrate preference | [`thermostability_vs_octanoate_preference.ipynb`](notebooks/thermostability_vs_octanoate_preference.ipynb) | `notebooks/figures/figure_S12_thermostability_preference/`<br>`figure_S12_thermostability_vs_octanoate_retention.{png,svg}` |
| **Supplementary Figure 14** | Composition and overlap of the model-guided validation panel | [`selection_venn.ipynb`](notebooks/selection_venn.ipynb) | `notebooks/figures/figure_S14_selected_venn/`<br>`figure_S14a_tasks.{png,svg}`, `figure_S14{b,c,d}_{task}.{png,svg}` |
| **Supplementary Figure 15** | Experimental validation of ML-guided sequence selection | [`task_scatter_plots.ipynb`](notebooks/task_scatter_plots.ipynb) | `notebooks/figures/figure_S15_experimental_validation_ml_selection/`<br>`figure_S15{a,b,c}_*_histogram.{png,svg}` |
| **Supplementary Figure 16** | Residue-level predictive importance across cluster 2 | [`feature_importance_cluster_02.ipynb`](notebooks/feature_importance_cluster_02.ipynb) | `notebooks/figures/figure_S16_residue_importance/`<br>`figure_S16{a,b,c}_*_residue_importance.{png,svg}` |
| **Supplementary Figure 17** | Prospective hit rate and discovery enrichment stratified by evolutionary distance | [`prospective_distance_analysis.ipynb`](notebooks/prospective_distance_analysis.ipynb) | `notebooks/figures/figure_S17_prospective_distance/figure_S17.{png,svg}` |

### Supplementary Tables

| Supplementary Item | Title / Content | Notebook | Primary Output Artefacts |
| :--- | :--- | :--- | :--- |
| **Supplementary Tables 7 & 8** | Functional improvement (Mann–Whitney $U$) and discovery enrichment (Fisher's exact test) | [`task_scatter_plots.ipynb`](notebooks/task_scatter_plots.ipynb) | Inline notebook DataFrame outputs |
| **Supplementary Tables 9 & 10** | Distance-stratified enrichment and within- vs. sister-clade predictive generalisation | [`prospective_distance_analysis.ipynb`](notebooks/prospective_distance_analysis.ipynb) | Inline notebook DataFrame outputs |

## Licence

- **Software and source code:** Released under the **BSD 3-Clause Licence** (see
  [`LICENCE.txt`](LICENCE.txt)).
- **Datasets (`data/`):** Released under the **Creative Commons Attribution 4.0
  International Licence (CC BY 4.0)** (see
  [`data/LICENCE.txt`](data/LICENCE.txt)).
