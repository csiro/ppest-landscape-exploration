# Feature Importance and Model Attribution Assets

This directory contains the specific trained model checkpoints, 3D structural
coordinates, and external bioinformatics annotations required to reproduce
**Figure 4** (*Prediction of residue importance by CNN-UCB ensemble*) and
**Supplementary Figure 16** (*Residue-level predictive importance across cluster
2*) from the notebook
[`notebooks/feature_importance_cluster_02.ipynb`](../../notebooks/feature_importance_cluster_02.ipynb).

Unlike the summary analysis notebooks in this repository—which operate solely on
the canonical CSV tables in [`data/reference/`](../reference/README.md) —
generating Figure 4 and Supplementary Figure 16 requires running neural network
gradient attribution (Integrated Gradients) and projecting scores onto 3D
structures and alignment profiles.

## Directory Structure

```
data/feature_importance
├── models/
│   ├── model_overall_activity_ens.pt    # CNN-ensemble for overall activity
│   ├── model_thermal_stability_ens.pt   # CNN-ensemble for thermostability
│   └── model_octanoate_ens.pt           # CNN-ensemble for octanoate preference
├── structures/
│   └── wp_015364100.1.pdb               # AlphaFold 3 model for Cluster 2 medoid (WP_015364100.1)
├── jpred/
│   ├── jp_Uczk6bQ.concise               # JPred4 secondary structure predictions
│   └── jp_Uczk6bQ.align                 # JPred4 PSI-BLAST multiple sequence alignment
├── conservation/
│   └── cluster_02_conser.csv            # Residue conservation scores for Cluster 2
└── meme/
    └── consensusMEME                    # MEME Suite consensus frequency profile
```

## Data Sources

- **Model Checkpoints:** 10-member CNN ensemble models trained on the initial
  screen data (round 1) for the three exploration tasks.
- **Structural Model:** Predicted using AlphaFold 3 (`WP_015364100.1`).
- **Secondary Structure:** Generated via JPred4 web server using the medoid
  sequence.
- **Conservation:** Generated via Scorecons using the MAFFT multiple sequence
  alignment of Cluster 2.
- **Consensus Motifs:** Generated via MEME Suite (v5.x).
