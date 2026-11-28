# tmdb-hollywood-gender-audit
Multimodal analysis of director gender representation in the TMDB 5000 dataset

Dataset: TMDB 5000 Movie & Credits Dataset (Kaggle).

Method: Leak-free 70/15/15 stratified split, class-weighted DistilBERT + tabular MLP classifier, and modality ablation baselines.

Key Findings: 0.729 blind test ROC-AUC, outperforming tabular-only (0.672) and text-only (0.659) models, alongside median budget ($10M vs. $25M) and genre disparities.
