# Tuberculosis detection delays in India: Bayesian, PCA and DAG synthesis

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24753533.svg)](https://doi.org/10.5281/zenodo.24753533)

Code and data for:

> Siddalingaiah HS. Mapping the Pathways and Determinants of Tuberculosis Detection Delays in India: An Integrated Bayesian, Principal-Component and DAG-Informed Synthesis. *Indian Journal of Family Medicine*. 2026. doi:[10.25259/IJFM_34_2026](https://doi.org/10.25259/IJFM_34_2026)

The repository holds the extraction dataset (13 Indian primary studies, 23 study-by-interval observations), the analysis that produced every number in the article, the saved outputs and the five figures.

## Contents

| File | What it is |
|---|---|
| `r5_dataset.py` | The extraction dataset (Table 1 of the article); run it to write `r5_extracted_studies.csv` |
| `r5_extracted_studies.csv` | The same dataset as CSV |
| `r5_analysis.py` | Hierarchical Bayesian random-effects model (PyMC, NUTS) for each delay interval, plus PCA of study-level features |
| `r5_bayesian.csv` | Posterior summaries: mean, SD, 95% HDI, between-study SD (tau), R-hat, ESS (Table 2) |
| `r5_bayesian_draws.csv` | Posterior draws of the pooled mean for each interval (Figure 2B) |
| `r5_pca.csv` | PCA explained variance (Figure 3) |
| `r5_figures.py` | Builds Figures 1-5 from the files above |
| `figures/` | Figures 1-5 as PNG |

## Model

For each interval with two or more studies:

```
sd_i    = reported SD; IQR / 1.349 for an IQR; otherwise 0.75 x central value (CV = 0.75)
se_i    = sd_i / sqrt(n_i)
mu      ~ Normal(30, 50)
tau     ~ HalfNormal(20)
theta_i ~ Normal(mu, tau)
y_i     ~ Normal(theta_i, se_i)
```

Sampling uses NUTS with 4 chains, 2,000 draws each after 1,500 tuning iterations, target acceptance 0.95 and random seed 42. PCA uses standardized study-level features (delay magnitudes, sample size, year and a tertiary-care indicator).

## Reproduce

```bash
pip install -r requirements.txt
python r5_dataset.py      # writes r5_extracted_studies.csv
python r5_analysis.py     # writes r5_bayesian.csv, r5_bayesian_draws.csv, r5_pca.csv (about 3-4 minutes)
python r5_figures.py      # writes Figure_1 ... Figure_5 (PNG and TIFF)
```

With the package versions in `requirements.txt`, a fresh run reproduces the three output files byte for byte. Key results: pooled total delay 51.4 days (95% HDI 40.6 to 63.0); patient delay 23.7 days (13.7 to 33.4); diagnostic delay 18.7 days (5.2 to 30.3); PC1 37.7%, PC2 17.0%, PC1-3 70.2%.

## Notes on the data

- **Publication year of Hassan S.** The study was published in January 2025 (PLoS One 2025;20:e0316273). The analysis codes it as 2024, and that coding produced the published results, so it is kept in the `year` column used by the PCA. The article and the figure labels show 2025 (`LABEL_YEAR` in `r5_dataset.py`).
- **Sheth M 2023** is the first author of the Vadodara drug-resistant TB pathway study (Public Health Action 2023;13:155-61).
- Records marked `abstract` were extracted from the published abstract under the article's two-tier policy; their sampling variance uses CV = 0.75 when no dispersion was reported.

## Citation

Please cite the article above. To cite this code and data specifically: Siddalingaiah HS. Tuberculosis detection delays in India: Bayesian, PCA and DAG synthesis (code and data), version 1.0.0. Zenodo; 2026. doi:[10.5281/zenodo.24753533](https://doi.org/10.5281/zenodo.24753533)

## Licence

MIT (see `LICENSE`).
