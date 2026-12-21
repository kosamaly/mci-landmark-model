# Two-Year Landmark Model for Predicting Progression from MCI to Alzheimer's Dementia

Analysis code for the article:

> Elzoghaly, K.O.; Alsalami, O.M.; Hassan, M.R.; El Shenbary, H.A.; for the Alzheimer's Disease Neuroimaging Initiative.
> **Development and External Validation of a Two-Year Landmark Model for Predicting Progression from Mild Cognitive Impairment to Alzheimer's Dementia Using Harmonized Cognitive Measures.**
> *Diagnostics* (MDPI), manuscript diagnostics-4750151. Accepted 14 December 2026. Article DOI: *to be added after publication*.

The code builds a two-year landmark model that predicts progression from mild cognitive impairment (MCI) to Alzheimer's disease (AD) dementia from harmonized cognitive scores, develops it in the National Alzheimer's Coordinating Center (NACC) data, validates it in held-out NACC centers and externally in the Alzheimer's Disease Neuroimaging Initiative (ADNI), and reproduces every table and figure of the article from the original data.

**No participant data are included in this repository.** The data are available only from NACC and ADNI under their data use agreements (see [Data access](#1-data-access)).

---

## Contents

| Path | What it is |
|---|---|
| `mci_landmark_analysis.py` | The complete analysis as one Python script |
| `notebook/mci_landmark_analysis.ipynb` | The same code as a one-cell Kaggle/Jupyter notebook (the version used for the article) |
| `requirements.txt` | Python packages and the exact versions used for the article |
| `results/primary_AD/` | Aggregate output of the primary analysis (tables as CSV, figures as PNG, settings as JSON) |
| `results/sensitivity_all_cause/` | Aggregate output of the all-cause dementia sensitivity analysis |
| `CITATION.cff`, `.zenodo.json` | Citation information for GitHub and Zenodo |
| `LICENSE` | MIT License for the code |

---

## 1. Data access

Apply for access on the official websites. Approval is required before any file can be downloaded.

| Source | Where to apply | Used for |
|---|---|---|
| NACC (Uniform Data Set) and ADSP-PHC harmonized NACC files | https://naccdata.org/ | Development and held-out validation |
| ADNI and ADSP-PHC harmonized ADNI files | https://adni.loni.usc.edu/ (files from the LONI Image and Data Archive, https://ida.loni.usc.edu/) | External validation |

The ADSP Phenotype Harmonization Consortium (ADSP-PHC) produces the harmonized cognitive scores (memory, executive function and language) and diagnoses used here.

## 2. Required data files

The code reads exactly these files (names as released; versions used for the article in brackets).

### NACC

| File | Content | Variables used |
|---|---|---|
| `NACC_ADSP_PHC_Cognition_2026.02.18.csv` | ADSP-PHC harmonized cognition, NACC (February 2026 release) | `NACCID`, `NACCVNUM`, `PHC_MEM`, `PHC_EXF`, `PHC_LAN`, `PHC_Age_Cognition` |
| `NACC_ADSP_PHC_Demographics_Diagnosis_2026.02.18.csv` | ADSP-PHC demographics and diagnosis, NACC | `NACCID`, `NACCVNUM`, `PHC_Diagnosis`, `PHC_Sex`, `PHC_Education` |
| `investigator_nacc75.csv` | NACC UDS investigator file (any recent freeze) | `NACCID`, `NACCVNUM`, `NACCADC`, `NACCNE4S`, `CDRSUM`, `NACCDIED`, `NACCYOD`, `NACCMOD`, `VISITDATE` |

### ADNI

| File | Content | Variables used |
|---|---|---|
| `ADSP_PHC_COGN_12Oct2026.csv` | ADSP-PHC harmonized cognition, ADNI | `RID`, `PHASE`, `VISCODE2`, `EXAMDATE`, `PHC_MEM`, `PHC_EXF`, `PHC_LAN`, `PHC_Age_Cognition` |
| `ADSP_PHC_DEMODX_12Oct2026.csv` | ADSP-PHC demographics and diagnosis, ADNI | `RID`, `PHASE`, `VISCODE2`, `PHC_Diagnosis`, `PHC_Age_Diagnosis`, `PHC_Sex`, `PHC_Education` |
| `ADNIMERGE_06Aug2026.csv` | ADNIMERGE summary table | `RID`, `EXAMDATE`, `APOE4`, `CDRSB` |
| `ADVERSE_*.csv` (e.g. `ADVERSE_05Dec2026.csv`) | Adverse-event log, ADNI3/ADNI4 | `RID`, `AEHDTHDT` (date of death) |
| `RECADV_*.csv` | Adverse-event log, ADNI1/GO/2 | `RID`, `AEHDTHDT` |

The two adverse-event files may be supplied as CSV files or inside a ZIP file whose name contains `adverse`.

**ADSP-PHC diagnosis codes** (`PHC_Diagnosis`): 1 = no impairment, 2 = MCI, 3 = AD dementia, 4 = non-AD dementia, 5 = other.
**ADNI merge key:** ADNI visits are joined on `RID + PHASE + VISCODE2`. Do not join on `SUBJID`: it has missing values, and the join would multiply the rows.

## 3. Folder layout

The script was run on Kaggle with this layout (`IN_ROOT = /kaggle/input/datasets/koko2025`):

```
<input root>/                                   e.g. /kaggle/input
├── datasets/koko2025/                          <- IN_ROOT
│   ├── clean-research-data-nacc-phc/Clean_Research_Data/ADSP-PHC-042026-investigator/
│   │   ├── Cognition/NACC_ADSP_PHC_Cognition_2026.02.18.csv
│   │   └── Demographics_Diagnosis/NACC_ADSP_PHC_Demographics_Diagnosis_2026.02.18.csv
│   ├── adni-adsp-phc-cogn-120ct2026-files/
│   │   ├── ADSP_PHC_COGN_12Oct2026.csv
│   │   └── ADSP_PHC_DEMODX_12Oct2026.csv
│   └── nimerge-06aug2026/ADNIMERGE_06Aug2026.csv
└── (anywhere below <input root>)
    ├── investigator_nacc75.csv
    ├── ADVERSE_*.csv   (or a ZIP named *adverse*)
    └── RECADV_*.csv
```

The files in `IN_ROOT` are read from the fixed paths shown. `investigator_nacc75.csv` and the two adverse-event logs are searched for anywhere below the folder two levels above `IN_ROOT`. If your files have newer names or versions, edit the paths in the `load()` function.

## 4. How to run

### On Kaggle (as for the article)
1. Create a **private** Kaggle dataset with the data files above. Never make it public: the data use agreements forbid sharing participant data.
2. Create a notebook, attach the dataset(s), and paste `notebook/mci_landmark_analysis.ipynb` (one cell).
3. Set `OUTCOME = 'AD'` for the primary analysis and run the cell. The full run (1000 bootstrap resamples, 10 repetitions of the matched experiment) takes a long time on a CPU session; keep the session active until `DONE` is printed.
4. Set `OUTCOME = 'ALL'` and run again for the all-cause dementia sensitivity analysis.
5. Download `results_AD.zip` and `results_ALL.zip` from the notebook output.

### On your own computer
```bash
python -m venv venv && source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
export IN_ROOT=/path/to/input_root/datasets/koko2025  # Windows: set IN_ROOT=...
export OUT_ROOT=/path/to/output/results_AD
python mci_landmark_analysis.py
```
Change `OUTCOME` near the top of the script to `'ALL'` (and `OUT_ROOT` to `.../results_ALL`) for the sensitivity analysis. For a quick test, set `N_BOOT` and `N_REP` to small values; use 1000 and 10 to reproduce the article.

Fixed settings: random seed 2026, landmark time 2 years, prediction horizons 2 and 4 years, five folds. With the same data release and package versions, the results reproduce the article.

## 5. What the code does, step by step

1. **Load and link the data.** NACC cognition and diagnosis files are joined on `NACCID + NACCVNUM`; the UDS investigator file adds center (`NACCADC`), APOE ε4 count, CDR-SB and death date. ADNI cognition and diagnosis are joined on `RID + PHASE + VISCODE2`; ADNIMERGE adds APOE ε4 and CDR-SB (nearest exam within ±90 days); the adverse-event logs add death dates.
2. **Clean.** Missing-value codes (−4, 88, 99, 888, 999, …) are set to missing; implausible ages and cognitive scores are removed.
3. **Build the landmark cohort.** Index visit = first MCI visit. Participants are excluded if dementia was recorded before the index visit, if there is no follow-up, or if dementia occurred or follow-up ended within 2 years. Predictors are taken from the 2-year window: baseline score, last score and slope for memory, executive function and language, plus age, sex, education and APOE ε4.
4. **Define the outcome.** Primary: AD dementia (code 3); non-AD dementia (code 4) and death are competing events. Sensitivity: all-cause dementia (codes 3 and 4).
5. **Split by center.** NACC participants without a center identifier are removed; 20% of NACC centers (8 of 42) are held out at random as the internal validation set. ADNI is the external validation set.
6. **Develop the model (development centers only).** Predictors are standardized and missing values are imputed (iterative imputation with a distance-weighted 5-nearest-neighbor regressor); a memory slope × APOE ε4 interaction is added. Three base learners are tuned with center-grouped five-fold cross-validation: a penalized Cox model and two XGBoost survival models (shallow and deep trees). Their out-of-fold risk scores are combined in an ensemble with non-negative weights that sum to 1, chosen to maximize the out-of-fold C-index, and the scores are recalibrated with a Breslow baseline hazard to give absolute risks.
7. **Validate.** In held-out NACC and ADNI: C-index, time-dependent AUC, Brier score and IPA (index of prediction accuracy), calibration (slope, observed/expected ratio, calibration-in-the-large), with participant and center-cluster bootstrap confidence intervals.
8. **Compare predictor sets.** Model A (cognitive predictors) versus Model A + CDR-SB, without APOE ε4, and baseline scores only; paired bootstrap differences.
9. **Further analyses.** Complete-case analysis, competing-risk (Aalen–Johansen) risks, matched comparison of random-participant and center-grouped cross-validation (10 repetitions), Cox hazard ratios and proportional-hazards tests, decision curves.
10. **Save outputs.** Aggregate tables and figures are written to `OUT_ROOT` and zipped.

## 6. Outputs

| File | Article |
|---|---|
| `T_flow.csv` | Figure 1, Table S1 (participant flow) |
| `T_characteristics.csv` | Table 1 (cohort characteristics) |
| `T_missing.csv` | Table S2 (missing data by predictor and cohort) |
| `model_settings.json` | Table S3 (hyperparameters, ensemble weights, out-of-fold C-indices) |
| `T_cox_all_predictors.csv`, `F_hazard_ratios.png` | Figure 6 (hazard ratios) |
| `T_proportional_hazards.csv` | Table S4 |
| `T_performance.csv` | Table 2, Tables S5–S7 |
| `T_paired_differences.csv` | Table 3 (alternative predictor sets and paired differences) |
| `T_complete_case.csv` | Table S8 |
| `T_competing_risk.csv` | Competing-risk analysis |
| `T_matched_protocol.csv` | Table S9 (random vs center-grouped validation) |
| `T_decision_curves.csv`, `F_decision_curves.png` | Figure 5 |
| `F_kaplan_meier.png` | Figure 3 |
| `F_calibration.png` | Figure 4 |
| `environment.json` | Package versions, seed and settings of the run |

The outputs of the runs used for the article are in `results/`. They contain only aggregate statistics.

## 7. Main results (primary analysis, AD dementia)

| | Held-out NACC (n = 1031) | ADNI (n = 791) |
|---|---|---|
| C-index (95% CI) | 0.815 (0.793–0.838) | 0.831 (0.807–0.855) |
| AUC at 2 years | 0.869 (0.838–0.897) | 0.876 (0.844–0.906) |
| AUC at 4 years | 0.872 (0.840–0.902) | 0.887 (0.849–0.920) |
| IPA at 4 years | 0.40 (0.32–0.47) | 0.43 (0.34–0.50) |
| Observed/expected at 2 years | 0.86 (0.78–0.96) | 0.88 (0.76–0.98) |

- Adding CDR-SB increased the C-index by only 0.012 (held-out NACC) and 0.008 (ADNI).
- Baseline cognitive scores alone performed worse (C-index lower by 0.037 and 0.069), so change over the 2-year window carries prognostic information.
- Random-participant and center-grouped cross-validation gave almost the same C-index (mean difference 0.0025 over 10 repetitions).

Participants: NACC landmark cohort 6094 (6080 analyzed: 5049 development, 1031 held-out), ADNI 791.

## 8. Project timeline

| Date | Step |
|---|---|
| September–October 2026 | Access to NACC and ADNI data approved; ADSP-PHC files obtained |
| 20 November 2026 | Manuscript submitted to *Diagnostics* |
| December 2026 | Major revision: full re-analysis (outcome definition, competing events, recalibration, center-level validation, matched validation experiment) |
| 14 December 2026 | Accepted for publication |
| 17 December 2026 | Proofreading completed |
| 2027 | Publication (DOI to be added) |

## 9. Citation

If you use this code, please cite the article (and this software, using the DOI shown on the Zenodo badge once released). GitHub reads `CITATION.cff` and shows a "Cite this repository" button.

## 10. Acknowledgments and data use

Data collection and sharing for ADNI is funded by the National Institute on Aging (NIH grant U19AG024904). The NACC database is funded by NIA/NIH grant U24 AG072122. ADSP-PHC is funded by NIA (U24 AG074855, U01 AG068057 and R01 AG059716). Users of this code must obtain the data directly from NACC and ADNI and follow their data use agreements and acknowledgment requirements.

## 11. License and contact

Code: MIT License (see `LICENSE`). Contact: Khaled Osama Elzoghaly, Department of Mathematics and Computer Science, Faculty of Science, Aswan University, Egypt (khaled.elzoghaly@stu.sci.aswu.edu.eg).
