# Study review: how flood-benchmark studies report and rank flood maps

`studies.csv` lists the 75 studies behind the review numbers in the paper
(for example: 44 of 75 report precision, none reports specificity, 7 state their test prevalence).
One row per study. The coding was done in December 2026.

## Which studies

A study is included if it reports its own quantitative results for binary flood or water
segmentation on at least one of nine public benchmarks: Sen1Floods11, UNOSAT flood dataset,
MMFlood, WorldFloods, Kuro Siwo, S1S2-Water (S1S2-Flood), UrbanSARFloods, STURM-Flood and
FloodPlanet. A paper that introduces one of these datasets and reports baselines counts.
Only citing or describing a dataset does not.

How the candidates were found:
1. **arXiv** full-text search for the benchmark names: 48 candidate preprints, of which 27 report
   results on a benchmark.
2. **OpenAlex**: the works that cite one of the nine benchmark papers and name the benchmark in
   their text (504). Screening their abstracts left 58 that clearly report results on a
   benchmark. Another 189 were marked "maybe" and **not opened**.
3. Of the 58, 21 had an open-access full text. Of the 37 paywalled ones, 27 were read through
   institutional library access. **10 could not be reached** (publisher bot checks or no
   access) and were dropped.

The table is therefore a documented sample, not an exhaustive census. Years run from 2021 to 2026.

## Coding

Each study was coded from its full text (evaluation and results sections) into these fields:

| column | meaning |
|---|---|
| `datasets` | benchmarks from the list above on which the study reports results |
| `metrics` | every metric reported for the binary map, in normalised names: IoU (also Jaccard, CSI, threat score), mIoU, F1 (also Dice, F-score), precision (also user's accuracy, PPV), recall (also producer's accuracy, POD, TPR, sensitivity), specificity (TNR), FPR (false alarm rate), FAR_ratio (false alarm ratio = 1 - precision), accuracy (overall accuracy), balanced_accuracy, kappa, MCC, ROC_AUC, PR_AUC, other |
| `headline_metric` | the one metric the study ranks or selects models by, or calls its main score. `unclear`: the study leads with F1 and IoU jointly or does not single one out; `none`: it ranks nothing |
| `iou_classes` | for IoU/mIoU: flood class only (`flood`), mean over flood and non-flood (`mean2`), `unclear`, or `na` |
| `states_test_prevalence` | does the study give the flood (or water) pixel share of its test data? |
| `aggregation` | `pooled` (one confusion matrix), `mean_img` (mean of per-image scores), `per_event`, `mixed`, `unclear` |
| `evidence_quote` | a few words copied from the study on which the headline coding rests |
| `reports_precision`, `reports_specificity` | derived from `metrics` |
| `any_prevalence_dependent`, `any_prevalence_independent` | derived from `metrics`. Dependent: IoU, mIoU, F1, precision, accuracy, kappa, MCC, FAR_ratio, PR_AUC. Independent: recall, specificity, FPR, balanced accuracy, ROC_AUC |

The coding was AI-assisted: a language model (Claude, Anthropic) read each full text and filled
the fields under the rules above, and quoted the passage it relied on. The author checked a
random sample of 10 studies against the papers and found no errors.

`found_via` says how the full text was obtained. One included study (arXiv:2403.03671) extends
MMFlood but reports no binary-map metric, so its `metrics` cell is empty.
