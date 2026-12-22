# Study review

`studies.csv` lists the 75 studies behind the review numbers in the paper, one row per study.
Each study reports its own results for binary flood or water mapping on at least one of nine
public benchmarks: Sen1Floods11, UNOSAT, MMFlood, WorldFloods, Kuro Siwo, S1S2-Water,
UrbanSARFloods, STURM-Flood and FloodPlanet. The studies were found through arXiv and through
the works citing the benchmark papers (OpenAlex), and run from 2021 to 2026. The table is a
sample, not a complete census.

For each study, the evaluation design was read from its full text and compared on these fields:

| column | meaning |
|---|---|
| `datasets` | benchmarks the study reports results on |
| `metrics` | metrics reported for the binary map, under common names (e.g. CSI is listed as IoU, Dice as F1) |
| `headline_metric` | the metric the study ranks models by (`unclear` if none is singled out, `none` if it ranks nothing) |
| `iou_classes` | IoU over the flood class only (`flood`) or averaged with non-flood (`mean2`) |
| `states_test_prevalence` | whether the study gives the flood share of its test data |
| `aggregation` | how scores are combined: `pooled`, `mean_img`, `per_event`, `mixed`, `unclear` |
| `evidence_quote` | the words of the study that the headline metric rests on |
| `reports_precision`, `reports_specificity`, `any_prevalence_dependent`, `any_prevalence_independent` | derived from `metrics` |
