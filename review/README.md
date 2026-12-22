# Study review

`studies.csv` lists the 109 studies behind the review numbers in the paper, one row per study.
Each study maps floods or surface water from satellite images, reports its own results on at least
one of nine public benchmarks (Sen1Floods11, UNOSAT, MMFlood, WorldFloods, Kuro Siwo, S1S2-Water,
UrbanSARFloods, STURM-Flood and FloodPlanet), and singles out one headline metric. The studies were
found through the works citing the benchmark papers. Only published studies are included, no
preprints. They run from 2020 to 2026 (year first online for journal articles).

For each study, the evaluation design was compared on these fields:

| column | meaning |
|---|---|
| `datasets` | benchmarks the study reports results on |
| `metrics` | metrics reported for the binary map, under common names (e.g. CSI is listed as IoU, Dice as F1, false-positive rate as specificity) |
| `headline_metric` | the metric the study ranks or selects models by |
| `iou_classes` | IoU over the flood class only (`flood`), averaged with non-flood (`mean2`), `unclear`, or not reported (`na`) |
| `states_test_prevalence` | whether the study gives the flood share of its test data |
| `aggregation` | how scores are combined: `pooled`, `mean_img`, `per_event`, `mixed`, `unclear` |
| `evidence_location` | where in the study the entries come from |
| `evidence_quote` | words of the study on the headline metric, where a short passage states it |
| `reports_specificity` | whether the study reports specificity or its complement, the false-positive rate, under any name |
| `specificity_reported_as` | the name or form the study uses for it |
| `reports_precision`, `any_prevalence_dependent`, `any_prevalence_independent` | derived from `metrics` |
