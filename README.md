# The Global Recall Gap

**Linking product recalls across borders to measure delays in consumer safety warnings**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1JZ8-2DHK-XNAq6j4tNKG4O6_A68cFEi0?usp=sharing)
[![Paper](https://img.shields.io/badge/paper-PDF-003d70)](paper/The_Global_Recall_Gap_Research_Paper.pdf)
[![Demo video](https://img.shields.io/badge/demo-YouTube-red)](https://www.youtube.com/watch?v=1NVnYA3uIIs)

CS5113 Essentials of Data Science · Final Project · Mahindra University, Hyderabad · November 2026

## Demo video

<p align="center">
<a href="https://www.youtube.com/watch?v=1NVnYA3uIIs"><img src="https://img.youtube.com/vi/1NVnYA3uIIs/hqdefault.jpg" width="70%" alt="Watch the demo video on YouTube"></a>
</p>

**[Watch the 11-minute demonstration on YouTube](https://www.youtube.com/watch?v=1NVnYA3uIIs).** All five of us walk through the problem, the dataset, the method, a live run of the notebook, the results and the key findings.

## Team

| Name | Roll number |
|---|---|
| Krishna Saathwik Adurthi | SE24UMCS005 |
| Manan Gupta | SE24UMCS007 |
| Taran Reddy Rondla | SE24UMCS024 |
| Ajeya Kumara Karthikeya Bandarupalli | SE24UMCS038 |
| Tanish Reddy Banswada | SE24UMCS055 |

## Contents

- [Problem statement](#problem-statement)
- [Dataset](#dataset)
- [Methodology](#methodology)
- [Results](#results)
- [Key findings](#key-findings)
- [Limitations](#limitations)
- [How to run the code](#how-to-run-the-code)
- [Repository structure](#repository-structure)
- [Libraries](#libraries)
- [References](#references)

## Problem statement

When a product turns out to be dangerous, every country's regulator announces its own recall on its own register. The US has the Consumer Product Safety Commission (CPSC), Canada has Health Canada and the European Union has Safety Gate. Nothing in the public record links these notices, so nobody can easily tell when the same product was recalled in two countries, or how far apart the warnings came.

A real case from our data shows why this matters. Health Canada recalled the Delta UV EA-4H-10 pool sanitiser, a fire hazard, in June 2019. The United States recalled the same model in December 2020, 541 days later. For a year and a half, American owners had no warning that already existed in Canada.

Linking the registers is hard because they share no identifiers. Only 6% of US recalls list a barcode, the US model-number field is empty in every record, and the same product often appears under the manufacturer's name in one country and the importer's or retailer's name in another.

We ask four research questions:

1. **Linking.** Can recalls of the same product be matched automatically across national registers, and which signals make this possible?
2. **The gap.** Once recalls are linked, how many days apart are consumers warned, and which country is usually first?
3. **Where it is largest.** Do delays differ between coordinated and uncoordinated recalls, and across categories, hazards, countries of manufacture and years?
4. **Europe.** How many North American recalls also appear on EU Safety Gate, and with what delays?

## Dataset

All data were collected on 28 November 2026 from public sources and cover 2015 to 2026. Everything is in [`data/`](data/), compressed with gzip so that each file stays under GitHub's size limit. [`DATA_CARD.md`](DATA_CARD.md) describes every field, the limitations and the licences.

| Register | Records | How we collected it |
|---|---|---|
| US CPSC | 3,761 recalls (10,098 since 1973) | official REST API ([saferproducts.gov](https://www.saferproducts.gov/RestWebServices/Recall)) |
| Health Canada | 2,947 consumer-product recalls | open-data index plus scraping every recall page ([recalls-rappels.canada.ca](https://recalls-rappels.canada.ca)) |
| EU Safety Gate | 31,975 alerts (27,026 without motor vehicles) | "Export to XML" on the public search page, one export per year ([ec.europa.eu/safety-gate-alerts](https://ec.europa.eu/safety-gate-alerts)) |

**Collection process.** The Canadian open-data file has no recall dates, brands or models, so we scraped all 2,947 recall pages, politely and with pauses between requests. The site uses two page designs. Our first parser only understood the newer one and silently lost the date for 55% of pages; we found this by checking how complete each field was, and the final parser reads both designs. The EU exports contain characters that make the XML invalid, so the parser repairs them before reading.

**Labels found in the data.** When the US and Canada announce a recall jointly, the US notice links to the Canadian one. Many of these links point to Health Canada's retired website, whose ID numbers look like the current ones but are not, so we followed every old link to the page it now redirects to. This gives **878 known matching pairs** without any manual labelling. We also hand-checked 100 predicted matches against the full record text.

<p align="center"><img src="results/figures/fig1_recalls_per_year.png" width="90%"></p>
<p align="center"><img src="results/figures/fig2_categories_origins.png" width="90%"></p>

## Methodology

```mermaid
flowchart LR
    A["US CPSC<br/>3,761 recalls"] --> D["Clean and normalise<br/>barcodes, model numbers, titles"]
    B["Health Canada<br/>2,947 scraped pages"] --> D
    C["EU Safety Gate<br/>27,026 alerts"] --> D
    D --> E["Blocking<br/>10 candidates per recall"]
    E --> F["12 similarity features"]
    F --> G["Random forest<br/>trained on 878 joint recalls"]
    G --> H["Matched recalls"]
    H --> I["Days between<br/>the two warnings"]
```

1. **Preprocessing.** All three registers are reduced to the same fields. Barcodes are normalised so that UPC and EAN forms compare as equal, model numbers are pulled out of free text (ignoring look-alikes such as "120V" or "CR2032"), and titles are split into a company and a product.
2. **Blocking.** For each US recall we keep the ten most similar Canadian recalls dated within two years, plus any recall sharing a barcode or a rare model number. This keeps 99.2% of the true pairs while cutting millions of comparisons down to 37,628.
3. **Features.** Each candidate pair is described by twelve features covering title, company, description, model number, barcode, hazard and country of origin. Two of them are ranks, saying whether a candidate is the best one available.
4. **Models.** We compare logistic regression, a random forest and gradient boosting against four baselines. Decision thresholds are chosen out-of-fold with cross-validation grouped by recall.
5. **Evaluation.** We train on 2015 to 2022 and test on 2023 to 2026. Because every labelled test recall has a partner, we add an **abstention test**: remove the true partner and check whether a method still claims a match. We leave the date gap out on purpose, because joint recalls share a date and the model would learn "same day means same product" (we show this leakage in an ablation).
6. **Lag analysis.** The best model is applied to the 2,884 US recalls that were never declared joint. For each match we measure the Canadian date minus the US date, with bootstrap confidence intervals, a Mann–Whitney test and a sign test.

## Results

### Matching against baselines (test set, 2023 to 2026)

"Abstain" is the share of recalls still matched after their true partner is removed, so lower is better.

| Method | Precision | Recall | F1 | PR-AUC | Abstain |
|---|---|---|---|---|---|
| Never match (baseline) | 0.000 | 0.000 | 0.000 | 0.100 | 0.000 |
| Exact barcode (baseline) | 1.000 | 0.041 | 0.079 | 0.137 | 0.000 |
| Title similarity (baseline) | 0.794 | 0.711 | 0.750 | 0.802 | 0.135 |
| Most similar candidate (baseline) | 0.966 | 0.966 | 0.966 | 0.959 | **1.000** |
| Logistic regression | 0.930 | 0.951 | 0.941 | 0.980 | 0.068 |
| **Random forest** | **0.977** | 0.951 | 0.964 | **0.989** | **0.023** |
| Gradient boosting | 0.952 | 0.970 | 0.961 | 0.975 | 0.049 |

The "most similar candidate" baseline looks as good as the models on F1, but only because every labelled test recall is guaranteed a partner. Once the partner is removed it is wrong every time, while the random forest wrongly claims a match for only 2.3% of recalls. We use the random forest for everything that follows.

<p align="center"><img src="results/figures/fig3_pr_curves.png" width="60%"></p>

### Ablations and feature importance

Most of the signal is in the product description. Without the description features F1 drops from 0.964 to 0.877, while the description features alone reach 0.961. Model numbers are precise but too rare (recall 0.489 on their own), and barcodes add nothing measurable. Adding the date gap raises F1 to 0.983, but only because test matches are same-day joint recalls, which is why it is left out. The full table is in [`results/ablation_results.csv`](results/ablation_results.csv).

<p align="center">
<img src="results/figures/fig4_ablation.png" width="48%">
<img src="results/figures/fig7_feature_importance.png" width="48%">
</p>

### Hand check of the matches

| Probability band | Correct | Precision (95% CI) | Predicted matches |
|---|---|---|---|
| 0.9 and above | 20 / 20 | 1.00 (0.83 to 1.00) | 462 |
| 0.7 to 0.9 | 8 / 20 | 0.40 (0.19 to 0.64) | 47 |
| below 0.7 | 1 / 20 | 0.05 (0.00 to 0.25) | 28 |

Precision falls quickly at lower probabilities, because true partners are much rarer among undeclared recalls than in training. We therefore report the lag results for matches with a probability of at least 0.9. Nearly every error pairs similar products from different brands, such as two different smoke alarms.

### How far apart are the warnings?

| Group | Pairs | Same day | Canada > 30 days later | Median lag (95% CI) |
|---|---|---|---|---|
| Declared joint recalls | 878 | 88.5% | 1.1% | 0 days (0 to 0) |
| Matches whose Canadian page says "joint" | 53 | 83.0% | 3.8% | 0 days (0 to 0) |
| **Undeclared matches, p ≥ 0.9** | **410** | **6.3%** | **42.4%** | **26 days (22 to 29)** |

Coordinated recalls go out on the same day. Uncoordinated recalls of the same product are a median of 26 days apart (Mann–Whitney p ≈ 2×10⁻¹⁷⁵), and Canada is the later country in 318 of the 384 cases with a gap (sign test p ≈ 10⁻⁴⁰). The result holds at every threshold from 0.55 to 0.99, with the median between 23 and 29 days.

<p align="center">
<img src="results/figures/fig5_lag_hist.png" width="48%">
<img src="results/figures/fig8_lag_by_year.png" width="48%">
</p>

Children's products are the exception, with a median gap of zero, and choking hazards move fastest (8 days). Outdoor, sports, clothing and appliance recalls lag by about a month, and fire hazards by 29 days. Yearly medians range from 13.5 to 33 days with no sign that the gap is closing.

### Europe

The model scored 37,620 US–EU and 29,494 Canada–EU candidate pairs and accepted 217 matches, so fewer than 1% of EU alerts correspond to a North American recall. Of 40 hand-checked EU matches, 33 were correct (82.5%).

| Pair | Matches | Same day | Median distance | Median, using the first EU national measure |
|---|---|---|---|---|
| US vs EU | 126 | 0.8% | 42 days | EU 35 days earlier |
| Canada vs EU | 83 | 0.0% | 57 days | EU 31 days earlier |

A national European authority often acts before North America, but the EU-wide public alert usually appears weeks later.

<p align="center"><img src="results/figures/fig6_eu_lag_hist.png" width="60%"></p>

## Key findings

- Recalls can be linked across countries with a small, explainable model. Its real advantage over simple rules is knowing when to say "no match".
- Coordination decides timing. Joint US–Canada recalls are announced on the same day; uncoordinated ones are a median of 26 days apart, usually with Canada later.
- The gap has not narrowed between 2015 and 2026. Children's products are the clear exception.
- Overlap with the EU is small, and there the national measure tends to come early while the EU-wide alert comes late.
- Requiring a barcode in every recall notice would turn cross-border monitoring into a simple lookup; today only 6% of US recalls carry one.

## Limitations

Dates mean slightly different things in each register, and a recall missing in one country may simply mean the product was never sold there, so we only measure gaps where both recalls exist. Precision rests on 100 hand-checked pairs, and errors concentrate among the most extreme lags, so medians are more reliable than individual extreme cases. The EU matches come from a model trained on US–Canada data. The results describe when warnings appeared, not why one was later.

## How to run the code

**In Colab (easiest).** Click the *Open in Colab* badge at the top, then choose **Runtime → Run all**. The notebook downloads the data from this repository by itself and reproduces every table and figure in the paper in about ten minutes.

**On your own computer.**

```bash
git clone https://github.com/AKSAATHWIK/EDS-Project.git
cd EDS-Project
pip install -r requirements.txt
jupyter lab notebook/recall_gap.ipynb
```

Then run all cells. The notebook downloads and unpacks the data into a `dataset/` folder next to it.

**Collecting the data again.** Set `COLLECT_FRESH = True` in the notebook's configuration cell to download the US data and scrape the Canadian pages again from the original websites (about forty minutes). The EU part always uses the saved Safety Gate exports, because that website only allows exports by hand. Those exports are downloaded only by a run with the default setting, so run the notebook once as it is first.

**The scripts in `src/`.** These are the same pipeline as standalone command-line tools; the notebook is built from them with `src/build_notebook.py`. Each script explains its usage at the top. They expect the uncompressed raw files, which the notebook unpacks into `dataset/raw/`.

| Script | What it does |
|---|---|
| `scrape_canada.py` | scrapes and parses every Health Canada recall page (both page designs) |
| `resolve_old_links.py` | follows old healthycanadians.gc.ca links to the current recall pages |
| `parse_eu.py` | parses the EU Safety Gate XML exports into one clean table |
| `match_us_ca.py` | cleans the US and Canadian records and builds the labelled joint-recall pairs |
| `experiment_matching.py` | blocking, features, models, baselines, ablations and evaluation |
| `annotation_details.py`, `apply_verified_labels.py` | support the hand check of predicted matches |
| `profile_us.py`, `profile_canada.py`, `inspect_json.py`, `inspect_eu_xml.py` | first looks at the raw files |
| `build_notebook.py`, `run_notebook.py`, `show_outputs.py` | build, execute and inspect the notebook |
| `build_github_folder.py` | packages the data and notebook for this repository |

## Repository structure

```
README.md                    this page
DATA_CARD.md                 how the data were collected, field meanings, limitations, licences
requirements.txt             Python libraries
notebook/recall_gap.ipynb    the full pipeline with outputs: preprocessing, exploration, models, evaluation, lag analysis
src/                         the pipeline as Python scripts
data/raw/                    raw files from the three registers (gzip)
data/processed/              cleaned tables, candidate pairs and predicted matches (gzip CSV)
data/annotations/            the 100 hand-checked matches
results/                     model and ablation results (CSV) and all figures
paper/                       the final research paper (PDF) and its LaTeX source
```

To read a table directly in Python:

```python
import pandas as pd
base = "https://raw.githubusercontent.com/AKSAATHWIK/EDS-Project/main"
matches = pd.read_csv(f"{base}/data/processed/predicted_matches.csv.gz")
```

## Libraries

Python 3.10 or newer, with pandas, NumPy, SciPy, scikit-learn, RapidFuzz, matplotlib, requests, BeautifulSoup, defusedxml and openpyxl. Exact versions are in [`requirements.txt`](requirements.txt). Colab already has most of them; the notebook installs the rest in its setup section.

## References

- Majid, K. A. and Bapuji, H. (2024). Consumer liability and firm responsiveness: Evidence from automobile recalls. *Journal of International Business Policy*, 7(3), 337–355.
- Freedman, S., Kearney, M. and Lederman, M. (2012). Product recalls, imperfect information, and spillover effects: Lessons from the consumer response to the 2007 toy recalls. *Review of Economics and Statistics*, 94(2), 499–516.
- Beamish, P. W. and Bapuji, H. (2008). Toy recalls and China: Emotion vs. evidence. *Management and Organization Review*, 4(2), 197–209.
- OECD (2020). *OECD GlobalRecalls Portal: 2015–2019 Enhancements*. OECD Digital Economy Papers No. 294.
- Konda, P. et al. (2016). Magellan: Toward building entity matching management systems. *PVLDB*, 9(12), 1197–1208.
- Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5–32.
- Kaufman, S. et al. (2012). Leakage in data mining: Formulation, detection, and avoidance. *ACM TKDD*, 6(4).
- Saerens, M., Latinne, P. and Decaestecker, C. (2002). Adjusting the outputs of a classifier to new a priori probabilities. *Neural Computation*, 14(1), 21–41.

The full list of 16 references is in the paper.

## Licences

- **US CPSC data:** public domain.
- **Health Canada data:** contains information licensed under the Open Government Licence – Canada.
- **EU Safety Gate data:** © European Union; reuse authorised with acknowledgement of the source.
- **Derived tables:** released under the same terms, with attribution to these sources.
