# The Global Recall Gap: dataset and notebook

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1JZ8-2DHK-XNAq6j4tNKG4O6_A68cFEi0?usp=sharing)

Do consumers in different countries get warned about the same dangerous product at the same time? This repository holds the dataset and the Colab notebook for our CS5113 *Essentials of Data Science* project. The project links consumer-product recalls across the **United States** (CPSC), **Canada** (Health Canada) and the **European Union** (Safety Gate), then measures how many days apart each country warned consumers.

**Team (Mahindra University, Hyderabad, India)**

| Name | Roll number |
|---|---|
| Krishna Saathwik Adurthi | SE24UMCS005 |
| Manan Gupta | SE24UMCS007 |
| Taran Reddy Rondla | SE24UMCS024 |
| Ajeya Kumara Karthikeya Bandarupalli | SE24UMCS038 |
| Tanish Reddy Banswada | SE24UMCS055 |

## Research paper

The final paper is [`paper/The_Global_Recall_Gap_Research_Paper.pdf`](paper/The_Global_Recall_Gap_Research_Paper.pdf).

## Run the notebook in Colab

Click the **Open In Colab** badge above, then choose **Runtime → Run all**. The notebook downloads the data from this repository by itself and reproduces every table and figure in the paper in about ten minutes. The same notebook is also kept in this repository at `notebook/recall_gap.ipynb`.

## Contents

```
data/raw/cpsc/recalls_all.json.gz        every US CPSC recall (official API), gzip
data/raw/canada/HCRSAMOpenData.json.gz   Health Canada open-data index of all notices, gzip
data/raw/canada/pages_v2.jsonl.gz        2,947 scraped and parsed Canadian consumer-recall pages, gzip
data/raw/canada/old_link_map.json.gz     old healthycanadians.gc.ca links -> current pages, gzip
data/raw/eu/eu_YYYY_search.xml.gz        EU Safety Gate XML exports, one per year 2015-2026, gzip
data/processed/*.csv.gz                  processed tables written by the notebook (see DATA_CARD.md)
data/annotations/*.csv                   hand-annotated samples of predicted matches
notebook/recall_gap.ipynb                the full pipeline, with outputs
paper/The_Global_Recall_Gap_Research_Paper.pdf   the final research paper
DATA_CARD.md                             collection method, fields, limitations, licences
```

To read a table directly in Python:

```python
import pandas as pd
base = "https://raw.githubusercontent.com/AKSAATHWIK/EDS-Project/main"
us = pd.read_csv(f"{base}/data/processed/us_recalls.csv.gz")
matches = pd.read_csv(f"{base}/data/processed/predicted_matches.csv.gz")
```

## Licences

- **US CPSC data:** public domain.
- **Health Canada data:** contains information licensed under the Open Government Licence – Canada.
- **EU Safety Gate data:** © European Union; reuse authorised with acknowledgement of the source.
- **Derived tables:** released under the same terms, with attribution to these sources.
