# Global Recall Gap dataset: data card

A linked dataset of consumer-product recalls and alerts from the **United States** (CPSC), **Canada** (Health Canada) and the **European Union** (Safety Gate), 2015 to November 2026. It was collected for the CS5113 *Essentials of Data Science* project "The Global Recall Gap".

## Why it exists

National regulators publish recalls one country at a time. Nothing in the public record says, in a structured way, when the *same* dangerous product was recalled in another country. This dataset:
- turns the Canadian recall pages into structured records
- extracts barcodes and model numbers from both registers
- links recalls across the two countries, using the agencies' own joint-recall declarations as labels
- adds a learned matcher's predictions for recalls that were never declared joint

**Team:** Krishna Saathwik Adurthi (SE24UMCS005), Manan Gupta (SE24UMCS007), Taran Reddy Rondla (SE24UMCS024), Ajeya Kumara Karthikeya Bandarupalli (SE24UMCS038) and Tanish Reddy Banswada (SE24UMCS055), all of Mahindra University, Hyderabad, India.

**On GitHub,** the same files sit under `data/` instead of `dataset/`. Every raw and processed file is gzip-compressed (`.gz`), and the Colab notebook downloads and decompresses them automatically.

## Contents

```
dataset/
  raw/
    cpsc/recalls_all.json          every US CPSC recall (official API download, all years)
    canada/HCRSAMOpenData.json     Health Canada open-data index of all recalls and alerts
    canada/pages_v2.jsonl          scraped and parsed pages of every Canadian consumer-product recall since 2015
    canada/old_link_map.json       old healthycanadians.gc.ca links -> current recall pages (followed redirects)
    eu/eu_YYYY_search.xml          EU Safety Gate XML exports, one per publication year 2015-2026 (2021-2022 combined)
  processed/                       written by the notebook (section 8)
    us_recalls.csv                 one row per US recall since 2015
    canada_recalls.csv             one row per Canadian consumer-product recall since 2015
    joint_recall_links.csv         declared joint recalls (US recall number <-> Canadian notice ID)
    candidate_pairs.csv            blocked US x Canada candidate pairs, 12 matching features, label where known
    predicted_matches.csv          model-predicted matches among undeclared recalls, with match probability and recall lag
    eu_alerts.csv                  31,975 EU Safety Gate alerts, one row per case number
    eu_predicted_matches.csv       predicted US-EU and Canada-EU matches (p >= 0.9), with lag
  annotations/
    annotation_labelled.csv        60 US-Canada predicted matches (20 per probability band), labelled same product yes/no
    annotation_labelled_eu.csv     40 North America-EU predicted matches, labelled same product yes/no
```

**How the annotations were made.** They were made with AI assistance (Claude), in two passes:
1. a first pass from the two titles
2. a second pass checking each pair against the full record text: descriptions, model, serial and article numbers, barcodes and companies

The second pass changed 5 labels. Labels mean 1 = same product recall, 0 = different product. The `note` column records the evidence for non-obvious pairs.

## How it was collected

| Step | Detail |
|---|---|
| US recalls | `https://www.saferproducts.gov/RestWebServices/Recall?format=json`, all records, downloaded 2026-11-28 |
| Canadian index | `https://recalls-rappels.canada.ca/sites/default/files/opendata-donneesouvertes/HCRSAMOpenData.json`, downloaded 2026-11-28 |
| Canadian pages | 2,947 pages (organisation "Consumer product safety", last updated 2015 or later), scraped 2026-11-28 with 3 workers and a 0.6 s delay per worker, generic research user agent |
| Page parsing | two layouts handled: modern (collapsible "Details/Background" boxes) and legacy (header list plus "Product description / Hazard identified / ..." sections) |
| Link resolution | 540 old Canadian links cited by US recalls, resolved by following HTTP redirects. The old numeric IDs are **not** the current IDs |
| EU alerts | `https://ec.europa.eu/safety-gate-alerts/screen/search`: Advanced search → Year → Search → download icon → "Export to XML", one export per year (the limit is 5,000 alerts per export), exported 2026-11-28. The XML has unescaped `&` characters, which the parser escapes |

## Key fields

- **Dates:**
  - US `recall_date` is the CPSC recall date.
  - Canadian `recall_date` is the "Recall date" (modern pages) or "Starting date" (legacy pages). `original_published_date` is the posting date.
- **Identifiers:**
  - `upcs` holds normalised barcodes with leading zeros stripped.
  - `model_tokens` holds alphanumeric tokens with both letters and digits, after removing units, battery codes and years.
- **Labels:**
  - `joint_recall_links.csv` holds pairs where the US record links to the Canadian notice.
  - On the Canadian side, `ca_joint_us` is true when the page says "joint recall with … US CPSC".
- **Recall lag:** `lag_days = Canadian recall date − US recall date`. Positive means Canada warned later.

## Known limitations

- **Missing joint flag doesn't mean not joint.** Some joint recalls are declared on only one side, so `ca_joint_us` is used as an extra check.
- **Date meanings differ.** "Recall date" in one country and "starting date" in another may differ from when the company actually started the recall.
- **Predicted matches are model output, not ground truth.** Precision is estimated from a hand-annotated sample (see the notebook, section 6).
- **Barcode coverage is low** (about 6% of US recalls), so most links depend on text.
- **Scope is consumer products only.** Vehicles (Transport Canada, NHTSA), food and drugs are excluded.
- **EU alerts are a different kind of record.** Most come from market surveillance (non-compliant products found by inspectors), so few overlap with North American company recalls.
- **EU dates can be later than the original alert.** The Safety Gate *publication date* changes when an alert is republished after a correction. These alerts are flagged (`republished`) and excluded from lag statistics.
- **EU matches use a transferred model.** The matcher was trained on US–Canada pairs; EU precision comes only from a hand-annotated sample.

## Licences

- **US CPSC data:** a US federal government work, public domain.
- **Health Canada data:** Open Government Licence – Canada, which requires the attribution "Contains information licensed under the Open Government Licence – Canada".
- **EU Safety Gate data:** © European Union. Reuse is generally authorised under the Commission's reuse policy (Decision 2011/833/EU), provided the source is acknowledged. Check the Safety Gate legal notice before redistributing.
- **Derived tables (processed/):** released under the same terms, with attribution to the sources above.
