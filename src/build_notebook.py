"""Build the Colab notebook (notebooks/recall_gap.ipynb) from the project scripts.

Library code is copied from src/*.py in named parts (lines starting with "# %% <part>"), so the notebook and
the command-line pipeline run exactly the same functions. The analysis cells and all explanations are written here.

Usage: python -I src/build_notebook.py <out_ipynb>
"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def module_parts(filename):
    with open(os.path.join(HERE, filename), encoding="utf-8") as f:
        src = f.read()
    src = src.split("# ---- CLI ----")[0]
    src = re.sub(r'^""".*?"""\s*', "", src, count=1, flags=re.S)
    parts = {}
    for chunk in re.split(r"(?m)^# %% ", src)[1:]:
        title, _, body = chunk.partition("\n")
        lines = []
        for line in body.splitlines():
            if "sys.path.insert" in line or re.match(r"from (match_us_ca|scrape_canada) import", line):
                continue
            lines.append(line.replace("  # noqa: E402", ""))
        parts[title.strip()] = "\n".join(lines).strip() + "\n"
    return parts


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.strip("\n")}


CELLS = [
    # ------------------------------------------------------------------ title
    md(r"""
# The Global Recall Gap

Linking product recalls across the United States, Canada and the European Union to measure how far apart consumers are warned about the same dangerous product.

CS5113 Essentials of Data Science, Mahindra University, Hyderabad, India

Krishna Saathwik Adurthi (SE24UMCS005), Manan Gupta (SE24UMCS007), Taran Reddy Rondla (SE24UMCS024), Ajeya Kumara Karthikeya Bandarupalli (SE24UMCS038) and Tanish Reddy Banswada (SE24UMCS055)
"""),
    md(r"""
When a product turns out to be dangerous, each country publishes its own recall notice on its own website, and nothing links the notices together. So if a charger is recalled in the United States in January, there is no easy way to check whether Canadian or European buyers of the same charger were warned in January too, or months later.

This notebook contains the full pipeline behind our report. It collects recall data from the three regulators, cleans it, and trains a model that recognises when two notices describe the same product. It then measures the gap between the two warnings, extends the analysis to Europe, and checks a sample of the matches by hand. It finishes by saving the dataset.

To run it, choose Runtime and then Run all. The notebook downloads our prepared dataset from the project's GitHub repository (AKSAATHWIK/EDS-Project) and takes about ten minutes on a free Colab machine. If you would rather collect the US and Canadian data again from the original websites, set `COLLECT_FRESH = True` in the configuration cell; that takes about forty minutes.
"""),
    # ------------------------------------------------------------------ 1. setup
    md(r"""
## 1. Setup

Colab already has most of what we need. This cell installs the three missing libraries: RapidFuzz for fuzzy text matching, BeautifulSoup for reading web pages, and defusedxml for parsing XML files safely.
"""),
    code(r"""
import importlib.util, subprocess, sys
for module, package in (("rapidfuzz", "rapidfuzz"), ("bs4", "beautifulsoup4"), ("defusedxml", "defusedxml")):
    if importlib.util.find_spec(module) is None:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", package], check=True)
"""),
    md(r"""
The configuration below says where the data comes from and where results are written. Everything later in the notebook reads these settings, so this is the only cell you should need to change.
"""),
    code(r"""
import os, json, re, time, zipfile, argparse, threading
import urllib.request
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

DATA_BASE_URL = "https://raw.githubusercontent.com/AKSAATHWIK/EDS-Project/main"
COLLECT_FRESH = False
RAW_DIR = "dataset/raw"
OUT_DIR = "outputs"
DATASET_ZIP_URL = ""
SINCE_YEAR = "2015"

US_JSON = f"{RAW_DIR}/cpsc/recalls_all.json"
CA_BULK = f"{RAW_DIR}/canada/HCRSAMOpenData.json"
CA_PAGES = f"{RAW_DIR}/canada/pages_v2.jsonl"
OLD_MAP = f"{RAW_DIR}/canada/old_link_map.json"
EU_DIR = f"{RAW_DIR}/eu"
FIG_DIR = f"{OUT_DIR}/figures"
os.makedirs(FIG_DIR, exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})
pd.set_option("display.max_colwidth", 80)
"""),
    # ------------------------------------------------------------------ 2. data
    md(r"""
## 2. Getting the data

We use three public sources.

The US Consumer Product Safety Commission publishes every recall since 1973 through an official API, which returns a single JSON file.

Health Canada publishes an index of all its recall notices. The index lacks the things we need most (the recall date, the brand and the model numbers), so we visit each consumer-product recall page and read those details from the page itself.

The EU's Safety Gate lets visitors export alerts to XML from its search page, so we downloaded one export per year from 2015 to 2026.

The code in this section is what we used to collect the data. When the notebook uses the prepared dataset, these functions are only defined and the last cell of the section simply downloads the files.
"""),
    md(r"""
### 2.1 Reading Health Canada recall pages

These first helpers clean up page text and pull out the labelled fields, such as the recall date, the companies involved and the place of origin, from the boxes that appear on each page.
"""),
    code("@@scrape_canada.py:scraper-setup@@"),
    md(r"""
Health Canada's site uses two page designs. Newer pages keep their details in collapsible boxes, while older pages put a list at the top and the details in separate sections further down. The parser below understands both and returns the same fields either way.

Our first version only knew the newer design and silently lost the recall dates of more than half the pages, which we only noticed when we checked how many pages actually had a date.
"""),
    code("@@scrape_canada.py:scraper-parse@@"),
    md(r"""
The scraper visits pages politely: three at a time, with a short pause between requests, and it retries when the server is busy. It writes one line per page, so an interrupted run can carry on where it stopped.
"""),
    code("@@scrape_canada.py:scraper-fetch@@"),
    md(r"""
### 2.2 Following old links between the two agencies

Many US recalls link to the matching Canadian notice, which gives us examples of pairs we know are the same product. About half of those links point to Health Canada's old website, and the numbers in the old addresses are not the same as today's notice numbers. Matching them by number would pair, for instance, a furniture recall with a Volkswagen recall. So instead of guessing, we follow each old link and record the page it ends up on.
"""),
    code("@@resolve_old_links.py:resolver@@"),
    md(r"""
### 2.3 Reading the EU exports

A few of the Safety Gate exports contain unescaped ampersands, which makes them invalid XML, so the parser repairs those before reading the file. An alert can appear in more than one export if it was corrected and published again, so we keep one row per case with its earliest publication date.
"""),
    code("@@parse_eu.py:eu-parser@@"),
    md(r"""
### 2.4 Downloading the dataset

This cell downloads the prepared files from GitHub. The files are stored compressed and are unpacked as they arrive. With `COLLECT_FRESH = True` it instead collects the US and Canadian data again from the original sources.
"""),
    code(r"""
CPSC_URL = "https://www.saferproducts.gov/RestWebServices/Recall?format=json"
CA_BULK_URL = "https://recalls-rappels.canada.ca/sites/default/files/opendata-donneesouvertes/HCRSAMOpenData.json"
RAW_FILES = (["cpsc/recalls_all.json", "canada/HCRSAMOpenData.json", "canada/pages_v2.jsonl", "canada/old_link_map.json"]
             + [f"eu/eu_{y}_search.xml" for y in ("2015", "2016", "2017", "2018", "2019", "2020", "2021-2022",
                                                   "2023", "2024", "2025", "2026")])
ANNOTATION_FILES = ["annotation_labelled.csv", "annotation_labelled_eu.csv"]


def download(url, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    r = requests.get(url, headers={"User-Agent": UA}, timeout=600)
    r.raise_for_status()
    with open(path, "wb") as f:
        f.write(r.content)
    print(f"downloaded {path} ({len(r.content) / 1e6:.1f} MB)")


def fetch_from_github(base):
    import gzip
    base = base.rstrip("/")
    for rel in RAW_FILES:
        dest = f"{RAW_DIR}/{rel}"
        if os.path.exists(dest):
            continue
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        r = requests.get(f"{base}/data/raw/{rel}.gz", timeout=300)
        r.raise_for_status()
        with open(dest, "wb") as f:
            f.write(gzip.decompress(r.content))
        print(f"downloaded {rel} ({os.path.getsize(dest) / 1e6:.1f} MB)")
    os.makedirs(OUT_DIR, exist_ok=True)
    for name in ANNOTATION_FILES:
        dest = f"{OUT_DIR}/{name}"
        if not os.path.exists(dest):
            r = requests.get(f"{base}/data/annotations/{name}", timeout=60)
            if r.ok:
                with open(dest, "wb") as f:
                    f.write(r.content)
                print(f"downloaded annotations/{name}")


def ensure_dataset():
    needed = (US_JSON, CA_BULK, CA_PAGES, OLD_MAP)
    if all(os.path.exists(p) for p in needed):
        print("Raw data already present in", RAW_DIR)
        return
    if DATA_BASE_URL:
        fetch_from_github(DATA_BASE_URL)
    elif DATASET_ZIP_URL:
        urllib.request.urlretrieve(DATASET_ZIP_URL, "dataset.zip")
        zipfile.ZipFile("dataset.zip").extractall(".")
    missing = [p for p in needed if not os.path.exists(p)]
    assert not missing, f"still missing: {missing}"


if COLLECT_FRESH:
    download(CPSC_URL, US_JSON)
    download(CA_BULK_URL, CA_BULK)
    scrape_pages(CA_BULK, CA_PAGES, since=SINCE_YEAR, workers=3)
    resolve_links(US_JSON, OLD_MAP, since=SINCE_YEAR)
else:
    ensure_dataset()
"""),
    # ------------------------------------------------------------------ 3. cleaning
    md(r"""
## 3. Cleaning and structuring the records

Before we can compare recalls, every record needs the same set of fields. The functions below do four things:

1. pull barcodes and model numbers out of free text;
2. split recall titles into a company name and a product description;
3. parse dates;
4. turn the joint-recall links into labelled examples.

Model numbers need some care. Strings like 120V, CR2032 (a coin battery) or a year look like model numbers but say nothing about which product it is, so we drop them, along with anything that is just the company's own name.
"""),
    code("@@match_us_ca.py:tokens@@"),
    md(r"""
The two loaders turn the raw US and Canadian files into one row per recall with the fields above.
"""),
    code("@@match_us_ca.py:loaders@@"),
    md(r"""
A pair counts as a known match when the US recall links to the Canadian notice, either directly or through one of the old links we resolved earlier.
"""),
    code("@@match_us_ca.py:answer-key@@"),
    code(r"""
SINCE = f"{SINCE_YEAR}-01-01"
us = load_us(US_JSON)
ca = load_ca(CA_BULK, CA_PAGES)
ca = ca[ca.ca_date >= SINCE].reset_index(drop=True)
key = answer_key_pairs(us, ca, OLD_MAP)
key_us = {i for i, _ in key}
key_ca = {j for _, j in key}
print(f"{len(us):,} US recalls, {len(ca):,} Canadian consumer recalls, {len(key):,} declared joint pairs")
"""),
    md(r"""
That leaves 3,761 US recalls and 2,947 Canadian consumer recalls from 2015 onwards. 878 pairs among them were declared by the agencies themselves to be the same recall, and these are the examples our model learns from.

Before moving on, it is worth checking how complete the Canadian fields are on each page design. Every page now has a date. Brands only appear as a separate field on the newer pages; for older pages the brand comes from the title.
"""),
    code(r"""
flags = pd.DataFrame({
    "recall or starting date": ca.ca_date != "", "brand": ca.ca_brands != "", "companies": ca.ca_companies != "",
    "place of origin": ca.ca_origin != "", "barcode": ca.ca_upcs.str.len() > 0, "model number": ca.ca_models.str.len() > 0,
    "says joint recall with US CPSC": ca.ca_joint_us})
coverage = flags.groupby(ca.ca_layout).mean().T
coverage["all pages"] = flags.mean()
coverage.round(3)
"""),
    # ------------------------------------------------------------------ 4. EDA
    md(r"""
## 4. A first look at the data
"""),
    code(r"""
summary = pd.DataFrame({
    "records": [len(us), len(ca)],
    "date range": [f"{us.us_date.min()} to {us.us_date.max()}", f"{ca.ca_date.min()} to {ca.ca_date.max()}"],
    "has barcode": [f"{(us.us_upcs.str.len() > 0).mean():.1%}", f"{(ca.ca_upcs.str.len() > 0).mean():.1%}"],
    "has model number": [f"{(us.us_models.str.len() > 0).mean():.1%}", f"{(ca.ca_models.str.len() > 0).mean():.1%}"],
    "names a partner agency": [f"{us.us_any_joint.mean():.1%}", f"{ca.ca_joint_us.mean():.1%}"],
}, index=["United States", "Canada"])
summary
"""),
    md(r"""
This already shows why matching is not trivial. Only 6% of US recalls include a barcode, and the US data has no separate model-number field, so most of the signal has to come from the text.
"""),
    code(r"""
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
yr = pd.DataFrame({"US": us.us_date.str[:4].value_counts(), "Canada": ca.ca_date.str[:4].value_counts()}).sort_index()
yr.plot(kind="bar", ax=axes[0], color=["#3b6fb6", "#d1495b"], width=0.8)
axes[0].set(title="Consumer product recalls per year", xlabel="", ylabel="recalls")
share = us.assign(y=us.us_date.str[:4], linked=[i in key_us for i in range(len(us))]).groupby("y").linked.mean()
axes[1].plot(share.index, share.values * 100, marker="o", color="#3b6fb6")
axes[1].set(title="US recalls with a declared Canadian twin", ylabel="% of US recalls", ylim=(0, None))
axes[1].tick_params(axis="x", rotation=90)
plt.tight_layout(); plt.savefig(f"{FIG_DIR}/fig1_recalls_per_year.png", bbox_inches="tight"); plt.show()
"""),
    md(r"""
US recalls jumped in 2025 and 2026 while the Canadian numbers stayed flat. Over the same period, the share of US recalls with a declared Canadian twin fell from around 30% to about 10%.
"""),
    code(r"""
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
cat = ca.ca_category.str.replace(r"^Consumer products\s*-\s*", "", regex=True).str.strip().replace("", "unknown")
cat.value_counts().head(12).sort_values().plot(kind="barh", ax=axes[0], color="#d1495b")
axes[0].set(title="Canadian recalls by category (top 12)", xlabel="recalls")
origin = us.us_origin.str.split(";").explode().str.strip().replace("", np.nan).dropna()
origin.value_counts().head(10).sort_values().plot(kind="barh", ax=axes[1], color="#3b6fb6")
axes[1].set(title="US recalls by country of manufacture (top 10)", xlabel="recalls")
plt.tight_layout(); plt.savefig(f"{FIG_DIR}/fig2_categories_origins.png", bbox_inches="tight"); plt.show()
"""),
    md(r"""
Household items are the largest Canadian category by a wide margin, and most of the products recalled in the US were made in China.
"""),
    # ------------------------------------------------------------------ 5. matching
    md(r"""
## 5. Matching recalls across the two countries

Comparing every US recall with every Canadian recall would mean around eleven million pairs, almost all of them obviously unrelated. So we work in two steps: first we pick a short list of likely candidates for each US recall, and then we decide which candidate, if any, is the same product.

For the short list, each pair gets a score from how similar the titles and the product descriptions are. We keep the ten best Canadian recalls within two years of the US recall, and add any recall that shares a barcode or an unusual model number.

Each candidate pair is then described by twelve numbers:

- three kinds of title similarity;
- description similarity;
- company similarity;
- shared model numbers (a count and an overlap score);
- a shared barcode;
- shared hazard words;
- whether the countries of manufacture agree;
- two ranks saying how the candidate compares with the other candidates for the same US recall.

We deliberately leave the gap between the two dates out of the model. Declared joint recalls are almost always announced on the same day, so a model that could see the dates would learn that "same day" means "same product". It would then miss exactly the delayed recalls we are looking for.

The settings and two small helpers come first.
"""),
    code("@@experiment_matching.py:exp-setup@@"),
    md(r"""
Next, the short-listing step and the twelve features. To keep memory use low, it works through the US recalls in batches.
"""),
    code("@@experiment_matching.py:candidates@@"),
    md(r"""
Finally, the evaluation helpers and the three models we compare.

Each model's decision threshold is chosen on cross-validated predictions from the training years only, never on the test set.

The abstention check deserves a word. In the labelled data every US recall has a partner, which flatters any method that always picks someone. So we remove the true partner and count how often a method still claims a match. That is the situation for most real recalls.
"""),
    code("@@experiment_matching.py:evaluation@@"),
    md(r"""
### 5.1 Candidate pairs and the train/test split

We train on US recalls from 2015 to 2022 and test on 2023 to 2026. The model is therefore always judged on recalls it has never seen, from a later period, just as it would be used in practice.
"""),
    code(r"""
cand = build_candidates(us, ca)
cand["y"] = [int((i, j) in key) for i, j in zip(cand.i, cand.j)]
found = int(cand.y.sum())
print(f"{len(cand):,} candidate pairs for {cand.i.nunique():,} US recalls ({len(cand) / cand.i.nunique():.1f} each)")
print(f"known matches kept by the short list: {found}/{len(key)} ({found / len(key):.1%})")

lab = cand[cand.i.isin(key_us)].copy()
lab["us_date"] = us.us_date.values[lab.i]
train, test = lab[lab.us_date < SPLIT_DATE], lab[lab.us_date >= SPLIT_DATE]
feats = [f for g in FEATURE_GROUPS.values() for f in g]
print(f"training: {len(train):,} pairs ({train.y.sum()} matches) from {train.i.nunique()} US recalls")
print(f"test:     {len(test):,} pairs ({test.y.sum()} matches) from {test.i.nunique()} US recalls")
"""),
    md(r"""
The short list keeps 99.2% of the known matches, so very little is lost before the model even starts. The cell below shows where the true partner usually ranks. For 94% of recalls it is already the single most similar candidate, which is a useful hint for later.
"""),
    code(r"""
kp = cand[cand.i.isin(key_us)].copy()
kp["rank"] = kp.groupby("i").block_score.rank(ascending=False, method="first")
pos_rank = kp[kp.y == 1].groupby("i")["rank"].min()
blocking = pd.DataFrame([{"candidates kept": f"top {k}", "partner kept": f"{int((pos_rank <= k).sum())}/{len(key_us)}",
                          "share": (pos_rank <= k).sum() / len(key_us)} for k in (1, 2, 3, 5, 10)])
blocking.round(3)
"""),
    md(r"""
### 5.2 Baselines against the models
"""),
    code(r"""
results, test_scores = [], {}
yt = test.y.values


def record(name, kind, scores, pred, pred_no_partner=None):
    p, r, f = prf(yt, pred)
    results.append({"method": name, "kind": kind, "precision": p, "recall": r, "f1": f,
                    "pr_auc": average_precision_score(yt, scores), "top1_acc": top1_accuracy(test, scores),
                    "abstain_fpr": abstention_fpr(test, pred if pred_no_partner is None else pred_no_partner)})
    test_scores[name] = scores


record("never match", "baseline", np.zeros(len(test)), np.zeros(len(test), bool))
record("exact barcode", "baseline", test.barcode.values, test.barcode.values >= 1)
t = best_threshold(train.y.values, train.title_set.values)
record("title similarity", "baseline", test.title_set.values, test.title_set.values >= t)
top1 = (test.groupby("i").block_score.transform("max") == test.block_score).values
neg = test[test.y == 0]
top1_np = (neg.groupby("i").block_score.transform("max") == neg.block_score).reindex(test.index, fill_value=False).values
record("most similar candidate", "baseline", test.block_score.values, top1, top1_np)

fitted = {}
for name, factory in MODEL_FACTORIES.items():
    thr = best_threshold(train.y.values, oof_scores(factory, train[feats], train.y, train.i))
    mdl = factory().fit(train[feats], train.y)
    s = mdl.predict_proba(test[feats])[:, 1]
    record(name.replace("_", " "), "model", s, s >= thr)
    fitted[name] = (mdl, thr)

res = pd.DataFrame(results)
res.to_csv(f"{OUT_DIR}/experiment_results.csv", index=False)
res.round(3)
"""),
    md(r"""
Barcodes on their own are perfectly precise but find only 4% of the matches.

Simply picking the most similar candidate looks excellent on F1, but it never says "no match". Once the real partner is missing, it is wrong every single time.

The random forest is the best overall. Its precision is 0.977 and its area under the precision-recall curve is 0.989. When the true partner is removed, it still claims a match for only 2.3% of recalls. We use it for the rest of the notebook.
"""),
    code(r"""
from sklearn.metrics import precision_recall_curve
fig, ax = plt.subplots(figsize=(6, 4.5))
for name in ["title similarity", "logistic regression", "random forest", "gradient boosting"]:
    p, r, _ = precision_recall_curve(yt, test_scores[name])
    ax.plot(r, p, label=f"{name} (AP {average_precision_score(yt, test_scores[name]):.3f})")
ax.set(xlabel="recall", ylabel="precision", title="Precision-recall on the 2023-2026 test set", ylim=(0, 1.02))
ax.legend(loc="lower left"); plt.savefig(f"{FIG_DIR}/fig3_pr_curves.png", bbox_inches="tight"); plt.show()
"""),
    code(r"""
from sklearn.metrics import confusion_matrix
rf, rf_thr = fitted["random_forest"]
s_rf = rf.predict_proba(test[feats])[:, 1]
tn, fp, fn, tp = confusion_matrix(yt, s_rf >= rf_thr).ravel()
print(f"random forest at threshold {rf_thr:.2f}: {tp} true matches found, {fp} false matches, "
      f"{fn} matches missed, {tn} correct rejections")
"""),
    md(r"""
### 5.3 What the model relies on

To see which features matter, we retrain the random forest without each group of features in turn, and then with each group on its own. The last row adds the date gap back in, to check our worry about it.
"""),
    code(r"""
abl_factory = MODEL_FACTORIES[ABLATION_MODEL]
abl = []


def run(feature_list, label):
    thr = best_threshold(train.y.values, oof_scores(abl_factory, train[feature_list], train.y, train.i))
    s = abl_factory().fit(train[feature_list], train.y).predict_proba(test[feature_list])[:, 1]
    p, r, f = prf(yt, s >= thr)
    abl.append({"setting": label, "n_features": len(feature_list), "precision": p, "recall": r, "f1": f,
                "pr_auc": average_precision_score(yt, s), "abstain_fpr": abstention_fpr(test, s >= thr)})


run(feats, "all features")
for g, fs in FEATURE_GROUPS.items():
    run([f for f in feats if f not in fs], f"without {g}")
for g, fs in FEATURE_GROUPS.items():
    run(fs, f"only {g}")
run(feats + DATE_FEATURES, "all + date gap")
abl = pd.DataFrame(abl)
abl.to_csv(f"{OUT_DIR}/ablation_results.csv", index=False)
abl.round(3)
"""),
    code(r"""
drop = abl[abl.setting.str.startswith("without")].assign(
    delta_f1=lambda d: d.f1 - abl.loc[abl.setting == "all features", "f1"].iloc[0])
fig, ax = plt.subplots(figsize=(6, 3.5))
ax.barh(drop.setting.str.replace("without ", ""), drop.delta_f1, color="#7a7a7a")
ax.axvline(0, color="black", lw=0.8)
ax.set(title="Change in F1 when a feature group is removed", xlabel="change in test F1")
plt.savefig(f"{FIG_DIR}/fig4_ablation.png", bbox_inches="tight"); plt.show()
"""),
    md(r"""
The product description carries most of the signal. Without it, F1 drops from 0.964 to 0.877 and false matches in the abstention check become six times more common, while the description features alone get almost all the way (0.961).

The other groups add little accuracy on top, but they help the model say no; without the company feature, false claims double.

Model numbers are precise when they exist but too rare to find most matches.

Adding the date gap pushes F1 up to 0.983. That only happens because the test matches are same-day joint recalls, which is exactly why we keep the dates out.

Shuffling one feature at a time and measuring the damage tells the same story. By far the most important feature is how a candidate's description ranks against the other candidates, in other words whether it is the best option available.
"""),
    code(r"""
from sklearn.inspection import permutation_importance
pi = permutation_importance(rf, test[feats], yt, scoring="average_precision", n_repeats=10, random_state=SEED, n_jobs=-1)
imp = pd.DataFrame({"feature": feats, "group": [next(g for g, fs in FEATURE_GROUPS.items() if f in fs) for f in feats],
                    "drop in PR-AUC": pi.importances_mean, "std": pi.importances_std,
                    "impurity importance": rf.feature_importances_}).sort_values("drop in PR-AUC", ascending=False)
fig, ax = plt.subplots(figsize=(6, 4))
ax.barh(imp.feature[::-1], imp["drop in PR-AUC"][::-1], xerr=imp["std"][::-1], color="#3b6fb6")
ax.set(title="Permutation importance (random forest, test set)", xlabel="drop in PR-AUC when shuffled")
plt.savefig(f"{FIG_DIR}/fig7_feature_importance.png", bbox_inches="tight"); plt.show()
imp.round(4)
"""),
    # ------------------------------------------------------------------ 6. lag
    md(r"""
## 6. How far apart are the warnings?

Now we apply the random forest to the 2,884 US recalls that have no declared Canadian partner. For each pair it accepts, the lag is the Canadian recall date minus the US recall date, so a positive number means Canada warned later.

There is one complication. The model's threshold was tuned on recalls that do have a partner, but most of these recalls do not, so the same threshold lets through some look-alike products from different brands. Our hand check in section 8 shows that matches with a probability of at least 0.9 are reliable. We therefore use those for the main results and keep the rest as a sensitivity check.

As a sanity check, some Canadian pages say "joint recall with the US CPSC" even when the US record does not link back. These pairs should behave like declared joint recalls, with almost no lag.
"""),
    code(r"""
HIGH_P = 0.9
best_name = max(fitted, key=lambda n: res.loc[res.method == n.replace("_", " "), "pr_auc"].iloc[0])
thr = best_threshold(lab.y.values, oof_scores(MODEL_FACTORIES[best_name], lab[feats], lab.y, lab.i))
final = MODEL_FACTORIES[best_name]().fit(lab[feats], lab.y)
unl = cand[~cand.i.isin(key_us) & ~cand.j.isin(key_ca)].copy()
unl["p"] = final.predict_proba(unl[feats])[:, 1]
pred = unl[unl.p >= thr].sort_values("p", ascending=False).drop_duplicates("i").drop_duplicates("j")
pred = pred.assign(
    us_id=us.us_id.values[pred.i], us_date=us.us_date.values[pred.i], us_title=us.us_title.values[pred.i],
    us_url=us.us_url.values[pred.i], us_origin=us.us_origin.values[pred.i],
    ca_nid=ca.ca_nid.values[pred.j], ca_date=ca.ca_date.values[pred.j], ca_title=ca.ca_title.values[pred.j],
    ca_url=ca.ca_url.values[pred.j], ca_category=ca.ca_category.values[pred.j],
    ca_joint_us=ca.ca_joint_us.values[pred.j])
pred.to_csv(f"{OUT_DIR}/predicted_matches.csv", index=False)
print(f"model: {best_name}, threshold {thr:.2f}")
print(f"{len(pred)} matches among the {len(us) - len(key_us):,} US recalls without a declared partner; "
      f"{(pred.p >= HIGH_P).sum()} of them have p >= {HIGH_P}; "
      f"{int(pred.ca_joint_us.sum())} are pages that say 'joint' themselves")
"""),
    code(r"""
joint_lag = pd.Series([int((pd.Timestamp(ca.ca_date[j]) - pd.Timestamp(us.us_date[i])).days) for i, j in key])
groups = {
    "declared joint": joint_lag,
    "Canadian page says joint": pred.loc[pred.ca_joint_us, "lag_days"],
    f"undeclared, p >= {HIGH_P}": pred.loc[~pred.ca_joint_us & (pred.p >= HIGH_P), "lag_days"],
    f"undeclared, all (p >= {thr:.2f})": pred.loc[~pred.ca_joint_us, "lag_days"],
}


def boot_median_ci(s, n=2000, seed=SEED):
    rng = np.random.default_rng(seed)
    meds = [np.median(rng.choice(s.values, len(s))) for _ in range(n)]
    return np.percentile(meds, [2.5, 97.5])


rows = []
for name, s in groups.items():
    lo, hi = boot_median_ci(s) if len(s) else (np.nan, np.nan)
    rows.append({"group": name, "n": len(s), "same day": (s == 0).mean(), "within a week": (s.abs() <= 7).mean(),
                 "Canada later > 30 d": (s > 30).mean(), "US later > 30 d": (s < -30).mean(),
                 "median lag": s.median(), "median 95% CI": f"[{lo:.0f}, {hi:.0f}]", "median |lag|": s.abs().median()})
lag_table = pd.DataFrame(rows)
lag_table.round(3)
"""),
    md(r"""
This is the main result. Declared joint recalls are announced on the same day 88.5% of the time, and the pages that call themselves joint behave the same way, which is reassuring.

The undeclared matches look completely different. Only 6.3% are announced on the same day, and the typical gap is 26 days (95% interval 22 to 29). In 42% of them Canada is more than a month behind.

The next cell checks that the difference is not chance, and asks which country tends to be later.
"""),
    code(r"""
nd = groups[f"undeclared, p >= {HIGH_P}"]
u = stats.mannwhitneyu(nd.abs(), joint_lag.abs(), alternative="greater")
later_ca, later_us = int((nd > 0).sum()), int((nd < 0).sum())
b = stats.binomtest(later_ca, later_ca + later_us, 0.5)
print(f"Undeclared gaps are larger than joint ones: Mann-Whitney p = {u.pvalue:.1e}")
print(f"Among undeclared matches with a gap, Canada is later in {later_ca} and the US in {later_us} (sign test p = {b.pvalue:.1e})")

fig, ax = plt.subplots(figsize=(8, 4))
bins = np.arange(-365, 366, 15)
ax.hist(joint_lag.clip(-365, 365), bins=bins, alpha=0.6, label="declared joint", color="#3b6fb6", density=True)
ax.hist(nd.clip(-365, 365), bins=bins, alpha=0.6, label=f"undeclared (p >= {HIGH_P})", color="#d1495b", density=True)
ax.axvline(0, color="black", lw=0.8)
ax.set(title="Recall lag (Canadian date minus US date)", xlabel="days", ylabel="density")
ax.legend(); plt.savefig(f"{FIG_DIR}/fig5_lag_hist.png", bbox_inches="tight"); plt.show()
"""),
    md(r"""
Canada is the later country in 318 of the 384 undeclared matches that have a gap, so uncoordinated Canadian recalls usually follow the US rather than happen in parallel.

### 6.1 Does the threshold change the conclusion?

We recompute the same numbers at several probability thresholds.
"""),
    code(r"""
und = pred[~pred.ca_joint_us]
rows = []
for t in [round(thr, 2), 0.7, 0.8, 0.9, 0.95, 0.99]:
    s = und.loc[und.p >= t, "lag_days"]
    lo, hi = boot_median_ci(s) if len(s) > 1 else (np.nan, np.nan)
    rows.append({"threshold": t, "n": len(s), "same day": (s == 0).mean(), "Canada later > 30 d": (s > 30).mean(),
                 "US later > 30 d": (s < -30).mean(), "median lag": s.median(), "median 95% CI": f"[{lo:.0f}, {hi:.0f}]",
                 "median |lag|": s.abs().median()})
pd.DataFrame(rows).round(3)
"""),
    md(r"""
The median stays between 23 and 29 days at every threshold. What does change is the share of matches where the US is much later: it shrinks from 15% to 2% as the threshold rises. That fits the idea that the remaining mistakes are look-alike products whose dates are effectively random.

### 6.2 Which products lag the most?
"""),
    code(r"""
hc = pred[~pred.ca_joint_us & (pred.p >= HIGH_P)].copy()
hc["category"] = (hc.ca_category.str.replace(r"^Consumer products\s*-\s*", "", regex=True)
                  .str.split(" - ").str[0].str.strip().str.title().replace("", "Unknown"))
by_cat = hc.groupby("category").lag_days.agg(n="size", median="median", share_ca_later_30d=lambda s: (s > 30).mean())
by_cat[by_cat.n >= 8].sort_values("median", ascending=False).round(2)
"""),
    code(r"""
HAZARD_GROUPS = [("fire / burn", ["fire", "burn", "overheat", "flammab", "explo"]),
                 ("choking / ingestion", ["chok", "ingest", "magnet", "swallow"]),
                 ("fall / tip-over", ["fall", "tip-over", "tip over", "tipover"]),
                 ("strangulation / suffocation / entrapment", ["strangulat", "suffocat", "entrap", "drown", "asphyx"]),
                 ("laceration / injury", ["lacerat", "cut", "pinch", "crush", "injur", "impact"]),
                 ("chemical / lead / poisoning", ["lead", "chemical", "poison", "phthalat", "child resistant", "child-resistant"]),
                 ("electric shock", ["electr", "shock"])]


def primary_hazard(title):
    t = str(title).lower().split("due to", 1)[-1]
    for name, words in HAZARD_GROUPS:
        if any(w in t for w in words):
            return name
    return "other"


hc["hazard"] = hc.us_title.map(primary_hazard)
hc["made_in_china"] = hc.us_origin.str.contains("China", na=False)
display(hc.groupby("hazard").lag_days.agg(n="size", median="median", share_ca_later_30d=lambda s: (s > 30).mean())
        .sort_values("n", ascending=False).round(2))
display(hc.groupby("made_in_china").lag_days.agg(n="size", median="median",
                                                 share_ca_later_30d=lambda s: (s > 30).mean()).round(2))
"""),
    md(r"""
Children's products are the clear exception: their median lag is zero. This fits the stricter and better-coordinated rules for anything made for small children.

Choking and ingestion hazards also move quickly, with a median of 8 days. Outdoor, sports, clothing and appliance recalls, and fire or laceration hazards, are about a month apart.

Products made in China lag a little more than the rest, with a median of 28 days against 21.

### 6.3 Is the gap shrinking over time?
"""),
    code(r"""
hc["year"] = hc.us_date.str[:4]
rows = []
for y, s in hc.groupby("year").lag_days:
    lo, hi = boot_median_ci(s) if len(s) >= 5 else (np.nan, np.nan)
    rows.append({"US recall year": y, "n": len(s), "median lag": s.median(), "ci_lo": lo, "ci_hi": hi,
                 "Canada later > 30 d": (s > 30).mean()})
by_year = pd.DataFrame(rows)
fig, ax = plt.subplots(figsize=(8, 3.8))
ok = by_year.dropna(subset=["ci_lo"])
ax.errorbar(ok["US recall year"], ok["median lag"], yerr=[ok["median lag"] - ok.ci_lo, ok.ci_hi - ok["median lag"]],
            fmt="o-", color="#d1495b", capsize=3)
for _, r in ok.iterrows():
    ax.annotate(f"n={r.n}", (r["US recall year"], r["median lag"]), textcoords="offset points", xytext=(0, 8),
                ha="center", fontsize=7)
ax.axhline(0, color="black", lw=0.8)
ax.set(title="Median US-Canada lag by year (95% bootstrap interval)", xlabel="US recall year", ylabel="median lag (days)")
plt.savefig(f"{FIG_DIR}/fig8_lag_by_year.png", bbox_inches="tight"); plt.show()
by_year.round(2)
"""),
    md(r"""
No. The yearly medians move between about 14 and 33 days with wide, overlapping intervals, and the three most recent years sit at the upper end.

### 6.4 The longest gaps

These are the most extreme matches in each direction. We checked each of them against the full recall text, and three turned out to be different generic products sold online rather than the same item: two pool drain covers, two magnetic strategy games and two Montessori busy boards. The rest are genuine. The report lists only the verified cases. The lesson is that mistakes collect at the extremes, so the median is trustworthy but a single extreme gap should be checked before it is quoted.
"""),
    code(r"""
cols = ["lag_days", "p", "us_date", "ca_date", "us_title", "ca_title"]
case_ca_later = hc.sort_values("lag_days", ascending=False).head(12)[cols]
case_us_later = hc.sort_values("lag_days").head(8)[cols]
case_ca_later.to_csv(f"{OUT_DIR}/case_studies_canada_later.csv", index=False)
case_us_later.to_csv(f"{OUT_DIR}/case_studies_us_later.csv", index=False)
display(case_ca_later)
display(case_us_later)
"""),
    # ------------------------------------------------------------------ 7. EU
    md(r"""
## 7. Bringing in Europe

Safety Gate works differently from the North American registers. Most of its alerts come from market inspectors who find non-compliant products, often unbranded cosmetics and toys, rather than from companies recalling their own products. We therefore expect far less overlap, and how much overlap there is turns out to be a finding in itself.

We reuse the random forest trained on US and Canadian pairs as it is, mapping the EU fields onto the same twelve features. EU alerts are written differently from the training data, so we only accept matches with a probability of at least 0.9.

For the EU warning date we use the date the alert was published on Safety Gate. Alerts that were corrected and republished carry a later date, so we leave them out of the lag numbers. As a second view, we also look at the date the first national measure in Europe took effect.
"""),
    code(r"""
eu_all = load_eu(EU_DIR)
eu = eu_all[(eu_all.category != "Motor vehicles") & (eu_all.publication_date >= SINCE)].reset_index(drop=True)
eu["republished"] = eu.publication_date.str[:4] != eu.case_year
print(f"{len(eu_all):,} EU alerts in total; {len(eu):,} non-vehicle alerts since {SINCE_YEAR} "
      f"({eu.republished.mean():.1%} republished after a correction)")
print(f"barcode {(eu.barcode != '').mean():.1%}, brand {(eu.brand != '').mean():.1%}, model {(eu.model != '').mean():.1%}")
"""),
    code(r"""
def eu_as_right(eu):
    upcs = eu.barcode.map(lambda s: {norm_upc(x) for x in re.split(r"[,;/\s]+", s)} - {""})
    return pd.DataFrame({
        "ca_nid": eu.case_number, "ca_date": eu.publication_date,
        "ca_title": (eu["product"] + " " + eu["name"] + " " + eu["brand"]).str.strip(),
        "ca_brands": eu["brand"], "ca_companies": "", "ca_product": (eu["name"] + " " + eu["product"]).str.strip(),
        "ca_upcs": upcs, "ca_models": (eu["model"] + " " + eu["name"]).map(model_tokens),
        "ca_origin": eu.country_of_origin, "ca_category": eu.category,
        "ca_affected": eu["product"] + " " + eu["name"] + " " + eu["model"] + " " + eu["description"],
        "ca_hazard": eu.risk_type + " " + eu.danger,
    })


def ca_as_left(ca):
    return pd.DataFrame({
        "us_id": ca.ca_nid.values, "us_date": ca.ca_date.values, "us_title": ca.ca_title.values,
        "us_company": np.where(ca.ca_brands != "", ca.ca_brands, ca.ca_product), "us_product": ca.ca_product.values,
        "us_desc": ca.ca_affected.values, "us_upcs": ca.ca_upcs.values, "us_models": ca.ca_models.values,
        "us_hazard": ca.ca_hazard.values,
        "us_origin": ca.ca_origin.str.replace(r"(?i)^manufactured in\s*", "", regex=True).str.rstrip(".").values,
    })


eu_r = eu_as_right(eu)
eu_matches = {}
for left_name, left in (("US", us), ("Canada", ca_as_left(ca))):
    c = build_candidates(left, eu_r)
    c["p"] = final.predict_proba(c[feats])[:, 1]
    m = c[c.p >= HIGH_P].sort_values("p", ascending=False).drop_duplicates("i").drop_duplicates("j")
    m = m.assign(left_register=left_name, left_id=left.us_id.values[m.i], left_date=left.us_date.values[m.i],
                 left_title=left.us_title.values[m.i], eu_case=eu.case_number.values[m.j],
                 eu_date=eu.publication_date.values[m.j], eu_measure_date=eu.first_measure_date.values[m.j],
                 eu_title=eu_r.ca_title.values[m.j], eu_category=eu.category.values[m.j],
                 eu_notifier=eu.notifying_country.values[m.j], eu_republished=eu.republished.values[m.j],
                 eu_barcode_match=m.barcode.values > 0, eu_url=eu.alert_url.values[m.j])
    eu_matches[left_name] = m
    print(f"{left_name} vs EU: {len(c):,} candidate pairs, {len(m)} matches with p >= {HIGH_P} "
          f"({int(m.eu_barcode_match.sum())} share a barcode)")
pd.concat(eu_matches.values()).drop(columns=["i", "j"]).to_csv(f"{OUT_DIR}/eu_matches.csv", index=False)
"""),
    md(r"""
Only 217 of about 27,000 EU alerts match a North American recall, which confirms how different the two kinds of register are.
"""),
    code(r"""
rows = []
for name, m in eu_matches.items():
    s = m.loc[~m.eu_republished, "lag_days"]
    lo, hi = boot_median_ci(s) if len(s) > 1 else (np.nan, np.nan)
    rows.append({"pair": f"{name} vs EU", "n": len(s), "same day": (s == 0).mean(), "EU later > 30 d": (s > 30).mean(),
                 "North America later > 30 d": (s < -30).mean(), "median lag": s.median(),
                 "median 95% CI": f"[{lo:.0f}, {hi:.0f}]", "median |lag|": s.abs().median()})
display(pd.DataFrame(rows).round(3))

fig, ax = plt.subplots(figsize=(8, 4))
for (name, m), col in zip(eu_matches.items(), ["#3b6fb6", "#d1495b"]):
    ax.hist(m.loc[~m.eu_republished, "lag_days"].clip(-730, 730), bins=np.arange(-730, 731, 30),
            alpha=0.55, label=f"{name} vs EU", color=col, density=True)
ax.axvline(0, color="black", lw=0.8)
ax.set(title="EU publication date minus North American recall date", xlabel="days (positive = EU later)",
       ylabel="density")
ax.legend(); plt.savefig(f"{FIG_DIR}/fig6_eu_lag_hist.png", bbox_inches="tight"); plt.show()
"""),
    md(r"""
Publication on Safety Gate almost never happens on the same day as the North American recall. The typical distance is 42 days for the US and 57 for Canada, and either side can be first.

The picture changes when we look at the date of the first national measure in Europe instead.
"""),
    code(r"""
em = pd.concat(eu_matches.values(), ignore_index=True)
em_ok = em[~em.eu_republished].copy()
em_ok["lag_measure"] = [(pd.Timestamp(m) - pd.Timestamp(l)).days if isinstance(m, str) and m else np.nan
                        for m, l in zip(em_ok.eu_measure_date, em_ok.left_date)]
rows = []
for name, g in em_ok.groupby("left_register"):
    s = g.lag_measure.dropna()
    rows.append({"pair": f"{name} vs EU", "n with a measure date": len(s), "median lag": s.median(),
                 "median |lag|": s.abs().median(), "EU measure later > 30 d": (s > 30).mean(),
                 "EU measure earlier > 30 d": (s < -30).mean()})
display(pd.DataFrame(rows).round(3))
first = em_ok.assign(first=np.select([em_ok.lag_days > 0, em_ok.lag_days < 0], ["North America first", "EU first"], "same day"))
display(pd.crosstab(first.left_register, first["first"]))
display(em_ok.eu_notifier.value_counts().head(10))
display(em_ok.groupby("eu_category").lag_days.agg(n="size", median="median").sort_values("n", ascending=False).head(10))
eu_cases = em_ok.reindex(em_ok.lag_days.abs().sort_values(ascending=False).index).head(10)[
    ["left_register", "lag_days", "left_date", "eu_date", "left_title", "eu_title", "eu_notifier"]]
eu_cases.to_csv(f"{OUT_DIR}/case_studies_eu.csv", index=False)
display(eu_cases)
reg_years = pd.DataFrame({"US": us.us_date.str[:4].value_counts(), "Canada": ca.ca_date.str[:4].value_counts(),
                          "EU (non-vehicle)": eu.publication_date.str[:4].value_counts()}).sort_index().fillna(0).astype(int)
reg_years.to_csv(f"{OUT_DIR}/register_counts_by_year.csv")
"""),
    md(r"""
Measured by the first national measure, Europe is usually about a month ahead of North America (a median of 35 days before the US and 31 before Canada). So for products sold on both continents, a national authority in Europe often acts first, but the EU-wide public alert only appears weeks later.

Most matched alerts were raised by the UK, Ireland and Poland, and toys are the largest category.

The largest raw gaps above should be read with care. Apart from the Black Diamond avalanche transceiver and the Kluster magnetic game, they pair different generic products such as smoke alarms and hoverboards, the same tail-error pattern we saw for Canada.
"""),
    # ------------------------------------------------------------------ 8. hand check
    md(r"""
## 8. Checking the matches by hand

High accuracy on the declared pairs does not prove that matches among undeclared recalls are right, so we checked a sample by hand. We took 20 predicted US-Canada matches from each probability band (0.9 and above, 0.7 to 0.9, and below 0.7), plus 40 Europe matches.

Each pair was judged against the full recall text: descriptions, model and serial numbers, barcodes and companies. A pair counts as correct only if both notices recall the same product for the same defect; similar products from different brands do not count. The labels are in the two annotation files downloaded with the data.
"""),
    code(r"""
edges = sorted({thr - 1e-9, max(thr, 0.7), max(thr, 0.9), 1.0001})
labels = ["low", "mid", "high"][-(len(edges) - 1):]
binned = pred.assign(bin=pd.cut(pred.p, bins=edges, labels=labels).astype(str))
sample = pd.concat([g.sample(min(len(g), 20), random_state=SEED) for _, g in binned.groupby("bin")])
sample = sample[["bin", "p", "lag_days", "us_title", "ca_title", "us_date", "ca_date", "us_url", "ca_url"]]
if not os.path.exists(f"{OUT_DIR}/annotation_sample.csv"):
    sample.insert(0, "label_same_product", "")
    sample.to_csv(f"{OUT_DIR}/annotation_sample.csv", index=False)

a = pd.read_csv(f"{OUT_DIR}/annotation_labelled.csv").dropna(subset=["label_same_product"])
by_bin = a.groupby("bin").label_same_product.agg(n_checked="size", precision="mean")
by_bin["matches in band"] = binned.bin.value_counts().reindex(by_bin.index).fillna(0).astype(int)
weighted = (by_bin.precision * by_bin["matches in band"]).sum() / by_bin["matches in band"].sum()
print(f"US-Canada: {len(a)} pairs checked; precision weighted by band size = {weighted:.1%}")
display(by_bin.round(3))

b_eu = pd.read_csv(f"{OUT_DIR}/annotation_labelled_eu.csv").dropna(subset=["label_same_product"])
print(f"Europe: {len(b_eu)} pairs checked; precision = {b_eu.label_same_product.mean():.1%}")
display(b_eu.groupby("left_register").label_same_product.agg(n_checked="size", precision="mean").round(3))
"""),
    md(r"""
All 20 high-probability US-Canada matches were correct, but only 8 of 20 in the middle band and 1 of 20 in the lowest band. Weighted by how many matches fall in each band, overall precision is about 90%. This is why the lag results rely on the high-probability matches.

In Europe, 33 of 40 checked matches were correct (82.5%). Every mistake paired two different products of the same generic kind whose brands were missing or did not agree.
"""),
    # ------------------------------------------------------------------ 9. export
    md(r"""
## 9. Saving the processed dataset

The last step writes the cleaned tables, the candidate pairs with their features, and the predicted matches to `dataset/processed`, so they can be used without rerunning the notebook.
"""),
    code(r"""
PROC = "dataset/processed"
os.makedirs(PROC, exist_ok=True)
js = lambda s: ";".join(sorted(s)) if s else ""
us.assign(us_upcs=us.us_upcs.map(js), us_models=us.us_models.map(js), us_ca_links=us.us_ca_links.map(";".join)) \
  .drop(columns=["us_text"]).to_csv(f"{PROC}/us_recalls.csv", index=False)
ca.assign(ca_upcs=ca.ca_upcs.map(js), ca_models=ca.ca_models.map(js)).to_csv(f"{PROC}/canada_recalls.csv", index=False)
pd.DataFrame([{"us_id": us.us_id[i], "ca_nid": ca.ca_nid[j], "us_date": us.us_date[i], "ca_date": ca.ca_date[j]}
              for i, j in sorted(key)]).to_csv(f"{PROC}/joint_recall_links.csv", index=False)
cand.assign(us_id=us.us_id.values[cand.i], ca_nid=ca.ca_nid.values[cand.j], label_known=cand.i.isin(key_us)) \
    .drop(columns=["i", "j"]).to_csv(f"{PROC}/candidate_pairs.csv", index=False)
pred.drop(columns=["i", "j"]).to_csv(f"{PROC}/predicted_matches.csv", index=False)
eu_all.to_csv(f"{PROC}/eu_alerts.csv", index=False)
pd.concat(eu_matches.values()).drop(columns=["i", "j"]).to_csv(f"{PROC}/eu_predicted_matches.csv", index=False)
for f in sorted(os.listdir(PROC)):
    print(f"{f}: {len(pd.read_csv(f'{PROC}/{f}')):,} rows")
"""),
    # ------------------------------------------------------------------ 10. summary
    md(r"""
## 10. Summary

Recalls of the same product can be linked across national registers with a small, explainable model, even though barcodes are almost never shared. Most of the signal is in the product description, and in particular in whether a candidate is the closest one available. Checking that the model can say "no match" turned out to matter more than squeezing out extra accuracy on the labelled pairs.

When the US and Canadian agencies coordinate a recall, both countries are warned on the same day. When they do not, the same product is recalled a median of 26 days apart, and Canada is the later country in more than four cases out of five. The gap is close to zero for children's products, about a month for many other categories, and it has not narrowed over the last decade.

Overlap with the EU is small. Where the same product does appear, European authorities often act before North America, but the EU-wide alert follows weeks later.

There are some limits to keep in mind. The precision figures rest on 100 hand-checked pairs. Dates do not mean exactly the same thing in every register. And the European matches come from a model trained on North American data. The natural next steps are to check more pairs by hand, train a separate model for Europe, and add other countries once their data is available in bulk.

## Team and contributions

Krishna Saathwik Adurthi (SE24UMCS005) framed the problem, reviewed the literature, collected the US data and coordinated the project.

Manan Gupta (SE24UMCS007) built the Health Canada scraper and the parser for both page designs, resolved the old links and checked the Canadian data.

Taran Reddy Rondla (SE24UMCS024) exported and parsed the EU Safety Gate data and ran the European analysis.

Ajeya Kumara Karthikeya Bandarupalli (SE24UMCS038) built the candidate short-listing, the features, the matching models and the ablations.

Tanish Reddy Banswada (SE24UMCS055) carried out the lag analysis and the statistics, verified the hand-checked sample, made the figures and wrote the report.

All five of us are at Mahindra University, Hyderabad, India.

## Data sources

Recall data come from the US Consumer Product Safety Commission (public domain), Health Canada (Open Government Licence, Canada) and the European Commission's Safety Gate (European Union). The analysis uses Python with pandas, NumPy, SciPy, scikit-learn, RapidFuzz, BeautifulSoup, defusedxml and matplotlib.
"""),
]


def main():
    out = sys.argv[1]
    parts = {}
    cells = []
    for k, c in enumerate(CELLS):
        m = re.fullmatch(r"@@(.+?):(.+?)@@", c["source"].strip())
        if m:
            fname, part = m.groups()
            parts.setdefault(fname, module_parts(fname))
            c = dict(c, source=parts[fname][part])
        c = dict(c, id=f"cell-{k:02d}")
        c["source"] = [line + "\n" for line in c["source"].split("\n")]
        c["source"][-1] = c["source"][-1].rstrip("\n")
        cells.append(c)
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}, "colab": {"provenance": []}},
          "nbformat": 4, "nbformat_minor": 5}
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)
    print(f"wrote {out} with {len(cells)} cells")


if __name__ == "__main__":
    main()
