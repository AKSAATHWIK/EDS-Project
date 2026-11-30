"""Apply the second-pass (verified) labels to both annotation files.

The second pass compared full record text for every pair: descriptions, model/serial/article numbers,
barcodes and companies. Labels: 1 = same product recall, 0 = different product.

Usage: python -I src/apply_verified_labels.py <annotations_dir> [<copy_to_dir> ...]
"""
import os
import shutil
import sys

import pandas as pd

ANNOTATOR = "Claude (AI-assisted), second pass against full record text"

US_CA_ONES = set(range(0, 20)) | {36, 41, 47, 50, 51, 54, 55, 56, 57}
US_CA_NOTES = {
    0: "shared barcodes (e.g. 5052776381048)", 6: "same model JP3030 and UPCs", 7: "identical SKU list",
    9: "identical model and serial range", 13: "same part no. 603NCF and UPC",
    14: "same product (brass tap on Mud Kitchen, lead); Canada recalled 443 days before the US",
    17: "identical serial ranges", 20: "same brand (VEVOR) and product type, but model lists differ; not confirmed",
    36: "same retailer group (TJX), same folding wood-and-rope 3/5-piece set, same maker in Vietnam, same hazard",
    46: "different Anker models (A1263 vs A1642)", 51: "PA-10 vs PA-10B, same date codes and bundled mixers",
    54: "same Bednest bedside crib", 55: "both name model BBL-MM-LAMP (BlockBlueLight)",
    59: "same brand, different product (stroller vs bassinet)",
}
EU_ZEROS = {2, 3, 13, 20, 24, 32, 36}
EU_NOTES = {
    1: "same HP notebook battery programme (same notebook lines, sold Mar 2013-Oct 2016)",
    5: "EU alert omits brand; description, lead finding, H&M-style article no. 1163609 and timing match",
    13: "generic magnetic balls, different seller", 17: "identical model and serial range",
    18: "same HEAD boot models (e.g. NEXT EDGE 85HT), 2016-2022", 20: "similar generic squishy dumpling; not confirmed",
    24: "different magnetic dartboards (different barcodes/models)", 32: "different magnet sets (3 mm vs 5 mm, different seller)",
    33: "EU model field 'Rainbow Mystery, Sugar Edition' = same product", 35: "same item no. 1701493",
    36: "unbranded hoverboard, different model",
}


def main():
    d = sys.argv[1]
    a = pd.read_csv(os.path.join(d, "annotation_labelled.csv"))
    a["label_same_product"] = [int(k in US_CA_ONES) for k in range(len(a))]
    a["note"] = [US_CA_NOTES.get(k, "") for k in range(len(a))]
    a["annotator"] = ANNOTATOR
    a.to_csv(os.path.join(d, "annotation_labelled.csv"), index=False)
    print(a.groupby("bin").label_same_product.agg(["size", "mean"]))

    b = pd.read_csv(os.path.join(d, "annotation_labelled_eu.csv"))
    b["label_same_product"] = [0 if k in EU_ZEROS else 1 for k in range(len(b))]
    b["note"] = [EU_NOTES.get(k, "") for k in range(len(b))]
    b["annotator"] = ANNOTATOR
    b.to_csv(os.path.join(d, "annotation_labelled_eu.csv"), index=False)
    print(f"EU precision {b.label_same_product.mean():.1%} on {len(b)}")
    print(b.groupby("left_register").label_same_product.agg(["size", "mean"]))

    for other in sys.argv[2:]:
        for f in ("annotation_labelled.csv", "annotation_labelled_eu.csv"):
            shutil.copy(os.path.join(d, f), os.path.join(other, f))


if __name__ == "__main__":
    main()
