"""Packs everything the notebooks need into colab_bundle.zip. Rerun after changing clin_common.py."""
import os, zipfile
here = os.path.dirname(os.path.abspath(__file__)); data = os.path.dirname(os.path.dirname(here))
files = {n: data for n in ("clinical.tsv", "follow_up.tsv", "pathology_detail.tsv")}
files.update({n: here for n in ("clin_common.py", "patient_splits.csv")})
files["method1_cv.csv"] = os.path.join(os.path.dirname(here), "method1_embedding", "results")
files["method2_cv.csv"] = os.path.join(os.path.dirname(here), "method2_transformer", "results")
out = os.path.join(here, "colab_bundle.zip")
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for n, d in files.items():
        z.write(os.path.join(d, n), n)
print(out, round(os.path.getsize(out) / 1e6, 2), "MB")
