"""Build data/subjects/subj0X/trials.csv straight from the wds tars (no extraction needed).

Columns: the 17 behavioral fields + split ("train" / "test" = new_test) + tar.
Usage: python scripts/build_trials.py            # all 8 subjects
       python scripts/build_trials.py 1 2 5 7    # only these
"""
import sys, io, glob, tarfile
from os.path import join, basename, dirname, abspath
import numpy as np, pandas as pd

DATA = join(dirname(dirname(abspath(__file__))), "data")
NAMES = ["Img idx", "Subject", "Session", "Run", "Trial", "G Trial", "Time", "Seen", "Correct", "RT",
         "Reconsider", "Seen Session", "Correct Session", "Tot1", "Tot2", "Button", "IS_SHARED1000"]

for s in [int(a) for a in sys.argv[1:]] or range(1, 9):
    rows = []
    for split, label in (("train", "train"), ("new_test", "test")):
        for path in sorted(glob.glob(join(DATA, "subjects", f"subj0{s}", split, "*.tar"))):
            with tarfile.open(path) as t:
                for m in t:
                    if m.name.endswith(".behav.npy") and not m.name.endswith(("olds_behav.npy", "past_behav.npy", "future_behav.npy")):
                        b = np.load(io.BytesIO(t.extractfile(m).read()))[0]
                        rows.append([*b, label, int(basename(path).split(".")[0])])
    df = pd.DataFrame(rows, columns=NAMES + ["split", "tar"])
    assert df["G Trial"].is_unique, "duplicate global trials"
    assert not set(df.loc[df.split == "train", "Img idx"]) & set(df.loc[df.split == "test", "Img idx"]), "image in both splits"
    out = join(DATA, "subjects", f"subj0{s}", "trials.csv")
    df.to_csv(out, index=False)
    print(f"subj0{s}: {len(df)} trials ({(df.split == 'train').sum()} train / {(df.split == 'test').sum()} test), "
          f"{df['Img idx'].nunique()} images, sessions {int(df.Session.min())}-{int(df.Session.max())}", flush=True)
