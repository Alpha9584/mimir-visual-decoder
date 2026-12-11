"""Download the MindEye2 packaging of NSD (Hugging Face: pscotti/mindeyev2) into data/.

Usage: python scripts/download_subjects.py            # all 8 subjects + the COCO images
       python scripts/download_subjects.py 1 2 5 7    # only these subjects (+ the COCO images)
Result:
  data/coco_images_224_float16.hdf5                        (about 22 GB, all 73k images, 224x224)
  data/subjects/subj0X/betas_all_subj0X_fp32_renorm.hdf5   (about 1.2-1.9 GB each)
  data/subjects/subj0X/train/*.tar, data/subjects/subj0X/new_test/*.tar
Then run scripts/build_trials.py to make data/subjects/subj0X/trials.csv.
"""
import os, sys, shutil
os.environ["HF_HUB_DISABLE_XET"] = "1"          # avoid Xet stalls on large downloads
from os.path import join, dirname, abspath, exists
from huggingface_hub import snapshot_download

DATA = join(dirname(dirname(abspath(__file__))), "data")
REPO = "pscotti/mindeyev2"
subs = [int(s) for s in sys.argv[1:]] or list(range(1, 9))

if not exists(join(DATA, "coco_images_224_float16.hdf5")):
    snapshot_download(REPO, repo_type="dataset", local_dir=DATA, allow_patterns=["coco_images_224_float16.hdf5"], max_workers=4)

for s in subs:
    d = join(DATA, "subjects", f"subj0{s}")
    betas = f"betas_all_subj0{s}_fp32_renorm.hdf5"
    if exists(join(d, betas)) and exists(join(d, "train")) and exists(join(d, "new_test")):
        print(f"subj0{s} already there", flush=True)
        continue
    pats = [betas, f"wds/subj0{s}/train/*", f"wds/subj0{s}/new_test/*"]
    snapshot_download(REPO, repo_type="dataset", local_dir=DATA, allow_patterns=pats, max_workers=4)
    os.makedirs(d, exist_ok=True)
    if exists(join(DATA, betas)) and not exists(join(d, betas)):
        shutil.move(join(DATA, betas), join(d, betas))
    for split in ["train", "new_test"]:
        src, dst = join(DATA, "wds", f"subj0{s}", split), join(d, split)
        if exists(src) and not exists(dst):
            shutil.move(src, dst)
    subj_wds = join(DATA, "wds", f"subj0{s}")
    if exists(subj_wds) and not any(os.scandir(subj_wds)):
        os.rmdir(subj_wds)
    print(f"subj0{s} done", flush=True)

wds_dir = join(DATA, "wds")
if exists(wds_dir) and not any(os.scandir(wds_dir)):
    os.rmdir(wds_dir)
