"""Extract 4x4 DreamSim-SynCLR patch embeddings (16 x 768 = 12,288-d) for all 73,000 NSD scenes.

Reads 224x224 COCO images from data/coco_images_224_float16.hdf5 and saves float16 patch features
to data/features/synclr_patch4x4_73k_feats.npy (~1.8 GB).
"""

import argparse
import os
import time
from os.path import exists, join

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm


def patch_embed(x, model):
    x = model._preprocess(x, "synclr_vitb16")
    t = model._extract_cls_and_patch(x)[:, 0, 0, 1:, :]
    n = t.shape[0]
    t = t.reshape(n, 14, 14, 768).permute(0, 3, 1, 2)
    t = F.adaptive_avg_pool2d(t, 4).permute(0, 2, 3, 1).reshape(n, 16, 768)
    return F.normalize(t, dim=-1).flatten(1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    data_dir = os.path.abspath(args.data_dir)
    img_path = join(data_dir, "coco_images_224_float16.hdf5")
    out_path = join(data_dir, "features", "synclr_patch4x4_73k_feats.npy")
    cache_dir = join(data_dir, "models", "dreamsim")

    if exists(out_path) and not args.overwrite:
        arr = np.load(out_path, mmap_mode="r")
        print(f"Found existing features at {out_path} with shape {arr.shape} ({arr.dtype}); skipping.", flush=True)
        return

    if not exists(img_path):
        raise FileNotFoundError(f"Missing {img_path}. Run scripts/download_subjects.py first.")

    os.makedirs(join(data_dir, "features"), exist_ok=True)
    os.makedirs(cache_dir, exist_ok=True)

    from dreamsim import dreamsim

    t0 = time.time()
    model, _ = dreamsim(pretrained=True, device="cuda", dreamsim_type="synclr_vitb16", cache_dir=cache_dir)
    model.eval()

    with h5py.File(img_path, "r") as f:
        key = next(k for k in f.keys() if isinstance(f[k], h5py.Dataset))
        n_total = f[key].shape[0]
        assert n_total == 73000, f"Expected 73000 NSD images, got {n_total}"
        tmp_path = out_path + ".tmp.npy"
        patch = np.lib.format.open_memmap(tmp_path, mode="w+", dtype=np.float16, shape=(n_total, 16 * 768))
        with torch.no_grad():
            for i0 in tqdm(range(0, n_total, args.batch_size), desc="Extracting 4x4 DreamSim-SynCLR"):
                i1 = min(i0 + args.batch_size, n_total)
                imgs = f[key][i0:i1].astype(np.float32)
                x = torch.from_numpy(imgs).cuda(non_blocking=True)
                patch[i0:i1] = patch_embed(x, model).half().cpu().numpy()
        patch.flush()
        del patch

    os.replace(tmp_path, out_path)
    del model
    torch.cuda.empty_cache()
    print(f"Saved {out_path} (73000, 12288) float16 in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
