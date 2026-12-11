"""Evaluate Mimir retrieval from 300-way up to all 73,000 NSD scenes.

Supports evaluating either a single prediction checkpoint or multiple seed checkpoints (reporting
exact mean +/- std across seeds), plus cluster paired bootstrap 95% CIs over the 1,000 shared test
images against a baseline checkpoint.
"""

import argparse
import os
import time
from os.path import join

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

SUBJS = [1, 2, 5, 7]


def get_train_means_and_meta(data_dir, feats_cpu):
    rng = np.random.default_rng(seed=42)
    df1 = pd.read_csv(join(data_dir, "subjects", "subj01", "trials.csv"))
    df1["Img idx"] = df1["Img idx"].astype(int)
    shuf1 = rng.permutation(sorted(set(df1[df1["split"] == "train"]["Img idx"].values)))
    train_ids_s1 = set(shuf1[500:].tolist())
    test_ids = np.array(sorted(set(df1[df1["split"] == "test"]["Img idx"].values)), dtype=np.int64)

    y_means, seen_tr = {}, {}
    rng = np.random.default_rng(seed=42)
    for s in SUBJS:
        df = pd.read_csv(join(data_dir, "subjects", f"subj{s:02d}", "trials.csv"))
        df["Img idx"] = df["Img idx"].astype(int)
        tr_df = df[df["split"] == "train"]
        all_tr = sorted(set(tr_df["Img idx"].values))
        seen_tr[s] = set(all_tr)
        if s == 1:
            tr_set = train_ids_s1
        else:
            v = rng.permutation(all_tr)[:500]
            tr_set = set(all_tr) - set(v.tolist())
        tr_imgs = tr_df[tr_df["Img idx"].isin(tr_set)]["Img idx"].to_numpy(copy=True)
        acc = torch.zeros(feats_cpu.shape[1], dtype=torch.float64)
        for i0 in range(0, len(tr_imgs), 4000):
            acc += feats_cpu[tr_imgs[i0 : i0 + 4000]].double().sum(dim=0)
        y_means[s] = (acc / len(tr_imgs)).float()
    return y_means, test_ids, seen_tr


@torch.no_grad()
def eval_300_and_1000(preds_dict, feats_cpu, y_means, test_ids):
    res_s = {}
    for s in SUBJS:
        q = F.normalize(preds_dict[s].cuda().float().reshape(1000, -1), dim=1)
        gt = F.normalize(feats_cpu[test_ids].cuda().float() - y_means[s].cuda(), dim=1)
        sim = q @ gt.T
        ar = torch.arange(1000, device="cuda")
        img1k = (sim.argmax(1) == ar).sum().item() / 1000.0
        brn1k = (sim.argmax(0) == ar).sum().item() / 1000.0

        g = torch.Generator(device="cuda").manual_seed(42)
        i300, b300 = [], []
        ar3 = torch.arange(300, device="cuda")
        for _ in range(200):
            idx = torch.randperm(1000, generator=g, device="cuda")[:300]
            sub = sim[idx][:, idx]
            i300.append((sub.argmax(1) == ar3).float().mean().item())
            b300.append((sub.argmax(0) == ar3).float().mean().item())
        res_s[s] = dict(i300=float(np.mean(i300)), b300=float(np.mean(b300)), i1k=img1k, b1k=brn1k)
    avg = {k: float(np.mean([res_s[s][k] for s in SUBJS])) for k in res_s[1]}
    return avg, res_s


@torch.no_grad()
def eval_gallery_ranks(preds_dict, gal_fn, feats_cpu, y_means, test_ids):
    ranks_s, cos_s, mar_s = {}, {}, {}
    test_t = torch.from_numpy(test_ids).cuda()
    for s in SUBJS:
        q = F.normalize(preds_dict[s].cuda().float().reshape(1000, -1), dim=1)
        m_gpu = y_means[s].cuda()
        gt = F.normalize(feats_cpu[test_ids].cuda().float() - m_gpu, dim=1)
        true_cos = (q * gt).sum(dim=1)
        n_gt = torch.zeros(1000, dtype=torch.long, device="cuda")
        max_w = torch.full((1000,), -1e9, device="cuda")
        gal_np = gal_fn(s)
        for i0 in range(0, len(gal_np), 4096):
            g_idx = gal_np[i0 : i0 + 4096]
            g = F.normalize(feats_cpu[g_idx].cuda().float() - m_gpu, dim=1)
            sims = q @ g.T
            is_self = test_t[:, None] == torch.from_numpy(g_idx).cuda()[None, :]
            sw = sims.masked_fill(is_self, -1e9)
            n_gt += (sw >= true_cos[:, None]).sum(dim=1)
            max_w = torch.maximum(max_w, sw.max(dim=1).values)
        ranks_s[s] = (n_gt + 1).cpu().numpy()
        cos_s[s] = true_cos.mean().item()
        mar_s[s] = (true_cos - max_w).mean().item()
    return ranks_s, cos_s, mar_s


def paired_bootstrap_ci(ranks_new, ranks_base, n_boot=5000):
    """Cluster paired bootstrap resampling the 1,000 shared test images (accounting for cross-subject correlation)."""
    a = np.stack([(ranks_new[s] == 1).astype(np.float32) for s in SUBJS], axis=0)
    b = np.stack([(ranks_base[s] == 1).astype(np.float32) for s in SUBJS], axis=0)
    diff_img = (a - b).mean(axis=0)
    idx = np.random.default_rng(42).integers(0, len(diff_img), size=(n_boot, len(diff_img)))
    means = diff_img[idx].mean(axis=1)
    return float(diff_img.mean() * 100), float(np.percentile(means, 2.5) * 100), float(np.percentile(means, 97.5) * 100)


def summarize_ranks(rs, cs, ms):
    return dict(
        t1=float(np.mean([(rs[s] == 1).mean() for s in SUBJS]) * 100),
        t5=float(np.mean([(rs[s] <= 5).mean() for s in SUBJS]) * 100),
        t10=float(np.mean([(rs[s] <= 10).mean() for s in SUBJS]) * 100),
        mrr=float(np.mean([(1.0 / rs[s]).mean() for s in SUBJS])),
        medr=float(np.mean([np.median(rs[s]) for s in SUBJS])),
        meanr=float(np.mean([rs[s].mean() for s in SUBJS])),
        cos=float(np.mean(list(cs.values()))),
        margin=float(np.mean(list(ms.values()))),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--preds", nargs="+", required=True, help="One or more .pt prediction files (multiple -> mean +/- std across seeds)")
    parser.add_argument("--baseline", default=None, help="Optional baseline .pt predictions for cluster paired bootstrap 95%% CI")
    args = parser.parse_args()

    t0 = time.time()
    data_dir = os.path.abspath(args.data_dir)
    feats_arr = np.load(join(data_dir, "features", "synclr_patch4x4_73k_feats.npy"), mmap_mode="r")
    feats_cpu = torch.from_numpy(np.array(feats_arr, dtype=np.float16))
    del feats_arr

    y_means, test_ids, seen_tr = get_train_means_and_meta(data_dir, feats_cpu)
    test_set = set(test_ids.tolist())
    all_73k = np.arange(73000, dtype=np.int64)
    unseen_perms = {
        s: np.random.default_rng(42).permutation(
            np.array([i for i in range(73000) if i not in test_set and i not in seen_tr[s]], dtype=np.int64)
        )
        for s in SUBJS
    }

    if len(args.preds) > 1:
        rows = []
        for p in args.preds:
            preds = torch.load(p, weights_only=True)["test"]
            avg3, _ = eval_300_and_1000(preds, feats_cpu, y_means, test_ids)
            r64, c64, m64 = eval_gallery_ranks(preds, lambda s: np.concatenate([test_ids, unseen_perms[s]]), feats_cpu, y_means, test_ids)
            r73, c73, m73 = eval_gallery_ranks(preds, lambda s: all_73k, feats_cpu, y_means, test_ids)
            s64, s73 = summarize_ranks(r64, c64, m64), summarize_ranks(r73, c73, m73)
            rows.append(dict(i300=avg3["i300"] * 100, b300=avg3["b300"] * 100, i1k=avg3["i1k"] * 100, b1k=avg3["b1k"] * 100,
                             t1_64k=s64["t1"], t1_73k=s73["t1"], t5_73k=s73["t5"], mrr_73k=s73["mrr"], meanr_73k=s73["meanr"]))
            print(f"  {os.path.basename(p):>24s}: 300w={rows[-1]['i300']:.2f}/{rows[-1]['b300']:.2f}% | "
                  f"1k={rows[-1]['i1k']:.2f}/{rows[-1]['b1k']:.2f}% | 64k={rows[-1]['t1_64k']:.2f}% | "
                  f"73k={rows[-1]['t1_73k']:.2f}% (Top5={rows[-1]['t5_73k']:.2f}%, MeanR={rows[-1]['meanr_73k']:.2f})", flush=True)
        print(f"\nMulti-seed summary (n={len(rows)}, mean +/- sample std, ddof=1):", flush=True)
        for k, fmt in [
            ("i300", "300w Image"), ("b300", "300w Brain"), ("i1k", "1k Image"), ("b1k", "1k Brain"),
            ("t1_64k", "64k Top-1"), ("t1_73k", "73k Top-1"), ("t5_73k", "73k Top-5"),
            ("mrr_73k", "73k MRR"), ("meanr_73k", "73k MeanR"),
        ]:
            vals = np.array([r[k] for r in rows])
            sd = vals.std(ddof=1)
            print(f"  {fmt:>12s}: {vals.mean():.2f} +/- {sd:.2f}" if k != "mrr_73k" else f"  {fmt:>12s}: {vals.mean():.4f} +/- {sd:.4f}", flush=True)
        if args.baseline:
            print("Note: --baseline paired bootstrap runs only in single-checkpoint mode (ignored for multi-seed summary).", flush=True)
        print(f"Done in {time.time() - t0:.1f}s!", flush=True)
        return

    preds = torch.load(args.preds[0], weights_only=True)["test"]
    avg3, per3 = eval_300_and_1000(preds, feats_cpu, y_means, test_ids)
    print(f"300-way (200 draws): {avg3['i300']*100:.2f}% / {avg3['b300']*100:.2f}% | 1,000-way: {avg3['i1k']*100:.2f}% / {avg3['b1k']*100:.2f}%", flush=True)

    print(f"\n{'Gallery':>18s} | {'Top-1':>7s} {'Top-5':>7s} {'Top-10':>7s} | {'MRR':>6s} {'MedR':>5s} {'MeanR':>6s} | {'Cos':>6s} {'Margin':>7s}", flush=True)
    print("-" * 92, flush=True)
    r73_main = None
    for lbl, fn in [
        ("1,000-way (test)",  lambda s: test_ids),
        ("5,000-way",         lambda s: np.concatenate([test_ids, unseen_perms[s][:4000]])),
        ("10,000-way",        lambda s: np.concatenate([test_ids, unseen_perms[s][:9000]])),
        ("30,000-way",        lambda s: np.concatenate([test_ids, unseen_perms[s][:29000]])),
        ("64k (subj-unseen)", lambda s: np.concatenate([test_ids, unseen_perms[s]])),
        ("73,000-way (ALL)",  lambda s: all_73k),
    ]:
        rs, cs, ms = eval_gallery_ranks(preds, fn, feats_cpu, y_means, test_ids)
        if lbl == "73,000-way (ALL)":
            r73_main = rs
        st = summarize_ranks(rs, cs, ms)
        print(f"{lbl:>18s} | {st['t1']:6.2f}% {st['t5']:6.2f}% {st['t10']:6.2f}% | {st['mrr']:6.4f} {st['medr']:5.1f} {st['meanr']:6.2f} | {st['cos']:6.4f} {st['margin']:+7.4f}", flush=True)

    print("\nPer-subject 73,000-way:", flush=True)
    for s in SUBJS:
        r = r73_main[s]
        print(f"  Subj {s}: 300w={per3[s]['i300']*100:.2f}/{per3[s]['b300']*100:.2f}% | 1k={per3[s]['i1k']*100:.2f}/{per3[s]['b1k']*100:.2f}% | 73k Top-1={(r==1).mean()*100:.2f}% Top-5={(r<=5).mean()*100:.2f}% MeanR={r.mean():.2f}", flush=True)

    if args.baseline:
        base_preds = torch.load(args.baseline, weights_only=True)["test"]
        r73_base, _, _ = eval_gallery_ranks(base_preds, lambda s: all_73k, feats_cpu, y_means, test_ids)
        dm, lo, hi = paired_bootstrap_ci(r73_main, r73_base)
        print(f"\nCluster paired bootstrap 95% CI vs baseline at 73,000-way (1,000 shared images, 4 subjects): {dm:+.2f}pp [{lo:+.2f}, {hi:+.2f}]", flush=True)
    print(f"Done in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
