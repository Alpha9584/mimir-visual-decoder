"""Train Mimir: standalone 4x4 DreamSim-SynCLR fMRI retrieval decoder on NSD.

Pipeline (100% real 7T fMRI, all artifacts saved cleanly under data/models/mimir/):
  1. Mimir-MLP (10 seeded runs): per-subject linear adapter + 2-layer shared MLP with BiMixCo (tau=0.02).
  2. Functional V2C (K=128 shared voxel clusters) built strictly on train splits (zero val/test leakage).
  3. Mimir-BIT (3 seeded runs): 4-layer Cross-Attention Brain-Interaction Transformer over the 128 V2C tokens.
  4. Hybrid blend weight w_bit selected strictly on VAL-72K (72,000 non-test scenes) -> mimir_hybrid_preds.pt.

Pass --ablate-synth to also run the synthetic 7T fMRI ablation (standalone 512-d SVD-Ridge Forward
Brain Encoders -> Mimir-MLP + Synth and Mimir-BIT + Synth across the same seeds).
"""

import argparse
import gc
import math
import os
import time
from os.path import exists, join

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

SUBJS = [1, 2, 5, 7]


def subj_path(data_dir, s, what):
    d = join(data_dir, "subjects", f"subj{s:02d}")
    return join(d, f"betas_all_subj{s:02d}_fp32_renorm.hdf5" if what == "betas" else "trials.csv")


def get_subj_img_ids(data_dir, subj, flt=None):
    df = pd.read_csv(subj_path(data_dir, subj, "trials"))
    df["Img idx"] = df["Img idx"].astype(int)
    if flt:
        df = df[df["split"] == flt]
    return sorted(set(df["Img idx"].values))


def get_XY(data_dir, ids, subj, average=False):
    trials = pd.read_csv(subj_path(data_dir, subj, "trials"))
    trials["Img idx"] = trials["Img idx"].astype(int)
    trials["G Trial"] = trials["G Trial"].astype(int)
    with h5py.File(subj_path(data_dir, subj, "betas"), "r") as f:
        betas = f["betas"][:]
    filtered = trials[trials["Img idx"].isin(ids)]
    if average:
        img_ids, xs = [], []
        for img_idx, g_trials in filtered.groupby("Img idx")["G Trial"]:
            xs.append(betas[g_trials.to_numpy()].mean(axis=0))
            img_ids.append(img_idx)
        return torch.from_numpy(np.stack(xs)), torch.from_numpy(np.array(img_ids))
    return (
        torch.from_numpy(betas[filtered["G Trial"].to_numpy()].copy()),
        torch.from_numpy(filtered["Img idx"].to_numpy().copy()),
    )


def load_splits(data_dir):
    rng = np.random.default_rng(seed=42)
    shuffled = rng.permutation(get_subj_img_ids(data_dir, 1, "train"))
    train_ids_s1, val_ids_s1 = shuffled[500:], shuffled[:500]
    test_ids = np.array(get_subj_img_ids(data_dir, 1, "test"), dtype=np.int64)
    test_set = set(test_ids.tolist())

    data_p, x_means, x_vals, val_u = [], {}, {}, {1: torch.as_tensor(np.sort(val_ids_s1))}
    rng = np.random.default_rng(seed=42)
    for s in range(1, 9):
        all_tr = get_subj_img_ids(data_dir, s, "train")
        x, idx = get_XY(data_dir, train_ids_s1 if s == 1 else all_tr, s)
        if s in [2, 5, 7]:
            v = rng.permutation(all_tr)[:500]
            m = torch.isin(idx, torch.as_tensor(v).to(idx.dtype))
            u, inv = idx[m].unique(return_inverse=True)
            xv = torch.zeros(len(u), x.shape[1]).index_add_(0, inv, x[m].float()) / torch.bincount(inv)[:, None]
            val_u[s] = u
            x, idx = x[~m], idx[~m]
        x_means[s] = x.mean(dim=0)
        if s in [2, 5, 7]:
            x_vals[s] = (xv - x_means[s]).cuda()
        data_p.append(((x - x_means[s]).half().pin_memory(), idx))
        del x
    x_vals[1] = (get_XY(data_dir, val_ids_s1, 1, average=True)[0] - x_means[1]).float().cuda()
    x_tests = {s: (get_XY(data_dir, test_ids, s, average=True)[0] - x_means[s]).float().cuda() for s in SUBJS}

    # Strict zero-leakage verification across all 8 subjects
    val_all = set()
    for s in SUBJS:
        val_all |= set(val_u[s].tolist())
    assert not (val_all & test_set), "Overlap between val and test image IDs!"
    for s_idx, (_, idx) in enumerate(data_p):
        tr_set = set(idx.tolist())
        assert not (tr_set & test_set), f"Test leak in subject {s_idx + 1} train split!"
        assert not (tr_set & val_all), f"Val leak in subject {s_idx + 1} train split!"

    return data_p, x_vals, x_tests, val_u, test_ids


def cos_mat(a, b):
    return F.normalize(a.float(), dim=1) @ F.normalize(b.float(), dim=1).T


def val_500_acc(pred, real):
    sim = cos_mat(pred, real)
    ar = torch.arange(len(sim), device=sim.device)
    return 0.5 * ((sim.argmax(1) == ar).float().mean().item() + (sim.argmax(0) == ar).float().mean().item())


def build_or_load_v2c(feats_cpu, save_dir, data_p, val_u, test_ids, k_clusters=128):
    out_path = join(save_dir, f"v2c_clusters_{k_clusters}.pt")
    if exists(out_path):
        print(f"Loaded standalone V2C clusters (K={k_clusters}) from {out_path}", flush=True)
        return torch.load(out_path, weights_only=False)

    t0 = time.time()
    excl = set(test_ids.tolist())
    for s in SUBJS:
        excl |= set(val_u[s].tolist())
    tr_img_ids = np.array([i for i in range(73000) if i not in excl], dtype=np.int64)
    assert not (set(tr_img_ids.tolist()) & excl), "Leakage in V2C image pool!"

    fit_idx = np.random.default_rng(42).choice(tr_img_ids, size=12000, replace=False)
    torch.manual_seed(42)
    x_fit = feats_cpu[fit_idx].cuda().float()
    mu = x_fit.mean(dim=0, keepdim=True)
    _, _, v_mat = torch.pca_lowrank(x_fit - mu, q=64, niter=4)
    proj = torch.empty((73000, 64), dtype=torch.float32)
    for i0 in range(0, 73000, 5000):
        i1 = min(i0 + 5000, 73000)
        proj[i0:i1] = ((feats_cpu[i0:i1].cuda().float() - mu) @ v_mat).cpu()
    f_vis = ((proj - proj[tr_img_ids].mean(0, keepdim=True)) / proj[tr_img_ids].std(0, keepdim=True).clamp_min(1e-4)).cuda()
    del x_fit, mu, v_mat, proj
    torch.cuda.empty_cache()

    w_list = []
    for x_cpu, idx in data_p:
        v_dim = x_cpu.shape[1]
        acc = torch.zeros((v_dim, 64), device="cuda", dtype=torch.float32)
        v_sq = torch.zeros((v_dim,), device="cuda", dtype=torch.float32)
        for i0 in range(0, len(idx), 2048):
            i1 = min(i0 + 2048, len(idx))
            xb = x_cpu[i0:i1].cuda().float()
            acc += xb.T @ f_vis[idx[i0:i1].cuda()]
            v_sq += (xb * xb).sum(dim=0)
        w_list.append(F.normalize(acc / (v_sq.sqrt().clamp_min(1e-4)[:, None] * math.sqrt(len(idx))), dim=1).cpu())

    w_all = torch.cat(w_list, dim=0).cuda()
    g = torch.Generator(device="cuda").manual_seed(42)
    centers = w_all[torch.randperm(len(w_all), generator=g, device="cuda")[:k_clusters]].clone()
    for _ in range(30):
        labels = (w_all @ centers.T).argmax(dim=1)
        new_c = torch.zeros_like(centers)
        new_c.index_add_(0, labels, w_all)
        empty = torch.bincount(labels, minlength=k_clusters) == 0
        if empty.any():
            new_c[empty] = w_all[torch.randint(0, len(w_all), (int(empty.sum()),), generator=g, device="cuda")]
        centers = F.normalize(new_c, dim=1)
    labels = (w_all @ centers.T).argmax(dim=1).cpu()

    cluster_ids, off = [], 0
    for w in w_list:
        cluster_ids.append(labels[off : off + len(w)].clone())
        off += len(w)
    pack = {"K": k_clusters, "centers": centers.cpu(), "cluster_ids": cluster_ids, "W_list": w_list}
    torch.save(pack, out_path)
    del f_vis, w_all
    torch.cuda.empty_cache()
    print(f"Built standalone V2C clusters (K={k_clusters}) in {time.time() - t0:.1f}s -> {out_path}", flush=True)
    return pack


def build_or_load_forward_encoders(feats_cpu, save_dir, data_p, val_u, test_ids):
    out_path = join(save_dir, "forward_encoders_7t.pt")
    if exists(out_path):
        print(f"Loaded standalone Forward 7T Brain Encoders from {out_path}", flush=True)
        return torch.load(out_path, weights_only=False)

    t0 = time.time()
    excl = set(test_ids.tolist())
    for s in SUBJS:
        excl |= set(val_u[s].tolist())
    synth_pool = np.array([i for i in range(73000) if i not in excl], dtype=np.int64)
    assert not (set(synth_pool.tolist()) & excl), "Leakage in synthetic fMRI scene pool!"

    fit_idx = np.random.default_rng(42).choice(synth_pool, size=12000, replace=False)
    torch.manual_seed(42)
    x_fit = feats_cpu[fit_idx].cuda().float()
    mu = x_fit.mean(dim=0, keepdim=True)
    _, _, v_mat = torch.pca_lowrank(x_fit - mu, q=512, niter=4)
    f_enc = torch.empty((73000, 512), dtype=torch.float32)
    for i0 in range(0, 73000, 4000):
        i1 = min(i0 + 4000, 73000)
        f_enc[i0:i1] = ((feats_cpu[i0:i1].cuda().float() - mu) @ v_mat).cpu()
    f_enc = (f_enc - f_enc[synth_pool].mean(0, keepdim=True)) / f_enc[synth_pool].std(0, keepdim=True).clamp_min(1e-4)
    del x_fit, mu, v_mat
    torch.cuda.empty_cache()

    alphas = [300.0, 1000.0, 3000.0, 10000.0, 30000.0]
    w_list, sigma_list = [], []
    for s, (x_cpu, idx) in enumerate(data_p):
        u_ids, inv = idx.unique(return_inverse=True)
        n_u, v_dim = len(u_ids), x_cpu.shape[1]
        x_avg = torch.zeros((n_u, v_dim), dtype=torch.float32)
        for i0 in range(0, len(idx), 4096):
            i1 = min(i0 + 4096, len(idx))
            x_avg.index_add_(0, inv[i0:i1], x_cpu[i0:i1].float())
        x_avg /= torch.bincount(inv).clamp_min(1)[:, None].float()

        perm = torch.randperm(n_u, generator=torch.Generator().manual_seed(42 + s))
        n_ho = n_u // 10
        f_tr, x_tr = f_enc[u_ids[perm[n_ho:]]].cuda(), x_avg[perm[n_ho:]].cuda()
        f_ho, x_ho = f_enc[u_ids[perm[:n_ho]]].cuda(), x_avg[perm[:n_ho]].cuda()
        u_svd, s_sv, vh = torch.linalg.svd(f_tr, full_matrices=False)
        utx = u_svd.T @ x_tr

        best_mse = torch.full((v_dim,), float("inf"), device="cuda")
        best_w = torch.zeros((f_enc.shape[1], v_dim), device="cuda")
        best_res = torch.zeros_like(x_ho)
        for a in alphas:
            w_a = vh.T @ ((s_sv / (s_sv * s_sv + a))[:, None] * utx)
            pred_ho = f_ho @ w_a
            mse_v = ((pred_ho - x_ho) ** 2).mean(dim=0)
            better = mse_v < best_mse
            best_mse = torch.where(better, mse_v, best_mse)
            best_w[:, better] = w_a[:, better]
            best_res[:, better] = (x_ho - pred_ho)[:, better]

        w_list.append(best_w.half().cpu())
        sigma_list.append(best_res.std(dim=0).clamp_min(0.05).half().cpu())
        del f_tr, x_tr, f_ho, x_ho, u_svd, s_sv, vh, utx, best_w, best_res
        torch.cuda.empty_cache()

    pack = {"F_enc": f_enc.half(), "W_list": w_list, "sigma_list": sigma_list, "synth_pool": synth_pool}
    torch.save(pack, out_path)
    print(f"Built standalone 8-subject Forward 7T Brain Encoders (512-d, {len(synth_pool)} scenes) in {time.time() - t0:.1f}s -> {out_path}", flush=True)
    return pack


class MultiSubjMLP(nn.Module):
    def __init__(self, n_voxels, H=1024, out=12288):
        super().__init__()
        self.adapters = nn.ModuleList([nn.Linear(n, H) for n in n_voxels])
        self.shared = nn.Sequential(nn.Linear(H, H), nn.ReLU(), nn.Linear(H, out))

    def forward(self, x, subj):
        return self.shared(self.adapters[subj](x))


class BrainTokenizer(nn.Module):
    def __init__(self, v2c_pack, D=384, max_vox_per_cluster=384):
        super().__init__()
        self.K, self.D, self.M = v2c_pack["K"], D, max_vox_per_cluster
        self.cluster_q = nn.Parameter(torch.randn(self.K, D) * 0.02)
        self.cluster_pos = nn.Parameter(torch.randn(1, self.K, D) * 0.02)
        self.norm = nn.LayerNorm(D)
        self.voxel_embs = nn.ParameterList()
        self.voxel_bias = nn.ParameterList()
        for s in range(len(v2c_pack["cluster_ids"])):
            cid, w, centers = v2c_pack["cluster_ids"][s], v2c_pack["W_list"][s], v2c_pack["centers"]
            idx_tbl = torch.zeros((self.K, self.M), dtype=torch.long)
            msk_tbl = torch.zeros((self.K, self.M), dtype=torch.bool)
            for c in range(self.K):
                vs = (cid == c).nonzero(as_tuple=False).squeeze(-1)
                if len(vs) > self.M:
                    vs = vs[(w[vs] @ centers[c]).topk(self.M).indices]
                if len(vs) > 0:
                    idx_tbl[c, : len(vs)] = vs
                    msk_tbl[c, : len(vs)] = True
            self.register_buffer(f"idx_{s}", idx_tbl)
            self.register_buffer(f"msk_{s}", msk_tbl)
            emb = torch.randn(self.K, self.M, D) * 0.02
            for c in range(self.K):
                nc = int(msk_tbl[c].sum().item())
                if nc > 0:
                    emb[c, :nc, :64] = w[idx_tbl[c, :nc]] * 0.25
            self.voxel_embs.append(nn.Parameter(emb))
            self.voxel_bias.append(nn.Parameter(torch.zeros(self.K, self.M)))

    def forward(self, x, subj, vox_drop=0.30):
        idx = getattr(self, f"idx_{subj}")
        msk = getattr(self, f"msk_{subj}")
        emb = self.voxel_embs[subj]
        bias = self.voxel_bias[subj]
        dt = torch.bfloat16 if torch.is_autocast_enabled() else emb.dtype
        x_c = x[:, idx].to(dt)
        if self.training and vox_drop > 0:
            eff_msk = (torch.rand(x_c.shape, device=x.device, dtype=dt) > vox_drop) & msk.unsqueeze(0)
            x_c = x_c * eff_msk.to(dt) * (1.0 / (1.0 - vox_drop))
        else:
            x_c = x_c * msk.unsqueeze(0).to(dt)
            eff_msk = msk.unsqueeze(0).expand(x.shape[0], -1, -1)
        emb_c = emb.to(dt)
        key_proj = torch.bmm(emb_c, self.cluster_q.to(dt).unsqueeze(-1)).squeeze(-1) * (1.0 / math.sqrt(self.D))
        logits = (x_c * key_proj.unsqueeze(0) + bias.to(dt).unsqueeze(0)).masked_fill(~eff_msk, -1e4)
        alpha = F.softmax(logits.float(), dim=-1).to(dt) * eff_msk.to(dt)
        cnt = eff_msk.to(dt).sum(dim=-1, keepdim=True).clamp_min(1.0)
        w = ((alpha + 0.5 / cnt) * x_c).transpose(0, 1).contiguous()
        tokens = torch.bmm(w, emb_c).transpose(0, 1)
        return self.norm(tokens + self.cluster_pos.to(dt))


class MultiHeadSDPA(nn.Module):
    def __init__(self, D=384, heads=6, drop=0.1):
        super().__init__()
        self.heads = heads
        self.head_dim = D // heads
        self.drop = drop
        self.q_proj = nn.Linear(D, D)
        self.kv_proj = nn.Linear(D, D * 2)
        self.out_proj = nn.Linear(D, D)

    def forward(self, q_in, kv_in):
        b, lq, d = q_in.shape
        lk = kv_in.shape[1]
        q = self.q_proj(q_in).view(b, lq, self.heads, self.head_dim).transpose(1, 2)
        k, v = self.kv_proj(kv_in).chunk(2, dim=-1)
        k = k.view(b, lk, self.heads, self.head_dim).transpose(1, 2)
        v = v.view(b, lk, self.heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=self.drop if self.training else 0.0)
        return self.out_proj(out.transpose(1, 2).reshape(b, lq, d))


class CrossBlock(nn.Module):
    def __init__(self, D=384, heads=6, drop=0.1):
        super().__init__()
        self.bn1 = nn.LayerNorm(D)
        self.bs = MultiHeadSDPA(D, heads, drop)
        self.bn2 = nn.LayerNorm(D)
        self.bf = nn.Sequential(nn.Linear(D, D * 3), nn.GELU(), nn.Dropout(drop), nn.Linear(D * 3, D))
        self.qn1 = nn.LayerNorm(D)
        self.qbn = nn.LayerNorm(D)
        self.qc = MultiHeadSDPA(D, heads, drop)
        self.qn2 = nn.LayerNorm(D)
        self.qf = nn.Sequential(nn.Linear(D, D * 3), nn.GELU(), nn.Dropout(drop), nn.Linear(D * 3, D))

    def forward(self, b, q):
        bh = self.bn1(b)
        b = b + self.bs(bh, bh)
        b = b + self.bf(self.bn2(b))
        q = q + self.qc(self.qn1(q), self.qbn(b))
        q = q + self.qf(self.qn2(q))
        return b, q


class MimirBIT(nn.Module):
    def __init__(self, v2c_pack, D=384, depth=4, heads=6, max_vox=384):
        super().__init__()
        self.tok = BrainTokenizer(v2c_pack, D=D, max_vox_per_cluster=max_vox)
        self.queries = nn.Parameter(torch.randn(1, 16, D) * 0.02)
        self.blocks = nn.ModuleList([CrossBlock(D=D, heads=heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(D)
        self.head = nn.Linear(D, 768)

    def forward(self, x, subj, vox_drop=0.30):
        b = self.tok(x, subj, vox_drop=vox_drop)
        q = self.queries.expand(x.shape[0], -1, -1)
        for blk in self.blocks:
            b, q = blk(b, q)
        return self.head(self.norm(q)).flatten(1)


def bimixco_loss(pred, yb, perm, lam, tau=0.02):
    n = yb.shape[0]
    eye = torch.eye(n, device=yb.device)
    t_lbl = lam[:, None] * eye + (1.0 - lam[:, None]) * eye[perm]
    logits = cos_mat(pred, yb) / tau
    return 0.5 * (F.cross_entropy(logits, t_lbl) + F.cross_entropy(logits.T, t_lbl.T))


def train_or_load_mlp_run(seed, save_dir, data_p, x_vals, x_tests, feats_cpu, y_means, y_vals, epochs=30, use_synth=False, enc_gpu=None, synth_cpu=None):
    tag = "mlp_synth" if use_synth else "mlp"
    pred_dir = join(save_dir, f"{tag}_preds")
    base_dir = join(save_dir, f"{tag}_base")
    ft_dir = join(save_dir, f"{tag}_ft")
    os.makedirs(pred_dir, exist_ok=True)
    os.makedirs(base_dir, exist_ok=True)
    os.makedirs(ft_dir, exist_ok=True)

    pred_path = join(pred_dir, f"run{seed}.pt")
    if exists(pred_path):
        print(f"Loaded cached {tag} run {seed} from {pred_path}", flush=True)
        return torch.load(pred_path, weights_only=True)

    n_vox = [x.shape[1] for x, _ in data_p]
    base_path = join(base_dir, f"run{seed}.pt")
    ft_paths = {s: join(ft_dir, f"s{s}_run{seed}.pt") for s in SUBJS}

    # Fast path: if all per-subject fine-tuned weights already exist, just run inference
    if all(exists(ft_paths[s]) for s in SUBJS):
        val_preds, test_preds = {}, {}
        for s in SUBJS:
            sd = torch.load(ft_paths[s], weights_only=True)
            sd_clean = {k.replace(f"adapters.{s - 1}.", "adapters.0."): v for k, v in sd.items()}
            m = MultiSubjMLP([n_vox[s - 1]], H=1024, out=12288).cuda().eval()
            m.load_state_dict(sd_clean)
            with torch.no_grad():
                val_preds[s] = F.normalize(m(x_vals[s], 0).float(), dim=1).cpu().half()
                test_preds[s] = F.normalize(m(x_tests[s], 0).float(), dim=1).cpu().half()
            del m
        pack = {"val": val_preds, "test": test_preds}
        torch.save(pack, pred_path)
        torch.cuda.empty_cache()
        print(f"Scored existing {tag} run {seed} weights -> {pred_path}", flush=True)
        return pack

    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    if exists(base_path):
        best_sd = torch.load(base_path, weights_only=True)
    else:
        model = MultiSubjMLP(n_vox, H=1024, out=12288).cuda()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01, fused=torch.cuda.is_available())
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
        best_v500, best_sd = -1.0, None
        for ep in range(epochs):
            ep_t0 = time.time()
            model.train()
            batches = [(s, idx) for s, (x, _) in enumerate(data_p) for idx in torch.randperm(x.shape[0]).split(256)]
            for i in torch.randperm(len(batches)).tolist():
                s, idx = batches[i]
                xb = F.dropout(data_p[s][0][idx].cuda(non_blocking=True).float(), p=0.30, training=True)
                yb = feats_cpu[data_p[s][1][idx]].cuda(non_blocking=True).float() - y_means[s]
                n = xb.shape[0]
                perm = torch.randperm(n, device="cuda")
                lam = torch.distributions.Beta(0.15, 0.15).sample((n,)).cuda()
                xmix = lam[:, None] * xb + (1.0 - lam[:, None]) * xb[perm]

                opt.zero_grad()
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    pred = model(xmix, s)
                bimixco_loss(pred, yb, perm, lam, tau=0.02).backward()
                del xb, yb, xmix, pred

                if use_synth:
                    f_enc_gpu, w_enc_gpu, sig_gpu = enc_gpu
                    s_ids_cpu = synth_cpu[torch.randint(0, len(synth_cpu), (256,))]
                    s_ids_gpu = s_ids_cpu.cuda(non_blocking=True)
                    n_sc = float(1.10 + 0.55 * torch.rand(()).item())
                    with torch.no_grad():
                        xs_syn = (f_enc_gpu[s_ids_gpu] @ w_enc_gpu[s]).float()
                        xs_syn = xs_syn + n_sc * torch.randn_like(xs_syn) * sig_gpu[s].float()
                    xs_syn = F.dropout(xs_syn, p=0.30, training=True)
                    ys_syn = feats_cpu[s_ids_cpu].cuda(non_blocking=True).float() - y_means[s]
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        pred_s = model(xs_syn, s)
                    ls = cos_mat(pred_s, ys_syn) / 0.02
                    ar_s = torch.arange(256, device="cuda")
                    # Synthetic batch loss weight = 0.5 of real symmetric contrastive loss
                    (0.5 * 0.5 * (F.cross_entropy(ls, ar_s) + F.cross_entropy(ls.T, ar_s))).backward()
                    del xs_syn, ys_syn, pred_s, ls

                opt.step()
            sched.step()
            model.eval()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                ma = sum(val_500_acc(model(x_vals[s], s - 1), y_vals[s]) for s in SUBJS) / len(SUBJS)
            if ma > best_v500:
                best_v500 = ma
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if ep in (0, 9, 19, epochs - 1):
                print(f"  {tag} seed={seed} ep={ep:2d} ({time.time() - ep_t0:.0f}s): 4-subj V500={ma:.2%} (best {best_v500:.2%})", flush=True)
        torch.save(best_sd, base_path)
        del model, opt, sched
        gc.collect()
        torch.cuda.empty_cache()

    val_preds, test_preds = {}, {}
    for s in SUBJS:
        keep = lambda k: not k.startswith("adapters.") or k.startswith(f"adapters.{s - 1}.")
        model = MultiSubjMLP(n_vox, H=1024, out=12288).cuda()
        model.load_state_dict(best_sd)
        if exists(ft_paths[s]):
            ft_sd = torch.load(ft_paths[s], weights_only=True)
        else:
            ft_params = [p for n, p in model.named_parameters() if keep(n)]
            opt_ft = torch.optim.AdamW(ft_params, lr=1e-4, weight_decay=0.01)
            xs, ids_s = data_p[s - 1]
            model.eval()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                ba = val_500_acc(model(x_vals[s], s - 1), y_vals[s])
            ft_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if keep(k)}
            for _ in range(8):
                model.train()
                for idx in torch.randperm(xs.shape[0]).split(256):
                    xb = F.dropout(xs[idx].cuda(non_blocking=True).float(), p=0.30, training=True)
                    yb = feats_cpu[ids_s[idx]].cuda(non_blocking=True).float() - y_means[s - 1]
                    n = xb.shape[0]
                    perm = torch.randperm(n, device="cuda")
                    lam = torch.distributions.Beta(0.15, 0.15).sample((n,)).cuda()
                    xmix = lam[:, None] * xb + (1.0 - lam[:, None]) * xb[perm]
                    opt_ft.zero_grad()
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        pred = model(xmix, s - 1)
                    bimixco_loss(pred, yb, perm, lam, tau=0.02).backward()
                    opt_ft.step()
                model.eval()
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    a = val_500_acc(model(x_vals[s], s - 1), y_vals[s])
                if a > ba:
                    ba = a
                    ft_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if keep(k)}
            torch.save(ft_sd, ft_paths[s])
            del opt_ft
        model.load_state_dict(ft_sd, strict=False)
        model.eval()
        with torch.no_grad():
            val_preds[s] = F.normalize(model(x_vals[s], s - 1).float(), dim=1).cpu().half()
            test_preds[s] = F.normalize(model(x_tests[s], s - 1).float(), dim=1).cpu().half()
        del model
        torch.cuda.empty_cache()

    pack = {"val": val_preds, "test": test_preds}
    torch.save(pack, pred_path)
    del best_sd
    gc.collect()
    torch.cuda.empty_cache()
    print(f"Finished {tag} seed={seed} in {time.time() - t0:.1f}s -> {pred_path}", flush=True)
    return pack


def train_or_load_bit_run(name, v2c_pack, data_p, x_vals, x_tests, feats_cpu, y_means, y_vals, use_synth, enc_gpu, synth_cpu, epochs, seed, out_path):
    if exists(out_path):
        print(f"Loaded cached {name} (seed {seed}) from {out_path}", flush=True)
        return torch.load(out_path, weights_only=True)

    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = MimirBIT(v2c_pack, D=384, depth=4, heads=6, max_vox=384).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.01, fused=torch.cuda.is_available())
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    best_v500, best_sd = -1.0, None
    for ep in range(epochs):
        ep_t0 = time.time()
        model.train()
        batches = [(s, idx) for s, (x, _) in enumerate(data_p) for idx in torch.randperm(x.shape[0]).split(256)]
        for i in torch.randperm(len(batches)).tolist():
            s, idx = batches[i]
            xb = data_p[s][0][idx].cuda(non_blocking=True).float()
            yb = feats_cpu[data_p[s][1][idx]].cuda(non_blocking=True).float() - y_means[s]
            n = xb.shape[0]
            perm = torch.randperm(n, device="cuda")
            lam = torch.distributions.Beta(0.15, 0.15).sample((n,)).cuda()
            xmix = lam[:, None] * xb + (1.0 - lam[:, None]) * xb[perm]

            opt.zero_grad()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = model(xmix, s, vox_drop=0.30).float()
            bimixco_loss(pred, yb, perm, lam, tau=0.02).backward()
            del xb, yb, xmix, pred

            if use_synth:
                f_enc_gpu, w_enc_gpu, sig_gpu = enc_gpu
                s_ids_cpu = synth_cpu[torch.randint(0, len(synth_cpu), (256,))]
                s_ids_gpu = s_ids_cpu.cuda(non_blocking=True)
                n_sc = float(1.10 + 0.55 * torch.rand(()).item())
                with torch.no_grad():
                    xs_syn = (f_enc_gpu[s_ids_gpu] @ w_enc_gpu[s]).float()
                    xs_syn = xs_syn + n_sc * torch.randn_like(xs_syn) * sig_gpu[s].float()
                ys_syn = feats_cpu[s_ids_cpu].cuda(non_blocking=True).float() - y_means[s]
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    pred_s = model(xs_syn, s, vox_drop=0.30).float()
                ls = cos_mat(pred_s, ys_syn) / 0.02
                ar_s = torch.arange(256, device="cuda")
                # Synthetic batch loss weight = 0.5 of real symmetric contrastive loss
                (0.5 * 0.5 * (F.cross_entropy(ls, ar_s) + F.cross_entropy(ls.T, ar_s))).backward()
                del xs_syn, ys_syn, pred_s, ls

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            ma = sum(val_500_acc(model(x_vals[s], s - 1, vox_drop=0.0).float(), y_vals[s]) for s in SUBJS) / len(SUBJS)
        if ma > best_v500:
            best_v500 = ma
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep in (0, 3, 7, 11, 15, 19, epochs - 1):
            print(f"  {name} seed={seed} ep={ep:2d} ({time.time() - ep_t0:.0f}s): 4-subj V500={ma:.2%} (best {best_v500:.2%})", flush=True)

    # Free base optimizer states before per-subject FT to keep VRAM well under 12 GB
    del opt, sched
    gc.collect()
    torch.cuda.empty_cache()

    val_preds, test_preds = {}, {}
    for s in SUBJS:
        model.load_state_dict(best_sd)
        active = lambda n: not n.startswith(("tok.voxel_embs.", "tok.voxel_bias.")) or n in (
            f"tok.voxel_embs.{s - 1}",
            f"tok.voxel_bias.{s - 1}",
        )
        opt_ft = torch.optim.AdamW([p for n, p in model.named_parameters() if active(n)], lr=1e-4, weight_decay=0.01, fused=torch.cuda.is_available())
        xs, ids_s = data_p[s - 1]
        model.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            ba = val_500_acc(model(x_vals[s], s - 1, vox_drop=0.0).float(), y_vals[s])
        bs_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        for _ in range(8):
            model.train()
            for idx in torch.randperm(xs.shape[0]).split(256):
                xb = xs[idx].cuda(non_blocking=True).float()
                yb = feats_cpu[ids_s[idx]].cuda(non_blocking=True).float() - y_means[s - 1]
                n = xb.shape[0]
                perm = torch.randperm(n, device="cuda")
                lam = torch.distributions.Beta(0.15, 0.15).sample((n,)).cuda()
                xmix = lam[:, None] * xb + (1.0 - lam[:, None]) * xb[perm]
                opt_ft.zero_grad()
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    pred = model(xmix, s - 1, vox_drop=0.30).float()
                bimixco_loss(pred, yb, perm, lam, tau=0.02).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt_ft.step()
            model.eval()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                a = val_500_acc(model(x_vals[s], s - 1, vox_drop=0.0).float(), y_vals[s])
            if a > ba:
                ba = a
                bs_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(bs_sd)
        model.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            val_preds[s] = F.normalize(model(x_vals[s], s - 1, vox_drop=0.0).float(), dim=1).cpu().half()
            test_preds[s] = F.normalize(model(x_tests[s], s - 1, vox_drop=0.0).float(), dim=1).cpu().half()
        del opt_ft, bs_sd
        torch.cuda.empty_cache()

    pack = {"val": val_preds, "test": test_preds}
    torch.save(pack, out_path)
    del model, best_sd
    gc.collect()
    torch.cuda.empty_cache()
    print(f"Finished {name} seed={seed} in {time.time() - t0:.1f}s -> {out_path}", flush=True)
    return pack


def average_preds(pred_list):
    out = {"val": {}, "test": {}}
    for sp in ("val", "test"):
        for s in SUBJS:
            acc = sum(F.normalize(p[sp][s].float().reshape(-1, 12288), dim=1) for p in pred_list)
            out[sp][s] = F.normalize(acc / len(pred_list), dim=1).half().cpu()
    return out


def blend_preds(p_a, p_b, w_b):
    out = {"val": {}, "test": {}, "w_bit": float(w_b)}
    for sp in ("val", "test"):
        for s in SUBJS:
            a = F.normalize(p_a[sp][s].float().reshape(-1, 12288), dim=1)
            b = F.normalize(p_b[sp][s].float().reshape(-1, 12288), dim=1)
            out[sp][s] = F.normalize((1.0 - w_b) * a + w_b * b, dim=1).half().cpu()
    return out


@torch.no_grad()
def select_w_bit_on_val72k(p_mlp, p_bit, feats_cpu, y_means, val_u, test_ids, label="Hybrid"):
    """Select blend weight w_bit strictly on VAL-72K (500 val queries vs all 72,000 non-test images)."""
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        test_set = set(test_ids.tolist())
        gal_72k = np.array([i for i in range(73000) if i not in test_set], dtype=np.int64)
        grid = [0.00, 0.20, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.70, 1.00]
        best_w, best_acc = 0.50, -1.0
        sweep = {}
        print(f"\nSweeping {label} w_bit strictly on VAL-72K (4-subject mean, 72,000 non-test gallery):", flush=True)
        for w in grid:
            accs = []
            for s in SUBJS:
                a = F.normalize(p_mlp["val"][s].cuda().float().reshape(-1, 12288), dim=1)
                b = F.normalize(p_bit["val"][s].cuda().float().reshape(-1, 12288), dim=1)
                q = F.normalize((1.0 - w) * a + w * b, dim=1)
                m_gpu = y_means[s - 1]
                v_ids = val_u[s].cuda()
                gt = F.normalize(feats_cpu[val_u[s]].cuda().float() - m_gpu, dim=1)
                true_cos = (q * gt).sum(dim=1)
                n_gt = torch.zeros(len(v_ids), dtype=torch.long, device="cuda")
                for i0 in range(0, len(gal_72k), 4096):
                    g_idx = gal_72k[i0 : i0 + 4096]
                    g = F.normalize(feats_cpu[g_idx].cuda().float() - m_gpu, dim=1)
                    sims = q @ g.T
                    is_self = v_ids[:, None] == torch.from_numpy(g_idx).cuda()[None, :]
                    n_gt += (sims.masked_fill(is_self, -1e9) >= true_cos[:, None]).sum(dim=1)
                accs.append((n_gt == 0).float().mean().item())
            ma = float(np.mean(accs))
            sweep[w] = ma
            print(f"  w_bit={w:.2f}: VAL-72K Top-1 = {ma * 100:.2f}%", flush=True)
            if ma > best_acc:
                best_acc, best_w = ma, w
        print(f"Locked {label} w_bit = {best_w:.2f} on VAL-72K ({best_acc * 100:.2f}%)", flush=True)
        return best_w, sweep
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--mlp-runs", type=int, default=10)
    parser.add_argument("--bit-seeds", type=int, default=3)
    parser.add_argument("--epochs-mlp", type=int, default=30)
    parser.add_argument("--epochs-bit", type=int, default=24)
    parser.add_argument("--w-bit", type=float, default=None, help="Optional fixed blend weight (default: VAL-72K sweep)")
    parser.add_argument("--ablate-synth", action="store_true", help="Also run synthetic 7T fMRI ablation (512-d Forward Encoders -> MLP+Synth and BIT+Synth)")
    args = parser.parse_args()
    assert args.mlp_runs >= 1 and args.bit_seeds >= 1, "--mlp-runs and --bit-seeds must be >= 1"

    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True

    data_dir = os.path.abspath(args.data_dir)
    save_dir = join(data_dir, "models", "mimir")
    os.makedirs(save_dir, exist_ok=True)

    feats_path = join(data_dir, "features", "synclr_patch4x4_73k_feats.npy")
    if not exists(feats_path):
        raise FileNotFoundError(f"Missing {feats_path}. Run scripts/extract_features.py first.")

    data_p, x_vals, x_tests, val_u, test_ids = load_splits(data_dir)
    feats_arr = np.load(feats_path, mmap_mode="r")
    feats_cpu = torch.from_numpy(np.array(feats_arr, dtype=np.float16)).pin_memory()
    del feats_arr
    y_means = [feats_cpu[idx].float().mean(dim=0).cuda() for _, idx in data_p]
    y_vals = {s: feats_cpu[val_u[s]].cuda().float() - y_means[s - 1] for s in SUBJS}

    # 1. Mimir-MLP (10 seeded runs)
    mlp_runs = [
        train_or_load_mlp_run(r, save_dir, data_p, x_vals, x_tests, feats_cpu, y_means, y_vals, epochs=args.epochs_mlp)
        for r in range(args.mlp_runs)
    ]
    mlp_ens = average_preds(mlp_runs)
    torch.save(mlp_ens, join(save_dir, "mlp_10run_preds.pt"))

    # 2. Functional V2C clusters (strictly train-only, SynCLR-only)
    v2c_pack = build_or_load_v2c(feats_cpu, save_dir, data_p, val_u, test_ids, k_clusters=128)

    # 3. Mimir-BIT (3 seeded runs, 100% real 7T fMRI)
    bit_runs = [
        train_or_load_bit_run(
            "Mimir-BIT",
            v2c_pack,
            data_p,
            x_vals,
            x_tests,
            feats_cpu,
            y_means,
            y_vals,
            False,
            None,
            None,
            args.epochs_bit,
            seed,
            join(save_dir, f"bit_seed{seed}.pt"),
        )
        for seed in range(args.bit_seeds)
    ]
    bit_ens = average_preds(bit_runs)
    torch.save(bit_ens, join(save_dir, "bit_ens_preds.pt"))

    # 4. VAL-72K Hybrid Blend -> Mimir (plus matched 2-run hybrids: 1r MLP + 1r BIT)
    if args.w_bit is not None:
        w_bit, sweep = args.w_bit, {}
    else:
        w_bit, sweep = select_w_bit_on_val72k(mlp_ens, bit_ens, feats_cpu, y_means, val_u, test_ids, label="Mimir Hybrid")
    hybrid = blend_preds(mlp_ens, bit_ens, w_bit)
    hybrid["val72k_sweep"] = sweep
    torch.save(hybrid, join(save_dir, "mimir_hybrid_preds.pt"))
    print(f"Saved Mimir Hybrid (w_bit={w_bit:.2f}) -> {join(save_dir, 'mimir_hybrid_preds.pt')}", flush=True)

    n_pair = min(len(mlp_runs), len(bit_runs))
    w_2r, _ = select_w_bit_on_val72k(mlp_runs[0], bit_runs[0], feats_cpu, y_means, val_u, test_ids, label="2-run Hybrid")
    for seed in range(n_pair):
        torch.save(blend_preds(mlp_runs[seed], bit_runs[seed], w_2r), join(save_dir, f"hybrid_2run_seed{seed}.pt"))
    print(f"Saved {n_pair} matched 2-run Hybrid seeds (w_bit={w_2r:.2f}).", flush=True)

    # 5. Optional synthetic 7T fMRI ablation (standalone 512-d Forward Brain Encoders)
    if args.ablate_synth:
        enc_pack = build_or_load_forward_encoders(feats_cpu, save_dir, data_p, val_u, test_ids)
        enc_gpu = (enc_pack["F_enc"].cuda(), [w.cuda() for w in enc_pack["W_list"]], [sg.cuda() for sg in enc_pack["sigma_list"]])
        synth_cpu = torch.from_numpy(enc_pack["synth_pool"])

        bit_syn_runs = [
            train_or_load_bit_run(
                "Mimir-BIT + Synth",
                v2c_pack,
                data_p,
                x_vals,
                x_tests,
                feats_cpu,
                y_means,
                y_vals,
                True,
                enc_gpu,
                synth_cpu,
                args.epochs_bit,
                seed,
                join(save_dir, f"bit_synth_seed{seed}.pt"),
            )
            for seed in range(args.bit_seeds)
        ]
        bit_syn_ens = average_preds(bit_syn_runs)
        torch.save(bit_syn_ens, join(save_dir, "bit_synth_ens_preds.pt"))
        w_syn, sw_syn = select_w_bit_on_val72k(mlp_ens, bit_syn_ens, feats_cpu, y_means, val_u, test_ids, label="Synth Hybrid")
        hyb_syn = blend_preds(mlp_ens, bit_syn_ens, w_syn)
        hyb_syn["val72k_sweep"] = sw_syn
        torch.save(hyb_syn, join(save_dir, "mimir_hybrid_synth_preds.pt"))
        print(f"Saved Synth Hybrid (w_bit={w_syn:.2f}) -> {join(save_dir, 'mimir_hybrid_synth_preds.pt')}", flush=True)

        mlp_syn_runs = [
            train_or_load_mlp_run(
                seed,
                save_dir,
                data_p,
                x_vals,
                x_tests,
                feats_cpu,
                y_means,
                y_vals,
                epochs=args.epochs_mlp,
                use_synth=True,
                enc_gpu=enc_gpu,
                synth_cpu=synth_cpu,
            )
            for seed in range(args.bit_seeds)
        ]
        torch.save(average_preds(mlp_syn_runs), join(save_dir, "mlp_synth_ens_preds.pt"))


if __name__ == "__main__":
    main()
