# Mimir: Reading What the Brain Sees (from 7T fMRI)

I built Mimir to test whether one person with a single consumer GPU can match and surpass [MindEye2](https://arxiv.org/abs/2403.11207) on brain-to-image retrieval, without an 8x A100 cluster, synthetic data tricks, or a generative diffusion stack.

Everything here is trained from scratch on real 7T fMRI from the [Natural Scenes Dataset](https://naturalscenesdataset.org/) (NSD) in a single standalone codebase. Mimir decodes visual-cortex activity into **4x4 spatial patch tokens** from frozen [DreamSim-SynCLR](https://dreamsim-nights.github.io/) (`16 x 768 = 12,288` dimensions) using two complementary neural architectures trained across all 8 NSD subjects with BiMixCo (`tau = 0.02`):

1. **`Mimir-MLP`**: a lightweight per-subject linear adapter + 2-layer shared MLP (~3.6 min per run on one RTX 5070).
2. **`Mimir-BIT`**: a Brain-Interaction Transformer (inspired by [Brain-IT](https://arxiv.org/abs/2510.25976)) that groups voxels across all 8 brains into `K = 128` shared functional clusters (`V2C`, covering 97.4% to 99.9% of visual cortex in scored subjects) and cross-attends into the 16 spatial patch queries (~27 min per run).

- **Single model (no ensemble, 3 seeds):** A single `Mimir-BIT` run reaches **98.78 +/- 0.09% image / 99.06 +/- 0.06% brain** on standard 300-way retrieval (+0.48pp image / +0.26pp brain over MindEye2's 98.3% / 98.8% across every seed) and **79.52 +/- 1.24%** at 73,000-way (+4.62pp over a single `Mimir-MLP`).
- **Mimir Hybrid (`10r MLP + 3r BIT`, plain cosine, `w_bit = 0.50` locked on validation):** Blending the two architectures pushes 300-way to **99.43% / 99.58%**, 1,000-way to **98.62% / 98.97%**, and **73,000-way retrieval (all 73,000 NSD scenes at once)** to **86.90%** (**+4.43pp**, 95% CI `[+3.62, +5.28]` over 10-run MLP; **+2.90pp**, 95% CI `[+2.05, +3.75]` over 3-run BIT), with **95.40%** Top-1 on Subject 1 (Mean Rank **1.30 out of 73,000**).
- **2 models beat 10:** Even a minimal 2-run hybrid (`1r MLP + 1r BIT`, `w_bit = 0.60`, 3 matched seeds) reaches **84.52 +/- 0.51%** at 73,000-way, beating the 10-run MLP ensemble (`82.47%`) by **+2.05pp**.

---

## Results

Top-1 retrieval evaluated on the 1,000 shared NSD test images (`new_test`, 3 repeats averaged) across subjects 1, 2, 5, and 7 using plain cosine similarity (200 random 300-way draws matching MindEye2's protocol, plus exact 1,000-way and full 73,000-way ranking with pessimistic tie-handling):

- **Image retrieval:** brain scan in -> find the exact image the person saw.
- **Brain retrieval:** image in -> find the exact brain scan it evoked.

| Model | Image / Brain (300-way) | Image / Brain (1,000-way) | **73,000-way Top-1 (All NSD)** | Mean Rank (73k) | Compute (1x RTX 5070 12 GB) |
|---|---|---|---|---|---|
| MindEye2 *(single model, no ensemble)* | 98.3% / 98.8% | - | - | - | 8x A100 80 GB, 150 epochs |
| `Mimir-MLP`, 1 run *(mean +/- sample std, 10 seeds)* | 98.47 +/- 0.11% / 98.72 +/- 0.09% | 96.39 +/- 0.22% / 97.03 +/- 0.17% | 74.90 +/- 0.62% | 7.59 +/- 1.07 | ~3.6 min / run |
| **`Mimir-BIT`, 1 run *(mean +/- sample std, 3 seeds)*** | **98.78 +/- 0.09% / 99.06 +/- 0.06%** | **97.16 +/- 0.05% / 97.85 +/- 0.11%** | **79.52 +/- 1.24%** | **5.14 +/- 0.94** | ~27 min / run |
| `Mimir-MLP`, 10 runs | 99.18% / 99.37% | 97.90% / 98.50% | 82.47% | 3.98 | ~36 min total |
| `Mimir-BIT`, 3 runs | 99.10% / 99.34% | 97.75% / 98.23% | 84.00% *(+1.52pp)* | 3.46 | ~81 min total |
| 2-run Hybrid *(1r MLP + 1r BIT, `w_bit = 0.60`, 3 seeds)* | 99.22 +/- 0.09% / 99.39 +/- 0.06% | 98.12 +/- 0.24% / 98.48 +/- 0.11% | 84.52 +/- 0.51% | 3.42 +/- 0.74 | ~31 min (2 models) |
| **`Mimir` (`10r MLP + 3r BIT`, VAL-locked `w_bit = 0.50`)** | **99.43% / 99.58%** | **98.62% / 98.97%** | **86.90%** *(+4.43pp)* | **2.53** | ~2 hours total |

### Per-subject breakdown (`Mimir` vs. `Mimir-MLP` 10-run baseline)

| Subject | Voxels (`nsdgeneral`) | 300-way Image / Brain | 1,000-way Image / Brain | **73,000-way Top-1 (MLP -> Mimir)** | **73k Top-5 / Mean Rank** |
|---|---|---|---|---|---|
| 1 | 15,724 | 99.84% / 99.92% | 99.70% / 99.80% | 91.50% -> **95.40%** *(+3.90pp)* | 99.60% / **1.30** |
| 2 | 14,278 | 99.95% / 99.86% | 99.80% / 99.60% | 89.20% -> **92.90%** *(+3.70pp)* | 98.90% / **1.19** |
| 5 | 13,039 | 99.36% / 99.70% | 98.30% / 99.10% | 77.00% -> **80.70%** *(+3.70pp)* | 96.50% / **2.23** |
| 7 | 12,682 | 98.60% / 98.83% | 96.70% / 97.40% | 72.20% -> **78.60%** *(+6.40pp)* | 92.20% / **5.42** |
| **Mean** | - | **99.43% / 99.58%** | **98.62% / 98.97%** | 82.47% -> **86.90%** *(+4.43pp)* | **96.80% / 2.53** |

Even when searching across **all 73,000 MS-COCO scenes in NSD at once** (73x larger than the full test set and 243x larger than the standard 300-way benchmark), Subject 1 lands on the exact scene at **Rank #1 95.40% of the time** (99.60% Top-5, Mean Rank **1.30**), and Subject 7, the noisiest subject, gets the largest improvement (**+6.40pp** at 73,000-way, cutting Mean Rank from `9.83` down to `5.42`).

---

## Gallery-Scaling Stress Test (1,000-way to 73,000-way)

Standard 300-way retrieval saturates above 99%, leaving almost no room to separate genuine architectural improvements from noise. To remove ceiling effects, I evaluate the exact same 1,000 held-out test scans against galleries scaling from **1,000** up to all **73,000 NSD scenes**, comparing **64,000-way (not seen by that subject)** against **73,000-way (including that subject's ~9,000 training/val scenes)** to check whether a subject's own training scans act as memorization attractors:

![Gallery Scaling Stress Test 1k to 73,000-way](assets/scaling_73k.png)

| Gallery Size | `Mimir-MLP` (10r) | `Mimir-BIT` (3r) | **`Mimir` Hybrid** | Gain vs. MLP | `Mimir` Top-5 | `Mimir` Mean Rank |
|---|---:|---:|---:|---:|---:|---:|
| 1,000-way (all test) | 97.90% | 97.75% | **98.62%** | +0.72pp | 99.95% | 1.03 |
| 5,000-way | 95.28% | 95.35% | **97.00%** | +1.72pp | 99.60% | 1.10 |
| 10,000-way | 93.10% | 93.60% | **95.58%** | +2.48pp | 99.40% | 1.20 |
| 30,000-way | 88.15% | 89.58% | **91.70%** | +3.55pp | 98.60% | 1.61 |
| 64,000-way *(not seen by target subject)* | 83.25% | 84.87% | **87.62%** | +4.37pp | 97.20% | 2.34 |
| **73,000-way *(all NSD incl. own train)*** | 82.47% | 84.00% | **86.90%** | **+4.43pp** | **96.80%** | **2.53** |

- **Cluster paired bootstrap 95% CIs at 73,000-way** (resampling the 1,000 shared test images across all 4 subjects to account for cross-subject correlation):
  - `Mimir` vs. `Mimir-MLP (10 runs)`: **+4.43pp `[+3.62, +5.28]`** (MRR `0.8797 -> 0.9126`, true cosine `0.2167 -> 0.2654`).
  - `Mimir` vs. `Mimir-BIT (3 runs)`: **+2.90pp `[+2.05, +3.75]`**.
  - `Mimir-BIT (3 runs)` vs. `Mimir-MLP (10 runs)`: **+1.52pp `[+0.37, +2.65]`**.
  - `2-run Hybrid` vs. `Mimir-MLP (10 runs)` (seed 0): **+2.38pp `[+1.40, +3.35]`**.
  - `1-run Mimir-BIT` vs. `1-run Mimir-MLP` (seed 0): **+5.68pp `[+4.17, +7.15]`**.
- **Low subject-memorization drop:** Adding each subject's ~9,000 seen training/val images to the 64,000-way gallery reduces Top-1 by only **-0.72pp** (`87.62% -> 86.90%`), matching normal distractor scaling rather than pulling test scans toward memorized training scenes.

![Mimir 73,000-way retrieval from fMRI](assets/retrieval_grid.png)

---

## How It Works

Both architectures decode the same train-mean-centered `nsdgeneral` visual-cortex betas (12,682 to 15,724 voxels in scored subjects; all 8 NSD subjects train the shared weights) into the same **4x4 DreamSim-SynCLR** spatial patch target (`16 x 768 = 12,288` dimensions) using symmetric BiMixCo contrastive loss (`lambda ~ Beta(0.15, 0.15)`, `tau = 0.02`, voxel dropout `0.30`, batch size `256`, `bf16` autocast, 4-subject 500-way validation early stopping, and 8-epoch per-subject fine-tuning at `lr = 1e-4`).

```mermaid
flowchart LR
    X["7T fMRI Trial<br/>12.7k-15.7k visual-cortex voxels<br/>(train-mean centered, drop 0.30)"]

    subgraph MLP["Mimir-MLP (10 runs)"]
        A1["Per-Subject Linear Adapter<br/>Linear(n_voxels -> 1024)"] --> A2["Shared 2-Layer Head<br/>1024 -> 1024 -> ReLU -> 12,288"]
    end

    subgraph BIT["Mimir-BIT (3 runs)"]
        B1["Functional V2C Tokenizer<br/>K=128 shared clusters (M=384)<br/>attention-pooled -> 128 x 384"] --> B2["4-Layer Cross-Attention<br/>Self-Attn (brain) + Cross-Attn<br/>into 16 spatial queries -> 16 x 768"]
    end

    X --> A1
    X --> B1
    A2 --> H["VAL-72K Hybrid Blend<br/>w_bit = 0.50 (L2-normed)"]
    B2 --> H

    I["Stimulus Image (224x224)"] --> E["Frozen DreamSim-SynCLR ViT-B/16<br/>block 11 patches -> 4x4 pool<br/>L2-norm/patch -> 12,288-d"]
    H <--> L["Symmetric BiMixCo Loss (tau = 0.02)<br/>Plain Cosine Retrieval"]
    E <--> L
```

1. **Human-aligned 4x4 patch targets:** Frozen [DreamSim](https://dreamsim-nights.github.io/) (`synclr_vitb16`, LoRA-tuned on human perceptual similarity judgments). Rather than collapsing an image to one 768-d `[CLS]` vector, I keep the 14x14 block-11 patch grid, average-pool to 4x4, L2-normalize each of the 16 tokens, and flatten into 12,288 dimensions. Both fMRI inputs and target vectors subtract only each subject's training-split mean.
2. **`Mimir-MLP` (flat dense projection):** One linear adapter per subject (`n_voxels -> 1024`) into a shared 2-layer head (`1024 -> 1024 -> ReLU -> 12,288`), trained for 30 epochs (`lr 1e-3 -> 1e-5` cosine, `wd = 0.01`) + 8-epoch per-subject fine-tuning (`lr = 1e-4`). Keeping the adapter-to-shared transition purely linear lets each brain align into a shared linear subspace before the ReLU.
3. **`Mimir-BIT` (functional tokenization + cross-attention):** Using only training trials and a non-val/test 64-d PCA of `4x4 SynCLR` features (70,000 scenes, zero val/test overlap enforced with `assert` checks), each voxel's tuning profile across all 8 subjects is clustered via spherical k-means into `K = 128` shared functional clusters (`V2C`, capped at `M = 384` voxels/cluster, covering 97.35% to 99.91% of scored subjects' voxels). A learned attention-pooling tokenizer builds 128 brain tokens (`D = 384`), which pass through 4 layers of brain self-attention and cross-attention (`heads = 6, ff_mult = 3, drop = 0.1`) into 16 learned spatial patch queries (`16 x 768 = 12,288`), trained for 24 epochs (`lr 5e-4 -> 1e-5`, `grad_clip = 1.0`) + 8-epoch per-subject fine-tuning (`lr = 1e-4`).
4. **Why the hybrid wins (`+4.43pp` over MLP, `+2.90pp` over BIT):** `Mimir-MLP` acts as a dense global voxel projection, while `Mimir-BIT` routes functionally clustered cortical populations into explicit spatial patch queries. Blending their unit-normalized predictions with `w_bit = 0.50` (chosen strictly on `VAL-72K`, where `w_bit = 0.00` scores `83.05%`, `w_bit = 1.00` scores `84.05%`, and `w_bit = 0.50` jumps to `87.40%`) captures strong architectural complementarity.

---

## Key Findings & Ablations

### 1. Component & Synthetic-fMRI Ablation (2x2 Factorial, Multi-Seed)

I also tested augmenting training with synthetic 7T fMRI generated on-the-fly from a standalone 512-d SVD-Ridge Forward Brain Encoder (`Image -> fMRI`) across all ~70,000 non-val/test NSD scenes (1 synthetic batch per real batch, `noise_scale ~ U(1.10, 1.65)`, reproducible via `--ablate-synth`). Testing all four cells across multiple seeds revealed a clear negative result for standalone linear-encoder synthetic fMRI:

| Architecture | Training Data | 300-way Image / Brain | 1,000-way Image / Brain | **73,000-way Top-1** | Delta vs. Real-Only |
|---|---|---|---|---|---|
| `Mimir-MLP` (1 run, 10 seeds) | Real 7T fMRI only | 98.47 +/- 0.11% / 98.72 +/- 0.09% | 96.39 +/- 0.22% / 97.03 +/- 0.17% | 74.90 +/- 0.62% | baseline |
| `Mimir-MLP + Synth` (1 run, 3 seeds) | Real + 512-d linear synth | 98.35 +/- 0.12% / 98.49 +/- 0.08% | 96.17 +/- 0.22% / 96.65 +/- 0.20% | 73.57 +/- 1.10% | -1.33pp |
| `Mimir-BIT` (1 run, 3 seeds) | **Real 7T fMRI only** | **98.78 +/- 0.09% / 99.06 +/- 0.06%** | **97.16 +/- 0.05% / 97.85 +/- 0.11%** | **79.52 +/- 1.24%** | **+4.62pp vs. MLP** |
| `Mimir-BIT + Synth` (1 run, 3 seeds) | Real + 512-d linear synth | 98.54 +/- 0.13% / 98.83 +/- 0.06% | 96.43 +/- 0.25% / 97.33 +/- 0.23% | 76.32 +/- 1.30% | -3.20pp |
| `10r MLP + 3r BIT + Synth` (VAL `w_bit = 0.50`) | Hybrid w/ synth BIT | 99.41% / 99.48% | 98.47% / 98.70% | 86.08% | -0.82pp vs. Real Hybrid |
| **`Mimir` (`10r MLP + 3r BIT`, VAL `w_bit = 0.50`)** | **Real 7T fMRI only** | **99.43% / 99.58%** | **98.62% / 98.97%** | **86.90%** | **best (2x faster)** |

A linear forward encoder built on the target embedding space produces low-rank synthetic scans with isotropic Gaussian residual noise rather than spatially correlated 7T cortical noise, hurting both architectures consistently across seeds. Dropping synthetic fMRI made Mimir simpler, 2x faster to train, completely free of non-target scene exposure, and **+0.82pp stronger** at 73,000-way (`86.90%` vs `86.08%`).

### 2. Core Design Lessons (from Validation Ablations)

1. **Human-aligned vision targets beat standard backbones by >25pp:** In a 13-backbone ridge sweep on Subject 1 validation (mean 300-way), `DreamSim-SynCLR` (**81.4%**) and `DreamSim` (**79.6%**) far outperformed `SigLIP2` (**55.2%**), `OpenCLIP ViT-H/14` (**55.0%**), `CLIP ViT-L/14` (**46.2%**), `DINOv2` (**27.4%**), and `MAE` (**15.9%**). Comparing `DINO` (**63.4%**) vs. `DreamSim-DINO` (**74.1%**) isolated a +10.7pp jump from human-similarity LoRA tuning alone.
2. **Spatial resolution peaks at 4x4:** Moving from one 768-d `[CLS]` vector to a 4x4 patch grid gave the biggest single target-space jump (+3.29pp on val). Testing 2x2 dropped -3.27pp and 7x7 flattened out (-0.05pp).
3. **Contrastive temperature must scale down with target dimension:** Re-tuning `tau` from `0.05` (good for 768-d) down to **`0.02`** for 12,288-d patches cut off-diagonal cosine std from `0.079` to `0.051` and added **+2.72pp** on `Val-Hard` (mean of 2,500-way image + 500-way brain retrieval).
4. **Early-stop on retrieval, not cross-entropy:** At `tau = 0.02`, validation cross-entropy hit its minimum near epoch 12 due to logit overconfidence while actual 500-way retrieval kept climbing past epoch 24. Early-stopping directly on 500-way retrieval with a cosine LR schedule added **+0.60pp** on `Val-Hard` (+1.15pp on unseen 2,500-way distractors).
5. **Simpler MLP head beat deeper/normed variants:** Adding `GELU` right after the subject adapter dropped `Val-Hard` by **-2.47pp**, and replacing the shared linear layer with a wider `LayerNorm + GELU` head dropped **~-3.5pp**.

<details>
<summary>Show all 21 earlier validation ablations (paired bootstrap 95% CIs on Val / Val-Hard)</summary>

| Change | Val gain (95% CI) | Kept? |
|---|---|---|
| Ridge regression -> contrastive linear -> 8-subject MLP | 81.4 -> 90.3 -> 95.9 | yes |
| **Patch tokens (4x4) instead of one `[CLS]` vector** | **+3.29 [+2.22, +4.55]** | **yes** |
| **Temperature `tau = 0.02` instead of `0.05`** (`Val-Hard`, 3 runs) | **+2.72 [+2.13, +3.38]** | **yes** |
| **Early-stop on 500-way retrieval + 30-ep cosine LR** (on top of `tau = 0.02`) | **+0.60 [+0.22, +0.98]** | **yes** |
| Per-subject fine-tune (pooled over 4 subjects) | +0.30 [+0.14, +0.46] | yes |
| CSLS, `k = 3` (inductive hubness post-processing) | +1.80 [+1.18, +2.49] | no (kept plain cosine) |
| LR schedule (OneCycle, 12 epochs, `tau = 0.05`) | +0.10 [-0.51, +0.80] | no |
| SoftCLIP phase after MixCo | -0.88 [-1.58, -0.15] | no |
| Same-image repeat mixup | -0.32 [-0.84, +0.23] | no |
| Extra negatives from all train images | -0.35 [-1.07, +0.45] | no |
| + DreamSim fusion on top of patch tokens | +0.11 [-0.19, +0.48] | no |
| + CLIP ViT-H/14 patch tokens fusion | +0.13 [-0.16, +0.43] | no |
| Residual trunk (2 blocks, `H = 1024`) | +0.14 [-0.10, +0.37] | no |
| Unique-image batches (no repeat negatives, `Val-Hard`) | +0.22 [-0.22, +0.72] | no |
| Per-token L2 normalization (`Val-Hard`) | -0.08 [-0.50, +0.35] | no |
| Weight EMA (`Val-Hard`) | -0.40 [-0.90, +0.05] | no |
| Grid 2x2 / 7x7 vs 4x4 (`Val-Hard`) | -3.27 [-4.02, -2.50] / -0.05 [-0.58, +0.45] | no (4x4 is peak) |
| Multi-layer `[block 8, block 11]` + unique-image batches (`Val-Hard`) | +0.22 [-0.15, +0.63] | no (kept simpler b11) |
| GELU right after adapter (`Val-Hard`) | -2.47 [-3.15, -1.80] | no |
| Wider 1-layer head (`H = 2048`, LayerNorm + GELU, shared linear dropped) | ~-3.5 (2 seeds) | no |
| Direct cosine loss (`aux_cos`, `tau = 0.05`) / SigLIP loss | -0.33 [-0.72, +0.08] / collapsed | no |

</details>

---

## Honest Notes & Limitations

- **Zero test leakage, shared validation split:** Across all 8 NSD subjects, the subject-specific splits are mutually disjoint: `67,566` unique training scenes plus `2,000` held-out validation scenes (500 per scored subject) = `69,566` viewed non-test scenes (with `2,434` unviewed scenes making up the rest of the 72,000 non-test NSD images), and zero overlap with the 1,000 shared test images. Every centering mean, `V2C` PCA, cluster assignment, and forward encoder excludes all val and test IDs (enforced by `assert` checks in `scripts/train.py`). Note that `val_u` (500 val images per scored subject) is reused for both early stopping and choosing `w_bit` on `VAL-72K`.
- **Meaning of "64,000-way (not seen by target subject)":** Those distractors were never viewed by the target subject being evaluated, though most were viewed by the other 7 NSD subjects while training the shared weights (`67,566` of the 72,000 non-test NSD scenes appear in some subject's post-val training split).
- **Test set usage during earlier MLP exploration:** Every design choice was gated on validation data, though the test set was scored at historical milestones during initial MLP development (which motivated 4-subject early stopping and per-subject fine-tuning). All final `Mimir-BIT`, hybrid, and synthetic-fMRI decisions were selected strictly on `VAL-72K` before scoring test.
- **Different target space & task scope vs. MindEye2:** MindEye2 maps fMRI to OpenCLIP ViT-bigG/14 because it also drives image reconstruction through a diffusion model. Mimir is retrieval-only and uses DreamSim-SynCLR 4x4 patches chosen specifically for retrieval. The NSD split and 300-way retrieval protocol are identical, so the comparison is close rather than exact.
- **Subject 7 remains the hardest:** Matching MindEye2 and NSD's lower SNR on Subject 7 (`98.60% / 98.83%` at 300-way, `78.60%` at 73,000-way), though Subject 7 benefits the most from `Mimir-BIT` (`+6.40pp` at 73k).

---

## Reproduce

1. **Get access to NSD:** Accept the [NSD terms of use](https://naturalscenesdataset.org/). Raw NSD data is not included in this repository.
2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
   *(Install CUDA `torch` and `torchvision` together first from the PyTorch index so `dreamsim` does not pull a CPU wheel, see [requirements.txt](requirements.txt).)*
3. **Download NSD betas, trials, and 224x224 COCO images** (~60 to 100 GB disk with caches):
   ```bash
   python scripts/download_subjects.py
   ```
4. **Build per-subject trial tables** (`data/subjects/subj0X/trials.csv`):
   ```bash
   python scripts/build_trials.py
   ```
5. **Extract 4x4 DreamSim-SynCLR patch features** (`data/features/synclr_patch4x4_73k_feats.npy`, ~1.8 GB):
   ```bash
   python scripts/extract_features.py --data-dir data
   ```
6. **Train Mimir** (10-run `Mimir-MLP`, train-only `V2C K=128`, 3-seed `Mimir-BIT`, and `VAL-72K` hybrid blend; ~2 hours total on one RTX 5070 12 GB, automatically resumes from saved checkpoints; add `--ablate-synth` to also reproduce the synthetic-fMRI ablation):
   ```bash
   python scripts/train.py --data-dir data
   ```
7. **Evaluate from 300-way to 73,000-way** (with cluster paired bootstrap 95% CI against `Mimir-MLP`):
   ```bash
   python scripts/evaluate.py --data-dir data \
     --preds data/models/mimir/mimir_hybrid_preds.pt \
     --baseline data/models/mimir/mlp_10run_preds.pt
   ```
   To report exact multi-seed `mean +/- std` for single-model `Mimir-BIT`:
   ```bash
   python scripts/evaluate.py --data-dir data \
     --preds data/models/mimir/bit_seed0.pt data/models/mimir/bit_seed1.pt data/models/mimir/bit_seed2.pt
   ```

All paths are relative to the repo root. Tested on one NVIDIA RTX 5070 (12 GB VRAM).

## Repo Layout

```
scripts/
  download_subjects.py   NSD subject betas, trials, and 224x224 COCO download
  build_trials.py        per-subject trial table builder
  extract_features.py    4x4 DreamSim-SynCLR patch feature extractor (73k x 12,288)
  train.py               standalone Mimir training (Mimir-MLP, V2C, Mimir-BIT, VAL-72K hybrid)
  evaluate.py            300-way to 73,000-way scaling eval, multi-seed stats, paired bootstrap CIs
assets/
  scaling_73k.png        1k to 73,000-way scaling curves and per-subject 73k breakdown
  retrieval_grid.png     Subject 1 73,000-way qualitative retrieval hits and near-misses
requirements.txt         minimal dependencies
```

## Credits

- **Data:** [Natural Scenes Dataset](https://naturalscenesdataset.org/) (Allen et al., 2022), packaged by [MindEye2](https://github.com/MedARC-AI/MindEyeV2) (Scotti et al., 2024).
- **Architecture inspiration:** [MindEye2](https://arxiv.org/abs/2403.11207) (multi-subject linear adapters + BiMixCo) and [Brain-IT](https://arxiv.org/abs/2510.25976) (functional voxel clustering + Brain-Interaction Transformer).
- **Image features:** [DreamSim](https://github.com/ssundaram21/dreamsim) (Fu et al., 2023).
- **Stimulus images:** [MS-COCO](https://cocodataset.org/).

*El Psy Kongroo.*
