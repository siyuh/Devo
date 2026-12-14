"""
This code is adapted from openai's guided-diffusion models and Konpat's diffae model:
https://github.com/openai/guided-diffusion
"""
import copy
import functools
import os
from devo.latent import get_codec

import torch as th
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel.distributed import DistributedDataParallel as DDP
from torch.optim import AdamW

from .helper import dist_util, logger
from .helper.fp16_util import MixedPrecisionTrainer
from .helper.nn import update_ema
from .helper.resample import LossAwareSampler, UniformSampler
import matplotlib.pyplot as plt
import numpy as np
from torch.utils.data import ConcatDataset,Dataset, DataLoader

INITIAL_LOG_LOSS_SCALE = 20.0

import geomloss
from .dataset import get_multi_zarr_dataloader,get_mixed_zarr_dataloader

sinkhorn_loss = geomloss.SamplesLoss("sinkhorn", p=2, blur=0.05).to('cuda')


import torch
from torch.nn.functional import pad

def plot_loss(losses,args_train):
    # Convert losses to a numpy array
    losses_np = np.array([i.detach().cpu().numpy() for i in losses])

    # Define the window size for the moving average
    window_size = int(args_train['lr_anneal_steps']/1000)+1  # You can adjust this value based on your preference

    # Calculate the moving average (mean of the windowed losses)
    windowed_mean_loss = np.convolve(losses_np, np.ones(window_size) / window_size, mode='valid')

    # Adjust the x-axis values for the windowed mean loss
    x_vals = np.linspace(0, args_train['lr_anneal_steps']-1, len(losses_np))
    windowed_x_vals = x_vals[window_size - 1:]  # Adjust to match the length of the windowed_mean_loss

    # Plotting
    fig,ax = plt.subplots(figsize=(4.5, 3.4), dpi=800)
    plt.plot(x_vals, losses_np, label='Training Loss', alpha=0.2)
    plt.plot(windowed_x_vals, windowed_mean_loss, label='Windowed Mean Loss', color='r', linewidth=1)

    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.title('Training Loss')
    plt.legend()
    plt.grid(True)
    fig.savefig(args_train['resume_checkpoint']+'/loss_plot.pdf', transparent=True)
    
    
def concat_prev_curr(cond):
    if cond.ndim == 2:
        cond = cond.unsqueeze(-1)
    prev = cond[:, :-1, :]
    curr = cond[:, 1:, :]
    return torch.cat([prev, curr], dim=-1).reshape(-1, cond.shape[-1] * 2)


def _energy_distance(P, Q, eps=1e-8):
    """Energy distance E(P,Q) = 2*E[||p-q||] - E[||p-p'||] - E[||q-q'||].
    Uses matmul-based pairwise norms (not torch.cdist) to avoid the
    NaN-gradient at zero self-distance. P: [n,D], Q: [m,D]."""
    if P.shape[0] < 2 or Q.shape[0] < 2:
        return torch.tensor(0.0, device=P.device, dtype=P.dtype)
    P_sq = (P * P).sum(dim=-1, keepdim=True)            # [n, 1]
    Q_sq = (Q * Q).sum(dim=-1, keepdim=True)            # [m, 1]
    Dpq2 = (P_sq + Q_sq.T - 2.0 * (P @ Q.T)).clamp(min=0.0)
    Dpp2 = (P_sq + P_sq.T - 2.0 * (P @ P.T)).clamp(min=0.0)
    Dqq2 = (Q_sq + Q_sq.T - 2.0 * (Q @ Q.T)).clamp(min=0.0)
    Dpq = (Dpq2 + eps).sqrt()
    Dpp = (Dpp2 + eps).sqrt()
    Dqq = (Dqq2 + eps).sqrt()
    n = P.shape[0]; m = Q.shape[0]
    e_pp = (Dpp.sum() - Dpp.diagonal().sum()) / (n * (n - 1))
    e_qq = (Dqq.sum() - Dqq.diagonal().sum()) / (m * (m - 1))
    e_pq = Dpq.mean()
    return 2.0 * e_pq - e_pp - e_qq


def _ccc_per_gene(P, R, eps=1e-6):
    """Concordance correlation coefficient per gene, averaged.
    CCC = 2*cov / (var_p + var_r + (mu_p - mu_r)^2).
    P, R: [N, G]. Returns mean(CCC) across genes — scalar in [-1, 1]."""
    mu_p = P.mean(dim=0); mu_r = R.mean(dim=0)
    P_c = P - mu_p; R_c = R - mu_r
    cov = (P_c * R_c).mean(dim=0)
    var_p = P_c.pow(2).mean(dim=0)
    var_r = R_c.pow(2).mean(dim=0)
    ccc = 2.0 * cov / (var_p + var_r + (mu_p - mu_r).pow(2) + eps)
    return ccc.mean()


def _xcell_loss_components(pred, real, src, i_idx, j_idx, valid,
                            min_cells=20, max_cells_per_bucket=256,
                            want_mmd=True, want_pseudobulk=True,
                            want_magnitude=True, want_ccc=True):
    """X-Cell-style population loss components.

    Bucketing:
      - MMD: by target stage j only — larger buckets, robust energy distance.
        Source-content-agnostic, so works with gensrc replacement.
      - Pseudobulk MSE + magnitude penalty: by (i, j) pair — Δμ direction
        only makes sense relative to a specific source set.
    CCC is computed globally across all valid cells (single scalar).

    Args:
      pred, real, src: [N, D] flattened predicted/real target/source cells.
      i_idx, j_idx:    [N] integer source/target stage indices.
      valid:           [N] bool mask of valid (non-padded) cells.
    Returns dict with keys mmd, pseudobulk, magnitude, ccc — all scalar
    tensors (0.0 if disabled or no valid buckets).
    """
    device = pred.device
    zero = torch.tensor(0.0, device=device, dtype=pred.dtype)
    out = {'mmd': zero, 'pseudobulk': zero, 'magnitude': zero, 'ccc': zero,
           'n_mmd_buckets': 0, 'n_pair_buckets': 0}
    if valid.sum().item() < min_cells:
        return out

    p_v = pred[valid]; r_v = real[valid]; s_v = src[valid]
    i_v = i_idx[valid]; j_v = j_idx[valid]

    # --- MMD by target stage j ---
    if want_mmd:
        mmd_sum = zero; n_mmd = 0
        for j_val in torch.unique(j_v).tolist():
            mask = (j_v == j_val)
            n_b = int(mask.sum().item())
            if n_b < min_cells:
                continue
            p_b = p_v[mask]; r_b = r_v[mask]
            if n_b > max_cells_per_bucket:
                idx = torch.randperm(n_b, device=device)[:max_cells_per_bucket]
                p_b = p_b[idx]
                # Independent subsample for real, same size — energy distance
                # doesn't require paired samples.
                idx2 = torch.randperm(n_b, device=device)[:max_cells_per_bucket]
                r_b = r_b[idx2]
            mmd_sum = mmd_sum + _energy_distance(p_b, r_b)
            n_mmd += 1
        if n_mmd > 0:
            out['mmd'] = mmd_sum / n_mmd
            out['n_mmd_buckets'] = n_mmd

    # --- Pseudobulk MSE + magnitude penalty by (i, j) pair ---
    if want_pseudobulk or want_magnitude:
        pb_sum = zero; mag_sum = zero; n_pair = 0
        # Encode (i, j) as a single integer key for grouping.
        T_max = int(j_v.max().item()) + 1
        keys = i_v * T_max + j_v
        for key_val in torch.unique(keys).tolist():
            mask = (keys == key_val)
            if int(mask.sum().item()) < min_cells:
                continue
            mu_pred = p_v[mask].mean(dim=0)
            mu_real = r_v[mask].mean(dim=0)
            mu_src = s_v[mask].mean(dim=0)
            delta_pred = mu_pred - mu_src
            delta_real = mu_real - mu_src
            if want_pseudobulk:
                pb_sum = pb_sum + F.mse_loss(delta_pred, delta_real)
            if want_magnitude:
                # Log-ratio magnitude penalty: symmetric in over/under-
                # prediction and bounded under early-training noise. The
                # X-Cell paper uses (1 - ρ)² where ρ = ||Δμ̂||/||Δμ||, but
                # at init x_pred_denoised is near-noise so Δμ̂ can be 1e6×
                # larger than Δμ, blowing the loss to 1e13. Log keeps
                # gradient finite.
                log_p = torch.log(delta_pred.norm() + 1e-3)
                log_r = torch.log(delta_real.norm() + 1e-3)
                mag_sum = mag_sum + (log_p - log_r).pow(2)
            n_pair += 1
        if n_pair > 0:
            if want_pseudobulk:
                out['pseudobulk'] = pb_sum / n_pair
            if want_magnitude:
                out['magnitude'] = mag_sum / n_pair
            out['n_pair_buckets'] = n_pair

    # --- Per-gene CCC across all valid cells ---
    if want_ccc:
        out['ccc'] = 1.0 - _ccc_per_gene(p_v, r_v)

    return out


def log_zinb_positive(x, mu, theta, pi, eps=1e-8):
    """ZINB log-likelihood per-element. Ported from scvi-tools.

    x:     (..., G) observed counts (non-negative float)
    mu:    (..., G) NB mean (>0)
    theta: (G,) or (..., G) NB inverse-dispersion (>0)
    pi:    (G,) or (..., G) zero-inflation logit (real-valued)
    Returns log-prob (..., G).
    """
    if theta.dim() == 1:
        theta = theta.view(*([1] * (x.dim() - 1)), theta.size(0))
    if pi.dim() == 1:
        pi = pi.view(*([1] * (x.dim() - 1)), pi.size(0))

    softplus_pi = F.softplus(-pi)
    log_theta_eps = th.log(theta + eps)
    log_theta_mu_eps = th.log(theta + mu + eps)
    pi_theta_log = -pi + theta * (log_theta_eps - log_theta_mu_eps)

    case_zero = F.softplus(pi_theta_log) - softplus_pi
    mul_case_zero = (x < eps).float() * case_zero

    case_non_zero = (
        -softplus_pi
        + pi_theta_log
        + x * (th.log(mu + eps) - log_theta_mu_eps)
        + th.lgamma(x + theta)
        - th.lgamma(theta)
        - th.lgamma(x + 1)
    )
    mul_case_non_zero = (x > eps).float() * case_non_zero

    return mul_case_zero + mul_case_non_zero


class _ZINBHead(nn.Module):
    """Learnable per-gene NB dispersion (log_theta) + zero-inflation logit (logit_pi)."""

    def __init__(self, n_genes):
        super().__init__()
        # log_theta starts at 0 -> theta=1 (high dispersion init).
        self.log_theta = nn.Parameter(th.zeros(n_genes))
        # logit_pi starts at -2 -> pi ~ 0.12 (mild dropout init).
        self.logit_pi = nn.Parameter(th.full((n_genes,), -2.0))


class TrainLoop:
    def __init__(
        self,
        *,
        model,
        diffusion,
        data_dir,
        batch_size,
        microbatch,
        lr,
        ema_rate,
        log_interval,
        save_interval,
        resume_checkpoint,
        resume_model,
        use_fp16,
        fp16_scale_growth,
        schedule_sampler,
        weight_decay,
        lr_anneal_steps,
        accelerator = None,
        finetune=False,
        mixing_ratio = None, 
        max_len=15,
        change_model_size=False,
        tahoe=False,
        llm_model = 'Bio-Medical-Llama-3-8B',
        llama=True,
        lambda_contrastive=0.0,
        contrastive_tau=1.0,
        lambda_contrastive_src=0.0,
        contrastive_src_tau=1.0,
        scheduled_sampling=False,
        ss_repredict_source=False,
        recursive_unroll_depth=0,
        recursive_unroll_steps=8,
        recursive_unroll_prob=1.0,
        dt_short_bias=1.0,
        lambda_cluster_mmd=0.0,
        cluster_mmd_k=20,
        cluster_mmd_xbatch=False,
        cluster_mmd_bank_size=256,
        random_frame_pairs=False,
        lambda_moment=0.0,
        shuffle_targets=False,
        shuffle_targets_within_ct=False,
        lambda_xcell_mmd=0.0,
        lambda_xcell_pseudobulk=0.0,
        lambda_xcell_magnitude=0.0,
        lambda_xcell_ccc=0.0,
        xcell_min_cells=20,
        xcell_max_cells_per_bucket=256,
        lambda_diffusion=1.0,
        lambda_zinb=0.0,
        zinb_n_genes=1925,
        p_source_drop=0.0,
        p_source_drop_known=0.0,
        dataloader=None,
    ):
        # dataloader: an externally built loader that replaces the zarr loader of the package (the spatial models read a
        # compact .npy store). Its batches come from devo.dataset.custom_collate and already hold the label embeddings,
        # so the gather of embeddings on the GPU (DEVO_GPU_EMBED) is skipped for it.
        self.external_loader = dataloader
        # lambda_contrastive:  weight on InfoNCE-style loss that pulls predicted
        #   target toward its own source's real target and pushes away from other
        #   sources' real targets in the batch. Only active when T > 2 (needs the
        #   x_pred_denoised sampling step already done for variance regularization).
        #   Default 0.0 keeps legacy behavior.
        # contrastive_tau: temperature for the InfoNCE softmax.
        # lambda_cluster_mmd: weight on per-source-cluster energy-distance loss.
        #   Each batch: PCA-reduce source cells, k-means cluster, compute
        #   energy_distance(gen, real) per cluster, sum. Tests conditional
        #   distribution matching without per-sample tautology.
        # cluster_mmd_k: target k for source clustering per batch.
        self.lambda_contrastive = lambda_contrastive
        self.contrastive_tau = contrastive_tau
        # Source-anchored contrastive (FM source-reading): pull each prediction
        # toward its OWN source cell (input_layer embedding) vs other sources.
        self.lambda_contrastive_src = lambda_contrastive_src
        self.contrastive_src_tau = contrastive_src_tau
        # Explicit opt-in for scheduled sampling. The prob ramp is gated on this
        # so an adjacent-pair run can't silently start rolling out (and, under
        # flow matching, ddim-decode garbage) at step 1000.
        self.scheduled_sampling_enabled = bool(scheduled_sampling)
        # REPREDICT scheduled-sampling variant: works WITH random_frame_pairs.
        # The classic SS (x_pred_shifted) assumes adjacency. This variant instead
        # re-predicts EACH pair's own source frame i from an earlier frame i'<i and
        # substitutes that model-generated source — so SS can coexist with random
        # (i,j) pairs. Opt-in; no effect unless scheduled_sampling + random_frame_pairs.
        self.ss_repredict_source = bool(ss_repredict_source)
        # RECURSIVE MULTI-STEP UNROLL (real autoregressive): regenerate each pair's
        # source by chaining `depth` TRUE generations (compounding drift) from frame
        # i-depth, then train the i->j velocity on that drifted source. depth=0 OFF.
        self.recursive_unroll_depth = int(recursive_unroll_depth)
        self.recursive_unroll_steps = int(recursive_unroll_steps)
        self.recursive_unroll_prob = float(recursive_unroll_prob)
        self.dt_short_bias = float(dt_short_bias)   # >1 upweights short Δt in random pairs
        self.lambda_cluster_mmd = lambda_cluster_mmd
        self.cluster_mmd_k = cluster_mmd_k
        # CROSS-BATCH per-source-CT cluster-MMD (optional, default OFF).
        # The per-batch path (below) only matches CTs with >=MIN_CELLS in the
        # current batch; with 87 imbalanced source CTs only the top few clear
        # the bar each step. When cluster_mmd_xbatch is True we instead keep a
        # per-CT FIFO memory bank of RAW real target gene-vectors (on CPU, raw
        # G-dim, projected fresh through input_layer every step -> no embedding
        # drift) so even rare CTs have a stable real reference distribution.
        self.cluster_mmd_xbatch = bool(cluster_mmd_xbatch)
        self.cluster_mmd_bank_size = int(cluster_mmd_bank_size)
        self._ctmmd_bank = {}  # CT(str) -> CPU float tensor [<=bank_size, G]
        # When True, sample random (i, j) pairs with j > i from each trajectory
        # instead of all adjacent (i, i+1) pairs. Forces the ΔU signal to span
        # the full range across the trajectory rather than only the fixed gaps
        # between consecutive training stages, so the model has to use Δu as a
        # genuine continuous knob rather than a stage-pair label. Disables the
        # scheduled-sampling rollout (its x_pred_shifted assumes adjacency).
        self.random_frame_pairs = random_frame_pairs
        # --- HELD-OUT CELL TYPES, target side only (DEVO_HELDOUT_CT) ---
        # `1` selects the canonical mouse set; a comma-separated list overrides it.
        # The model may still be CONDITIONED on a held-out CT as a SOURCE (that keeps
        # trajectories intact and is not what the zero-shot claim is about); it is never
        # asked to GENERATE one. Implemented as a filter on the (i, j) target draw, not a
        # mask token and not zeroed expression -- the loss is supervised on frame j alone,
        # so rejecting a j costs nothing and needs no new token.
        #
        # Why it is here and not in the OT build: the alltime zarr is deliberately written
        # with mask_heldout=False (precompute_ot_corrected.py:245) because the SAME zarr
        # feeds the eval, which must retain those cells. Nothing then filtered them on the
        # training side, so every alltime model was trained on all three "held-out" types.
        #
        # DEVO_HELDOUT_CT_OBSERVE=1 is the matched CONTROL: it computes the same tally over the
        # UNCHANGED draw and filters nothing, so "the filter fires" is a comparison of two runs
        # through one code path rather than an assertion about one of them.
        _ho = os.environ.get('DEVO_HELDOUT_CT', '').strip()
        _ho_obs = os.environ.get('DEVO_HELDOUT_CT_OBSERVE', '').strip() == '1'
        if _ho in ('', '0') and not _ho_obs:
            self.heldout_ct = None
        else:
            _default = ['first heart field', 'forebrain/midbrain', 'hindbrain']
            names = _default if _ho in ('', '0', '1') else [s.strip() for s in _ho.split(',') if s.strip()]
            # rct arrives from the dataloader already lowercased (dataset.py `np.char.lower`)
            self.heldout_ct = np.array(sorted({n.lower() for n in names}), dtype=object)
            self._ho_observe = _ho in ('', '0')      # observe-only: measure, never filter
            self._heldout_ct_seen = 0        # held-out CTs drawn as targets; must be 0 when filtering
            self._heldout_ct_kept = 0
            self._heldout_ct_dropped_traj = 0
            # DEVO_HELDOUT_CT_AUDIT=1 tallies the cell types actually drawn as targets, so the
            # check is positive evidence (these CTs were generated, those never were) rather
            # than only the absence of a violation. Always on in observe mode -- that tally IS
            # the measurement.
            self._ho_audit = (os.environ.get('DEVO_HELDOUT_CT_AUDIT', '').strip() == '1'
                              or self._ho_observe)
            self._ho_counter = {}
            # SPECIES-SCOPED, and this is not a detail: HELD_OUT_CTS is a MOUSE list, but
            # zebrafish has its OWN cell type literally named 'hindbrain' (~1.6% of its
            # frames). A bare string match blocks it too, quietly removing zebrafish
            # training data that was never meant to be held out and confounding every
            # cross-species comparison in the ablation. Measured, not assumed:
            # mouse hits {hindbrain, forebrain/midbrain, first heart field};
            # zebrafish hits {hindbrain}; human hits {} (its names are 'midhindbrain
            # junction (mhb)', 'second heart field (shf)' -- no exact collisions).
            self._ho_species = os.environ.get('DEVO_HELDOUT_CT_SPECIES', 'mouse').strip()
            self._ho_sp_rows = None
            print(f"[heldout-ct] {'OBSERVE-ONLY (no filtering)' if self._ho_observe else 'target-side holdout ON'}"
                  f": {list(self.heldout_ct)} | species={self._ho_species} only", flush=True)
            if not random_frame_pairs and not self._ho_observe:
                # Adjacent pairs fix j = i+1, so there is no draw to filter. Failing here is
                # deliberate: the whole reason this code exists is a holdout that was written,
                # believed and never checked.
                raise ValueError("DEVO_HELDOUT_CT requires --random_frame_pairs true "
                                 "(adjacent pairs have no target draw to filter)")
        # lambda_moment: weight on per-gene moment-matching auxiliary loss.
        # Targets: μ(pred_x_start[:, g]) and σ(pred_x_start[:, g]) over the
        # batch — match to GT batch's per-gene mean/std. Computed inside
        # diffusion.training_losses with SNR weighting. 0 = off.
        self.lambda_moment = lambda_moment
        # When True, randomize the per-cell pairing between source and target
        # in every batch (cells stay at their original stage; only the
        # source<->target identity link is broken). Diagnostic for whether
        # OT pair quality is the bottleneck.
        self.shuffle_targets = shuffle_targets
        # WITHIN-SOURCE-CT target shuffle (the "ctdist" ablation). Like
        # shuffle_targets above, but the permutation is restricted to cells that
        # share the same SOURCE cell type, so the CT-conditional target
        # distribution is preserved while the per-cell OT identity is destroyed.
        # Tests how much can be learned from p(target | source-CT) alone.
        # Mutually exclusive with shuffle_targets (both rewrite x_curr_all).
        self.shuffle_targets_within_ct = bool(shuffle_targets_within_ct)

        # X-Cell-style population loss weights. All four are set-level
        # objectives computed on x_pred_denoised reused from the var-reg
        # block. See _xcell_loss_components for bucketing details.
        #   lambda_xcell_mmd:        energy-distance MMD per target stage
        #   lambda_xcell_pseudobulk: ||Δμ̂ - Δμ||² per (i,j) pair
        #   lambda_xcell_magnitude:  (1 - ||Δμ̂||/||Δμ||)² per (i,j) pair
        #   lambda_xcell_ccc:        1 - mean(per-gene CCC across all cells)
        # Motivation: per-cell ε-MSE collapses to mean given noisy OT pairs.
        # Set-level supervision is robust to per-cell pair noise AND to
        # gensrc-replaced source inputs (bucketed by target stage only).
        self.lambda_xcell_mmd = lambda_xcell_mmd
        self.lambda_xcell_pseudobulk = lambda_xcell_pseudobulk
        self.lambda_xcell_magnitude = lambda_xcell_magnitude
        self.lambda_xcell_ccc = lambda_xcell_ccc
        self.xcell_min_cells = xcell_min_cells
        self.xcell_max_cells_per_bucket = xcell_max_cells_per_bucket
        # lambda_diffusion: scale on the per-cell ε-MSE+VB term from
        # diffusion.training_losses. Set <1 (e.g. 0.0) to make X-Cell loss
        # the primary objective. Gradient still flows to the ε head via
        # X-Cell loss → ddim_sample's pred_xstart → model, so the denoising
        # chain trains even when this is 0.
        self.lambda_diffusion = lambda_diffusion

        # ZINB auxiliary loss on raw counts. When lambda_zinb > 0, the
        # dataloader is expected to yield raw integer counts (rawcount zarr).
        # Inside forward_backward we convert raw -> log1p(TP10K) on GPU for
        # model input, then recover x_hat_0 (in log1p-TP10K space), compute
        # mu = expm1(x_hat_0) * lib / 1e4 (count-space NB mean), and add
        # lambda_zinb * mean(ZINB-NLL) to the total loss. log_theta and
        # logit_pi are learned per-gene parameters owned by self.model so
        # they get optimized / checkpointed alongside the diffusion weights.
        self.lambda_zinb = lambda_zinb
        self.zinb_n_genes = zinb_n_genes
        self.p_source_drop = float(p_source_drop)   # CFG source-dropout prob (0 = off)
        # KNOWN-GF-CONDITIONAL source dropout. p_source_drop above fires on every row, which
        # on half_half data also strips the source from gf='unknown' rows -- and there the
        # source is the ONLY conditioning, so those rows become pure unconditional noise
        # rather than a label->expression lesson. This variant drops the source ONLY where a
        # cell-type label is actually present, so the model is forced to render a named fate
        # from the label alone while the unknown half keeps learning source-conditioned
        # dynamics untouched. Bears directly on zero-shot CT generation: a model that always
        # has a source cell to lean on never has to learn label -> expression.
        self.p_source_drop_known = float(p_source_drop_known)
        self._gf_unknown_rows = None
        # NOTE: actual ZINB head registration on the model happens after
        # `self.model = model` below — see the second block guarded by
        # `if self.lambda_zinb > 0`.

        # Optional: pre-fitted global cluster model. When DEVO_SOURCE_CLUSTER_MODEL
        # points at a valid .npz with keys {pca_mean, pca_components, kmeans_centers},
        # the per-source-cluster MMD loss uses THESE stable global cluster IDs
        # instead of per-batch k-means. Pooled across frame positions and batches,
        # cluster sizes per batch are large (~300 cells per cluster at batch 512,
        # 18 frames, k=30), giving robust energy-distance estimates.
        self._cluster_pca_mean = None
        self._cluster_pca_components = None
        self._cluster_centers = None
        cp = os.environ.get('DEVO_SOURCE_CLUSTER_MODEL', '').strip()
        if cp and os.path.exists(cp):
            try:
                import numpy as _np
                m = _np.load(cp)
                self._cluster_pca_mean = th.tensor(m['pca_mean'], dtype=th.float32)
                self._cluster_pca_components = th.tensor(m['pca_components'], dtype=th.float32)
                self._cluster_centers = th.tensor(m['kmeans_centers'], dtype=th.float32)
                self.cluster_mmd_k = int(m['k']) if 'k' in m.files else self.cluster_mmd_k
                print(f'[TrainLoop] global source-cluster model loaded from {cp} '
                      f'(k={self.cluster_mmd_k})', flush=True)
            except Exception as _e:
                print(f'[TrainLoop] WARN: failed to load cluster model {cp}: {_e}',
                      flush=True)
        self.max_len = max_len
        self.mixing_ratio = mixing_ratio
        self.finetune = finetune
        self.accelerator = accelerator
        self.model = model
        # Attach learnable ZINB head BEFORE MixedPrecisionTrainer captures
        # `self.model.parameters()` so log_theta / logit_pi are optimized
        # and checkpointed alongside the diffusion weights.
        if self.lambda_zinb > 0:
            self.model.zinb_head = _ZINBHead(self.zinb_n_genes)
            print(f'[TrainLoop] ZINB auxiliary loss ENABLED '
                  f'(lambda_zinb={self.lambda_zinb}, n_genes={self.zinb_n_genes})',
                  flush=True)
        self.diffusion = diffusion
        self.batch_size = batch_size
        self.data_dir = data_dir
        self.microbatch = microbatch if microbatch > 0 else batch_size
        self.lr = lr
        self.tahoe = tahoe
        self.llama = llama
        self.llm_model = llm_model 
        self.ema_rate = (
            [ema_rate]
            if isinstance(ema_rate, float)
            else [float(x) for x in ema_rate.split(",")]
        )
        self.log_interval = log_interval
        self.save_interval = save_interval
        self.resume_checkpoint = resume_checkpoint
        self.resume_model = resume_model
        self.use_fp16 = use_fp16
        self.fp16_scale_growth = fp16_scale_growth
        self.schedule_sampler = schedule_sampler or UniformSampler(diffusion)
        self.weight_decay = weight_decay
        self.lr_anneal_steps = lr_anneal_steps
        

        self.scheduled_sampling_prob = 0 
        self.step = 0
        self.resume_step = 0
        self.global_batch = self.batch_size #* dist.get_world_size()

        self.sync_cuda = th.cuda.is_available()
        self.loss_list = []

        # GPU-side input transform (optional). When DEVO_INPUT_TRANSFORM_GPU=1
        # and DEVO_PCA_TRANSFORM is set, the dataloader returns gene-space
        # video and we transform on GPU per-batch here. Much faster than
        # per-sample CPU matmul in the dataloader workers.
        self._gpu_pca_V = None
        self._gpu_pca_mean = None
        self._gpu_pca_scale = None
        self._gpu_scvi_encoder = None
        self._gpu_scvi_on_device = False
        if os.environ.get('DEVO_INPUT_TRANSFORM_GPU', '').strip() == '1':
            pca_path = os.environ.get('DEVO_PCA_TRANSFORM', '').strip()
            if pca_path and os.path.exists(pca_path):
                pd_ = np.load(pca_path, allow_pickle=True)
                V = pd_['V'].astype(np.float32)
                mean = pd_['mean'].astype(np.float32)
                sqrt_eig = pd_['sqrt_eigenvalues'].astype(np.float32)
                ncomps = int(os.environ.get('DEVO_PCA_NCOMPS', V.shape[1]))
                V = V[:, :ncomps]
                sqrt_eig = sqrt_eig[:ncomps]
                mode = os.environ.get('DEVO_PCA_MODE', 'pc').strip().lower()
                self._gpu_pca_V_np = V                  # (G, K)
                self._gpu_pca_mean_np = mean            # (G,)
                self._gpu_pca_scale_np = sqrt_eig if mode == 'u' else None
                print(f'[TrainLoop] GPU PCA transform ENABLED ({pca_path}, K={ncomps}, mode={mode})',
                      flush=True)
            # scVI GPU encoder
            scvi_path = os.environ.get('DEVO_SCVI_MODEL', '').strip()
            if scvi_path and os.path.isdir(scvi_path):
                try:
                    import scvi as _scvi
                    import anndata as _ad
                    n_genes = int(os.environ.get('DEVO_SCVI_NGENES', 1925))
                    dummy = _ad.AnnData(X=np.zeros((2, n_genes), dtype=np.float32))
                    _scvi.model.SCVI.setup_anndata(dummy)
                    self._gpu_scvi_model = _scvi.model.SCVI.load(scvi_path, adata=dummy)
                    self._gpu_scvi_n_genes = n_genes
                    # Eval mode; we use the encoder's posterior mean directly.
                    self._gpu_scvi_model.module.eval()
                    # The z_encoder is a small MLP on the model's module. Use it directly
                    # on GPU to bypass scVI's lightning-batch machinery.
                    self._gpu_scvi_encoder = self._gpu_scvi_model.module.z_encoder
                    print(f'[TrainLoop] GPU scVI encoder ENABLED ({scvi_path}, n_genes={n_genes}, '
                          f'n_latent={self._gpu_scvi_model.module.n_latent})', flush=True)
                except Exception as e:
                    print(f'[TrainLoop] WARN: failed to load scVI from {scvi_path}: {e}', flush=True)
                    self._gpu_scvi_encoder = None
            elif getattr(self, '_gpu_pca_V_np', None) is None:
                print('[TrainLoop] DEVO_INPUT_TRANSFORM_GPU=1 but neither DEVO_PCA_TRANSFORM '
                      'nor DEVO_SCVI_MODEL set; ignoring', flush=True)
                self._gpu_pca_V_np = None
        

        
        self.mp_trainer = MixedPrecisionTrainer(
            model=self.model,
            use_fp16=self.use_fp16,
            fp16_scale_growth=fp16_scale_growth,
            accelerator = self.accelerator
        )
        self._load_model()   
        
        if change_model_size:        
            pretrained_genes = np.load('datasets/filtered_genes.npy',allow_pickle=True)
            finetune_genes = np.load('datasets/filtered_1861.npy',allow_pickle=True)

            pretrained_genes = list(pretrained_genes)  # Fix for .index()
            gene_idx_map = [pretrained_genes.index(g) for g in finetune_genes]

 
            # === Replace input_layer ===
            old_input = self.model.module.input_layer
            hidden_dim = old_input.weight.shape[0]

            new_input = nn.Linear(1861, hidden_dim)
            new_input.weight.data = old_input.weight.data[:, gene_idx_map]  # subset columns
            new_input.bias.data = old_input.bias.data.clone()
            self.model.module.input_layer = new_input

            # === Replace noise_pred_head ===
            # assuming it predicts both x_0 and x_t (2x genes)
            old_output = self.model.module.noise_pred_head
            out_dim = 2 * 1861
            new_output = nn.Linear(hidden_dim, out_dim)

            noise_idx_map = gene_idx_map + [i + 1909 for i in gene_idx_map]

            # Subset rows of weight/bias
            new_output.weight.data = old_output.weight.data[noise_idx_map, :]
            new_output.bias.data = old_output.bias.data[noise_idx_map]
            self.model.module.noise_pred_head = new_output


     
        
        
        
        #print('loaded')
        if self.resume_step:
            self._load_optimizer_state()
            # Model was resumed, either due to a restart or a checkpoint
            # being specified at the command line.
            self.ema_params = [
                self._load_ema_parameters(rate) for rate in self.ema_rate
            ]
        else:
            self.ema_params = [
                copy.deepcopy(self.mp_trainer.master_params)
                for _ in range(len(self.ema_rate))
            ]

        #if th.cuda.is_available():
            #self.use_ddp = True
            #self.ddp_model = DDP(
            #    self.model,
            #    device_ids=[dist_util.dev()],
            #    output_device=dist_util.dev(),
            #    broadcast_buffers=False,
            #    bucket_cap_mb=128,
            #    find_unused_parameters=False,
            #)
            #self.ddp_model = self.model
        #else:
        #    if dist.get_world_size() > 1:
        #        logger.warn(
        #            "Distributed training requires CUDA. "
        #            "Gradients will not be synchronized properly!"
        #        )
        #    self.use_ddp = False
        #    self.ddp_model = self.model
        
        
        #self._load_and_sync_parameters()

    def _load_model(self):
        state_dict = None
    
        if self.resume_model and self.accelerator.is_main_process:
            print(f"[Rank {self.accelerator.process_index}] Loading checkpoint from: {self.resume_model}")
            raw_state_dict = torch.load(self.resume_model, map_location="cpu")

            # Remove 'module.' if needed
            if any(k.startswith("module.") for k in raw_state_dict):
                raw_state_dict = {k.replace("module.", ""): v for k, v in raw_state_dict.items()}

            state_dict = raw_state_dict
        obj_list = [state_dict]
        
        if torch.distributed.is_initialized():
            torch.distributed.broadcast_object_list(obj_list, src=0)
        else:
            assert self.accelerator.num_processes == 1, "Expected DDP, but torch.distributed is not initialized."

        if self.resume_model:
            state_dict = obj_list[0]

            # strict=False tolerates MISSING keys but a SHAPE MISMATCH on a key that is
            # present still raises. That happens whenever a conditioning slot is re-widthed --
            # e.g. the drug slot going from the 3072-d GPT table to a 1280-d ESM-2 table for
            # gene-knockout conditioning. Dropping those keys re-initialises exactly the
            # affected layer, which for a slot that only ever saw a constant token ("none",
            # "healthy") has learned a bias and nothing more. Reported loudly and per key: a
            # silently re-initialised layer is indistinguishable from a loaded one.
            _cur = self.model.state_dict()
            _shape_dropped = {k: (tuple(v.shape), tuple(_cur[k].shape))
                              for k, v in state_dict.items()
                              if k in _cur and tuple(v.shape) != tuple(_cur[k].shape)}
            for k in _shape_dropped:
                state_dict.pop(k)

            # Load on all processes
            missing_keys, unexpected_keys = self.model.load_state_dict(state_dict, strict=False)
            if self.accelerator.is_main_process:
                print("✅ Checkpoint loaded.")
                if _shape_dropped:
                    print("⚠️ RE-INITIALISED (shape mismatch vs checkpoint):")
                    for k, (was, now) in _shape_dropped.items():
                        print(f"     {k}: checkpoint {was} -> model {now}")
                if missing_keys:
                    print("⚠️ Missing keys:", missing_keys)
                if unexpected_keys:
                    print("⚠️ Unexpected keys:", unexpected_keys)

            # Carry resume-step forward so the global step counter, LR anneal,
            # and save-interval all continue from the checkpoint's step.
            self.resume_step = parse_resume_step_from_filename(self.resume_model)
            if self.accelerator.is_main_process:
                print(f"resume_step set to {self.resume_step} "
                      f"(parsed from {os.path.basename(self.resume_model)})")

        
        if self.use_fp16:
            self.model.convert_to_fp16()

        # ---------------------------------------------------------------- PARAMETER FREEZING
        # DEVO_FREEZE_MODULES: comma-separated top-level module names to hold fixed, e.g.
        #   DEVO_FREEZE_MODULES=stage_embed,delta_u_embed
        #   DEVO_TRAIN_ONLY=disease_embed          (the complement: freeze everything else)
        #
        # WHY THIS EXISTS. Disease finetuning runs at 0.99 weight on data whose stage label is a
        # single placeholder ('organoid culture long', u=0.826 on BOTH frames), so 99% of samples
        # carry Delta-u = 0 and give the time pathway no gradient at all -- which is what
        # "stage 2 erodes stage conditioning" means. Selecting an early checkpoint only trades the
        # erosion off against disease learning; freezing the time encoders removes the trade-off,
        # because they cannot be degraded by data that says nothing about time.
        #
        # Frozen params are dropped BEFORE the optimizer is built, so they never enter AdamW and
        # weight decay cannot move them either.
        _freeze = [x.strip() for x in os.environ.get('DEVO_FREEZE_MODULES', '').split(',') if x.strip()]
        _only   = [x.strip() for x in os.environ.get('DEVO_TRAIN_ONLY', '').split(',') if x.strip()]
        if _freeze and _only:
            raise ValueError('set DEVO_FREEZE_MODULES or DEVO_TRAIN_ONLY, not both')
        if _freeze or _only:
            _tops = {n.split('.')[0] for n, _ in self.model.named_parameters()}
            _bad = [m for m in (_freeze + _only) if m not in _tops]
            if _bad:
                raise ValueError(f'unknown module(s) {_bad}; model has {sorted(_tops)}')
            _nfz = _ntr = 0
            for n, prm in self.model.named_parameters():
                top = n.split('.')[0]
                keep = (top not in _freeze) if _freeze else (top in _only)
                prm.requires_grad_(bool(keep))
                if keep: _ntr += prm.numel()
                else:    _nfz += prm.numel()
            _mode = f'freeze={_freeze}' if _freeze else f'train_only={_only}'
            print(f'[freeze] {_mode}: {_ntr:,} trainable / {_nfz:,} frozen '
                  f'({100*_ntr/max(_ntr+_nfz,1):.1f}% trainable)', flush=True)
            if not any(q.requires_grad for q in self.mp_trainer.master_params):
                raise ValueError('every parameter was frozen -- nothing to train')

        # FIX 2026-09-28 (first real launch of the freeze): master_params must stay the FULL,
        # index-aligned parameter list. _update_ema zips it with ema_params (full), and
        # master_params_to_state_dict (helper/fp16_util.py:109-112) assigns master_params[i] to the
        # i-th named parameter -- a trainable-only list crashed the EMA update (16 vs 3072) and
        # would have SILENTLY saved every tensor after the first frozen module under the wrong
        # name. The freeze lives in the OPTIMIZER only: frozen params get requires_grad=False, so
        # no grad, no Adam step and no weight decay; _optimize_normal skips p.grad is None.
        self.opt = AdamW(
            [q for q in self.mp_trainer.master_params if q.requires_grad],
            lr=self.lr, weight_decay=self.weight_decay
        )
 
        self.model, self.opt = self.accelerator.prepare(self.model, self.opt)
        self.best_model_path = os.path.join(self.resume_checkpoint, "model_best.pt")
        
        
        # keep in sync: the FULL list, index-aligned with named_parameters() (see the freeze fix
        # above). The freeze is carried by requires_grad and by the optimizer's param list.
        self.mp_trainer.master_params = list(self.model.parameters())

        self.ddp_model = self.model
        
        self.accelerator.wait_for_everyone()
        self.model.train()
    
    def _load_and_sync_parameters_old(self):
        
        resume_checkpoint = find_resume_checkpoint() or self.resume_checkpoint

        
        if resume_checkpoint:
            self.resume_step = parse_resume_step_from_filename(resume_checkpoint)
            if dist.get_rank() == 0:
                logger.log(f"loading model from checkpoint: {resume_checkpoint}...")
                self.model.load_state_dict(
                    dist_util.load_state_dict(
                        resume_checkpoint, map_location=dist_util.dev()
                    )
                )

        dist_util.sync_params(self.model.parameters())

    def _load_and_sync_parameters(self):
        resume_checkpoint = find_resume_checkpoint() or self.resume_checkpoint

        if resume_checkpoint:
            self.resume_step = parse_resume_step_from_filename(resume_checkpoint)

            if self.accelerator.is_main_process:
                logger.log(f"Loading model from checkpoint: {resume_checkpoint}...")
                checkpoint = th.load(resume_checkpoint, map_location="cpu")
            else:
                checkpoint = None

            self.accelerator.wait_for_everyone()
            obj_list = [checkpoint]
            torch.distributed.broadcast_object_list(obj_list, src=0)
            state_dict = obj_list[0]  # Already the raw state_dict

            self.model.load_state_dict(state_dict)


    def _load_ema_parameters(self, rate):
        ema_params = copy.deepcopy(self.mp_trainer.master_params)

        main_checkpoint = find_resume_checkpoint() or self.resume_checkpoint
        ema_checkpoint = find_ema_checkpoint(main_checkpoint, self.resume_step, rate)
        if ema_checkpoint:
            is_main = (
                dist.get_rank() == 0
                if (dist.is_available() and dist.is_initialized())
                else True
            )
            if is_main:
                logger.log(f"loading EMA from checkpoint: {ema_checkpoint}...")
                state_dict = dist_util.load_state_dict(
                    ema_checkpoint, map_location=dist_util.dev()
                )
                ema_params = self.mp_trainer.state_dict_to_master_params(state_dict)

        dist_util.sync_params(ema_params)
        return ema_params

    def _load_optimizer_state(self):
        main_checkpoint = find_resume_checkpoint() or self.resume_checkpoint
        # main_checkpoint may be a file or a directory; use the dir correctly.
        base_dir = main_checkpoint if os.path.isdir(main_checkpoint) else os.path.dirname(main_checkpoint)
        opt_checkpoint = os.path.join(base_dir, f"opt{self.resume_step:06d}.pt")
        if os.path.exists(opt_checkpoint):
            logger.log(f"loading optimizer state from checkpoint: {opt_checkpoint}")
            state_dict = dist_util.load_state_dict(
                opt_checkpoint, map_location=dist_util.dev()
            )
            self.opt.load_state_dict(state_dict)

    def _gpu_emb(self, stage, species, growthfactor, disease, drug):
        """opt2 (DEVO_GPU_EMBED): the dataloader yields integer label-indices; gather the
        [B,T,dim] embeddings HERE on the GPU (matrices resident on device), instead of
        materializing/stacking/transferring ~400 MB of float embeddings per batch in the
        worker. Identical result to the CPU path (same matrices, same indices). Default ON;
        no-op when DEVO_GPU_EMBED=0 (the tensors are already the embeddings)."""
        if os.environ.get('DEVO_GPU_EMBED', '1').strip() == '0' or self.external_loader is not None:
            return stage, species, growthfactor, disease, drug
        if getattr(self, '_gpu_emb_mats', None) is None:
            ds = self._emb_ds                                   # set where the loader is created
            self._gpu_emb_mats = {k: th.from_numpy(m).to(dist_util.dev()) for k, m in
                (('stg', ds._stg_mat), ('sp', ds._sp_mat), ('gf', ds._gf_mat),
                 ('dis', ds._dis_mat), ('drug', ds._drug_mat))}
        M = self._gpu_emb_mats; d = M['stg'].device
        return (M['stg'][stage.long().to(d)], M['sp'][species.long().to(d)],
                M['gf'][growthfactor.long().to(d)], M['dis'][disease.long().to(d)],
                M['drug'][drug.long().to(d)])

    def _prefetch_val_batches(self, n_batches=4):
        """Grab N batches from a fresh dataloader call at train start.
        Kept on CPU; each eval pass moves them to GPU and back.
        Held-out in the sense that they are never consumed by the training loop
        (we use separate loaders). Minor i.i.d. overlap with training is possible
        because the underlying zarrs are sampled with replacement."""
        from .dataset import get_mixed_zarr_dataloader as _gmzd
        val_loader = _gmzd(
            self.mixing_ratio, batch_size=self.batch_size,
            max_len=self.max_len, tahoe=self.tahoe, llm_model=self.llm_model,
        )
        self._emb_ds = val_loader.dataset       # opt2: matrices source (if train loop hasn't set it)
        self._val_batches = []
        for i, batch in enumerate(val_loader):
            cpu_batch = tuple(b.cpu() if hasattr(b, 'cpu') else b for b in batch)
            self._val_batches.append(cpu_batch)
            if i + 1 >= n_batches:
                break
        if self.accelerator.is_main_process:
            logger.log(f"[early_stop] prefetched {len(self._val_batches)} val batches")

    @torch.no_grad()
    def _compute_val_mse(self):
        """One forward pass over all val batches, return mean ε-prediction MSE."""
        _m = self.accelerator.unwrap_model(self.model)
        was_train = _m.training
        _m.eval()
        total, n = 0.0, 0
        for batch in self._val_batches:
            if len(batch) >= 11:
                video, frame, stage, species, gf, disease, drug, stage_u, videos_mask, frame_mask, _rct = batch[:11]
            else:
                video, frame, stage, species, gf, disease, drug, stage_u, videos_mask, frame_mask = batch
            dev = dist_util.dev()
            stage, species, gf, disease, drug = self._gpu_emb(stage, species, gf, disease, drug)  # opt2
            video = video.to(dev, non_blocking=True); frame = frame.to(dev, non_blocking=True); stage = stage.to(dev, non_blocking=True)
            species = species.to(dev, non_blocking=True); gf = gf.to(dev, non_blocking=True); disease = disease.to(dev, non_blocking=True)
            drug = drug.to(dev, non_blocking=True); stage_u = stage_u.to(dev, non_blocking=True)
            videos_mask = videos_mask.to(dev, non_blocking=True)  # pinned dataloader tensors -> overlap copy with compute
            # ZINB mode: convert raw counts to log1p(TP10K) to match the
            # input space the model was trained on. Validation here measures
            # only ε-MSE in log1p space; no ZINB term is added.
            if self.lambda_zinb > 0:
                lib_v = video.sum(dim=-1, keepdim=True).clamp(min=1.0)
                video = th.log1p(video / lib_v * 1e4)
            # Apply same GPU input transform (PCA / scVI) as in forward_backward,
            # so validation sees reduced-dim input matching the model.
            if self._gpu_pca_V is not None:
                video = (video - self._gpu_pca_mean) @ self._gpu_pca_V
                if self._gpu_pca_scale is not None:
                    video = video / self._gpu_pca_scale
            elif getattr(self, '_gpu_scvi_encoder', None) is not None:
                video = self._gpu_scvi_encode(video)
            B, T, D = video.shape
            x_prev = video[:, :-1, :].reshape(-1, D)
            x_curr = video[:, 1:,  :].reshape(-1, D)
            t_sample, weights = self.schedule_sampler.sample(B, dev)
            weights_expanded = weights.unsqueeze(1).expand(B, T - 1).reshape(-1)
            t_expanded = t_sample.unsqueeze(1).expand(B, T - 1).reshape(-1)
            zero_mask = torch.zeros_like(x_curr).bool()
            mk = {
                'frame': concat_prev_curr(frame),
                'stage': concat_prev_curr(stage),
                'stage_u': concat_prev_curr(stage_u),
                'species': concat_prev_curr(species),
                'growthfactor': concat_prev_curr(gf),
                'disease': concat_prev_curr(disease),
                'drug': concat_prev_curr(drug),
                'zero_mask': zero_mask,
            }
            ld = self.diffusion.training_losses(
                model=_m, x_start=x_curr, prev_frames=x_prev, t=t_expanded,
                model_kwargs=mk,
            )
            vm = videos_mask.view(B * T, -1)
            mw = weights_expanded * vm
            mse = (ld['mse'] * mw).sum() / mw.sum().clamp(min=1.0)
            total += float(mse.item()) * float(mw.sum().item())
            n += float(mw.sum().item())
        if was_train:
            _m.train()
        return total / max(n, 1.0)

    def run_loop(self):

        # DEVO_STOP_STEP (2026-10-13, env-gated, default off): end the run at this absolute step WITHOUT changing lr_anneal_steps, which is both the
        # LR-decay horizon and the loop bound. Lets a finetune stop at the shipped policy step while keeping the shipped LR schedule.
        _stop_step = int(os.environ.get('DEVO_STOP_STEP', '0') or 0)
        while (
            (not self.lr_anneal_steps
             or self.step + self.resume_step < self.lr_anneal_steps)
            and not (_stop_step and self.step + self.resume_step >= _stop_step)
        ):
            
            if self.external_loader is not None:
                loader = self.external_loader
            elif self.finetune: 
                loader = get_mixed_zarr_dataloader(
                                                   self.mixing_ratio,
                                                   batch_size=self.batch_size,
                                                   max_len=self.max_len,
                                                   tahoe = self.tahoe,
                                                   llm_model = self.llm_model
                )
            else:
                loader = get_mixed_zarr_dataloader(
                                                   self.mixing_ratio,
                                                   batch_size=self.batch_size,
                                                   max_len=self.max_len,
                                                   tahoe = self.tahoe,
                                                   llm_model = self.llm_model
                )
                #loader = get_multi_zarr_dataloader(self.data_dir, 
                #                                   batch_size=self.batch_size, 
                #                                   max_len=self.max_len,
                #                                   tahoe = self.tahoe,
                #                                   llm_model = self.llm_model
                #                                  )
                
            self._emb_ds = loader.dataset          # opt2: matrices source for GPU embed gather
            loader = self.accelerator.prepare(loader)


            for batch_data in loader:

                if self.lr_anneal_steps and (self.step + self.resume_step >= self.lr_anneal_steps):
                    break
                if _stop_step and (self.step + self.resume_step >= _stop_step):
                    break

                self.run_step(batch_data)

                # --- Early stop on EMA of VAL MSE ------------------------------
                # Opt-in via DEVO_EARLY_STOP_PATIENCE > 0.
                # Every val_interval steps: compute ε-MSE on a fixed pre-fetched
                # set of val batches (never consumed by training loop). Track EMA;
                # save model_best_mse.pt when EMA hits a new min; stop when no new
                # min for `patience` steps after `min_step` warmup.
                if not hasattr(self, "_es_initialized"):
                    self._es_initialized = True
                    self._es_patience = int(os.environ.get("DEVO_EARLY_STOP_PATIENCE", "0"))
                    self._es_min_step = int(os.environ.get("DEVO_EARLY_STOP_MIN_STEP", "5000"))
                    self._es_beta     = float(os.environ.get("DEVO_EARLY_STOP_BETA", "0.9"))
                    self._es_val_interval = int(os.environ.get("DEVO_EARLY_STOP_VAL_INTERVAL", "500"))
                    self._es_val_batches  = int(os.environ.get("DEVO_EARLY_STOP_VAL_BATCHES", "4"))
                    self._es_ema       = None
                    self._es_best_ema  = float("inf")
                    self._es_best_step = 0
                    if self._es_patience > 0:
                        if not hasattr(self, "_val_batches"):
                            self._prefetch_val_batches(n_batches=self._es_val_batches)
                        if self.accelerator.is_main_process:
                            logger.log(
                                f"[early_stop] ENABLED  patience={self._es_patience}  "
                                f"min_step={self._es_min_step}  val_interval={self._es_val_interval}  "
                                f"val_batches={self._es_val_batches}  ema_beta={self._es_beta}"
                            )
                if (self._es_patience > 0
                        and self.step > 0
                        and self.step % self._es_val_interval == 0):
                    val_mse = self._compute_val_mse()
                    self._es_ema = val_mse if self._es_ema is None else (
                        self._es_beta * self._es_ema + (1.0 - self._es_beta) * val_mse
                    )
                    _gs = self.step + self.resume_step
                    if self.accelerator.is_main_process:
                        logger.log(
                            f"[early_stop] step={_gs}  val_mse={val_mse:.6f}  "
                            f"ema={self._es_ema:.6f}  best_ema={self._es_best_ema:.6f}@{self._es_best_step}"
                        )
                    if _gs >= self._es_min_step and self._es_ema < self._es_best_ema - 1e-5:
                        self._es_best_ema = self._es_ema
                        self._es_best_step = _gs
                        if self.accelerator.is_main_process:
                            _best_path = os.path.join(self.resume_checkpoint, "model_best_mse.pt")
                            _m = self.accelerator.unwrap_model(self.model)
                            torch.save(_m.state_dict(), _best_path)
                    if (_gs >= self._es_min_step
                            and _gs - self._es_best_step >= self._es_patience):
                        if self.accelerator.is_main_process:
                            logger.log(
                                f"[early_stop] no val-EMA improvement for "
                                f"{self._es_patience} steps  "
                                f"best_ema={self._es_best_ema:.6f} @ step {self._es_best_step}  "
                                f"current_ema={self._es_ema:.6f} @ step {_gs}  STOPPING."
                            )
                        self.save()
                        return

                ### save best model
                loss_tensor = torch.tensor([self.best_loss], device=self.accelerator.device, dtype=torch.float32)
                if torch.distributed.is_initialized():
                    torch.distributed.all_reduce(loss_tensor, op=torch.distributed.ReduceOp.AVG)
                avg_loss = loss_tensor.item()
                if not hasattr(self, "best_loss"):
                    self.best_loss = float('inf')
                if not hasattr(self, "last_best_step"):
                    self.last_best_step = -1  # step of last best save

                if self.accelerator.is_main_process:
                    should_save_best = avg_loss < (self.best_loss - 1e-4)
                else:
                    should_save_best = False
                if torch.distributed.is_initialized():
                    flag = torch.tensor([int(should_save_best)], device=self.accelerator.device)
                    torch.distributed.broadcast(flag, src=0)
                    should_save_best = bool(flag.item())
                
                # 4) if yes, update best_loss (on all ranks) and synchronously save
                if should_save_best and (self.step - self.last_best_step >= 300):
                    self.best_loss = avg_loss
                    self.last_best_step = self.step
                    logger.log(
                        f"[Step {self.step}] New best avg_loss={avg_loss:.6f} "
                        f"(prev best {self.best_loss:.6f}), saving model_best.pt"
                    )
                    self.save_best_model() 
                    
                if self.step % self.log_interval == 0:
                    logger.dumpkvs()

                if self.step % self.save_interval == 0:
                    self.save()
                    if os.environ.get("DIFFUSION_TRAINING_TEST", "") and self.step > 0:
                        return

                self.step += 1
                
                if self.step % 1e3 == 0 and getattr(self, "scheduled_sampling_enabled", False):
                    self.scheduled_sampling_prob = min(getattr(self, "scheduled_sampling_prob", 0.0) + 0.2, 0.8)


        # Save the last checkpoint if it wasn't already saved.
        if (self.step - 1) % self.save_interval != 0:
            self.save()
           

                        
    def _fm_predict_xstart(self, x_prev_batch, x_curr_batch, t, model_kwargs):
        """Flow-matching one-step target estimate: sample x_t on the noise->target
        interpolant at the given timestep, run the velocity model, and return
        x1_hat = x_t + (1-tau) v. Mirrors the FM branch of training_losses so the
        aux losses see the same model behavior. Caller controls grad context
        (grad on for aux-loss training; no_grad for scheduled-sampling sources)."""
        diff = self.diffusion
        nt = max(diff.num_timesteps - 1, 1)
        tau = (t.float() / nt).view(-1, *([1] * (x_curr_batch.ndim - 1)))
        x0 = torch.randn_like(x_curr_batch)
        x_t = (1.0 - tau) * x0 + tau * x_curr_batch
        mk = dict(model_kwargs)
        mk['x_start'] = x_curr_batch
        v = self.ddp_model(prev_frames=x_prev_batch,
                           current_noisy_frame=x_t,
                           timesteps=diff._scale_timesteps(t),
                           **mk)
        if v.shape[1] == 2 * x_t.shape[1]:
            v = v[:, : x_t.shape[1]]
        return x_t + (1.0 - tau) * v
    def _fm_generate(self, source_batch, model_kwargs, n_steps=8):
        """TRUE flow-matching generation: Euler-integrate dx/dtau=v from pure noise
        (tau=0) to the target (tau=1), conditioned ONLY on the source frame + stage
        conditioning — NO real target used (unlike _fm_predict_xstart). This is what
        actual autoregressive rollout does, so chaining it produces genuine compounding
        drift. Caller uses no_grad. Mirrors sample_utils.sample_sequence's FM ODE."""
        diff = self.diffusion
        nt = max(diff.num_timesteps - 1, 1)
        x = torch.randn_like(source_batch)                      # tau = 0
        mk = dict(model_kwargs); mk.pop('x_start', None)        # model doesn't read x_start at inference
        for s in range(n_steps):
            tau = s / n_steps
            t = torch.full((source_batch.shape[0],), int(round(tau * nt)),
                           device=source_batch.device, dtype=torch.long)
            v = self.ddp_model(prev_frames=source_batch, current_noisy_frame=x,
                               timesteps=diff._scale_timesteps(t), **mk)
            if v.shape[1] == 2 * x.shape[1]:
                v = v[:, : x.shape[1]]
            x = x + (1.0 / n_steps) * v
        return x


    def run_step(self, batch_data):
        
        self.forward_backward(batch_data)
        took_step = self.mp_trainer.optimize(self.opt)
        if took_step:
            self._update_ema()
        self._anneal_lr()
        self.log_step()
 
    def _gpu_scvi_encode(self, x):
        """Encode (B, T, G) gene-space tensor through scVI z_encoder to (B, T, K).
        Uses posterior mean directly on GPU, bypassing scVI's batching."""
        B, T, G = x.shape
        flat = x.reshape(B * T, G)
        with th.no_grad():
            # scVI Encoder.forward returns (Normal dist, latent_sample). We want
            # the posterior mean for a deterministic latent.
            out = self._gpu_scvi_encoder(flat)
            if isinstance(out, tuple):
                first = out[0]
                q_m = first.loc if hasattr(first, 'loc') else first
            elif hasattr(out, 'loc'):
                q_m = out.loc
            else:
                q_m = out
        return q_m.reshape(B, T, -1)

    def forward_backward(self, batch_data):
        self.mp_trainer.zero_grad()
        
        #video,frame,stage, species, growthfactor,disease,drug,video_name = batch_data
        # New: `real_cell_type` (B, T) of CT label strings per frame. Used by
        # the per-CT MMD loss. If loading an old (10-element) collate path,
        # real_cell_type defaults to None and the MMD branch is skipped.
        if len(batch_data) >= 11:
            video,frame,stage, species, growthfactor,disease,drug,stage_u, videos_mask,frame_mask, real_cell_type = batch_data[:11]
        else:
            video,frame,stage, species, growthfactor,disease,drug,stage_u, videos_mask,frame_mask = batch_data
            real_cell_type = None
        # Spatial batch (devo.dataset.custom_collate on samples of a spatial store): a 12th element, a dict with
        # 'spatial' [B, T, spatial_dim] (the slot of every frame), 'concentration' [B, T] and 'mask' [B, T, G].
        _extra = batch_data[11] if len(batch_data) >= 12 else None
        if _extra is not None:
            if self.random_frame_pairs or self.scheduled_sampling_enabled or self.recursive_unroll_depth >= 1 \
                    or self.shuffle_targets or self.shuffle_targets_within_ct or self.heldout_ct is not None:
                raise RuntimeError("a spatial batch is supported for adjacent pairs only (no random pairs, scheduled "
                                   "sampling, recursive unroll, target shuffle or held-out cell types)")

        # Held-out CTs are species-scoped, so keep the RAW species label-indices before
        # _gpu_emb replaces them with embedding vectors. Species is constant along a
        # trajectory, so column 0 identifies the row.
        _ho_is_target_sp = None
        if self.heldout_ct is not None:
            if os.environ.get('DEVO_GPU_EMBED', '1').strip() == '0':
                raise RuntimeError("DEVO_HELDOUT_CT needs DEVO_GPU_EMBED=1 (it reads the raw "
                                   "species label-index to scope the holdout to one species)")
            if self._ho_sp_rows is None:
                _ix = self._emb_ds._sp_ix
                rows = np.zeros(max(_ix.values()) + 1, dtype=bool)
                for _lab, _i in _ix.items():
                    rows[_i] = str(_lab).split('_species_')[-1] == self._ho_species
                if not rows.any():
                    raise RuntimeError(f"[heldout-ct] species '{self._ho_species}' not in the "
                                       f"species vocabulary {sorted(_ix)}")
                self._ho_sp_rows = rows
                print(f"[heldout-ct] species vocabulary rows matching "
                      f"'{self._ho_species}': {int(rows.sum())}/{len(rows)}", flush=True)
            _ho_is_target_sp = self._ho_sp_rows[species[:, 0].long().cpu().numpy()]   # (B,)

        # Known-gf-conditional source dropout needs the gf LABEL, not its embedding, so the
        # raw label-indices are read here for the same reason as species above.
        _gf_known = None
        if self.p_source_drop_known > 0:
            if os.environ.get('DEVO_GPU_EMBED', '1').strip() == '0':
                raise RuntimeError("p_source_drop_known needs DEVO_GPU_EMBED=1 (it reads the "
                                   "raw growth-factor label-index)")
            if self._gf_unknown_rows is None:
                _ix = self._emb_ds._gf_ix
                rows = np.zeros(max(_ix.values()) + 1, dtype=bool)
                for _lab, _i in _ix.items():
                    rows[_i] = str(_lab).split('_growth_factor_')[-1] == 'unknown'
                if not rows.any():
                    raise RuntimeError("[srcdrop-known] no 'unknown' growth_factor in the "
                                       "vocabulary -- every row would count as known")
                self._gf_unknown_rows = rows
                print(f"[srcdrop-known] p={self.p_source_drop_known}; 'unknown' gf rows in "
                      f"vocabulary: {int(rows.sum())}/{len(rows)}", flush=True)
            _gf_known = th.from_numpy(~self._gf_unknown_rows[growthfactor.long().cpu().numpy()])

        # opt2: if the dataloader yielded label-indices, gather embeddings on GPU here.
        stage, species, growthfactor, disease, drug = self._gpu_emb(stage, species, growthfactor, disease, drug)

        

        # Lazy: move GPU PCA / scVI tensors to device on first batch.
        if self._gpu_pca_V is None and getattr(self, '_gpu_pca_V_np', None) is not None:
            dev_ = dist_util.dev()
            self._gpu_pca_V = th.from_numpy(self._gpu_pca_V_np).to(dev_)
            self._gpu_pca_mean = th.from_numpy(self._gpu_pca_mean_np).to(dev_)
            if self._gpu_pca_scale_np is not None:
                self._gpu_pca_scale = th.from_numpy(self._gpu_pca_scale_np).to(dev_)
        if self._gpu_scvi_encoder is not None and not self._gpu_scvi_on_device:
            self._gpu_scvi_encoder.to(dist_util.dev())
            self._gpu_scvi_on_device = True

        for i in range(0, video.shape[0], self.microbatch):
            micro = video[i : i + self.microbatch].to(dist_util.dev())
            # ZINB mode: dataloader yields RAW counts. Keep a raw copy for
            # the ZINB likelihood, then convert to log1p(TP10K) for the
            # diffusion model input. Mutually exclusive with PCA/scVI GPU
            # transforms (they expect log1p input already).
            micro_raw = None
            micro_lib = None
            if self.lambda_zinb > 0:
                if self._gpu_pca_V is not None or self._gpu_scvi_encoder is not None:
                    raise RuntimeError("lambda_zinb > 0 is incompatible with GPU PCA / scVI "
                                       "input transforms; expects raw-count zarr.")
                micro_raw = micro                              # (B, T, G) raw counts
                micro_lib = micro_raw.sum(dim=-1, keepdim=True).clamp(min=1.0)  # (B, T, 1)
                micro = th.log1p(micro_raw / micro_lib * 1e4)
            # GPU input transform: (B, T, G) -> (B, T, K). Done once per micro
            # so all downstream code sees already-reduced dimension.
            if self._gpu_pca_V is not None:
                micro = (micro - self._gpu_pca_mean) @ self._gpu_pca_V
                if self._gpu_pca_scale is not None:
                    micro = micro / self._gpu_pca_scale
            elif self._gpu_scvi_encoder is not None:
                micro = self._gpu_scvi_encode(micro)
            # DEVO_LATENT (2026-10-13, devo/latent.py): encode every frame to the K-dim latent space. The flow sees DETACHED latents; a learned
            # codec is trained by the reconstruction loss on the real (non-padding) frames, added to the loss below.
            self._latent_rec = None; self._micro_gene = None; self._micro_gene_all = None
            _codec = get_codec(self.model)
            if _codec is not None:
                if self.lambda_zinb > 0:
                    raise RuntimeError("DEVO_LATENT is incompatible with lambda_zinb")
                _codec.trained.fill_(1.0)
                _real = micro.abs().sum(-1) > 0                       # padding frames are all zero
                if _codec.mode == "ae":
                    self._latent_rec = _codec.rec_loss(micro[_real])
                    logger.logkv_mean("reg/latent_rec", self._latent_rec.item())
                self._micro_gene = micro if getattr(_codec, "src_gene", False) else None      # DEVO_LATENT_SRC=gene keeps the source in genes
                self._micro_gene_all = micro                                                   # gene-space frames (DEVO_NFT rewards)
                # DEVO_LATENT_JOINT=full (2026-10-26, default off): do NOT detach, so the flow loss also trains the encoder (fully joint).
                micro = _codec.encode(micro) if os.environ.get("DEVO_LATENT_JOINT", "") == "full" else _codec.encode(micro).detach()
            micro_cond_species = species[i : i + self.microbatch].to(dist_util.dev())
            micro_cond_frame = frame[i : i + self.microbatch].to(dist_util.dev())
            micro_cond_stage = stage[i : i + self.microbatch].to(dist_util.dev())
            micro_cond_stage_u = stage_u[i : i + self.microbatch].to(dist_util.dev())
            micro_cond_gf = growthfactor[i : i + self.microbatch].to(dist_util.dev())
            micro_cond_disease = disease[i : i + self.microbatch].to(dist_util.dev())
            micro_cond_drug = drug[i : i + self.microbatch].to(dist_util.dev())
            # CT labels (strings) stay on CPU — used only for grouping.
            if real_cell_type is not None:
                micro_rct = real_cell_type[i : i + self.microbatch]   # (B, T)
            else:
                micro_rct = None
            micro_gf_known = (_gf_known[i : i + self.microbatch].to(dist_util.dev())
                              if _gf_known is not None else None)

            # --- HELD-OUT CELL TYPES (target side). One vectorised pass per microbatch:
            # a [B, T] bool of frames ALLOWED as a generation target. No per-cell string
            # comparison beyond this np.isin over B*T short labels (~1e3 per microbatch,
            # the same shape as the label work the dataloader already does per chunk), and
            # no per-row Python loop anywhere. Computed from the rct array the collate
            # already carries, so it is aligned with `micro` by construction -- there is no
            # separate frame-index bookkeeping to get off by one.
            ho_valid = None
            if self.heldout_ct is not None:
                if micro_rct is None:
                    raise RuntimeError("DEVO_HELDOUT_CT set but the dataloader yielded no "
                                       "real_cell_type (old 10-element collate path)")
                _rct = np.asarray(micro_rct, dtype=str)
                if _rct.shape[1] != micro.shape[1]:
                    raise RuntimeError(f"real_cell_type frames {_rct.shape[1]} != video frames "
                                       f"{micro.shape[1]}; the holdout mask would be misaligned")
                _sp_b = _ho_is_target_sp[i : i + self.microbatch][:, None]      # (B, 1)
                ho_valid = ~(np.isin(_rct, self.heldout_ct) & _sp_b)  # True = may be a target
                # A trajectory is usable iff SOME frame j>=1 is allowed (any i<j then works).
                usable = ho_valid[:, 1:].any(axis=1)
                if self._ho_observe:
                    usable = np.ones_like(usable)                   # measure only, drop nothing
                if not usable.all():
                    # Drop the trajectory. Explicitly NOT a fallback to uniform sampling --
                    # that is precisely the failure mode this whole exercise is about.
                    keep = np.where(usable)[0]
                    self._heldout_ct_dropped_traj += int(len(usable) - len(keep))
                    if len(keep) == 0:
                        continue
                    kt = th.from_numpy(keep).to(micro.device)
                    micro = micro.index_select(0, kt)
                    if micro_raw is not None:
                        micro_raw = micro_raw.index_select(0, kt)
                        micro_lib = micro_lib.index_select(0, kt)
                    (micro_cond_species, micro_cond_frame, micro_cond_stage, micro_cond_stage_u,
                     micro_cond_gf, micro_cond_disease, micro_cond_drug) = [
                        t.index_select(0, kt) for t in
                        (micro_cond_species, micro_cond_frame, micro_cond_stage,
                         micro_cond_stage_u, micro_cond_gf, micro_cond_disease, micro_cond_drug)]
                    micro_rct = micro_rct[keep]
                    ho_valid = ho_valid[keep]
                    _sp_b = _sp_b[keep]
                    if micro_gf_known is not None:
                        micro_gf_known = micro_gf_known.index_select(0, kt)

            B, T, D = micro.shape
            t_sample, weights = self.schedule_sampler.sample(B, dist_util.dev())

            weights_expanded = weights.unsqueeze(1).expand(B, T - 1).reshape(-1)
            t_expanded = t_sample.unsqueeze(1).expand(B, T - 1).reshape(-1)

            
            # previous frames

            if self.random_frame_pairs:
                # Random non-adjacent pairs: for each trajectory in the
                # microbatch, pick T-1 (i, j) pairs uniformly with j > i so the
                # Δu signal spans the full trajectory range, breaking the
                # "ΔU = stage-pair label" shortcut. Gather video frames AND
                # conditioning rows for the matching (i, j) indices.
                dev_ = micro.device
                if ho_valid is not None and not self._ho_observe:
                    # Held-out-CT draw: uniform over ALLOWED targets, in one shot. No
                    # rejection loop, no resampling, and no uniform fallback: `i` is drawn
                    # only from positions that still have an allowed j after them, so every
                    # j-row of W has support by construction.
                    if float(getattr(self, 'dt_short_bias', 1.0)) != 1.0:
                        raise ValueError("dt_short_bias is not applied under DEVO_HELDOUT_CT; "
                                         "refusing to train with a silently different Δt prior")
                    vj = th.from_numpy(ho_valid).to(dev_)                       # [B, T] bool
                    ar = th.arange(T, device=dev_)
                    later = ar.view(1, 1, T) > ar.view(1, T, 1)                 # [1, T, T] j > i
                    allowed = vj.unsqueeze(1) & later                           # [B, T(i), T(j)]
                    # DEVO_PAIR_BREAK_U=<u> (2026-10-12, unset = unchanged): TWO-CHAIN training for the species of the held-out filter (mouse).
                    # A pair may not cross the given developmental coordinate: source and target must lie on the same side (u < thr or
                    # u >= thr). With 0.3815 the mouse chain splits between E8.5a (u 0.38, older atlas) and E8.5b (u 0.383, newer atlas), so
                    # no training pair maps cells of one atlas onto the other. Rows of other species are not restricted.
                    _bu = os.environ.get("DEVO_PAIR_BREAK_U", "").strip()
                    if _bu:
                        _u = micro_cond_stage_u.reshape(B, T, -1)[..., 0].float().to(dev_)
                        _seg = (_u >= float(_bu)) & th.from_numpy(np.asarray(_sp_b, dtype=bool)).to(dev_).view(B, 1)
                        _same = (_seg.unsqueeze(2) == _seg.unsqueeze(1))
                        # DEVO_PAIR_BREAK_W (default 0 = crossing pairs removed): relative sampling weight of a pair that crosses the break. A small
                        # positive value keeps a few crossing pairs, so the model still sees the direction of time across the break (the hard
                        # split lost accuracy at E8.25, the first held-out stage after the last training stage of the first chain).
                        _bw = float(os.environ.get("DEVO_PAIR_BREAK_W", "0") or 0)
                        _pw = allowed.float() * (_same.float() + (1.0 - _same.float()) * _bw)
                        allowed = allowed & _same
                        self._pb_n = getattr(self, '_pb_n', 0) + int(bool(_seg.any()))
                        if bool(_seg.any()) and (self._pb_n <= 3 or self.step % 5000 == 0):
                            print(f"[pair-break] u>={_bu}: post-break frames per restricted row {float(_seg.float().sum(1)[_seg.any(1)].mean()) if _seg.any() else 0:.1f} of {T}; "
                                  f"allowed pairs {int(allowed.sum())} of {int((vj.unsqueeze(1) & later).sum())}; u range [{float(_u.min()):.3f}, {float(_u.max()):.3f}]", flush=True)
                    _wm = _pw if (_bu and _bw > 0) else allowed.float()            # pair weights [B, T(i), T(j)]
                    ok_i = (_wm.sum(-1) > 0)[:, :T - 1].float()                  # [B, T-1]
                    i_idx = th.multinomial(ok_i, T - 1, replacement=True)       # [B, T-1]
                    W = _wm.gather(1, i_idx.unsqueeze(-1).expand(B, T - 1, T))
                    j_idx = th.multinomial(W.reshape(B * (T - 1), T), 1).reshape(B, T - 1)
                    max_off = None
                else:
                    i_idx = th.randint(0, T - 1, (B, T - 1), device=dev_)
                    max_off = (T - 1 - i_idx).clamp(min=1).float()
                # PAIR SAMPLER (DEVO_PAIR_SAMPLER, default "uniform"). Two defects in the
                # original scheme, measured 2026-09-03 by replaying the sampler:
                #
                #  (a) COVERAGE. offset = floor(r * m) with m = T-1-i lands in {0..m-1}, and
                #      clamp(min=1) makes it {1..m-1} -- so offset <= T-2-i and j <= T-2 for
                #      every i <= T-3. Only i = T-2 (where m=1 and the clamp forces 1) can
                #      reach the last frame. For T=13 that leaves 11 of 78 pairs with
                #      probability ZERO -- every (i, 12) except (11, 12) -- so P(dt = T-1) = 0
                #      and the full-trajectory transition is never trained on.
                #
                #  (b) dt DISTRIBUTION. i is uniform but the offset range SHRINKS with i, so
                #      P(i,j) = 1/((T-1)(T-1-i)): late-starting pairs are over-sampled and
                #      dt=1 takes 43% of all pairs at T=13. That is an implicit prior nobody
                #      chose.
                #
                # Modes:
                #   full (DEFAULT)    -- fixes coverage only (offset = 1 + floor(r*m) spans
                #                        {1..m}), keeping the i-uniform prior every existing model
                #                        was trained under. Chosen as the default because it
                #                        changes ONLY what was broken, and because the resulting
                #                        target marginal rises hardest into the late frames
                #                        (T=13: 0.259 on the last frame vs 0.153 for `uniform`) --
                #                        which is where the cell-type diversity is, so the harder
                #                        transitions get the most samples.
                #   uniform           -- exactly uniform over the C(T,2) ordered pairs: draw i
                #                        with P(i) proportional to m_i = T-1-i, then j uniform
                #                        in {i+1..T-1}, giving P(i,j) = 1/C(T,2). Full support.
                #   legacy            -- the original behaviour, bugs included. REQUIRED to
                #                        reproduce any model trained before 2026-09-03.
                _pm = os.environ.get("DEVO_PAIR_SAMPLER", "full").strip().lower()
                if _pm not in ("uniform", "full", "legacy"):
                    raise ValueError(f"DEVO_PAIR_SAMPLER must be uniform|full|legacy, got {_pm!r}")
                if max_off is not None:
                    _b = float(getattr(self, 'dt_short_bias', 1.0))
                    if _pm == "uniform":
                        if _b != 1.0:
                            raise ValueError(
                                "dt_short_bias reshapes the offset draw, which would destroy the "
                                "uniform-over-pairs property. Use DEVO_PAIR_SAMPLER=full with "
                                "dt_short_bias, or set dt_short_bias=1.")
                        # P(i) proportional to the number of valid j after i
                        _w = (T - 1 - th.arange(T - 1, device=dev_)).float()
                        i_idx = th.multinomial(_w, B * (T - 1), replacement=True).view(B, T - 1)
                        _m = (T - 1 - i_idx).float()
                        offset = 1 + (th.rand(B, T - 1, device=dev_) * _m).long()
                        j_idx = (i_idx + offset).clamp(max=T - 1)
                    elif _pm == "full":
                        _r = th.rand(B, T - 1, device=dev_)
                        if _b != 1.0:
                            _r = _r ** _b
                        offset = 1 + (_r * max_off).long()
                        j_idx = (i_idx + offset).clamp(max=T - 1)
                    else:   # legacy
                        _r = th.rand(B, T - 1, device=dev_)
                        if _b != 1.0:
                            _r = _r ** _b
                        offset = (_r * max_off).long().clamp(min=1)
                        j_idx = (i_idx + offset).clamp(max=T - 1)
                    if self.step == 0:
                        print(f"[pair-sampler] mode={_pm} T={T} dt_short_bias={_b}", flush=True)

                # BACKWARD PAIRS (DEVO_BACKWARD_FRAC, default 0 = unchanged).
                #
                # Every pair above has j > i, so every Delta-u the model ever sees is POSITIVE and
                # asking it to predict an earlier day is out of distribution. That matters for the
                # D2 extrapolation, where the checkable biology (progenitor-stage phenotypes) lies
                # BEFORE the single observed timepoint, not after it.
                #
                # A trajectory is already a chain of OT-coupled cells through the days, so the
                # reverse pair (j, i) is the SAME correspondence read the other way -- there is no
                # coupling to transpose and no new data to build. Swapping a fraction of the pairs
                # therefore teaches negative Delta-u at essentially no cost.
                #
                # Kept a fraction rather than 0.5 so the forward task, which is what deployment
                # uses, keeps most of the capacity. The swap is applied AFTER the held-out-CT
                # filter has chosen j, so a swapped pair could put a held-out CT in the SOURCE
                # slot -- which is allowed (the constraint is on targets) -- but the target of a
                # swapped pair is the old i, drawn from all positions, so it is re-checked below.
                _bf = float(os.environ.get("DEVO_BACKWARD_FRAC", "0") or 0)
                if _bf > 0:
                    if not (0 < _bf <= 0.5):
                        raise ValueError(f"DEVO_BACKWARD_FRAC must be in (0, 0.5], got {_bf}")
                    _swap = th.rand(i_idx.shape, device=dev_) < _bf
                    if ho_valid is not None and not self._ho_observe:
                        # A swap makes the OLD SOURCE the target, and the held-out filter only ever
                        # vetted j. Rather than refuse outright (the first version did, and it just
                        # blocked the run, because run_ft_chain sets HOLDOUT_CT=1 to stop the
                        # finetune re-introducing the three held-out MOUSE cell types), swap only
                        # where the reversed target is allowed. The rest stay forward, so the
                        # realised backward fraction is <= _bf and is logged, never assumed.
                        _vj = th.from_numpy(ho_valid).to(dev_)
                        _ok = _vj.gather(1, i_idx)          # is the OLD SOURCE a legal target?
                        _swap = _swap & _ok
                    i_new = th.where(_swap, j_idx, i_idx)
                    j_idx = th.where(_swap, i_idx, j_idx)
                    i_idx = i_new
                    if self.step % self.log_interval == 0:
                        _r_real = float(_swap.float().mean().item())
                        print(f"[backward-pairs] requested frac={_bf:.2f}, REALISED {_r_real:.3f} "
                              f"at step {self.step}: {int(_swap.sum().item())}/{_swap.numel()} "
                              f"pairs reversed (negative Delta-u)"
                              + ("" if ho_valid is None or self._ho_observe
                                 else "  [reduced: reversed targets must clear the held-out-CT "
                                      "filter]"), flush=True)

                if ho_valid is not None:
                    # Same tally in both modes: filtering => must be 0; observing => this is
                    # the "before" number that shows the filter had something to remove.
                    _bad = int((~th.from_numpy(ho_valid).to(dev_).gather(1, j_idx)).sum().item())
                    self._heldout_ct_seen += _bad
                    self._heldout_ct_kept += int(j_idx.numel())
                    if _bad and not self._ho_observe:
                        raise RuntimeError(f"[heldout-ct] {_bad} sampled targets are held-out "
                                           f"cell types -- the filter is not working")
                    if self._ho_audit:
                        # Tally the SPECIES-QUALIFIED target label, so a zebrafish 'hindbrain'
                        # can never be mistaken for a mouse holdout violation in the log.
                        _sel = np.take_along_axis(np.asarray(micro_rct, dtype=str),
                                                  j_idx.cpu().numpy(), axis=1)
                        _sel = np.where(_sp_b, np.char.add(self._ho_species + ':', _sel),
                                        _sel).ravel()
                        _u, _c = np.unique(_sel, return_counts=True)
                        for _k, _v in zip(_u.tolist(), _c.tolist()):
                            self._ho_counter[_k] = self._ho_counter.get(_k, 0) + _v
                    if self.step % self.log_interval == 0:
                        _rej = float((~ho_valid).mean())
                        print(f"[heldout-ct] step {self.step} "
                              f"({'observe' if self._ho_observe else 'filter'}): "
                              f"{_rej:.3%} of frames are held-out CTs, "
                              f"{self._heldout_ct_kept} targets drawn, "
                              f"{self._heldout_ct_seen} of them held-out, "
                              f"{self._heldout_ct_dropped_traj} trajectories dropped", flush=True)
                        if self._ho_audit:
                            _top = sorted(self._ho_counter.items(), key=lambda kv: -kv[1])
                            _ho_q = {f"{self._ho_species}:{c}" for c in self.heldout_ct}
                            _hit = {k: v for k, v in _top if k in _ho_q}
                            print(f"[heldout-ct] target CTs drawn ({len(_top)} distinct), "
                                  f"top10={_top[:10]}, held-out drawn={_hit}", flush=True)

                def _gather2(t, idx):
                    if t.dim() == 2:
                        return t.gather(1, idx)
                    return t.gather(1, idx.unsqueeze(-1).expand(-1, -1, t.size(-1)))

                x_prev_all = _gather2(micro if self._micro_gene is None else self._micro_gene, i_idx)        # [B, T-1, D] (genes for DEVO_LATENT_SRC=gene)
                x_curr_all = _gather2(micro, j_idx)        # [B, T-1, D]
                self._x_curr_gene_all = _gather2(self._micro_gene_all if self._micro_gene_all is not None else micro, j_idx)   # DEVO_NFT
                if self.lambda_zinb > 0:
                    x_curr_raw_all = _gather2(micro_raw, j_idx)   # [B, T-1, G_raw]
                    lib_target_all = _gather2(micro_lib, j_idx)   # [B, T-1, 1]
                cond_pairs = {}
                for nm, t in [('frame', micro_cond_frame),
                              ('stage', micro_cond_stage),
                              ('stage_u', micro_cond_stage_u),
                              ('species', micro_cond_species),
                              ('gf', micro_cond_gf),
                              ('disease', micro_cond_disease),
                              ('drug', micro_cond_drug)]:
                    cond_pairs[nm] = (_gather2(t, i_idx), _gather2(t, j_idx))

                def _concat_pair(P, C):
                    """[prev|curr] concat for pre-gathered random pairs."""
                    if P.dim() == 2:
                        P = P.unsqueeze(-1)
                        C = C.unsqueeze(-1)
                    return torch.cat([P, C], dim=-1).reshape(-1, P.shape[-1] * 2)
            else:
                x_prev_all = (micro if self._micro_gene is None else self._micro_gene)[:, :-1, :]              # [B, T-1, D]
                x_curr_all = micro[:, 1:, :]               # [B, T-1, D]
                self._x_curr_gene_all = (self._micro_gene_all if self._micro_gene_all is not None else micro)[:, 1:, :]   # DEVO_NFT
                if self.lambda_zinb > 0:
                    x_curr_raw_all = micro_raw[:, 1:, :]   # [B, T-1, G_raw]
                    lib_target_all = micro_lib[:, 1:, :]   # [B, T-1, 1]
                # Logical stage indices for adjacency: source[t]=t, target[t]=t+1.
                # Used by X-Cell loss bucketing; cheap to construct even when unused.
                _dev = micro.device
                i_idx = th.arange(T - 1, device=_dev).unsqueeze(0).expand(B, -1).contiguous()
                j_idx = i_idx + 1
                cond_pairs = None

                # Helpers for the recursive-unroll block below — adjacency defines i_idx
                # but not these (the random branch does); replicate so recursive unroll
                # can run on adjacent pairs too (the substit-good/rollout-bad base).
                def _gather2(t, idx):
                    if t.dim() == 2:
                        return t.gather(1, idx)
                    return t.gather(1, idx.unsqueeze(-1).expand(-1, -1, t.size(-1)))

                def _concat_pair(P, C):
                    if P.dim() == 2:
                        P = P.unsqueeze(-1)
                        C = C.unsqueeze(-1)
                    return torch.cat([P, C], dim=-1).reshape(-1, P.shape[-1] * 2)

            # Optional: break per-cell OT pairing. For each frame index, shuffle
            # the batch dimension of x_curr_all so the target cell at stage T
            # paired with a source cell from trajectory v gets replaced by a
            # target cell at the same stage T from a different trajectory v'.
            # Tests whether the per-cell OT pairing helps (signal that linear
            # baselines miss) or hurts (mispair noise — measured ~50% at late
            # stages). Conditioning rows are NOT shuffled because target-side
            # conditioning is stage-derived, not cell-derived, in the devo
            # data. Only the cell CONTENT moves to a different trajectory.
            if getattr(self, 'shuffle_targets', False):
                B_loc, T_m1, D_loc = x_curr_all.shape
                # Per-frame batch permutations [B, T-1]
                perm = th.stack([
                    th.randperm(B_loc, device=x_curr_all.device)
                    for _ in range(T_m1)
                ], dim=1)
                frame_idx_arange = th.arange(T_m1, device=x_curr_all.device)
                x_curr_all = x_curr_all[perm, frame_idx_arange[None, :].expand(B_loc, -1)]

            # WITHIN-SOURCE-CT target shuffle (ctdist ablation). Permute targets
            # only among cells sharing the same source CT, so p(target|source-CT)
            # is preserved but the per-cell coupling is gone. Source CT for the
            # target at frame t = the source frame t's CT = micro_rct[:, t].
            if getattr(self, 'shuffle_targets_within_ct', False) and micro_rct is not None:
                assert not getattr(self, 'shuffle_targets', False), \
                    "set only one of shuffle_targets / shuffle_targets_within_ct"
                B_loc, T_m1, _ = x_curr_all.shape
                rct = np.asarray(micro_rct)                  # [B, T] source-CT labels
                for t in range(T_m1):
                    src_ct = rct[:, t]                        # source CT per cell
                    new_t = x_curr_all[:, t, :].clone()
                    for c in np.unique(src_ct):
                        idx = np.where(src_ct == c)[0]
                        if idx.size > 1:
                            p = idx[th.randperm(idx.size).numpy()]
                            new_t[idx] = x_curr_all[p, t, :]
                    x_curr_all[:, t, :] = new_t

            x_curr_batch = x_curr_all.reshape(-1, D)       # [B*(T-1), D]
            x_prev_all_used = x_prev_all.clone()

            # RECURSIVE MULTI-STEP UNROLL (real autoregressive). For each pair (i, j),
            # regenerate the SOURCE frame i by chaining `depth` TRUE generations from
            # frame (i-depth): each step generates the next frame from the PREVIOUS
            # GENERATION (compounding drift), NOT from real data. The drifted source
            # then trains the i->j velocity (+ aux losses) -> the model learns to map
            # its own accumulated-error inputs back to truth. Unlike ss_repredict (1
            # generation deep, real-target-anchored), this matches what long rollout
            # actually feeds the model. no_grad on the source chain. Gated by flag.
            # NOTE: runs on BOTH random and adjacent pairing (i_idx + helpers exist in
            # both branches). Adjacent is the substit-good/rollout-bad base this targets.
            if (getattr(self, 'recursive_unroll_depth', 0) >= 1
                    and torch.rand(1).item() < getattr(self, 'recursive_unroll_prob', 1.0)):
                with torch.no_grad():
                    dev_ = micro.device
                    depth = int(self.recursive_unroll_depth)
                    nstep = int(getattr(self, 'recursive_unroll_steps', 8))
                    cur = (i_idx - depth).clamp(min=0)             # [B, T-1] start frame
                    x = _gather2(micro, cur)                       # [B, T-1, D] real start
                    for _ in range(depth):
                        nxt = torch.minimum(cur + 1, i_idx)
                        cp = {nm: (_gather2(t, cur), _gather2(t, nxt)) for nm, t in [
                              ('frame', micro_cond_frame), ('stage', micro_cond_stage),
                              ('stage_u', micro_cond_stage_u), ('species', micro_cond_species),
                              ('gf', micro_cond_gf), ('disease', micro_cond_disease),
                              ('drug', micro_cond_drug)]}
                        mk = {'frame': _concat_pair(*cp['frame']),   'stage': _concat_pair(*cp['stage']),
                              'stage_u': _concat_pair(*cp['stage_u']), 'species': _concat_pair(*cp['species']),
                              'growthfactor': _concat_pair(*cp['gf']), 'disease': _concat_pair(*cp['disease']),
                              'drug': _concat_pair(*cp['drug']),
                              'zero_mask': torch.zeros_like(x.reshape(-1, D)).bool()}
                        x_gen = self._fm_generate(x.reshape(-1, D), mk, n_steps=nstep).reshape(B, T - 1, D)
                        advancing = (cur < i_idx).unsqueeze(-1)    # cells not yet at frame i
                        x = torch.where(advancing, x_gen, x)
                        cur = nxt
                    mask = (i_idx > 0).reshape(-1, 1)              # i==0 keeps real source
                    x_prev_all_used = torch.where(
                        mask, x.reshape(-1, D), x_prev_all.reshape(-1, D)).reshape(B, T - 1, D)


            # SS-REPREDICT — scheduled sampling that COEXISTS with random_frame_pairs.
            # The classic block below shifts adjacent predictions (x_pred_shifted), which
            # is meaningless for non-adjacent (i,j) pairs. Here we instead re-predict EACH
            # pair's OWN source frame i from an earlier frame i'<i and substitute that
            # model-generated source (prob ramp), so the source is a real model output —
            # matching autoregressive-rollout exposure for arbitrary time gaps.
            if (self.scheduled_sampling_prob > 0.0
                    and getattr(self, 'random_frame_pairs', False)
                    and getattr(self, 'ss_repredict_source', False)):
                if torch.rand(1).item() < self.scheduled_sampling_prob:
                    with torch.no_grad():
                        dev_ = micro.device
                        # predecessor i' uniform in [0, i-1]; pairs with i==0 keep real source
                        ip = (torch.rand(B, T - 1, device=dev_) * i_idx.float()).long()
                        ip = torch.minimum(ip, (i_idx - 1).clamp(min=0))
                        has_pred = (i_idx > 0)
                        x_src_in = _gather2(micro, ip).reshape(-1, D)     # source = frame i'
                        x_tgt_pred = x_prev_all.reshape(-1, D)            # predict frame i
                        cp = {nm: (_gather2(t, ip), _gather2(t, i_idx)) for nm, t in [
                              ('frame', micro_cond_frame), ('stage', micro_cond_stage),
                              ('stage_u', micro_cond_stage_u), ('species', micro_cond_species),
                              ('gf', micro_cond_gf), ('disease', micro_cond_disease),
                              ('drug', micro_cond_drug)]}
                        mk_pred = {
                            'frame': _concat_pair(*cp['frame']),   'stage': _concat_pair(*cp['stage']),
                            'stage_u': _concat_pair(*cp['stage_u']), 'species': _concat_pair(*cp['species']),
                            'growthfactor': _concat_pair(*cp['gf']), 'disease': _concat_pair(*cp['disease']),
                            'drug': _concat_pair(*cp['drug']),
                            'zero_mask': torch.zeros_like(x_tgt_pred).bool(),
                        }
                        if getattr(self.diffusion, 'flow_matching', False):
                            x_pred = self._fm_predict_xstart(x_src_in, x_tgt_pred, t_expanded, mk_pred)
                        else:
                            x_eff = (x_tgt_pred - x_src_in
                                     if getattr(self.diffusion, 'residual_target', False) else x_tgt_pred)
                            noise = torch.randn_like(x_eff)
                            x_noisy = self.diffusion.q_sample(x_start=x_eff, t=t_expanded, noise=noise)
                            x_pred = self.diffusion.ddim_sample(
                                model=self.ddp_model, prev_frames=x_src_in,
                                current_noisy_frame=x_noisy, timesteps=t_expanded,
                                model_kwargs=mk_pred)['sample']
                            if getattr(self.diffusion, 'residual_target', False):
                                x_pred = x_pred * getattr(self.diffusion, 'residual_scale', 1.0) + x_src_in
                        mask = ((torch.rand(B, T - 1, device=dev_) < self.scheduled_sampling_prob)
                                & has_pred).reshape(-1, 1)
                        x_prev_all_used = torch.where(
                            mask, x_pred, x_prev_all.reshape(-1, D)).reshape(B, T - 1, D)

            # Classic adjacency SS: only when NOT random-pair sampling (x_pred_shifted
            # assumes adjacent ordering). Mutually exclusive with the repredict branch above.
            if (self.scheduled_sampling_prob > 0.0
                    and not getattr(self, 'random_frame_pairs', False)):
                if torch.rand(1).item() < self.scheduled_sampling_prob:
                    with torch.no_grad():
                        x_prev_batch_gt = x_prev_all.reshape(-1, D)
                        
                        model_kwargs_pred = {
                            'frame': concat_prev_curr(micro_cond_frame),
                            'stage': concat_prev_curr(micro_cond_stage),
                            'stage_u': concat_prev_curr(micro_cond_stage_u),
                            'species': concat_prev_curr(micro_cond_species),
                            'growthfactor': concat_prev_curr(micro_cond_gf),
                            'disease': concat_prev_curr(micro_cond_disease),
                            'drug': concat_prev_curr(micro_cond_drug),
                            'zero_mask': torch.zeros_like(x_curr_batch).bool(),  # dummy
                        }
                        
                        #print(concat_prev_curr(micro_cond_gf).shape)
                        x_curr_clean = x_curr_all.reshape(-1, D)  # [B*(T-1), D]

                        if getattr(self.diffusion, "flow_matching", False):
                            # FM emits velocity, not eps — ddim_sample would decode
                            # garbage. Use the one-step velocity reconstruction to
                            # generate the source for scheduled sampling.
                            x_pred_denoised = self._fm_predict_xstart(
                                x_prev_batch_gt, x_curr_clean, t_expanded, model_kwargs_pred
                            ).reshape(B, T - 1, D)
                        else:
                            noise = torch.randn_like(x_curr_clean)

                            # Residual-target: diffusion operates on (target - source).
                            if getattr(self.diffusion, "residual_target", False):
                                x_start_eff = x_curr_clean - x_prev_batch_gt
                            else:
                                x_start_eff = x_curr_clean

                            x_curr_noisy = self.diffusion.q_sample(x_start=x_start_eff, t=t_expanded, noise=noise)

                            x_pred_denoised = self.diffusion.ddim_sample(
                                model = self.ddp_model,
                                prev_frames = x_prev_batch_gt,
                                current_noisy_frame=x_curr_noisy,
                                timesteps=t_expanded,
                                model_kwargs = model_kwargs_pred
                            )['sample'].reshape(B, T - 1, D)

                            # ddim_sample output is in residual space when residual_target;
                            # restore target space so downstream scheduled-sampling prev
                            # replacement and contrastive loss stay consistent.
                            if getattr(self.diffusion, "residual_target", False):
                                _rs = getattr(self.diffusion, "residual_scale", 1.0)
                                x_pred_denoised = x_pred_denoised * _rs + x_prev_all
                        
                        mask = (torch.rand(B, T - 1, device=micro.device) < self.scheduled_sampling_prob).unsqueeze(-1)
                        
                        x_pred_shifted = torch.cat([x_prev_all[:, :1, :] , x_pred_denoised[:, :-1, :]], dim=1)  
                        x_prev_all_used = torch.where(mask, x_pred_shifted, x_prev_all)


            x_prev_batch = x_prev_all_used.reshape(-1, x_prev_all_used.shape[-1])      # source dim may differ from D (DEVO_LATENT_SRC=gene)

            # CFG source-dropout: replace a random fraction of source rows with the learned
            # null-source token so the model learns to generate from the CT label alone
            # (and, combined with gf='unknown' from half_half data, sees the both-dropped
            # unconditional needed for classifier-free guidance at inference).
            if self.p_source_drop > 0:
                _mdl = getattr(self.ddp_model, "module", self.ddp_model)
                _drop = (torch.rand(x_prev_batch.shape[0], device=x_prev_batch.device) < self.p_source_drop)
                x_prev_batch = torch.where(_drop[:, None],
                                           _mdl.null_source[None, :].to(x_prev_batch.dtype),
                                           x_prev_batch)

            # Known-gf-conditional source dropout: same null-source substitution, but only on
            # rows whose TARGET carries a real cell-type label. gf is constant in unknown-ness
            # along a trajectory, so the target's flag also describes the source's.
            if self.p_source_drop_known > 0:
                _mdl = getattr(self.ddp_model, "module", self.ddp_model)
                _kn = micro_gf_known.gather(1, j_idx).reshape(-1)          # [B*(T-1)] bool
                _drop = (torch.rand(x_prev_batch.shape[0], device=x_prev_batch.device)
                         < self.p_source_drop_known) & _kn
                x_prev_batch = torch.where(_drop[:, None],
                                           _mdl.null_source[None, :].to(x_prev_batch.dtype),
                                           x_prev_batch)
                if self.step % self.log_interval == 0:
                    print(f"[srcdrop-known] step {self.step}: {float(_kn.float().mean()):.1%} of "
                          f"pairs have a known gf, {float(_drop.float().mean()):.1%} of all pairs "
                          f"had their source dropped", flush=True)

            zero_mask = (x_curr_batch == 0) & (torch.rand_like(x_curr_batch.float()) < 0.5)

            if cond_pairs is not None:
                # Random-pair path: build conditioning from gathered (i, j).
                model_kwargs = {
                    'frame':        _concat_pair(*cond_pairs['frame']),
                    'stage':        _concat_pair(*cond_pairs['stage']),
                    'stage_u':      _concat_pair(*cond_pairs['stage_u']),
                    'species':      _concat_pair(*cond_pairs['species']),
                    'growthfactor': _concat_pair(*cond_pairs['gf']),
                    'disease':      _concat_pair(*cond_pairs['disease']),
                    'drug':         _concat_pair(*cond_pairs['drug']),
                    'zero_mask':    zero_mask,
                }
            else:
                model_kwargs = {
                    'frame': concat_prev_curr(micro_cond_frame),          # [B*T, 2]
                    'stage': concat_prev_curr(micro_cond_stage),          # [B*T, 2*D]
                    'stage_u': concat_prev_curr(micro_cond_stage_u),
                    'species': concat_prev_curr(micro_cond_species),
                    'growthfactor': concat_prev_curr(micro_cond_gf),
                    'disease': concat_prev_curr(micro_cond_disease),
                    'drug': concat_prev_curr(micro_cond_drug),
                    'zero_mask': zero_mask                                # [B*T, D]
                }
                if _extra is not None:
                    # the model reads 'spatial' and 'concentration'; 'mask' is carried for completeness
                    for _k in ('concentration', 'spatial', 'mask'):
                        _v = _extra.get(_k)
                        model_kwargs[_k] = concat_prev_curr(_v[i : i + self.microbatch].to(dist_util.dev())) if _v is not None else None
            

            
            loss_dict = self.diffusion.training_losses(
                model=self.ddp_model,
                x_start=x_curr_batch,
                prev_frames=x_prev_batch,
                t=t_expanded,
                model_kwargs=model_kwargs
            )
            
            
            
            videos_mask = videos_mask.view(B * T, -1)
            masked_weights = weights_expanded * videos_mask
            loss = self.lambda_diffusion * (loss_dict["loss"] * masked_weights).sum() / masked_weights.sum()
            # DEVO_NFT=1 (2026-10-24, default off): reward post-training (devo/nft_posttrain.py) REPLACES the flow-matching loss.
            if os.environ.get("DEVO_NFT", "") == "1":
                if getattr(self, "_nft", None) is None:
                    from devo.nft_posttrain import NFT
                    self._nft = NFT(self.model, self.diffusion)
                # a pair is valid when its real target frame is not padding (padding frames are all zero in gene space)
                _xg = self._x_curr_gene_all.reshape(-1, self._x_curr_gene_all.shape[-1])
                if _xg.shape[0] != x_curr_batch.shape[0]:
                    raise RuntimeError(f"[nft] {_xg.shape[0]} gene targets for {x_curr_batch.shape[0]} pairs")
                _valid = (_xg.abs().sum(1) > 0) & (weights_expanded.reshape(-1) > 0)
                _nl = self._nft.loss(self.ddp_model, x_prev_batch, x_curr_batch, _xg, model_kwargs, _valid, get_codec(self.model),
                                     self.step + self.resume_step, logger.logkv_mean)
                if _nl is not None:
                    loss = _nl
            if getattr(self, "_latent_rec", None) is not None:
                # DEVO_LATENT_WARMUP=N (2026-10-14, default 0 = off): for the first N steps train ONLY the encoder/decoder (the flow loss is
                # multiplied by 0), so the flow does not start on a latent space that is still changing fast.
                if self.step + self.resume_step < int(os.environ.get("DEVO_LATENT_WARMUP", "0") or 0):
                    loss = loss * 0.0
                loss = loss + float(os.environ.get("DEVO_LATENT_REC", "1.0")) * self._latent_rec

            # -------- ZINB auxiliary loss on raw counts --------
            # Recover x_hat_0 in log1p(TP10K) space, transform to count-space
            # NB mean mu = expm1(x_hat_0) * lib / 1e4, then evaluate ZINB NLL
            # against the actual raw target counts. theta and pi are learned
            # per-gene parameters (model.zinb_head). Gradient flows through
            # mu -> pred_xstart -> model output (ε head).
            zinb_loss = th.tensor(0.0, device=micro.device)
            # Pop pred_xstart_tgt out so the downstream log_loss_dict loop
            # (which expects scalar-per-cell terms only) doesn't try to
            # broadcast a (B*(T-1), G) tensor against weights_expanded.
            pred_xstart_tgt = loss_dict.pop("pred_xstart_tgt", None)
            # DEVO_LATENT_JOINT=dec|full (2026-10-26, default off): decode the flow's predicted target latent and add a gene-space MSE against the
            # real target cell (weight DEVO_LATENT_DEC_W, default 1). The gradient reaches the flow THROUGH the decoder, and the decoder also learns
            # from generated latents, not only from encoded real cells. 'full' additionally un-detaches the encoder (see the encode call above).
            _joint = os.environ.get("DEVO_LATENT_JOINT", "")
            if _joint in ("dec", "full") and pred_xstart_tgt is not None and get_codec(self.model) is not None:
                if getattr(self, 'shuffle_targets', False) or getattr(self, 'shuffle_targets_within_ct', False):
                    raise RuntimeError("DEVO_LATENT_JOINT needs targets aligned with the gene-space frames; target shuffles are not supported")
                _cd = get_codec(self.model)
                _xg = self._x_curr_gene_all.reshape(-1, self._x_curr_gene_all.size(-1))      # (B*(T-1), G), same order as x_curr_all.reshape(-1, D)
                assert _xg.size(0) == pred_xstart_tgt.size(0), (_xg.shape, pred_xstart_tgt.shape)
                _dec_per_cell = ((_cd.decode(pred_xstart_tgt) - _xg) ** 2).mean(dim=-1)
                _mw = masked_weights.reshape(-1)[: _dec_per_cell.size(0)]
                _dec_loss = (_dec_per_cell * _mw).sum() / _mw.sum().clamp(min=1e-6)
                logger.logkv_mean("reg/latent_dec", _dec_loss.item())
                loss = loss + float(os.environ.get("DEVO_LATENT_DEC_W", "1.0")) * _dec_loss
            elif _joint not in ("", "dec", "full"):
                raise ValueError(f"DEVO_LATENT_JOINT must be dec|full, got {_joint!r}")
            if self.lambda_zinb > 0 and pred_xstart_tgt is not None:
                G_raw = x_curr_raw_all.size(-1)
                x_raw_batch = x_curr_raw_all.reshape(-1, G_raw)           # (B*(T-1), G)
                lib_target_batch = lib_target_all.reshape(-1, 1)          # (B*(T-1), 1)
                # Clamp pred_xstart to keep expm1 in a sane range during
                # early training when noisy ε predictions can blow up.
                pred_clamped = pred_xstart_tgt.clamp(min=0.0, max=15.0)
                mu_count = th.expm1(pred_clamped) * (lib_target_batch / 1e4)
                mu_count = mu_count.clamp(min=1e-6)
                zinb_head = getattr(self.model, "module", self.model).zinb_head \
                    if hasattr(getattr(self.model, "module", self.model), "zinb_head") \
                    else self.model.zinb_head
                theta_g = th.exp(zinb_head.log_theta).clamp(min=1e-6)     # (G,)
                pi_g = zinb_head.logit_pi                                  # (G,)
                log_p = log_zinb_positive(x_raw_batch, mu_count, theta_g, pi_g)  # (B*(T-1), G)
                # Mean over genes (not sum) so the scale matches per-cell
                # ε-MSE (~1) and lambda_zinb~0.1 is a meaningful weighting.
                # Summing would give ~G·NLL_per_gene ≈ 2000, which would
                # drown the diffusion term unless lambda were ~5e-5.
                zinb_nll_per_cell = -log_p.mean(dim=-1)                   # (B*(T-1),)
                mw_flat = masked_weights.reshape(-1)[: zinb_nll_per_cell.size(0)]
                zinb_loss = (zinb_nll_per_cell * mw_flat).sum() / mw_flat.sum().clamp(min=1e-6)
                loss = loss + self.lambda_zinb * zinb_loss

            # -------- Variance Regularization --------
            # Skip when residual_target is on. The var-reg's ddim_sample call
            # produces target-space outputs (model output is residual + source);
            # using those for an in-batch variance loss couples gradients
            # through the residual rescaling and was empirically tied to the
            # mid-training divergence in v2u_C2/v2u_D2'. Cleanest is to disable
            # for residual configs and rely on the diffusion MSE alone.
            if T <= 2 or getattr(self.diffusion, 'residual_target', False) or getattr(self.diffusion, 'flow_matching', False):
                λ_var = 0.0
                λ_consistency = 0.0
                var_consistency_loss = torch.tensor(0.0, device=video.device)
                frame_var_mean = torch.tensor(0.0, device=video.device)
                λ_scale = 0.0
                scale_loss = torch.tensor(0.0, device=video.device)
                # Flow matching skips the var-reg DDIM call (model emits velocity,
                # not eps), but cluster-MMD / contrastive / X-Cell still need a
                # predicted target. Reconstruct it one-step from the velocity,
                # WITH grad, so those aux losses train the model. No var-reg term.
                if (getattr(self.diffusion, 'flow_matching', False) and T > 2
                        and not getattr(self.diffusion, 'residual_target', False)):
                    x_pred_denoised = self._fm_predict_xstart(
                        x_prev_batch, x_curr_all.reshape(-1, D), t_expanded, model_kwargs
                    ).reshape(B, T - 1, D)
                    valid_mask = frame_mask[:, 1:]
            else:
                λ_var = 0.1
                λ_consistency = 0.05
                
                x_curr_all_ = x_curr_all.reshape(-1, D)

                noise = torch.randn_like(x_curr_all_)

                x_curr_noisy = self.diffusion.q_sample(x_start=x_curr_all_, t=t_expanded, noise=noise)

                x_pred_denoised = self.diffusion.ddim_sample(
                                model = self.ddp_model,
                                prev_frames = x_prev_batch,
                                current_noisy_frame=x_curr_noisy,
                                timesteps=t_expanded,
                                model_kwargs = model_kwargs
                            )['sample'].reshape(B, T - 1, D)


                valid_mask = frame_mask[:, 1:]
                valid_mask_d2 = valid_mask[:, 1:]

                frame_var = torch.var(x_pred_denoised, dim=2)  # [B, T-1]
                masked_frame_var = frame_var * valid_mask
                frame_var_mean = masked_frame_var.sum() / valid_mask.sum()
                #frame_var_mean = frame_var.mean()     # scalar

                var_diff = torch.diff(frame_var, dim=1)     # [B, T-2]
                masked_var_diff = var_diff * valid_mask_d2
                var_consistency_loss = (masked_var_diff ** 2).sum() / valid_mask_d2.sum()


            loss = loss + λ_var * frame_var_mean + λ_consistency * var_consistency_loss

            logger.logkv_mean("reg/frame_var", frame_var_mean.item())

            if self.lambda_zinb > 0:
                logger.logkv_mean("zinb/nll_per_cell", zinb_loss.item())

            if T>2:
                logger.logkv_mean("reg/var_consistency", var_consistency_loss.item())

            # -------- Per-gene Moment-matching loss (optional) --------
            # Adds (μ_pred − μ_real)² + (σ_pred − σ_real)² aggregated over
            # the batch dim, computed inside diffusion.training_losses (so
            # it sees the SNR-weighted pred_xstart). Motivation: post-hoc
            # per-gene affine calibration recovers most of v2u_B_rdt's R²
            # gap, which means structure is correct but per-gene scale is
            # off. This bakes the calibration target into training.
            λ_moment = float(getattr(self, 'lambda_moment', 0.0))
            if λ_moment > 0 and "moment_match" in loss_dict:
                moment_loss = loss_dict["moment_match"]
                loss = loss + λ_moment * moment_loss
                logger.logkv_mean("reg/moment_match", moment_loss.item())

            # -------- Contrastive Source -> Target Loss (optional) --------
            # InfoNCE on (pred_i, target_j) pairs at each predicted frame. A low
            # contrastive loss means pred_i is nearer target_i than any other
            # target_j — i.e. the model's output is genuinely conditioned on the
            # specific source. This directly targets the "source is ignored"
            # failure mode observed in the conditioning-ablation diagnostic.
            # Contrastive + cluster-MMD losses depend on x_pred_denoised computed
            # in the variance-reg block. That block is now skipped under
            # residual_target, so disable these losses too in residual mode.
            _residual_skip_aux = getattr(self.diffusion, 'residual_target', False)
            if self.lambda_contrastive > 0 and T > 2 and not _residual_skip_aux:
                # x_pred_denoised already computed above for variance reg: [B, T-1, D]
                contrast_loss = torch.tensor(0.0, device=video.device)
                n_valid_c = 0
                tau = float(self.contrastive_tau)
                for t_idx in range(T - 1):
                    pred_t = x_pred_denoised[:, t_idx, :]   # [B, D]
                    real_t = x_curr_all[:, t_idx, :]         # [B, D]
                    valid = valid_mask[:, t_idx].bool()
                    if valid.sum().item() < 2:
                        continue
                    p = pred_t[valid]     # [n, D]
                    r = real_t[valid]     # [n, D]
                    # squared-L2 distance matrix; negative for similarity
                    dist2 = torch.cdist(p, r, p=2.0).pow(2)   # [n, n]
                    logits = -dist2 / tau
                    labels = torch.arange(p.shape[0], device=video.device)
                    contrast_loss = contrast_loss + F.cross_entropy(logits, labels)
                    n_valid_c += 1
                if n_valid_c > 0:
                    contrast_loss = contrast_loss / n_valid_c
                loss = loss + self.lambda_contrastive * contrast_loss
                logger.logkv_mean("reg/contrast_loss", contrast_loss.item())

            # -------- Source-anchored contrastive loss (optional) --------
            # InfoNCE pulling each prediction toward its OWN source cell (in the
            # model's input_layer embedding space) against the other sources in
            # the batch. Anchored on source EXPRESSION, not the source CT label
            # (which is "unknown" under allunknown) — directly attacks the
            # srcCT_gap~0 failure by forcing the output to carry source identity.
            λ_csrc = float(getattr(self, 'lambda_contrastive_src', 0.0))
            if λ_csrc > 0 and T > 2 and not _residual_skip_aux:
                _model = self.accelerator.unwrap_model(self.model)
                input_layer = _model.input_layer
                tau_cs = float(getattr(self, 'contrastive_src_tau', 1.0))
                csrc_loss = torch.tensor(0.0, device=video.device)
                n_valid_cs = 0
                for t_idx in range(T - 1):
                    valid = valid_mask[:, t_idx].bool()
                    if valid.sum().item() < 2:
                        continue
                    p = input_layer(x_pred_denoised[:, t_idx, :][valid])   # [n, hidden]
                    s = input_layer(x_prev_all[:, t_idx, :][valid])        # [n, hidden]
                    dist2 = torch.cdist(p, s, p=2.0).pow(2)                 # [n, n]
                    logits = -dist2 / tau_cs
                    labels = torch.arange(p.shape[0], device=video.device)
                    csrc_loss = csrc_loss + F.cross_entropy(logits, labels)
                    n_valid_cs += 1
                if n_valid_cs > 0:
                    csrc_loss = csrc_loss / n_valid_cs
                loss = loss + λ_csrc * csrc_loss
                logger.logkv_mean("reg/contrast_src", csrc_loss.item())

            # -------- Per-source-CT Gaussian MMD loss (optional) --------
            # Compute MMD in the model's OWN input_layer embedding space
            # (Linear(G -> hidden)), not raw gene space. That gives a
            # semantically-aligned embedding (model's internal perception of
            # the cell), adapts to training, and reduces dim from G=1925 to
            # hidden=2048 while re-weighting genes by learned importance.
            # Kernel: Gaussian with median-heuristic bandwidth → bounded
            # MMD² in [-1, 1], no scale tuning needed per run.
            if self.lambda_cluster_mmd > 0 and T > 2 and micro_rct is not None and not _residual_skip_aux:
                pred_flat = x_pred_denoised.reshape(-1, D)
                real_flat = x_curr_all.reshape(-1, D)
                valid_flat = valid_mask.reshape(-1).bool()
                src_ct_flat = np.asarray(micro_rct[:, :-1]).reshape(-1)
                src_ct_flat = src_ct_flat[valid_flat.cpu().numpy()]
                p = pred_flat[valid_flat]
                r = real_flat[valid_flat]

                # Access the model's input_layer (first Linear(G -> hidden)).
                # Works on the accelerator-wrapped model too.
                _model = self.accelerator.unwrap_model(self.model)
                input_layer = _model.input_layer

                cluster_loss = torch.tensor(0.0, device=video.device)
                n_valid_cl = 0

                def _offdiag_mean(K):
                    n_ = K.shape[0]
                    return (K.sum() - K.trace()) / (n_ * (n_ - 1))

                if not self.cluster_mmd_xbatch:
                    # -------- ORIGINAL per-batch path (unchanged) --------
                    MIN_CELLS = 20
                    for ct in np.unique(src_ct_flat):
                        if not ct or ct == 'PAD':
                            continue
                        mask_np = (src_ct_flat == ct)
                        if mask_np.sum() < MIN_CELLS:
                            continue
                        idx_t = torch.from_numpy(np.where(mask_np)[0]).to(p.device)
                        # Project gen and real targets into model embedding space.
                        # Grad flows through input_layer and through pc (diffusion path).
                        pc_emb = input_layer(p[idx_t])   # (n_c, hidden)
                        rc_emb = input_layer(r[idx_t])   # (n_c, hidden)

                        # Median-heuristic bandwidth over pooled embeddings.
                        with torch.no_grad():
                            joint = torch.cat([pc_emb, rc_emb], dim=0)
                            dsq = torch.cdist(joint, joint, p=2.0).pow(2)
                            n = dsq.shape[0]
                            triu = torch.triu(torch.ones(n, n, dtype=torch.bool,
                                                         device=dsq.device), diagonal=1)
                            sigma2 = dsq[triu].median().clamp(min=1e-6)

                        Kpp = torch.exp(-torch.cdist(pc_emb, pc_emb, p=2.0).pow(2) / (2.0 * sigma2))
                        Krr = torch.exp(-torch.cdist(rc_emb, rc_emb, p=2.0).pow(2) / (2.0 * sigma2))
                        Kpr = torch.exp(-torch.cdist(pc_emb, rc_emb, p=2.0).pow(2) / (2.0 * sigma2))

                        mmd = _offdiag_mean(Kpp) + _offdiag_mean(Krr) - 2.0 * Kpr.mean()
                        cluster_loss = cluster_loss + mmd
                        n_valid_cl += 1
                else:
                    # -------- CROSS-BATCH path: per-CT FIFO real bank --------
                    # For each source-CT in the batch with >=1 generated cell,
                    # match it against the raw real bank for that CT (>=MIN_BANK).
                    # The bank is projected through the SAME current input_layer
                    # so both p and r flow grad through it (no embedding drift).
                    MIN_BANK = 8
                    cts_in_batch = [c for c in np.unique(src_ct_flat) if c and c != 'PAD']
                    for ct in cts_in_batch:
                        mask_np = (src_ct_flat == ct)
                        n_gen = int(mask_np.sum())
                        if n_gen < 1:
                            continue
                        r_bank_raw = self._ctmmd_bank.get(ct)  # CPU [Nb, G] raw
                        if r_bank_raw is None or r_bank_raw.shape[0] < MIN_BANK:
                            continue
                        idx_t = torch.from_numpy(np.where(mask_np)[0]).to(p.device)
                        # Generated target cells of this CT (current batch, WITH grad).
                        pc_emb = input_layer(p[idx_t])                       # (n_gen, hidden)
                        # Real reference from the bank, projected through the
                        # SAME current input_layer (grad flows through it too).
                        r_bank = r_bank_raw.to(p.device, dtype=p.dtype, non_blocking=True)
                        rc_emb = input_layer(r_bank)                         # (Nb, hidden)

                        # Median-heuristic bandwidth over pooled embeddings.
                        with torch.no_grad():
                            joint = torch.cat([pc_emb, rc_emb], dim=0)
                            dsq = torch.cdist(joint, joint, p=2.0).pow(2)
                            n = dsq.shape[0]
                            triu = torch.triu(torch.ones(n, n, dtype=torch.bool,
                                                         device=dsq.device), diagonal=1)
                            sigma2 = dsq[triu].median().clamp(min=1e-6)

                        Krr = torch.exp(-torch.cdist(rc_emb, rc_emb, p=2.0).pow(2) / (2.0 * sigma2))
                        Kpr = torch.exp(-torch.cdist(pc_emb, rc_emb, p=2.0).pow(2) / (2.0 * sigma2))
                        # Guard |P|=1: a single generated cell has no off-diagonal
                        # Kpp term (would divide by zero); set it to 0 so only the
                        # -2*mean(Kpr) cross-term gradient pushes it toward the bank.
                        if pc_emb.shape[0] >= 2:
                            Kpp = torch.exp(-torch.cdist(pc_emb, pc_emb, p=2.0).pow(2) / (2.0 * sigma2))
                            kpp_term = _offdiag_mean(Kpp)
                        else:
                            kpp_term = torch.zeros((), device=pc_emb.device, dtype=pc_emb.dtype)

                        mmd = kpp_term + _offdiag_mean(Krr) - 2.0 * Kpr.mean()
                        cluster_loss = cluster_loss + mmd
                        n_valid_cl += 1

                if n_valid_cl > 0:
                    cluster_loss = cluster_loss / n_valid_cl
                loss = loss + self.lambda_cluster_mmd * cluster_loss
                logger.logkv_mean("reg/cluster_mmd", cluster_loss.item())
                logger.logkv_mean("reg/cluster_mmd_n_cts", float(n_valid_cl))

                # -------- BANK UPDATE (cross-batch mode only) --------
                # Push this batch's RAW real target cells per CT into the FIFO
                # bank (detached, on CPU), capped at cluster_mmd_bank_size. Raw
                # G-dim vectors -> projected fresh next step (drift-free).
                if self.cluster_mmd_xbatch:
                    cap = self.cluster_mmd_bank_size
                    for ct in np.unique(src_ct_flat):
                        if not ct or ct == 'PAD':
                            continue
                        mask_np = (src_ct_flat == ct)
                        if not mask_np.any():
                            continue
                        idx_t = torch.from_numpy(np.where(mask_np)[0]).to(r.device)
                        new_raw = r[idx_t].detach().cpu()           # [n_ct, G] raw
                        prev = self._ctmmd_bank.get(ct)
                        if prev is None:
                            merged = new_raw
                        else:
                            merged = torch.cat([prev, new_raw], dim=0)
                        if merged.shape[0] > cap:
                            merged = merged[-cap:]                   # FIFO: keep newest
                        self._ctmmd_bank[ct] = merged

            # -------- X-Cell Distribution Loss (optional) --------
            # Population-level supervision (energy-MMD by target stage,
            # pseudobulk Δμ MSE + magnitude penalty by (i,j) pair, per-gene
            # CCC global). Reuses x_pred_denoised from var-reg block — no
            # extra DDIM call. See _xcell_loss_components docstring for the
            # bucketing rationale. Bucketing by target stage j (not source
            # identity) keeps the loss symmetric under gensrc replacement.
            _xcell_active = (
                (self.lambda_xcell_mmd > 0
                 or self.lambda_xcell_pseudobulk > 0
                 or self.lambda_xcell_magnitude > 0
                 or self.lambda_xcell_ccc > 0)
                and T > 2
                and not _residual_skip_aux
            )
            if _xcell_active:
                pred_flat = x_pred_denoised.reshape(-1, D)
                real_flat = x_curr_all.reshape(-1, D)
                src_flat  = x_prev_all.reshape(-1, D)
                valid_flat = valid_mask.reshape(-1).bool()
                i_flat = i_idx.reshape(-1)
                j_flat = j_idx.reshape(-1)
                xc = _xcell_loss_components(
                    pred_flat, real_flat, src_flat,
                    i_flat, j_flat, valid_flat,
                    min_cells=int(self.xcell_min_cells),
                    max_cells_per_bucket=int(self.xcell_max_cells_per_bucket),
                    want_mmd=(self.lambda_xcell_mmd > 0),
                    want_pseudobulk=(self.lambda_xcell_pseudobulk > 0),
                    want_magnitude=(self.lambda_xcell_magnitude > 0),
                    want_ccc=(self.lambda_xcell_ccc > 0),
                )
                loss = (loss
                        + self.lambda_xcell_mmd        * xc['mmd']
                        + self.lambda_xcell_pseudobulk * xc['pseudobulk']
                        + self.lambda_xcell_magnitude  * xc['magnitude']
                        + self.lambda_xcell_ccc        * xc['ccc'])
                logger.logkv_mean("xcell/mmd",        xc['mmd'].item())
                logger.logkv_mean("xcell/pseudobulk", xc['pseudobulk'].item())
                logger.logkv_mean("xcell/magnitude",  xc['magnitude'].item())
                logger.logkv_mean("xcell/ccc",        xc['ccc'].item())
                logger.logkv_mean("xcell/n_mmd_buckets",  float(xc['n_mmd_buckets']))
                logger.logkv_mean("xcell/n_pair_buckets", float(xc['n_pair_buckets']))

            current_lr = self.opt.param_groups[0]["lr"]
            #print(current_lr)
            log_loss_dict(
                self.diffusion,
                t_sample,
                {
                **{k: v * weights_expanded for k, v in loss_dict.items()},
                "lr": torch.full_like(weights_expanded, fill_value=current_lr)                }
            )

            self.mp_trainer.backward(loss)

            loss_val = loss.item()

            if not hasattr(self, "best_loss"):
                self.best_loss = float("inf")
                self.prev_loss = loss_val
                self.no_improve_steps = 0
                self.patience = 5e2
                self.decay_factor = 0.5
                self.min_lr = 1e-7
            

           # real_opt = self.opt.optimizer if hasattr(self.opt, "optimizer") else self.opt


       #     if loss_val > self.prev_loss * 5:
         #       for i, g in enumerate(real_opt.param_groups):
         #           old_lr = g["lr"]
         #           new_lr = max(old_lr * self.decay_factor, self.min_lr)
        #            if abs(new_lr - old_lr) > 1e-10:
         #               g["lr"] = new_lr
         #               logger.log(f"Loss spike! LR group {i}: {old_lr:.2e} → {new_lr:.2e}")
         #           else:
         #               logger.log(f"LR group {i} already at minimum {old_lr:.2e}, skipping decay.")
        #      self.no_improve_steps = 0
            # Detect no improvement (plateau)
         #   elif loss_val < self.best_loss - 1e-4:
         #       self.best_loss = loss_val
        #        self.no_improve_steps = 0
        #    else:
        #        self.no_improve_steps += 1
            
              #  if self.no_improve_steps >= self.patience:
              #      for i, g in enumerate(real_opt.param_groups):
              # #         old_lr = g["lr"]
               #         new_lr = max(old_lr * self.decay_factor, self.min_lr)
              #          if abs(new_lr - old_lr) > 1e-10:
              ##              g["lr"] = new_lr
               #             logger.log(
                #                f"No improvement for {self.patience} steps. "
                #                f"Lowered LR group {i}: {old_lr:.2e} → {new_lr:.2e}"
                #            )
                #            self.no_improve_steps = 0
                       # else:
                 #           logger.log(f"LR group {i} already at minimum {old_lr:.2e}, skipping decay.")
                    #if torch.distributed.is_available() and torch.distributed.is_initialized():
                     #   for i, g in enumerate(real_opt.param_groups):
                     #       lr_tensor = torch.tensor([g["lr"]], device=self.accelerator.device)
                     #       torch.distributed.broadcast(lr_tensor, src=0)   # rank0 → all others
                     #       g["lr"] = lr_tensor.item()
                   # if hasattr(self.opt, "optimizer"):
                   #         for i, (outer, inner) in enumerate(zip(self.opt.param_groups, self.opt.optimizer.param_groups)):
                   #             outer["lr"] = inner["lr"]
                   #             outer["initial_lr"] = inner.get("initial_lr", inner["lr"])
                   #         logger.log(f"Synced Accelerate wrapper: {[g['lr'] for g in self.opt.param_groups]}")
                   # if hasattr(self, "lr_scheduler") and self.lr_scheduler is not None:
                    #    logger.log("Disabling lr_scheduler — manual LR control in effect")
                    #    self.lr_scheduler = None
                        
            self.prev_loss = loss_val
            
                
            
        self.loss_list.append(loss.detach())
            
            

    def _update_ema(self):
        for rate, params in zip(self.ema_rate, self.ema_params):
            update_ema(params, self.mp_trainer.master_params, rate=rate)

    def _anneal_lr(self):
        if not self.lr_anneal_steps:
            return
        frac_done = (self.step + self.resume_step) / self.lr_anneal_steps
        lr = self.lr * (1 - frac_done)
        for param_group in self.opt.param_groups:
            param_group["lr"] = lr

    def log_step(self):
        logger.logkv("step", self.step + self.resume_step)
        logger.logkv("samples", (self.step + self.resume_step + 1) * self.global_batch)

    def save(self):
        self.accelerator.wait_for_everyone()
        global_step = self.step + self.resume_step
        def save_checkpoint(rate, params):
            state_dict = (self.mp_trainer.master_params_to_state_dict(params)  if self.mp_trainer else self.model.state_dict())

            #if not dist.is_available() or not dist.is_initialized() or dist.get_rank() == 0:
            if self.accelerator.is_main_process:
                logger.log(f"saving model {rate}...")
                if not os.path.exists(self.resume_checkpoint):
                    # Directory doesn't exist, so create it
                    os.makedirs(self.resume_checkpoint)
                if not rate:
                    filepath = os.path.join(self.resume_checkpoint, "model.pt")
                    step_filepath = os.path.join(self.resume_checkpoint, f"model_step{global_step:06d}.pt")
                else:
                    filepath = os.path.join(self.resume_checkpoint, f"model_{rate}.pt")
                    step_filepath = os.path.join(self.resume_checkpoint, f"model_{rate}_step{global_step:06d}.pt")

                with open(filepath, "wb") as f:
                    th.save(state_dict, f)
                # Preserve intermediates: step-numbered copy alongside the rolling file.
                with open(step_filepath, "wb") as f:
                    th.save(state_dict, f)

        save_checkpoint(0, self.mp_trainer.master_params if self.mp_trainer else self.model.parameters())
        for rate, params in zip(self.ema_rate, self.ema_params):
            save_checkpoint(rate, params)

        # DEVO_KEEP_CKPT=N (default off): every N steps also keep a copy of model.pt under the name ckpt_<step>.pt.
        # These are the file names of the spatial models (aging brain, lung). The content equals model_step<step>.pt.
        _keep = int(os.environ.get('DEVO_KEEP_CKPT', '0'))
        if _keep and self.accelerator.is_main_process and global_step % _keep == 0:
            import shutil
            _src = os.path.join(self.resume_checkpoint, "model.pt")
            if os.path.exists(_src):
                shutil.copyfile(_src, os.path.join(self.resume_checkpoint, f"ckpt_{global_step:06d}.pt"))

        if not dist.is_available() or not dist.is_initialized() or dist.get_rank() == 0:
            opt_filename = f"opt{(self.step+self.resume_step):06d}.pt"
            opt_filepath = os.path.join(get_blob_logdir(), opt_filename)
            with open(opt_filepath, "wb") as f:
                th.save(self.opt.state_dict(), f)

        self.accelerator.wait_for_everyone()

        # -------- Optional: inline inference after each checkpoint --------
        # Gated by env var DEVO_INLINE_INFERENCE=1. Runs a light inference
        # pass on pre-built test zarrs using the current model weights, saves
        # predictions to eval/predictions/. OVERWRITES previous inline preds
        # so we keep only the latest step's output. Used to avoid having to
        # queue separate inference jobs after every training run.
        if (os.environ.get('DEVO_INLINE_INFERENCE', '0') == '1'
                and self.accelerator.is_main_process):
            try:
                self._inline_inference(global_step)
            except Exception as _e:
                logger.log(f"[inline_inference] WARN: {type(_e).__name__}: {_e}")
            self.accelerator.wait_for_everyone()

    def _inline_inference(self, global_step):
        """Quick inference pass over a fixed set of test pairs. Overwrites the
        previous step's predictions. Controlled by:
          DEVO_INLINE_INFERENCE=1                  enable
          DEVO_INLINE_NUM_STEPS=250               diffusion steps per cell (default 250)
          DEVO_INLINE_STAGE_SET=seen|heldout|all  which pairs (default seen)
          DEVO_INLINE_RUN_NAME=<name>             base of prediction filenames;
                                                  defaults to basename(resume_checkpoint).
        Output: eval/predictions/pred_<run_name>_inline_<target>_unknown.npy
        """
        import time as _time
        t0 = _time.time()
        run_name = os.environ.get('DEVO_INLINE_RUN_NAME', '').strip()
        if not run_name:
            run_name = os.path.basename(os.path.normpath(self.resume_checkpoint))
            # 'output_gpt_ot_v3_isofix_zscore' -> drop the 'output_' prefix
            if run_name.startswith('output_'):
                run_name = run_name[len('output_'):]
        num_steps = int(os.environ.get('DEVO_INLINE_NUM_STEPS', '250'))
        stage_set = os.environ.get('DEVO_INLINE_STAGE_SET', 'seen').strip()

        # Minimal hard-coded test layout (seen training-stage pairs).
        seen_pairs = [
            ('E4.5', 'E3.5'), ('E5.5', 'E4.5'), ('E6.25', 'E5.5'), ('E6.5', 'E6.25'),
            ('E7.0', 'E6.5'), ('E7.25', 'E7.0'), ('E7.5', 'E7.25'), ('E8.0', 'E7.5'),
            ('E9.5', 'E8.0'), ('E10.5', 'E9.5'), ('E11.5', 'E10.5'), ('E12.5', 'E11.5'),
        ]
        heldout_pairs = [
            ('E5.25', 'E4.5'), ('E6.75', 'E6.5'), ('E7.75', 'E7.5'), ('E8.0', 'E7.5'),
            ('E8.25', 'E8.0'), ('E8.5a', 'E8.25'), ('E13.5', 'E12.5'),
        ]
        pairs = seen_pairs if stage_set == 'seen' else (heldout_pairs if stage_set == 'heldout' else seen_pairs + heldout_pairs)
        test_zarr_dir = os.environ['DEVO_INLINE_TEST_ZARR_DIR']     # folder of the test zarrs (required when DEVO_INLINE_INFERENCE=1)
        pred_dir = os.environ['DEVO_INLINE_PRED_DIR']               # folder that receives the predictions
        os.makedirs(pred_dir, exist_ok=True)

        # Lazy imports to avoid cross-depending at module top
        from devo import utils, sample_utils
        from devo.diffusion import create_diffusion

        # Use an unwrapped view of the model for inference
        model_unwrapped = self.accelerator.unwrap_model(self.model)
        was_training = model_unwrapped.training
        model_unwrapped.eval()
        # Fresh diffusion (respect residual_target flag on self.diffusion)
        diff = create_diffusion(
            timestep_respacing=str(num_steps) if num_steps != 1000 else '',
            residual_target=getattr(self.diffusion, 'residual_target', False),
        )
        llm_model = self.llm_model
        n_done = 0
        for target, source in pairs:
            zarr_name = f'{source}_{target}_unknown'
            zpath = os.path.join(test_zarr_dir, zarr_name + '.zarr')
            if not os.path.exists(zpath):
                continue
            try:
                test_data = utils.get_test_data(
                    output_dir=test_zarr_dir, output_name=zarr_name + '.zarr',
                    disease=False, llm_model=llm_model)
                videos, frames, stages, species, gfs, diseases, drugs, stage_us = test_data[:8]
                with th.no_grad():
                    gen = sample_utils.sample_sequence(
                        model=model_unwrapped, start_scvideo=videos[:, 0, :],
                        start_stage=stages[:, 0, :], start_stage_u=stage_us[:, 0, :],
                        start_frame=frames[:, 0], start_species=species[:, 0, :],
                        start_growthfactor=gfs[:, 0, :], start_disease=diseases[:, 0, :],
                        start_drug=drugs[:, 0, :],
                        to_generate_frame=frames[:, 1:2], to_generate_stage=stages[:, 1:2, :],
                        to_generate_stage_u=stage_us[:, 1:2, :], to_generate_species=species[:, 1:2, :],
                        to_generate_disease=diseases[:, 1:2, :], to_generate_growthfactor=gfs[:, 1:2, :],
                        to_generate_drug=drugs[:, 1:2, :],
                        diffusion=diff, num_steps=num_steps, use_ddim=True,
                    )
                pred = gen[:, 0, :].detach().cpu().numpy()
                out = f'{pred_dir}pred_{run_name}_inline_{target}_unknown.npy'
                import numpy as _np
                _np.save(out, pred)
                n_done += 1
            except Exception as _e:
                logger.log(f"[inline_inference] {target}<-{source} FAILED: {_e}")
        if was_training:
            model_unwrapped.train()
        logger.log(f"[inline_inference] step={global_step} wrote {n_done}/{len(pairs)} preds "
                   f"(steps={num_steps}) in {_time.time()-t0:.1f}s")

    def save_best_model(self):
        """Save best model (non-EMA) based on training loss."""
        self.accelerator.wait_for_everyone()
    
        if self.accelerator.is_main_process:
            logger.log(f"Saving new best model at step {self.step} ...")
    
            state_dict = (
                self.mp_trainer.master_params_to_state_dict(self.mp_trainer.master_params)
                if self.mp_trainer else self.model.state_dict()
            )
    
            best_path = os.path.join(self.resume_checkpoint, "model_best.pt")
            os.makedirs(self.resume_checkpoint, exist_ok=True)
    
            with open(best_path, "wb") as f:
                th.save(state_dict, f)
    
        self.accelerator.wait_for_everyone()

        
def parse_resume_step_from_filename(filename):
    """
    Parse the step number from a checkpoint filename.
    Supports both:
      path/to/modelNNNNNN.pt       (legacy — digits immediately after 'model')
      path/to/model_stepNNNNNN.pt  (new step-numbered files from patched save())
    Returns 0 if no step can be parsed (e.g. rolling 'model.pt').
    """
    import re
    base = os.path.basename(filename)
    m = re.search(r'model_step(\d+)\.pt$', base) or re.search(r'model(\d+)\.pt$', base)
    return int(m.group(1)) if m else 0


def get_blob_logdir():
    # You can change this to be a separate path to save checkpoints to
    # a blobstore or some external drive.
    return logger.get_dir()


def find_resume_checkpoint():
    # On your infrastructure, you may want to override this to automatically
    # discover the latest checkpoint on your blob storage, etc.
    return None


def find_ema_checkpoint(main_checkpoint, step, rate):
    """Locate the EMA checkpoint matching the current (step, rate).

    Supports both the patched step-numbered format saved by TrainLoop.save()
    (`model_{rate}_step{N:06d}.pt`) and the legacy `ema_{rate}_{N:06d}.pt`.
    If `main_checkpoint` is a directory it's used directly; if it's a file
    its dirname is used.
    """
    if main_checkpoint is None:
        return None
    base_dir = main_checkpoint if os.path.isdir(main_checkpoint) else os.path.dirname(main_checkpoint)
    candidates = [
        os.path.join(base_dir, f"model_{rate}_step{step:06d}.pt"),
        os.path.join(base_dir, f"ema_{rate}_{step:06d}.pt"),
        os.path.join(base_dir, f"model_{rate}.pt"),  # rolling fallback
    ]
    for p in candidates:
        if os.path.exists(p):
            return p
    return None


def log_loss_dict(diffusion, ts, losses):
    for key, values in losses.items():
        logger.logkv_mean(key, values.mean().item())
        # Log the quantiles (four quartiles, in particular).
        for sub_t, sub_loss in zip(ts.cpu().numpy(), values.detach().cpu().numpy()):
            quartile = int(4 * sub_t / diffusion.num_timesteps)
            logger.logkv_mean(f"{key}_q{quartile}", sub_loss)