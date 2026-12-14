import torch
from torch.utils.data import Dataset, DataLoader
from torch.utils.data import IterableDataset
import zarr
import pandas as pd
import numpy as np
import scanpy as sc
import os
import pickle
import glob
import functools
from sentence_transformers import SentenceTransformer
import warnings
warnings.filterwarnings("ignore", category=FutureWarning, message="Series.__getitem__ treating keys as positions is deprecated")


import torch
from torch.nn.functional import pad

import random

import numpy as np

def pad_string_array(array, target_len, pad_token="PAD", return_mask=True):
    """
    Pads or truncates a 1D string array to target_len.
    
    Args:
        array (np.ndarray or list): 1D array or list of strings
        target_len (int): desired length
        pad_token (str): token used to pad
        return_mask (bool): whether to return a mask (1 for real, 0 for padded)
        
    Returns:
        padded_array (np.ndarray): shape [target_len]
        mask (np.ndarray, optional): 1s for real, 0s for padding
    """
    array = np.asarray(array, dtype=str)
    current_len = len(array)

    if current_len > target_len:
        padded = array[:target_len]
        mask = np.ones(target_len, dtype=np.float32)
    elif current_len < target_len:
        padded = np.concatenate([array, np.full(target_len - current_len, pad_token, dtype=str)])
        mask = np.concatenate([np.ones(current_len, dtype=np.float32), np.zeros(target_len - current_len, dtype=np.float32)])
    else:
        padded = array
        mask = np.ones(target_len, dtype=np.float32)
    
    return (padded, mask) if return_mask else padded


def pad_tensor(tensor, target_len, return_mask=True):
    """
    Pads or truncates the tensor to target_len along the first dimension.
    Works for tensors of shape [T], [T, F], [T, C, H, W], etc.
    
    Args:
        tensor (Tensor): input tensor with shape [T, ...]
        target_len (int): desired number of time steps (frames)
        return_mask (bool): whether to return a mask tensor
        
    Returns:
        padded_tensor (Tensor)
        frame_mask (Tensor, optional): 1s for real frames, 0s for pad
    """
    current_len = tensor.shape[0]
    
    if current_len > target_len:
        tensor = tensor[:target_len]
        mask = torch.ones(target_len, dtype=torch.float32, device=tensor.device)

    elif current_len < target_len:
        pad_shape = [0] * (2 * (tensor.dim() - 1)) + [0, target_len - current_len]
        tensor = pad(tensor, pad_shape)
        mask = torch.cat([
            torch.ones(current_len, dtype=torch.float32, device=tensor.device),
            torch.zeros(target_len - current_len, dtype=torch.float32, device=tensor.device)
        ])
    else:
        mask = torch.ones(target_len, dtype=torch.float32, device=tensor.device)

    return (tensor, mask) if return_mask else tensor

        
def custom_collate(batch, max_len = 2, train_mode = True):
    # TO DO: change max_len
    #videos, frames, stage_embs, species_embs, gf_embs, disease_embs, drug_embs, video_names = zip(*batch)
    # Dynamic length (DEFAULT ON; set DEVO_DYNAMIC_MAXLEN=0 to force the fixed max_len):
    # pad each batch to its OWN max trajectory length instead of a fixed global max_len.
    # Each batch is a single species (uniform length), so this = zero padding for EVERY
    # species/organ (mouse 13 / zebrafish 10 / human 3 / brain 42 / lung 6 ...), and NEVER
    # truncates. Strictly more correct than a fixed max_len (which padded short trajectories
    # and degraded rollout, and truncated long ones). Computed from the batch's videos
    # BEFORE any padding so all fields agree.
    _dyn = os.environ.get('DEVO_DYNAMIC_MAXLEN', '1').strip() != '0'
    if _dyn:
        max_len = max(b[0].shape[0] for b in batch)   # b[0] = video, shape [T, D]
    # Spatial sample (11 fields): (video, frame, stage, species, growth factor, disease, drug, stage_u, mask, spatial,
    # concentration). The batch has the 11 fields of a non-spatial training batch (cell type labels = None) and a 12th
    # field, a dict with 'spatial' [B, T, spatial_dim], 'concentration' [B, T] and 'mask' [B, T, G] (see TrainLoop).
    _spatial_sample = len(batch[0]) == 11
    if _spatial_sample and not train_mode:
        raise NotImplementedError("spatial samples are collated in training mode only")
    if _spatial_sample:
        videos, frames, stage_embs, species_embs, gf_embs, disease_embs, drug_embs, stage_us, masks, spatials, concentrations = zip(*batch)
    elif train_mode:
        videos, frames, stage_embs, species_embs, gf_embs, disease_embs, drug_embs, stage_us, real_cell_type = zip(*batch)
        padded_real_cell_type_label, _ = zip(*[pad_string_array(r, max_len, return_mask=True) for r in real_cell_type])
    else:

        videos, frames, stage_embs, species_embs, gf_embs, disease_embs, drug_embs, stage_us, drug, gf, disease, species, stage, frame, real_cell_type = zip(*batch)
        padded_drug_label, _ = zip(*[pad_string_array(drug_, max_len, return_mask=True) for drug_ in drug])
        padded_gf_label, _ = zip(*[pad_string_array(gf_, max_len, return_mask=True) for gf_ in gf])
        padded_disease_label, _ = zip(*[pad_string_array(disease_, max_len, return_mask=True) for disease_ in disease])
        padded_species_label, _ = zip(*[pad_string_array(species_, max_len, return_mask=True) for species_ in species])
        padded_stage_label, _ = zip(*[pad_string_array(stage_, max_len, return_mask=True) for stage_ in stage])
        padded_frame_label, _ = zip(*[pad_string_array(frame_, max_len, return_mask=True) for frame_ in frame])
        padded_real_cell_type_label, _ = zip(*[pad_string_array(real_cell_type_, max_len, return_mask=True) for real_cell_type_ in real_cell_type])
    # Determine max frame length
    #max_len = max(video.shape[0] for video in videos)
    
    #gene_exps = np.array(gene_exps)        # much faster than letting PyTorch do it
    #gene_exps = torch.from_numpy(gene_exps)  # avoids copy if possible
    # Pad all frame-aligned tensors
    padded_videos, videos_mask = zip(*[pad_tensor(video, max_len, return_mask=True) for video in videos])
    #padded_gene_exps, gene_exp_mask = zip(*[pad_tensor(gene_exp, max_len, return_mask=True) for gene_exp in gene_exps])
    padded_frames, frame_mask = zip(*[pad_tensor(frame, max_len, return_mask=True) for frame in frames])
    padded_stage, stage_mask = zip(*[pad_tensor(stage, max_len, return_mask=True) for stage in stage_embs])
    padded_stage_us, stage_us_mask = zip(*[pad_tensor(stage, max_len, return_mask=True) for stage in stage_us])
    
    padded_species, species_mask = zip(*[pad_tensor(species, max_len, return_mask=True) for species in species_embs])
    padded_gf, gf_mask = zip(*[pad_tensor(gf, max_len, return_mask=True) for gf in gf_embs])
    padded_disease, disease_mask = zip(*[pad_tensor(disease, max_len, return_mask=True) for disease in disease_embs])
    padded_drug, drug_mask = zip(*[pad_tensor(drug, max_len, return_mask=True) for drug in drug_embs])
    

    if _spatial_sample:
        padded_spatials, _ = zip(*[pad_tensor(x, max_len, return_mask=True) for x in spatials])
        padded_masks, _ = zip(*[pad_tensor(x, max_len, return_mask=True) for x in masks])
        padded_concs, _ = zip(*[pad_tensor(x, max_len, return_mask=True) for x in concentrations])
        return (
            torch.stack(padded_videos),
            torch.stack(padded_frames),
            torch.stack(padded_stage),
            torch.stack(padded_species),
            torch.stack(padded_gf),
            torch.stack(padded_disease),
            torch.stack(padded_drug),
            torch.stack(padded_stage_us),
            torch.stack(videos_mask),
            torch.stack(frame_mask),
            None,                                     # no cell type labels
            {'spatial': torch.stack(padded_spatials), 'concentration': torch.stack(padded_concs),
             'mask': torch.stack(padded_masks)},
        )

    if train_mode:
        return (
            torch.stack(padded_videos),
            torch.stack(padded_frames),
            torch.stack(padded_stage),
            torch.stack(padded_species),
            torch.stack(padded_gf),
            torch.stack(padded_disease),
            torch.stack(padded_drug),
            torch.stack(padded_stage_us),
            torch.stack(videos_mask),
            torch.stack(frame_mask),
            np.stack(padded_real_cell_type_label),   # (B, max_len) strings
        )
        
    else:
        return (
            torch.stack(padded_videos),
            torch.stack(padded_frames),
            torch.stack(padded_stage),
            torch.stack(padded_species),
            torch.stack(padded_gf),
            torch.stack(padded_disease),
            torch.stack(padded_drug),
            torch.stack(padded_stage_us),
            torch.stack(videos_mask),
            torch.stack(frame_mask),
            
            np.stack(padded_drug_label),
            np.stack(padded_gf_label),
            np.stack(padded_disease_label),
            np.stack(padded_species_label),
            np.stack(padded_stage_label),
            np.stack(padded_frame_label),
            np.stack(padded_real_cell_type_label),
            #np.stack(padded_gene_exps),
        )


class MixedMultiZarrDataset(IterableDataset):
    def __init__(self, mixing_ratio: dict, use_emd=False, train_mode = True, disease=False,tahoe=False, llm_model=None, sample_range=None):
        """
        mixing_ratio: dict like {'/path/to/organoid': 0.8, '/path/to/natural_tissue': 0.2}
        sample_range: optional tuple (start_frac, end_frac) e.g. (0.0, 0.9) for first 90%

        Env-var hooks (set at job submission time):
          DEVO_ZSCORE_STATS : path to .npz with per-gene `mean`/`std` arrays.
              When set, each yielded video frame is z-scored: (x - mean)/std.
          DEVO_BATCH_SPLIT_PRE : comma-separated set of stage names considered
              "pre-batch". When set, samples whose stages mix pre/post are
              rejected (yielded only if all frames lie on one side).
          DEVO_PCA_TRANSFORM : path to .npz with PCA model (V, mean, sqrt_eigenvalues).
              When set, each gene-space frame is projected: (x - mean) @ V[:, :n].
          DEVO_PCA_MODE : 'pc' (raw PC scores) or 'u' (divide by sqrt_eigenvalues).
              Defaults to 'pc'. Only used when DEVO_PCA_TRANSFORM is set.
          DEVO_PCA_NCOMPS : how many leading PCs to keep (default = all in the file).
          DEVO_SCVI_MODEL : path to a saved scVI model dir. When set, each frame is
              encoded through the scVI encoder to its latent space. Loaded once per
              worker. NOTE: heavier than PCA; ~10ms/sample on CPU.
        """
        self.sample_range = sample_range
        self.zarr_sources = {}
        self.weights = []
        self.source_names = []
        self.disease = disease

        # Z-score stats (optional).
        self._zscore_mean = None
        self._zscore_std = None
        zscore_path = os.environ.get('DEVO_ZSCORE_STATS', '').strip()
        if zscore_path and os.path.exists(zscore_path):
            try:
                d = np.load(zscore_path)
                self._zscore_mean = d['mean'].astype(np.float32)
                self._zscore_std  = d['std'].astype(np.float32)
                # PER-SPECIES stats: mean/std of shape (n_species, n_genes) plus a `species`
                # array. Standardising every species with one vector is wrong when they differ
                # in per-gene variance -- zebrafish sits at 0.44x mouse on the all-time data, so
                # mouse stats leave it under-scaled, and low per-gene variance is exactly where an
                # isotropic DDPM schedule misbehaves. 1-D stats keep the old behaviour.
                self._zscore_sp = None
                if self._zscore_mean.ndim == 2:
                    self._zscore_sp = {str(x): i for i, x in enumerate(d['species'])}
                    print(f'[dataset] z-score is PER SPECIES: {list(self._zscore_sp)}', flush=True)
                    # Row lookup is built ONCE against the species-embedding vocabulary, so the
                    # per-batch cost is a fancy-index and nothing else -- no Python loop over
                    # cells, no str() per row, and never anything per gene.
                    self._zscore_row = None      # filled after _sp_ix exists (see _init_zrow)
                print(f'[dataset] z-score ENABLED from {zscore_path} '
                      f'(mean_range=[{self._zscore_mean.min():.3g},{self._zscore_mean.max():.3g}])',
                      flush=True)
            except Exception as e:
                print(f'[dataset] WARN: failed to load {zscore_path}: {e}', flush=True)

        # PCA on-the-fly (optional, CPU-per-sample). Skipped when caller
        # wants to do the transform on GPU in the train loop instead
        # (DEVO_INPUT_TRANSFORM_GPU=1).
        self._pca_V = None
        self._pca_mean = None
        self._pca_scale = None
        pca_path = os.environ.get('DEVO_PCA_TRANSFORM', '').strip()
        gpu_transform = os.environ.get('DEVO_INPUT_TRANSFORM_GPU', '').strip() == '1'
        if pca_path and os.path.exists(pca_path) and not gpu_transform:
            try:
                pd_ = np.load(pca_path, allow_pickle=True)
                V = pd_['V'].astype(np.float32)             # (G, K)
                mean = pd_['mean'].astype(np.float32)        # (G,)
                sqrt_eig = pd_['sqrt_eigenvalues'].astype(np.float32)  # (K,)
                ncomps = int(os.environ.get('DEVO_PCA_NCOMPS', V.shape[1]))
                if ncomps > V.shape[1]:
                    raise ValueError(f'DEVO_PCA_NCOMPS={ncomps} exceeds K={V.shape[1]}')
                V = V[:, :ncomps]
                sqrt_eig = sqrt_eig[:ncomps]
                mode = os.environ.get('DEVO_PCA_MODE', 'pc').strip().lower()
                self._pca_V = V
                self._pca_mean = mean
                if mode == 'u':
                    self._pca_scale = sqrt_eig
                elif mode == 'pc':
                    self._pca_scale = None
                else:
                    raise ValueError(f'DEVO_PCA_MODE must be pc|u, got {mode!r}')
                print(f'[dataset] PCA on-the-fly ENABLED ({pca_path}, K={ncomps}, mode={mode})',
                      flush=True)
            except Exception as e:
                print(f'[dataset] WARN: failed to load PCA from {pca_path}: {e}', flush=True)

        # scVI encoder on-the-fly (optional, CPU-per-sample). Skipped when
        # caller wants GPU encode in the train loop (DEVO_INPUT_TRANSFORM_GPU=1)
        # — this is also required: scVI's CUDA encoder can't be re-initialized
        # in dataloader-fork workers.
        self._scvi_model = None
        self._scvi_n_genes = None
        scvi_path = os.environ.get('DEVO_SCVI_MODEL', '').strip()
        if scvi_path and os.path.isdir(scvi_path) and not gpu_transform:
            try:
                import scvi as _scvi
                import anndata as _ad
                # Probe the gene count from the model's registry
                # Load with a dummy adata; we only need the encoder forward.
                # Inferring n_genes: peek at model.pt summary_stats if available,
                # else fall back to the gene list length we set on the dummy AnnData.
                # Use 1925 (our standard) as default.
                n_genes = int(os.environ.get('DEVO_SCVI_NGENES', 1925))
                dummy = _ad.AnnData(X=np.zeros((2, n_genes), dtype=np.float32))
                _scvi.model.SCVI.setup_anndata(dummy)
                self._scvi_model = _scvi.model.SCVI.load(scvi_path, adata=dummy)
                self._scvi_model.module.eval()
                self._scvi_n_genes = n_genes
                print(f'[dataset] scVI on-the-fly ENABLED ({scvi_path}, n_genes={n_genes}, '
                      f'n_latent={self._scvi_model.module.n_latent})', flush=True)
            except Exception as e:
                print(f'[dataset] WARN: failed to load scVI from {scvi_path}: {e}', flush=True)

        # Batch-split filter (optional).
        # BATCH KEY (DEVO_BATCH_KEY_PRE, added 2026-08-18). Comma-separated SHORT stage labels
        # forming the PRE-batch side; every frame is then conditioned on 'batch_a' (pre) or
        # 'batch_b' (post) through the otherwise-unused `disease` slot, which is constant
        # ('healthy') in this dataset. Needs DEVO_DISEASE_EMBED_PATH pointing at a table that
        # carries <species>_disease_batch_a / _batch_b.
        #
        # Why this slot and not a new one: no architecture change, no new token, and the eval path
        # reads the same conditioning. Why a key at all when batch is collinear with stage under
        # the default split: it is a SHARED low-rank parameter -- one token instead of an offset
        # rediscovered inside each post-break stage embedding -- so it changes the inductive bias
        # even where it adds no information. It only becomes IDENTIFIABLE when the two batches
        # share an age (E8.5a / E8.5b), which is what the paired arm supplies.
        bk_env = os.environ.get('DEVO_BATCH_KEY_PRE', '').strip()
        self._batch_key_pre = None
        if bk_env:
            self._batch_key_pre = set(x.strip() for x in bk_env.split(',') if x.strip())
            print(f'[dataset] batch_key ENABLED, pre-batch stages: {sorted(self._batch_key_pre)}',
                  flush=True)

        pre_env = os.environ.get('DEVO_BATCH_SPLIT_PRE', '').strip()
        self._batch_split_pre = None
        if pre_env:
            self._batch_split_pre = set(s.strip() for s in pre_env.split(',') if s.strip())
            print(f'[dataset] batch_split ENABLED, pre-batch stages: {sorted(self._batch_split_pre)}',
                  flush=True)

        #print('mixed_multi=',llm_model)
        for source_path, weight in mixing_ratio.items():
            #print(source_path)f
            if source_path.endswith('.zarr') and os.path.exists(source_path):
                source_paths = [source_path]
            elif os.path.isdir(source_path):
                source_paths = glob.glob(os.path.join(source_path, '*.zarr'))
            else:
                raise ValueError(f"Invalid zarr_dir: {source_path}")
            self.zarr_sources[source_path] = source_paths
            self.weights.append(weight)
            self.source_names.append(source_path)

        self.use_emd = use_emd
        self.train_mode = train_mode

        # Load embeddings
        self.stage_embedding_dict = pd.read_csv(os.environ.get('DEVO_STAGE_EMBED_PATH', '').strip() or f'../datasets/{llm_model}_embeddings_stage.tsv', sep='\t', index_col=0)
        # Optional override of the stage_U file via DEVO_STAGE_U_PATH (matches
        # the DEVO_ZSCORE_STATS pattern). Used to swap in regenerated U axes.
        _u_path = os.environ.get('DEVO_STAGE_U_PATH', '').strip()
        if not _u_path:
            # DEFAULT is v2 (biologically-anchored, monotonic, no ties). The old
            # stage_U_label.tsv is the deprecated v1 (tied u for some stages) — a launcher
            # that forgets DEVO_STAGE_U_PATH must NOT silently fall back to v1.
            _u_path = '../datasets/stage_U_label_v2.tsv'
        self.stage_U_dict = pd.read_csv(_u_path, sep='\t', index_col=0)
        if tahoe:
            self.drug_embedding_dict = pd.read_csv('../datasets/molformer_emd.tsv', sep='\t', index_col=0)
        else:
            # DEVO_DRUG_EMBED_PATH: the drug slot is the perturbation channel, and a gene
            # knockout enters through it as an ESM-2 protein embedding at its own width --
            # the same shape of swap `tahoe` already does with MoLFormer at 768. Overridable
            # like the disease/species/gf tables directly above.
            self.drug_embedding_dict = pd.read_csv(
                os.environ.get('DEVO_DRUG_EMBED_PATH', '').strip()
                or f'../datasets/{llm_model}_embeddings_drug.tsv', sep='\t', index_col=0)
        self.disease_embedding_dict = pd.read_csv(
            os.environ.get('DEVO_DISEASE_EMBED_PATH', '').strip()
            or f'../datasets/{llm_model}_embeddings_disease.tsv', sep='\t', index_col=0)
        self.species_embedding_dict = pd.read_csv(os.environ.get('DEVO_SPECIES_EMBED_PATH', '').strip() or f'../datasets/{llm_model}_embeddings_species.tsv', sep='\t', index_col=0)
        self.gf_embedding_dict = pd.read_csv(os.environ.get('DEVO_GF_EMBED_PATH', '').strip() or f'../datasets/{llm_model}_embeddings_growth_factor.tsv', sep='\t', index_col=0)

        # --- fast vectorized embedding lookup: precompute {label->row} index maps and
        # contiguous float32 matrices ONCE, so per-cell conditioning is a dict lookup +
        # numpy gather instead of pandas .loc (which was the data-loader bottleneck
        # starving the GPU). Produces byte-identical embeddings to the .loc path. ---
        def _mk(df):
            return ({l: i for i, l in enumerate(df.index)},
                    np.ascontiguousarray(df.values, dtype=np.float32))
        self._drug_ix, self._drug_mat = _mk(self.drug_embedding_dict)
        self._gf_ix,   self._gf_mat   = _mk(self.gf_embedding_dict)
        self._dis_ix,  self._dis_mat  = _mk(self.disease_embedding_dict)
        self._sp_ix,   self._sp_mat   = _mk(self.species_embedding_dict)
        self._stg_ix,  self._stg_mat  = _mk(self.stage_embedding_dict)
        self._u_map = {l: float(v) for l, v in
                       zip(self.stage_U_dict.index, np.asarray(self.stage_U_dict.iloc[:, 0]).ravel())}

        # --- Train-only timepoint selection (opt-in via env) ---
        # When DEVO_TRAIN_SPLIT_ONLY=1 and a zarr carries a per-frame 'split' field
        # (train/heldout, e.g. the all-timepoint zarrs), only the split=='train'
        # frames are used for training; held-out timepoints stay in the zarr for the
        # eval to read but are never sampled here. The train-frame positions are
        # precomputed ONCE per zarr (split is identical across trajectories) and the
        # per-chunk subset is a single vectorized fancy-index — no per-sample cost.
        # Unset => every frame is used (the all-timepoint model).
        # GPU-embed (DEFAULT ON; set DEVO_GPU_EMBED=0 to disable): yield integer label-
        # INDICES for the 5 embeddings instead of the [T,3072] float vectors, so collate
        # stacks ~0.1 MB of ints (not ~400 MB of floats) and the model gathers embeddings
        # on the GPU. Removes the ~560 ms/batch collate + the huge host->GPU transfer (16x
        # collate speedup, verified byte-identical). The consumer (TrainLoop) indexes the
        # same matrices on device. Only affects MixedMultiZarrDataset (training); the eval
        # uses MultiZarrDataset which is untouched.
        self._gpu_embed = os.environ.get('DEVO_GPU_EMBED', '1').strip() != '0'
        self._train_split_only = os.environ.get('DEVO_TRAIN_SPLIT_ONLY', '').strip() == '1'
        # DEVO_EXCLUDE_STAGES: comma-separated stage labels dropped from every trajectory
        # (e.g. 'embryonic day 8.55' = the redundant E8.5b batch frame — same time as 8.5a).
        # Applied to ALL runs (all-timepoint and train-only); combines with the split filter.
        _ex = os.environ.get('DEVO_EXCLUDE_STAGES', '').strip()
        self._exclude_stages = set(s.strip() for s in _ex.split(',') if s.strip()) if _ex else set()
        # DEVO_FORCE_INCLUDE_STAGES: stages KEPT for training even though the zarr marks them
        # split=='heldout'. Added 2026-08-18 for the E8.5b bridge frame ('embryonic day 8.55'):
        # the only stage measured in BOTH batches at the same age, so the only thing that makes a
        # batch effect separable from time. Clearing DEVO_EXCLUDE_STAGES alone does NOT re-admit
        # it -- the split filter drops it independently, which silently made the first `bkey_b`
        # run a duplicate of `bkey`. An explicit DEVO_EXCLUDE_STAGES still WINS.
        _fi = os.environ.get('DEVO_FORCE_INCLUDE_STAGES', '').strip()
        self._force_include_stages = (set(x.strip() for x in _fi.split(',') if x.strip())
                                      if _fi else set())
        self._train_pos_cache = {}

    def _train_pos_for(self, z, zarr_path):
        """Frame indices to KEEP for this zarr (cached): drops excluded stages, and (when
        DEVO_TRAIN_SPLIT_ONLY) keeps only split=='train'. None => keep all frames."""
        if (not self._train_split_only and not self._exclude_stages
                and not self._force_include_stages):
            return None
        if zarr_path not in self._train_pos_cache:
            T = z['video'].shape[1]
            keep = np.ones(T, bool)
            if self._exclude_stages and 'stage' in z:
                st = np.asarray(z['stage'][0], dtype=str)          # [T], same for all traj
                keep &= ~np.isin(st, list(self._exclude_stages))
            if self._train_split_only:
                if 'split' in z:
                    sp = np.asarray(z['split'][0], dtype=str)
                    keep &= (sp == 'train')
                else:
                    print(f"[dataset] TRAIN_SPLIT_ONLY set but {os.path.basename(zarr_path)} "
                          f"has no 'split' field -> split filter skipped", flush=True)
            if self._force_include_stages and 'stage' in z:
                st_f = np.asarray(z['stage'][0], dtype=str)
                forced = np.isin(st_f, list(self._force_include_stages))
                if self._exclude_stages:                      # explicit exclusion wins
                    forced &= ~np.isin(st_f, list(self._exclude_stages))
                if forced.any():
                    print('[dataset] force-include ' + os.path.basename(zarr_path) + ': '
                          + str(sorted(set(st_f[forced].tolist()))) + ' kept despite split',
                          flush=True)
                keep |= forced
            pos = np.where(keep)[0]
            self._train_pos_cache[zarr_path] = pos if (len(pos) and len(pos) < T) else (
                pos if len(pos) else None)
            print(f"[dataset] frame-select {os.path.basename(zarr_path)}: keep {len(pos)}/{T} "
                  f"(split_only={self._train_split_only}, exclude={sorted(self._exclude_stages)}, force={sorted(self._force_include_stages)}) "
                  f"{pos.tolist()}", flush=True)
        return self._train_pos_cache[zarr_path]

    @staticmethod
    def _stage_to_short(stage_full_name):
        """'embryonic day 8.5a' -> 'E8.5a'. Returns '' for non-mouse stages
        (zebrafish/human) so batch-split only affects mouse trajectories."""
        s = str(stage_full_name)
        if s.startswith('embryonic day '):
            return 'E' + s[len('embryonic day '):]
        return ''

    def _process_single(self, z, idx):
        """Process a single sample from zarr, returning embeddings or None on error."""
        video = torch.tensor(z['video'][idx].copy(), dtype=torch.float32)
        species = np.asarray(z['species'][idx].copy(), dtype=str)
        stage = np.asarray(z['stage'][idx].copy(), dtype=str)
        drug = np.asarray([d.decode('utf-8') if isinstance(d, bytes) else d for d in z['drug'][idx].copy()], dtype='U')
        gf = np.asarray(z['growth_factor'][idx].copy(), dtype=str)
        disease_raw = z['disease'][idx].copy()
        if isinstance(disease_raw[0], bytes):
            disease = np.array([d.decode('utf-8') for d in disease_raw])
        else:
            disease = np.asarray(disease_raw, dtype=str)

        if self.disease:
            real_cell_type = z['growth_factor'][idx].copy()
        else:
            real_cell_type = z['real_cell_type'][idx].copy()

        label = np.char.add(np.char.add(species, '_drug_'), drug)
        if any(l == '_drug_' for l in label):
            return None

        drug_emb = torch.from_numpy(self._drug_mat[[self._drug_ix[l] for l in label]])
        label = np.char.add(np.char.add(species, '_growth_factor_'), gf)
        gf_emb = torch.from_numpy(self._gf_mat[[self._gf_ix[l] for l in label]])
        label = np.char.add(np.char.add(species, '_disease_'), disease)
        disease_emb = torch.from_numpy(self._dis_mat[[self._dis_ix[l] for l in label]])
        label = np.char.add(np.char.add(species, '_species_'), species)
        species_emb = torch.from_numpy(self._sp_mat[[self._sp_ix[l] for l in label]])
        label = np.char.add(np.char.add(species, '_'), stage)
        stage_emb = torch.from_numpy(self._stg_mat[[self._stg_ix[l] for l in label]])
        stage_u = torch.tensor([self._u_map[l] for l in label], dtype=torch.float32)
        frame = torch.arange(len(video), dtype=torch.long)

        if self.train_mode:
            return video, frame, stage_emb, species_emb, gf_emb, disease_emb, drug_emb, stage_u
        else:
            return video, frame, stage_emb, species_emb, gf_emb, disease_emb, drug_emb, stage_u, drug, gf, disease, species, stage, frame, real_cell_type

    def __iter__(self):
        while True:
            # Randomly pick a source according to weights
            source_name = random.choices(self.source_names, weights=self.weights, k=1)[0]
            zarr_path = random.choice(self.zarr_sources[source_name])

            z = zarr.open(zarr_path, mode='r')
            num_samples = z['video'].shape[0]
            chunk_size = z['video'].chunks[0] if hasattr(z['video'], 'chunks') and z['video'].chunks else 1
            # Train-only timepoint subset (held-out frames dropped at read time).
            train_pos = self._train_pos_for(z, zarr_path)

            # Apply sample_range to select subset of data
            if self.sample_range is not None:
                start_idx = int(num_samples * self.sample_range[0])
                end_idx = int(num_samples * self.sample_range[1])
            else:
                start_idx = 0
                end_idx = num_samples

            # Build list of chunk start indices and shuffle them
            chunk_starts = [s for s in range(0, num_samples, chunk_size)
                           if s >= start_idx and s < end_idx]
            random.shuffle(chunk_starts)

            for chunk_start in chunk_starts:
                chunk_end = min(chunk_start + chunk_size, num_samples)

                # Read entire chunk at once (single I/O op)
                video_chunk = z['video'][chunk_start:chunk_end]
                species_chunk = z['species'][chunk_start:chunk_end]
                stage_chunk = z['stage'][chunk_start:chunk_end]
                drug_chunk = z['drug'][chunk_start:chunk_end]
                gf_chunk = z['growth_factor'][chunk_start:chunk_end]
                disease_chunk = z['disease'][chunk_start:chunk_end]
                if self.disease:
                    rct_chunk = z['growth_factor'][chunk_start:chunk_end]
                else:
                    rct_chunk = z['real_cell_type'][chunk_start:chunk_end]

                # Drop held-out timepoints (vectorized, once per chunk) so training
                # never samples them; frame axis is axis 1 ([chunk_n, T, ...]).
                if train_pos is not None:
                    video_chunk = video_chunk[:, train_pos]
                    species_chunk = species_chunk[:, train_pos]
                    stage_chunk = stage_chunk[:, train_pos]
                    drug_chunk = drug_chunk[:, train_pos]
                    gf_chunk = gf_chunk[:, train_pos]
                    disease_chunk = disease_chunk[:, train_pos]
                    rct_chunk = rct_chunk[:, train_pos]

                # Shuffle within chunk for randomness
                indices_in_chunk = list(range(chunk_end - chunk_start))
                random.shuffle(indices_in_chunk)

                # --- Vectorized chunk preprocessing (replaces the old per-sample
                # Python loop, which was ~half the dataloader cost). All labels,
                # embedding gathers, u-values and the video tensor are built ONCE
                # for the whole chunk; the yield loop below only slices + filters.
                # Byte-identical to the former per-sample path (verified). ---
                C_, T_ = video_chunk.shape[0], video_chunk.shape[1]

                def _S(a):                                              # bytes/obj -> [C,T] unicode
                    return np.asarray(a, dtype=str)
                species_all = _S(species_chunk); stage_all = _S(stage_chunk); gf_all = _S(gf_chunk)
                drug_all = _S(drug_chunk); disease_all = _S(disease_chunk)

                drug_lab = np.char.add(np.char.add(species_all, '_drug_'), drug_all)
                gf_lab   = np.char.add(np.char.add(species_all, '_growth_factor_'), gf_all)
                if self._batch_key_pre is not None:
                    # `_stage_to_short` returns '' for NON-MOUSE stages, so only mouse frames are
                    # relabelled; zebrafish/human keep their original value ('healthy'). Without
                    # this they would be labelled batch_b and the lookup
                    # `zebrafish_disease_batch_b` would raise, taking down any multi-species run.
                    _sh = np.vectorize(self._stage_to_short, otypes=[object])(stage_all)
                    _is_mouse = _sh != ''
                    _bk = np.where(np.isin(_sh, list(self._batch_key_pre)), 'batch_a', 'batch_b')
                    disease_all = np.where(_is_mouse, _bk, disease_all).astype(object)
                dis_lab  = np.char.add(np.char.add(species_all, '_disease_'), disease_all)
                sp_lab   = np.char.add(np.char.add(species_all, '_species_'), species_all)
                stg_lab  = np.char.add(np.char.add(species_all, '_'), stage_all)

                def _idx(ix, lab):                                    # [C,T] labels -> [C,T] int64
                    a = np.fromiter((ix[l] for l in lab.ravel()), dtype=np.int64, count=lab.size)
                    return a.reshape(lab.shape)
                drug_i = _idx(self._drug_ix, drug_lab); gf_i = _idx(self._gf_ix, gf_lab)
                dis_i  = _idx(self._dis_ix, dis_lab);   sp_i = _idx(self._sp_ix, sp_lab)
                stg_i  = _idx(self._stg_ix, stg_lab)
                if self._gpu_embed:
                    # yield the INDICES ([C,T] int); the TrainLoop gathers on GPU.
                    drug_emb_all    = torch.from_numpy(drug_i)
                    gf_emb_all      = torch.from_numpy(gf_i)
                    disease_emb_all = torch.from_numpy(dis_i)
                    species_emb_all = torch.from_numpy(sp_i)
                    stage_emb_all   = torch.from_numpy(stg_i)
                else:
                    def _emb(mat, idx):
                        return torch.from_numpy(mat[idx.ravel()]).reshape(idx.shape[0], idx.shape[1], -1)
                    drug_emb_all    = _emb(self._drug_mat, drug_i)
                    gf_emb_all      = _emb(self._gf_mat,   gf_i)
                    disease_emb_all = _emb(self._dis_mat,  dis_i)
                    species_emb_all = _emb(self._sp_mat,   sp_i)
                    stage_emb_all   = _emb(self._stg_mat,  stg_i)
                stage_u_all = torch.from_numpy(
                    np.fromiter((self._u_map[l] for l in stg_lab.ravel()),
                                dtype=np.float32, count=stg_lab.size)).reshape(C_, T_)

                video_all = torch.from_numpy(np.ascontiguousarray(video_chunk, dtype=np.float32))
                if self._zscore_mean is not None:
                    if getattr(self, '_zscore_sp', None) is not None:
                        if getattr(self, '_zscore_row', None) is None:
                            # sp_ix maps a species LABEL to its embedding row; invert once into an
                            # array so a batch costs one gather. Unknown species map to row 0 but
                            # are reported, because silently standardising a species with another
                            # species' statistics is the failure this format exists to prevent.
                            n = max(self._sp_ix.values()) + 1
                            r = np.zeros(n, dtype=np.int64)
                            miss = []
                            for lab, ix in self._sp_ix.items():
                                key = str(lab).split('_species_')[-1]
                                if key in self._zscore_sp:
                                    r[ix] = self._zscore_sp[key]
                                else:
                                    miss.append(lab)
                            if miss:
                                print(f'[dataset] WARN z-score has no stats for {miss}; '
                                      f'those use row 0', flush=True)
                            self._zscore_row = r
                        # sp_i is [C,T] and already computed above; one species per trajectory
                        _row = self._zscore_row[sp_i[:, 0]]
                        _mu = torch.from_numpy(self._zscore_mean[_row]).unsqueeze(1)
                        _sd = torch.from_numpy(self._zscore_std[_row]).unsqueeze(1)
                    else:
                        _mu = torch.from_numpy(self._zscore_mean)
                        _sd = torch.from_numpy(self._zscore_std)
                    video_all = (video_all - _mu) / _sd
                    video_all = torch.clamp(video_all, -10.0, 10.0)
                if self._pca_V is not None:
                    video_all = video_all - torch.from_numpy(self._pca_mean)
                    video_all = video_all @ torch.from_numpy(self._pca_V)
                    if self._pca_scale is not None:
                        video_all = video_all / torch.from_numpy(self._pca_scale)
                elif self._scvi_model is not None:
                    import anndata as _ad, scvi as _scvi
                    _enc = []
                    for c in range(C_):
                        with torch.no_grad():
                            tmp = _ad.AnnData(X=video_all[c].numpy())
                            tmp.obs['_scvi_batch'] = 0; tmp.obs['_scvi_labels'] = 0
                            _scvi.model.SCVI.setup_anndata(tmp)
                            zc = self._scvi_model.get_latent_representation(tmp, batch_size=T_)
                        _enc.append(torch.from_numpy(zc.astype(np.float32)))
                    video_all = torch.stack(_enc)

                frame_t = torch.arange(T_, dtype=torch.long)
                rct_all = np.char.lower(_S(rct_chunk))                 # decode + lower, [C,T]

                # skip = empty-drug OR (batch-split mixes pre/post). Same outcome as
                # the old per-sample `continue`s (order-independent).
                skip = (drug_lab == '_drug_').any(axis=1)
                if self._batch_split_pre is not None:
                    short = np.vectorize(self._stage_to_short, otypes=[object])(stage_all)
                    for r in range(C_):
                        srow = short[r]
                        has_pre  = any(s in self._batch_split_pre for s in srow if s)
                        has_post = any(s and s not in self._batch_split_pre for s in srow)
                        skip[r] = bool(skip[r]) or (has_pre and has_post)

                for i in indices_in_chunk:
                    if skip[i]:
                        continue
                    if self.train_mode:
                        yield (video_all[i], frame_t, stage_emb_all[i], species_emb_all[i],
                               gf_emb_all[i], disease_emb_all[i], drug_emb_all[i], stage_u_all[i], rct_all[i])
                    else:
                        yield (video_all[i], frame_t, stage_emb_all[i], species_emb_all[i],
                               gf_emb_all[i], disease_emb_all[i], drug_emb_all[i], stage_u_all[i],
                               drug_all[i], gf_all[i], disease_all[i], species_all[i], stage_all[i], frame_t, rct_chunk[i])

                
class MultiZarrDataset(IterableDataset):
    def __init__(self, zarr_dir, use_emd=False, train_mode = True, disease=False,tahoe=False, llm_model=None):
        
        if zarr_dir.endswith('.zarr') and os.path.exists(zarr_dir):
            self.zarr_files = [zarr_dir]
        elif os.path.isdir(zarr_dir):
            self.zarr_files = glob.glob(os.path.join(zarr_dir, '*.zarr'))
        
        else:
            raise ValueError(f"Invalid zarr_dir: {zarr_dir}. Must be a directory or a .zarr file/folder.")


        self.use_emd = use_emd
        self.train_mode = train_mode
        self.disease = disease

        
        self.stage_embedding_dict = pd.read_csv(os.environ.get('DEVO_STAGE_EMBED_PATH', '').strip() or f'../datasets/{llm_model}_embeddings_stage.tsv', sep='\t', index_col=0)
        _u_path = os.environ.get('DEVO_STAGE_U_PATH', '').strip()
        if not _u_path:
            # DEFAULT is v2 (biologically-anchored, monotonic, no ties). The old
            # stage_U_label.tsv is the deprecated v1 (tied u for some stages) — a launcher
            # that forgets DEVO_STAGE_U_PATH must NOT silently fall back to v1.
            _u_path = '../datasets/stage_U_label_v2.tsv'
        self.stage_U_dict = pd.read_csv(_u_path, sep='\t', index_col=0)
        if tahoe:
            self.drug_embedding_dict = pd.read_csv('../datasets/molformer_emd.tsv', sep='\t', index_col=0)
        else:
            # DEVO_DRUG_EMBED_PATH: the drug slot is the perturbation channel, and a gene
            # knockout enters through it as an ESM-2 protein embedding at its own width --
            # the same shape of swap `tahoe` already does with MoLFormer at 768. Overridable
            # like the disease/species/gf tables directly above.
            self.drug_embedding_dict = pd.read_csv(
                os.environ.get('DEVO_DRUG_EMBED_PATH', '').strip()
                or f'../datasets/{llm_model}_embeddings_drug.tsv', sep='\t', index_col=0)
        self.disease_embedding_dict = pd.read_csv(
            os.environ.get('DEVO_DISEASE_EMBED_PATH', '').strip()
            or f'../datasets/{llm_model}_embeddings_disease.tsv', sep='\t', index_col=0)
        self.species_embedding_dict = pd.read_csv(os.environ.get('DEVO_SPECIES_EMBED_PATH', '').strip() or f'../datasets/{llm_model}_embeddings_species.tsv', sep='\t', index_col=0)
        self.gf_embedding_dict = pd.read_csv(os.environ.get('DEVO_GF_EMBED_PATH', '').strip() or f'../datasets/{llm_model}_embeddings_growth_factor.tsv', sep='\t', index_col=0)

        # Fast vectorized embedding lookup (same optimization as MixedMultiZarrDataset):
        # precompute {label->row} maps + contiguous float32 matrices ONCE, replacing the
        # per-cell pandas .loc loop below. Byte-identical embeddings.
        def _mk(df):
            return ({l: i for i, l in enumerate(df.index)},
                    np.ascontiguousarray(df.values, dtype=np.float32))
        self._drug_ix, self._drug_mat = _mk(self.drug_embedding_dict)
        self._gf_ix,   self._gf_mat   = _mk(self.gf_embedding_dict)
        self._dis_ix,  self._dis_mat  = _mk(self.disease_embedding_dict)
        self._sp_ix,   self._sp_mat   = _mk(self.species_embedding_dict)
        self._stg_ix,  self._stg_mat  = _mk(self.stage_embedding_dict)
        self._u_map = {l: float(v) for l, v in
                       zip(self.stage_U_dict.index, np.asarray(self.stage_U_dict.iloc[:, 0]).ravel())}

    def __iter__(self):

        for zarr_path in self.zarr_files:
            #print(zarr_path)
            z = zarr.open(zarr_path, mode='r')

            num_samples = z['video'].shape[0]

            if self.train_mode:
                random.shuffle(indices)   # shuffle once per epoch

            for idx in range(num_samples):
                video = torch.tensor(z['video'][idx].copy(), dtype=torch.float32)
                species = z['species'][idx].copy()
                stage = z['stage'][idx].copy()
                drug = z['drug'][idx].copy()
                gf = z['growth_factor'][idx].copy()
                disease = z['disease'][idx].copy()
                #gene_exp = z['gene_exp'][idx].copy()
                
                species = np.asarray(species, dtype=str)
                stage = np.asarray(stage, dtype=str)
                drug = np.asarray(drug, dtype=str)
                #gene_exp = np.asarray(gene_exp, dtype=float)
                gf = np.asarray(gf, dtype=str)
                if isinstance(disease[0], bytes):
                    disease = np.array([d.decode('utf-8') for d in disease])
                else:
                    disease = np.asarray(disease, dtype=str)
                
                if self.disease:
                    real_cell_type = z['growth_factor'][idx].copy()
                else:
                    real_cell_type = z['real_cell_type'][idx].copy()
                    
                #video_name_array = np.array(z['video_name'], copy=True)
                #video_name = str(video_name_array[idx])

                #print(species)
                suffix = np.full_like(species, '_drug_', dtype='<U250')
                label = np.char.add(np.char.add(species, suffix), drug)
                #print(label)
                if any(l == '_drug_' for l in label):
                    
                    continue  # skip to next batch

                    
                drug_emb = torch.from_numpy(self._drug_mat[[self._drug_ix[l] for l in label]])

                suffix = np.full_like(species, '_growth_factor_', dtype='<U250')
                label = np.char.add(np.char.add(species, suffix), gf)
                gf_emb = torch.from_numpy(self._gf_mat[[self._gf_ix[l] for l in label]])

                suffix = np.full_like(species, '_disease_', dtype='<U250')
                label = np.char.add(np.char.add(species, suffix), disease)
                disease_emb = torch.from_numpy(self._dis_mat[[self._dis_ix[l] for l in label]])

                suffix = np.full_like(species, '_species_', dtype='<U250')
                label = np.char.add(np.char.add(species, suffix), species)
                species_emb = torch.from_numpy(self._sp_mat[[self._sp_ix[l] for l in label]])

                suffix = np.full_like(species, '_', dtype='<U250')
                label = np.char.add(np.char.add(species, suffix), stage)
                stage_emb = torch.from_numpy(self._stg_mat[[self._stg_ix[l] for l in label]])
                stage_u = torch.tensor([[self._u_map[l]] for l in label], dtype=torch.float32)  # [T,1] as before
                
                frame = torch.arange(len(video), dtype=torch.long)

                if self.train_mode:
                    yield video, frame, stage_emb, species_emb, gf_emb, disease_emb, drug_emb, stage_u
                else:
                    yield video, frame, stage_emb, species_emb, gf_emb, disease_emb, drug_emb , stage_u, drug, gf, disease, species, stage, frame, real_cell_type#, gene_exp    
                
        
        
                    
def get_multi_zarr_dataloader(zarr_dir, batch_size=None, max_len=2, disease=False,tahoe=False,num_workers=8, llm_model=None):
    dataset = MultiZarrDataset(zarr_dir=zarr_dir, use_emd=False, disease = disease,tahoe=tahoe, llm_model = llm_model)
    
    return DataLoader(
        dataset,
        batch_size=batch_size,
        collate_fn=lambda batch: custom_collate(batch, max_len=max_len),
        shuffle=False,  # can't shuffle IterableDataset directly
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )

def get_mixed_zarr_dataloader(mixing_ratio: dict, batch_size=None, max_len=2, disease=False,tahoe=False,num_workers=None,  llm_model=None, sample_range=None):
    # Allow per-job override via env var so big-batch / T=2 runs can pump
    # more workers (each sample does ~12 pandas .loc lookups; at B=6144 a
    # single worker hits CPU ceiling).
    if num_workers is None:
        num_workers = int(os.environ.get('DEVO_NUM_WORKERS', '8'))

    dataset = MixedMultiZarrDataset(mixing_ratio, disease=disease,tahoe=tahoe, llm_model=llm_model, sample_range=sample_range)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        collate_fn=functools.partial(custom_collate, max_len=max_len),
        shuffle=False,  # can't shuffle IterableDataset directly
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=num_workers > 0,
        prefetch_factor=int(os.environ.get('DEVO_PREFETCH_FACTOR', '4')) if num_workers > 0 else None,
    )


class AnnDataDataset(Dataset):
    def __init__(self, adata,use_emd):
        #if type(adata.X)==np.ndarray:
        #    self.features = torch.tensor(adata.X, dtype=torch.float32)
        #else:
        #    self.features = torch.tensor(adata.X.toarray(), dtype=torch.float32)
        
        #self.obs = adata.obs.copy()
        #self.encoded_obs_tensor = torch.tensor(self.obs.values, dtype=torch.float32)
        self.feature = adata
        self.use_emd = use_emd
        
        
    def __len__(self):
        return len(self.feature)

    def __getitem__(self, idx):
        
       
       
        video = torch.Tensor(self.feature[idx]['video'])
        cell_types_emb = textembmodel.encode(self.feature[idx]['cell_type'])
        cell_types = torch.Tensor(cell_types_emb)
        
        perturbation_emb = textembmodel.encode(self.feature[idx]['perturbation'])
        perturbation = torch.Tensor(perturbation_emb)
        #video_name = self.feature[idx]['video_name']
        frame = torch.arange(len(self.feature[idx]['video']) , dtype=torch.long)
        
        if self.use_emd:
            return video,frame,cell_types,perturbation#,video_name, torch.Tensor(self.feature[idx]['embedding'])
        else:
            return video,frame,cell_types,perturbation#,video_name

        
def prepared_data(data_dir=None,
                  fn = None,
                  use_emd = False,
                 ):
    train_adata, val_adata, test_adata = fn(data_dir=data_dir)
    _data_dataset = AnnDataDataset(train_adata, use_emd)
    
    return _data_dataset



