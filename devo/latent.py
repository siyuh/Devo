"""Latent-space generation for Devo (2026-10-13, env-gated; nothing changes unless DEVO_LATENT is set).

Why: generated cells sit 2.2-5.5x farther from the real-cell principal subspace than real cells do (embryo and organoid), while STATE, which
predicts in a learned embedding and decodes, sits at 1.1. The flow therefore runs in a K-dimensional latent space, and cells are decoded to genes.

  DEVO_LATENT=pca   fixed linear encoder/decoder from DEVO_LATENT_BASIS (npz: mean, sd, V[G,K]); z = ((x-mean)/sd) @ V, x = (z @ V.T)*sd + mean
  DEVO_LATENT=ae    learned MLP encoder/decoder trained in the same run as the flow, by a reconstruction loss on real cells
                    (weight DEVO_LATENT_REC, default 1). The flow sees DETACHED latents, so the encoder cannot make the flow loss trivial
                    by shrinking the latent space; the encoder output is normalised (LayerNorm without affine) so its scale is fixed.
                    DEVO_LATENT_BASIS, when given, initialises the encoder/decoder at the PCA solution (first linear layers) -- optional.
  DEVO_LATENT_K     latent size (default 100; for pca it must not exceed V.shape[1])

The wrapper is built by devo.model.get_models whenever DEVO_LATENT is set, at training AND at inference, so checkpoint keys match
(inner.* and latent.*). `latent.trained` is a buffer set to 1 by training; sampling refuses a wrapper whose buffer is 0, which is what a
checkpoint that silently failed to load (strict=False) would look like.
"""
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def latent_mode():
    return os.environ.get("DEVO_LATENT", "").strip().lower()


def latent_k():
    return int(os.environ.get("DEVO_LATENT_K", "100"))


class LatentCodec(nn.Module):
    def __init__(self, mode, num_gene, k, basis_path=""):
        super().__init__()
        self.mode, self.k = mode, k
        self.register_buffer("trained", torch.zeros(()))
        B = np.load(basis_path) if basis_path else None
        if B is not None:
            assert B["mean"].shape[0] == num_gene, (B["mean"].shape, num_gene)
            if mode == "pca":      # only the fixed PCA codec uses V; the learned codec takes mean and sd from the basis file
                assert B["V"].shape[1] >= k, (B["V"].shape, k)
        if mode == "pca":
            assert B is not None, "DEVO_LATENT=pca needs DEVO_LATENT_BASIS"
            self.register_buffer("mean", torch.tensor(B["mean"], dtype=torch.float32))
            self.register_buffer("sd", torch.tensor(B["sd"], dtype=torch.float32))
            self.register_buffer("V", torch.tensor(B["V"][:, :k], dtype=torch.float32))
            # per-component scale so that every latent coordinate has unit variance on the basis data (flow noise is N(0, I))
            self.register_buffer("scale", torch.tensor(B["sv"][:k], dtype=torch.float32).clamp(min=1e-3))
        elif mode == "ae":
            h = 1024
            self.enc = nn.Sequential(nn.Linear(num_gene, h), nn.SiLU(), nn.Linear(h, k))
            # DEVO_LATENT_NORM (2026-10-14): 'ln' (default) normalises each CELL's latent vector, which removes its overall scale;
            # 'bn' standardises each latent DIMENSION over cells (running statistics at inference), which keeps differences between cells.
            self.norm_kind = os.environ.get("DEVO_LATENT_NORM", "ln").strip().lower()
            self.norm = nn.LayerNorm(k, elementwise_affine=False) if self.norm_kind == "ln" else nn.BatchNorm1d(k, affine=False)
            self.dec = nn.Sequential(nn.Linear(k, h), nn.SiLU(), nn.Linear(h, num_gene))
            if B is not None:
                self.register_buffer("mean", torch.tensor(B["mean"], dtype=torch.float32))
                self.register_buffer("sd", torch.tensor(B["sd"], dtype=torch.float32))
            else:
                self.register_buffer("mean", torch.zeros(num_gene))
                self.register_buffer("sd", torch.ones(num_gene))
        else:
            raise ValueError(f"DEVO_LATENT must be pca|ae, got {mode!r}")

    def encode(self, x):
        if self.mode == "pca":
            return ((x - self.mean) / self.sd) @ self.V / self.scale
        h = self.enc((x - self.mean) / self.sd)
        if self.norm_kind == "ln":
            return self.norm(h)
        return self.norm(h.reshape(-1, h.shape[-1])).reshape(h.shape)

    def decode(self, z):
        if self.mode == "pca":
            return ((z * self.scale) @ self.V.T) * self.sd + self.mean
        return self.dec(z) * self.sd + self.mean

    def rec_loss(self, x):
        """Reconstruction loss on real cells (ae only; 0 for pca). x: [..., G] in model space."""
        if self.mode != "ae":
            return x.new_zeros(())
        return F.mse_loss(self.decode(self.encode(x)), x)


class LatentWrapper(nn.Module):
    """inner = the flow model built with num_gene = K. forward and every attribute fall through to it."""

    def __init__(self, inner, codec):
        super().__init__()
        self.inner, self.latent = inner, codec

    def forward(self, *a, **k):
        return self.inner(*a, **k)

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(super().__getattr__("inner"), name)


def wrap_if_latent(build_inner, args):
    """Called by get_models. build_inner(gene_size) -> model."""
    mode = latent_mode()
    if not mode:
        return build_inner(args["gene_size"])
    k = latent_k(); G = args["gene_size"]
    codec = LatentCodec(mode, G, k, os.environ.get("DEVO_LATENT_BASIS", "").strip())
    inner = build_inner(k)
    # DEVO_LATENT_SRC=gene (2026-10-14, default 'latent'): the SOURCE cell enters the model in gene space through its own input layer,
    # while the noisy target, the velocity and the output stay in the latent space. The codec then cannot lose source information.
    codec.src_gene = os.environ.get("DEVO_LATENT_SRC", "latent").strip().lower() == "gene"
    if codec.src_gene:
        h = inner.input_layer.out_features
        inner.input_layer = nn.Linear(G, h); inner.input_layer_noisy = nn.Linear(k, h); inner.residual_input_split = True
        inner.null_source = nn.Parameter(torch.zeros(G))
    print(f"[latent] {mode} K={k} genes={G} norm={getattr(codec, 'norm_kind', '-')} source={'gene' if codec.src_gene else 'latent'} "
          f"basis={os.environ.get('DEVO_LATENT_BASIS', '') or 'none'}", flush=True)
    return LatentWrapper(inner, codec)


def get_codec(model):
    m = getattr(model, "module", model)          # DDP
    return m.latent if isinstance(m, LatentWrapper) else None
