# Latent-space Devo (learned encoder/decoder)

Written 2026-10-26. Code state: branch `latent-model` of this repository.

## What it is

The flow runs in a K-dimensional latent space instead of the 1,925-gene space. A learned MLP
encoder/decoder is trained in the SAME run as the flow, by a reconstruction loss on real cells.
Generated latents are decoded back to genes. Nothing changes unless `DEVO_LATENT` is set.

Motivation: generated gene-space cells sat 2.2 to 5.5 times farther from the principal subspace
of real cells than held-out real cells do (off-manifold ratio). The latent model reduces the
embryo ratio from 3.48 to 2.85 (3 seeds).

## Files

| file | role |
|---|---|
| `devo/latent.py` | `LatentCodec` (encoder, decoder, reconstruction loss), `LatentWrapper` (wraps the flow model built with `num_gene = K`), `wrap_if_latent()` called by `get_models`, `get_codec()` |
| `devo/model/__init__.py` | `get_models` builds the wrapper whenever `DEVO_LATENT` is set, at training AND inference, so checkpoint keys match (`inner.*`, `latent.*`) |
| `devo/train_utils.py` (around line 1880) | adds `DEVO_LATENT_REC * reconstruction loss` to the flow loss; optional `DEVO_LATENT_WARMUP` |
| `devo/sample_utils.py` (around line 125) | encodes the source cell, samples in latent space, decodes; optional `DEVO_LATENT_DELTA_DECODE`, `DEVO_LATENT_SRC=gene` |

The flow sees DETACHED latents, so the encoder cannot make the flow loss trivial by shrinking
the latent space. The encoder output is normalised (LayerNorm without affine by default) so its
scale is fixed. A buffer `latent.trained` is set to 1 by training; sampling refuses a wrapper whose
buffer is 0, which is what a checkpoint that silently failed to load would look like.

## Switches (all default off)

| switch | default | meaning |
|---|---|---|
| `DEVO_LATENT` | unset | `ae` = learned encoder/decoder (used in the paper); `pca` = fixed linear codec from the basis file |
| `DEVO_LATENT_K` | 100 | latent size |
| `DEVO_LATENT_REC` | 1.0 | weight of the reconstruction loss |
| `DEVO_LATENT_BASIS` | unset | npz with `mean`, `sd` (and `V`, `sv` for `pca`). For `ae` only `mean` and `sd` are used, to z-score the encoder input |
| `DEVO_LATENT_NORM` | `ln` | `ln` normalises each cell's latent vector; `bn` standardises each latent dimension over cells |
| `DEVO_LATENT_SRC` | `latent` | `gene` = the source cell enters through its own gene-space input layer; noise and output stay latent |
| `DEVO_LATENT_WARMUP` | 0 | first N steps train only the codec (flow loss multiplied by 0) |
| `DEVO_LATENT_DELTA_DECODE` | unset | `1` = output = source + dec(z) - dec(enc(source)) |

The same `DEVO_LATENT*` values must be set at inference as at training.

## Configurations used for the figures

| use | run names | settings | step |
|---|---|---|---|
| Figure 2, embryo (3 species) | `v2u_hoct_symdrop_latae200r5_s{42,1,2}` | `DEVO_LATENT=ae DEVO_LATENT_K=200 DEVO_LATENT_REC=5.0 DEVO_LATENT_BASIS=<project>/261012_realism/bases/basis_embryo_train.npz`; otherwise the deployed `symdrop` recipe with the held-out cell types (`HOLDOUT_CT=1`) | 30,000 |
| Figure 3 a,b, organoid only (8 leave-one-study-out runs) | `v2u_hoct_symdrop_s{42,1,2}_orgS_dA_a5la_loo_brain_<study>` | `DEVO_LATENT=ae DEVO_LATENT_K=100 DEVO_LATENT_REC=1.0`, basis `<project>/261012_realism/bases/basis_brain_<held-out study>.npz` (built from the other 7 studies only); random init, LR 1e-4 | 40,000 (chosen by convergence on 3 seeds) |

`<project>` is the working folder of the analysis. The basis files are not in this
repository. Inference modes are the deployed ones (mouse: no text embedding; zebrafish: no u
embedding). Figure 3 panels c to i (GBM, Schwarz mouse ASD) use the deployed gene-space model.

## Known limits

- The codec does not represent every change fully. On GBM (week 2 to week 24), encode-then-decode
  of real cells keeps r 0.64 to 0.66 of the change on the consistent DESeq2 genes, at about half
  of its size; K = 200 with reconstruction weight 5 gives r 0.651.
- Task 1 (mouse, held-out stages) is lower than the gene-space model: one-step per-CT / population
  0.338 / 0.644 against 0.355 / 0.678; iterative 0.265 / 0.616 against 0.316 / 0.641.

Run log with every decision, job and incident:
`<project>/261012_realism/RUNLOG.md`.
