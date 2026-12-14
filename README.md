# Devo

Devo is a generative model of single-cell state transitions. Given a set of source cells and a text or numeric
description of a target condition (stage, species, disease, drug, cell-type label, and optionally the spatial
neighbourhood of each cell), it generates the cells of the target condition. This repository holds the model package
`devo`. One version of the package trains and samples every model in the paper.

All analysis code of the paper (data preparation, including the notebooks that build the training stores and the
label embeddings, training and inference launchers, scoring and figures) is in a separate repository,
[zhoujt1994/devo_paper](https://github.com/zhoujt1994/devo_paper). Its pipelines import this package.

## Install

```bash
git clone https://github.com/siyuh/Devo.git
cd Devo
pip install -e .                 # core: training and sampling
pip install -e ".[preprocess]"   # also: devo/preprocess_utils.py (gene mapping, label embeddings)
pip install -e ".[extras]"       # also: optional losses and codecs that are off by default
```

The package was tested with Python 3.10, PyTorch 2.5.1 and one NVIDIA H100 GPU. The samplers place tensors on `cuda`,
so sampling needs a GPU.

## Layout

| path | content |
|---|---|
| `devo/model/vioModel.py` | the transformer `denoiseModel`, its condition embedders and the spatial additions |
| `devo/model/__init__.py` | `get_models(args)`, which builds the model from a configuration dictionary |
| `devo/latent.py` | the latent codec (`DEVO_LATENT=ae` or `pca`) that wraps the model for training in a latent space |
| `devo/diffusion/` | the diffusion and flow-matching objectives (`create_diffusion(flow_matching=True)`) |
| `devo/train_utils.py` | `TrainLoop` |
| `devo/sample_utils.py` | `sample_next_frame` and `sample_sequence` (one step and autoregressive rollout) |
| `devo/dataset.py` | zarr data loaders and `custom_collate` |
| `devo/preprocess_utils.py` | label rephrasing and embedding; needs the environment variable `OPENAI_API_KEY` |
| `datasets/` | label-embedding tables, and the description of the lung store |
| `docs/LATENT_MODEL.md` | description of the latent codec |
| `tests/equivalence/` | the check against the two earlier code versions (see below) |

## Use

```python
from devo.model import get_models
from devo.diffusion import create_diffusion
from devo.train_utils import TrainLoop

model = get_models(config)                                   # config: a dict, see devo/model/__init__.py
diffusion = create_diffusion(timestep_respacing="", flow_matching=True)
TrainLoop(model=model, diffusion=diffusion, data=..., ...).run_loop()
```

Complete, runnable training and sampling scripts for each dataset of the paper are in `pipeline/` of the paper
repository. Most options are read from environment variables with the prefix `DEVO_`. The most used ones are:

| variable | effect | default |
|---|---|---|
| `DEVO_LATENT`, `DEVO_LATENT_K` | train in a latent space (`ae` or `pca`) of this dimension | gene space |
| `DEVO_PAIR_SAMPLER` | how source and target frames are paired | full |
| `DEVO_FM_STEPS` | number of integration steps of the flow-matching sampler | 100 |
| `DEVO_FM_SOLVER` | `euler` or `heun` | `euler` |
| `DEVO_FM_CACHE` | `1` computes the condition embeddings once per rollout step | off |
| `DEVO_FM_AMP` | `bf16` (autocast) or `tf32` for sampling | off |
| `DEVO_CFG_SCALE`, `DEVO_CFG_SRC_SCALE` | classifier-free guidance on the labels and on the source cells | off |
| `DEVO_KEEP_CKPT` | `1` also keeps a copy `ckpt_<step>.pt` at every save | off |
| `DEVO_SAMPLE_SEED` users | seed the sampler in the calling script with `torch.manual_seed` | |

## Spatial models

The aging-brain and lung models add the neighbourhood of a cell to the condition. Pass `spatial_dim` (the width of
the neighbourhood vector) in the model configuration. A model without `spatial_dim` has exactly the parameters of
the non-spatial model. Related options: `non_spatial=True` builds the spatial layout but ignores the neighbourhood,
and `fm_dropout` sets the dropout of the transformer blocks. `TrainLoop(dataloader=...)` accepts an external data
loader, whose samples carry the keys `spatial`, `concentration` and `mask`.

## Origin of the code and the equivalence check

The paper was produced with two versions of this package, which were two branches of one private development
repository: `latent-model` (embryo, organoid and disease, morphogen and zebrafish models) and `spatial_release`
(aging-brain and lung models). This repository is `latent-model` with the spatial features of `spatial_release`
added as options that are off by default.

`tests/equivalence/run_equivalence.py` runs the same seeded case in an earlier version and in this package, in
separate processes, and requires a maximum absolute difference of 0 between all tensors. It compares the initial
weights, the gradients of the first training step, the weights and the EMA weights after three optimizer steps, and
the cells generated by a rollout. On an H100 GPU all 20 comparisons against the two earlier versions gave a
difference of 0 (9 spatial cases, 11 non-spatial cases), and three negative controls gave a non-zero difference.
In addition, a training of 60 steps on the aging-brain data gave bit-identical weights in `spatial_release` and in
this package, and a checkpoint written by `spatial_release` loads into this package with no missing and no
unexpected keys.

Three things changed for users of `spatial_release`:

1. The configuration key `dropout` of the model builder is now `fm_dropout`.
2. `create_diffusion` no longer takes `fm_source_start`; the paper only used the value `False`, which is the
   behaviour of this package. The options `fm_src_sigma` and `fm_ot_coupling`, and the environment variables
   `DEVO_FM_AVG_K` and `DEVO_FM_COMPILE`, were not used by the paper and are not included. The same holds for the
   model options `spatial_film`, `spatial_token` and `spatial_nbr_token` and the variables `DEVO_FM_NBR_CT`,
   `DEVO_FM_NBR_RECON` and `DEVO_FM_NBR_RECON_ON`; the model builder raises an error when one of these six is set.
3. The package is imported from the repository root (`devo/`), not from `src/devo`.

## License

See `LICENSE`.
