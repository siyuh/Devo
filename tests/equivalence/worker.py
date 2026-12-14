"""Runs one seeded case in ONE copy of the package and writes every tensor of the result to a file.

    python worker.py <package root> <kind> <case> <out.pt>

<package root> is the folder that contains `devo/`. <kind> says which copy it is, because three argument names differ:
    ref_lat   branch latent-model of the former repository (non-spatial models)
    ref_spa   branch spatial_release of the former repository (spatial models; its root is `src/`)
    new       this repository
run_equivalence.py starts this script once per copy and compares the files. A case builds every input from fixed seeds, so
two copies that do the same computation write the same numbers.
"""
import os
import sys
import json
import random
import tempfile

root, kind, case, out = sys.argv[1:5]
sys.path.insert(0, root)
CFG = json.loads(os.environ.get("EQ_CFG", "{}"))
for k, v in CFG.get("env", {}).items():
    os.environ[k] = str(v)

import numpy as np
import torch

torch.set_num_threads(4)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
G, H, B = 120, 64, 16            # genes, hidden size, batch size
RES = {}


def put(name, x):
    RES[name] = x.detach().float().cpu().clone() if torch.is_tensor(x) else torch.as_tensor(np.asarray(x, dtype=np.float64))


def base_args(emb):
    from devo.script_util import get_default_args
    a = get_default_args()
    a.update({'batch_size': B, 'microbatch': -1, 'log_interval': 1e9, 'save_interval': 1e9, 'lr_anneal_steps': 100,
              'max_len': 2, 'tahoe': False, 'llama': emb == 4096, 'learn_sigma': True, 'use_embedding': False,
              'gene_size': G, 'hidden_sizes': H, 'num_layers': 2, 'num_heads': 4, 'resume_model': '',
              'weight_decay': CFG.get('weight_decay', 0.0)})
    return a


def state(model, prefix):
    for k, v in model.state_dict().items():
        put(f"{prefix}/{k}", v)


def grads(model, prefix):
    for k, p in model.named_parameters():
        put(f"{prefix}/{k}", p.grad if p.grad is not None else torch.zeros(()))


def make_loop(model, diffusion, args, **kw):
    from accelerate import Accelerator
    from devo.helper import logger
    from devo.helper.resample import create_named_schedule_sampler
    from devo.train_utils import TrainLoop
    log = tempfile.mkdtemp(prefix="eq_")
    logger.configure(dir=log)
    return TrainLoop(model=model, diffusion=diffusion, data_dir=log, batch_size=B, microbatch=-1, lr=1e-3,
                     ema_rate=args['ema_rate'], log_interval=1e9, save_interval=1e9, resume_checkpoint=log,
                     resume_model='', use_fp16=False, fp16_scale_growth=args['fp16_scale_growth'],
                     schedule_sampler=create_named_schedule_sampler('uniform', diffusion),
                     weight_decay=args['weight_decay'], lr_anneal_steps=100, accelerator=Accelerator(),
                     max_len=args['max_len'], tahoe=False, mixing_ratio=None, **kw)


def to_dev(batch):
    def f(x):
        if torch.is_tensor(x):
            return x.to(DEV)
        if isinstance(x, dict):
            return {k: f(v) for k, v in x.items()}
        return x
    return tuple(f(x) for x in batch)


# ------------------------------------------------------------------------------------------------ spatial models
def spatial_model():
    from devo.model import get_models
    a = base_args(3072)
    a.update({'spatial_dim': G, 'non_spatial': CFG.get('non_spatial', False)})
    do = CFG.get('dropout', 'default')
    if kind == 'ref_spa':
        if do != 'default':
            a['dropout'] = do                      # None or a value; 'default' keeps get_default_args (inference scripts)
    else:
        a['fm_dropout'] = None if do == 'default' else do
    torch.manual_seed(0)
    return get_models(a).to(DEV), a


def spatial_diffusion():
    from devo.diffusion import create_diffusion
    if kind == 'ref_spa':
        return create_diffusion(timestep_respacing="", flow_matching=True, fm_source_start=False)
    return create_diffusion(timestep_respacing="", flow_matching=True)


def spatial_samples(seed):
    """Samples with the 11 fields of the spatial store loader (LungNpyDataset._one of the paper repository)."""
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g)
    samples = []
    for _ in range(B):
        video = r(2, G)
        spatial = torch.stack([torch.zeros(G), r(G)])
        samples.append((video, torch.arange(2), r(2, 3072), r(2, 3072), r(2, 3072), r(2, 3072), r(2, 3072),
                        torch.rand(2, generator=g), (video != -1).float(), spatial, torch.full((2,), -1.0)))
    return samples


def case_spatial_train():
    from devo.dataset import custom_collate
    model, a = spatial_model()
    state(model, "init")
    tl = make_loop(model, spatial_diffusion(), a, dataloader=[0])
    torch.manual_seed(1); np.random.seed(1); random.seed(1)      # the timestep sampler draws from numpy
    for step in range(3):
        batch = to_dev(custom_collate(spatial_samples(100 + step), max_len=2, train_mode=True))
        if step == 0:
            tl.forward_backward(batch)
            grads(tl.model, "grad0")
            put("loss0", tl.loss_list[-1])
        tl.run_step(batch)
        put(f"loss_step{step}", tl.loss_list[-1])
    state(tl.model, "after3")
    for i, p in enumerate(tl.ema_params[0]):
        put(f"ema/{i}", p)


def case_spatial_sample():
    from devo import sample_utils
    from devo.latent import get_codec
    model, a = spatial_model()
    model.eval()
    codec = get_codec(model)
    if codec is not None:
        codec.trained.fill_(1.0)
    g = torch.Generator().manual_seed(7)
    r = lambda *s: torch.randn(*s, generator=g).to(DEV)
    T = 3                                                                   # rollout of 3 steps
    kw = dict(model=model, start_scvideo=r(B, G), start_spatial=torch.zeros(B, G, device=DEV), start_stage=r(B, 3072),
              start_stage_u=torch.rand(B, 1, generator=g).to(DEV), start_frame=torch.zeros(B, dtype=torch.long, device=DEV),
              start_species=r(B, 3072), start_growthfactor=r(B, 3072), start_disease=r(B, 3072), start_drug=r(B, 3072),
              to_generate_frame=torch.ones(B, T, dtype=torch.long, device=DEV), to_generate_stage=r(B, T, 3072),
              to_generate_stage_u=torch.rand(B, T, 1, generator=g).to(DEV), to_generate_species=r(B, T, 3072),
              to_generate_disease=r(B, T, 3072), to_generate_growthfactor=r(B, T, 3072), to_generate_drug=r(B, T, 3072),
              to_generate_spatial=r(B, T, G), diffusion=spatial_diffusion(), num_steps=4, use_ddim=True)
    torch.manual_seed(2)
    with torch.no_grad():
        put("generated", sample_utils.sample_sequence(**kw))


# ------------------------------------------------------------------------------------------------ non-spatial models
def lat_model():
    from devo.model import get_models
    a = base_args(3072)
    a.update(CFG.get('model', {}))
    torch.manual_seed(0)
    return get_models(a).to(DEV), a


def lat_diffusion():
    from devo.diffusion import create_diffusion
    kw = {'timestep_respacing': ''}
    kw.update(CFG.get('diffusion', {'flow_matching': True}))
    return create_diffusion(**kw)


def lat_samples(seed, T):
    """Samples with the 9 fields of the zarr loader in training mode; the label fields hold embeddings (DEVO_GPU_EMBED=0)."""
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g)
    cts = np.array(['a', 'b', 'c', 'unknown'])
    samples = []
    for i in range(B):
        samples.append((r(T, G), torch.arange(T), r(T, 3072), r(T, 3072), r(T, 3072), r(T, 3072), r(T, 3072),
                        torch.sort(torch.rand(T, generator=g)).values, cts[(np.arange(T) + i) % 4]))
    return samples


def case_lat_train():
    from devo.dataset import custom_collate
    model, a = lat_model()
    state(model, "init")
    tl = make_loop(model, lat_diffusion(), a, **CFG.get('loop', {}))
    T = CFG.get('T', 5)
    torch.manual_seed(1); np.random.seed(1); random.seed(1)      # the timestep sampler draws from numpy
    for step in range(3):
        batch = to_dev(custom_collate(lat_samples(100 + step, T), max_len=T, train_mode=True))
        if step == 0:
            tl.forward_backward(batch)
            grads(tl.model, "grad0")
            put("loss0", tl.loss_list[-1])
        tl.run_step(batch)
        put(f"loss_step{step}", tl.loss_list[-1])
    state(tl.model, "after3")
    for i, p in enumerate(tl.ema_params[0]):
        put(f"ema/{i}", p)


def case_lat_sample():
    from devo import sample_utils
    from devo.latent import get_codec
    model, a = lat_model()
    model.eval()
    codec = get_codec(model)
    if codec is not None:
        codec.trained.fill_(1.0)
    with torch.no_grad():                                   # give the zero-initialised parts non-zero weights
        g0 = torch.Generator().manual_seed(11)
        for n, p in model.named_parameters():
            if p.abs().sum() == 0:
                p.copy_(0.05 * torch.randn(p.shape, generator=g0).to(p.device))
    g = torch.Generator().manual_seed(7)
    r = lambda *s: torch.randn(*s, generator=g).to(DEV)
    T = 3
    kw = dict(model=model, start_scvideo=r(B, G), start_stage=r(B, 3072), start_stage_u=torch.rand(B, 1, generator=g).to(DEV),
              start_frame=torch.zeros(B, dtype=torch.long, device=DEV), start_species=r(B, 3072), start_growthfactor=r(B, 3072),
              start_disease=r(B, 3072), start_drug=r(B, 3072), to_generate_frame=torch.ones(B, T, dtype=torch.long, device=DEV),
              to_generate_stage=r(B, T, 3072), to_generate_stage_u=torch.rand(B, T, 1, generator=g).to(DEV),
              to_generate_species=r(B, T, 3072), to_generate_disease=r(B, T, 3072), to_generate_growthfactor=r(B, T, 3072),
              to_generate_drug=r(B, T, 3072), diffusion=lat_diffusion(), num_steps=4, use_ddim=True)
    torch.manual_seed(2)
    with torch.no_grad():
        put("generated", sample_utils.sample_sequence(**kw))


{'spatial_train': case_spatial_train, 'spatial_sample': case_spatial_sample,
 'lat_train': case_lat_train, 'lat_sample': case_lat_sample}[case]()
torch.save(RES, out)
print(f"[{kind}] {case}: {len(RES)} tensors, device {DEV}")
