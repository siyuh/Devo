import os
import sys
sys.path.append(os.path.split(sys.path[0])[0])

from .vioModel import denoiseModel

#from .latte import Latte_models
#from .latte_img import LatteIMG_models
#from .latte_t2v import LatteT2V

from torch.optim.lr_scheduler import LambdaLR


def customized_lr_scheduler(optimizer, warmup_steps=5000): # 5000 from u-vit
    from torch.optim.lr_scheduler import LambdaLR
    def fn(step):
        if warmup_steps > 0:
            return min(step / warmup_steps, 1)
        else:
            return 1
    return LambdaLR(optimizer, fn)


def get_lr_scheduler(optimizer, name, **kwargs):
    if name == 'warmup':
        return customized_lr_scheduler(optimizer, **kwargs)
    elif name == 'cosine':
        from torch.optim.lr_scheduler import CosineAnnealingLR
        return CosineAnnealingLR(optimizer, **kwargs)
    else:
        raise NotImplementedError(name)
    
# Spatial variants that were explored and are not part of the released model (FiLM niche modulation, a niche token,
# neighbour-cell tokens). An argument dict that carries one of them set to True, or one of their environment switches,
# is refused, so that a different model is never built without a message.
_REMOVED_SPATIAL_ARGS = ('spatial_film', 'spatial_token', 'spatial_nbr_token')
_REMOVED_SPATIAL_ENV = ('DEVO_FM_NBR_CT', 'DEVO_FM_NBR_RECON', 'DEVO_FM_NBR_RECON_ON')


def _check_removed_spatial_options(args):
    on = [k for k in _REMOVED_SPATIAL_ARGS if args.get(k)]
    on += [k for k in _REMOVED_SPATIAL_ENV if os.environ.get(k, '0') not in ('', '0')]
    if on:
        raise ValueError(f"removed spatial option(s) {on}: the Devo spatial model uses only the additive "
                         "embedding of the neighbour mean (spatial_dim, non_spatial)")


def get_models(args):
    _check_removed_spatial_options(args)
    # DEVO_LATENT (2026-10-13): when set, the flow model is built in a K-dim latent space and wrapped with an encoder/decoder (devo/latent.py).
    from devo.latent import wrap_if_latent
    return wrap_if_latent(lambda g: _build_denoise(args, g), args)


def _build_denoise(args, num_gene):
    return denoiseModel(
                num_gene=num_gene,
                num_layers = args['num_layers'],
                hidden_sizes = args['hidden_sizes'],
                time_pos_dim = args['hidden_sizes'],
                time_embed_dim = args['hidden_sizes'],
                stage_embed_dim = args['hidden_sizes'],
                species_embed_dim = args['hidden_sizes'],
                growthfactor_embed_dim = args['hidden_sizes'],
                disease_embed_dim = args['hidden_sizes'],
                drug_embed_dim = args['hidden_sizes'],
                num_heads = args['num_heads'],
                use_checkpoint = args['use_checkpoint'],
                use_fp16 = args['use_fp16'],
                dropout = args['dropout'],
                tahoe = args['tahoe'],
                llama = args['llama'],
                source_cond_mode = args.get('source_cond_mode', 'legacy'),
                delta_u_cond = args.get('delta_u_cond', False),
                residual_input_split = args.get('residual_input_split', False),
                learn_sigma_bio = args.get('learn_sigma_bio', False),
                sigma_bio_mode = args.get('sigma_bio_mode', 'global'),
                # Spatial model (aging brain, lung): see denoiseModel. Without 'spatial_dim' the model is the non-spatial one.
                spatial_dim = args.get('spatial_dim'),
                spatial_embed_dim = args['hidden_sizes'],
                non_spatial = args.get('non_spatial', False),
                fm_dropout = args.get('fm_dropout'),
                # The spatial models have no null-source token (they were trained without source dropout).
                null_source = args.get('null_source', args.get('spatial_dim') is None),
            )

    
    