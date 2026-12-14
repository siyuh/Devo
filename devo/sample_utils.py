import os
import torch


def attach_zinb_head(model, state_dict):
    """Re-attach the ZINB head from a training checkpoint so zinb_emit can use it.

    TrainLoop creates `model.zinb_head` at train time (train_utils.py:442), so the params ARE
    saved (`zinb_head.log_theta`, `zinb_head.logit_pi`), but the inference-side model is built
    without that attribute and `load_state_dict(..., strict=False)` discards them as
    "training-only" keys. Call this right after loading, before sampling.

    Returns True if a head was attached. Safe to call on non-ZINB checkpoints (no-op).
    """
    import torch as _th
    keys = [k for k in state_dict if k.endswith(("zinb_head.log_theta", "zinb_head.logit_pi"))]
    if not keys:
        return False
    lt = next(state_dict[k] for k in keys if k.endswith("log_theta"))
    lp = next(state_dict[k] for k in keys if k.endswith("logit_pi"))
    tgt = getattr(model, "module", model)

    class _Head(_th.nn.Module):
        def __init__(self):
            super().__init__()
            self.log_theta = _th.nn.Parameter(lt.clone().float())
            self.logit_pi = _th.nn.Parameter(lp.clone().float())

    dev = next(tgt.parameters()).device
    tgt.zinb_head = _Head().to(dev)
    print(f"  [zinb] attached head from checkpoint (theta mean "
          f"{_th.exp(lt.float()).mean():.3f}, pi mean {_th.sigmoid(lp.float()).mean():.3f})",
          flush=True)
    return True


def zinb_emit(x_lognorm, model):
    """ZINB EMISSION: turn the flow's lognorm output into a sparse non-negative sample.

    Off unless DEVO_ZINB_EMIT is set. Requires a checkpoint trained with lambda_zinb>0, which
    is what learns the per-gene dispersion theta and zero-inflation logit pi (model.zinb_head).

    Why this exists: the flow emits an unbounded dense vector. ~44% of its values are NEGATIVE
    and, after clipping at 0, only ~44% of entries are exactly zero against 93.8% in the real
    lognorm data -- so the output is far too DENSE, and no post-hoc rescaling fixes that
    (renormalising to TP10K spreads a fixed count total over all 1925 genes and makes the
    log1p mean worse, 0.466 vs real 0.251). Genuine zeros have to come from the learned
    zero-inflation, i.e. by SAMPLING the ZINB rather than reporting its mean.

    Mirrors the training-time construction exactly (train_utils.py:1465-1470):
        mu = expm1(clamp(x, 0, 15)) * lib/1e4 ;  theta = exp(log_theta) ;  pi = sigmoid(logit_pi)
    then draws counts ~ ZINB(mu, theta, pi) and returns them back in log1p(TP10K) space so all
    existing metrics apply unchanged. The library size CANCELS in that round trip, so `lib` only
    sets the counting scale (DEVO_ZINB_LIB, default 1e4) and not the result's distribution.

    DEVO_ZINB_EMIT=mean returns mu renormalised instead of sampling -- the dense variant, kept
    only as a diagnostic contrast (it is what the "no retraining needed" shortcut gives).
    """
    import os as _os
    mode = (_os.environ.get('DEVO_ZINB_EMIT') or '').strip().lower()
    if not mode:
        return x_lognorm
    head = getattr(getattr(model, 'module', model), 'zinb_head', None)
    if head is None:
        raise RuntimeError('DEVO_ZINB_EMIT set but the checkpoint has no zinb_head '
                           '(train with --lambda_zinb > 0)')
    lib = float(_os.environ.get('DEVO_ZINB_LIB', '1e4'))
    mu = torch.expm1(x_lognorm.clamp(min=0.0, max=15.0)) * (lib / 1e4)
    mu = mu.clamp(min=1e-6)
    if mode == 'mean':
        counts = mu
    else:
        theta = torch.exp(head.log_theta).clamp(min=1e-6).to(mu.device)      # (G,)
        pi = torch.sigmoid(head.logit_pi).to(mu.device)                      # (G,)
        # NB as a Gamma-Poisson mixture: lambda ~ Gamma(theta, theta/mu), counts ~ Poisson(lambda)
        rate = torch.distributions.Gamma(theta.expand_as(mu),
                                         (theta / mu).clamp(min=1e-8)).sample()
        counts = torch.poisson(rate.clamp(min=0.0, max=1e6))
        counts = counts * (torch.rand_like(counts) >= pi).to(counts.dtype)   # zero-inflation
    tot = counts.sum(dim=-1, keepdim=True).clamp(min=1.0)
    return torch.log1p(counts / tot * 1e4)


@torch.no_grad()
def count_emit(x, prev):
    """COUNT CONVERSION inside the sampler (2026-10-12; env-gated by DEVO_EMIT, unset = x returned unchanged).
    A generated vector x (log1p TP10K) is turned into a sparse cell with the sequencing depth N of its SOURCE cell `prev`. N is read from the source
    cell itself: in log1p(TP10K) the smallest positive value of expm1 is the value of one count, 1e4 / N (exact for real cells; checked in
    261012_realism). Expected counts e = expm1(max(x, 0)) * N / 1e4.
      DEVO_EMIT=sround   stochastic rounding of e (floor + Bernoulli of the fraction): integers, no extra over-dispersion
      DEVO_EMIT=counts   Poisson(e): sampling noise that depends on the cell's own rate, as in real data
      DEVO_EMIT=round    nearest integer
    Output log1p(c / sum(c) * 1e4), the unit of real cells. Because the conversion sits at the sampler's return, a ROLLOUT feeds the converted,
    cell-like vector to the next step, which is what the model saw as source during training."""
    import os as _o
    how = _o.environ.get('DEVO_EMIT', '').strip()
    if not how:
        return x
    E = torch.expm1(prev.clamp(min=0).double()); E = torch.where(E > 1e-9, E, torch.full_like(E, float('inf')))
    N = (1e4 / E.min(dim=1, keepdim=True).values).round().clamp(min=50.0, max=1e7)
    e = torch.expm1(x.clamp(min=0, max=15).double()) * (N / 1e4)
    if how == 'counts':
        c = torch.poisson(e)
    elif how == 'round':
        c = torch.floor(e + 0.5)
    elif how == 'sround':
        c = torch.floor(e) + (torch.rand_like(e) < (e - torch.floor(e))).double()
    else:
        raise ValueError(f'DEVO_EMIT must be sround|counts|round, got {how!r}')
    s = c.sum(dim=1, keepdim=True)
    if (s == 0).any():                                    # a cell with no count: give its largest expected gene one count
        i = (s.squeeze(1) == 0).nonzero().squeeze(1); c[i, e[i].argmax(dim=1)] = 1.0; s = c.sum(dim=1, keepdim=True)
    return torch.log1p(c / s * 1e4).to(x.dtype)


def sample_next_frame(model, prev_frame, condition, diffusion, num_steps=1000, use_ddim = True):
    """DEVO_LATENT (2026-10-13): for a latent-wrapped model, encode the source cells, sample in the latent space, decode to genes.
    Output is always in gene space, so a rollout re-encodes its own decoded output at the next step."""
    from devo.latent import get_codec
    codec = get_codec(model)
    if codec is None:
        return _sample_next_frame_core(model, prev_frame, condition, diffusion, num_steps, use_ddim)
    if float(codec.trained) != 1.0:
        raise RuntimeError("latent codec was never trained -- the checkpoint did not load into the latent wrapper")
    if getattr(codec, "src_gene", False):          # DEVO_LATENT_SRC=gene: source stays in gene space, noise and output are latent
        return codec.decode(_sample_next_frame_core(model, prev_frame, condition, diffusion, num_steps, use_ddim, out_dim=codec.k))
    z_src = codec.encode(prev_frame)
    z = _sample_next_frame_core(model, z_src, condition, diffusion, num_steps, use_ddim)
    # DEVO_LATENT_DELTA_DECODE=1 (2026-10-14, default off): decode the predicted CHANGE and add it to the source cell,
    # x = source + dec(z) - dec(enc(source)). Removes the decoder's systematic reconstruction bias, which is 0.82-0.86x the size of the real
    # E8.25->E8.5a change (codec_check.py), from the predicted change. The source cell's own off-manifold part is kept, not generated.
    if os.environ.get("DEVO_LATENT_DELTA_DECODE", "") == "1":
        return prev_frame + codec.decode(z) - codec.decode(z_src)
    return codec.decode(z)


def _sample_next_frame_core(model, prev_frame, condition, diffusion, num_steps=1000, use_ddim = True, out_dim=None):
    """
    model: 
    prev_frame: (batch_size, num_gene)
    condition: dict 
               {'perturbation': ..., 'growthfactor': ..., 'stage': ..., 'frame': ..., 'species': ...}
    diffusion:
    num_steps: 
    """
    model.eval()
    device = prev_frame.device
    
    model_kwargs = {
            'drug': condition['drug'],
            'disease': condition['disease'],
            'growthfactor': condition['growthfactor'],
            'stage': condition['stage'],
            'stage_u':condition['stage_u'],
            'frame': condition['frame'],
            'species': condition['species']
        }
    # Spatial model: the two slots of the microenvironment, and the concentration.
    if condition.get('spatial') is not None:
        model_kwargs['spatial'] = condition['spatial']
    if condition.get('concentration') is not None:
        model_kwargs['concentration'] = condition['concentration']
    # ---- Flow-matching ODE sampler: Euler integration of dx/dtau = v, ----
    # ---- from x0=noise (tau=0) to the target (tau=1), conditioned on source. ----
    # Mirrors the training call: integer timestep index ts=round(tau*(nT-1)),
    # take the first C of the 2C model head as velocity (x_start kwarg omitted,
    # exactly like the diffusion sampler — the model doesn't read it at inference).
    if getattr(diffusion, 'flow_matching', False):
        import os as _os2
        wrapped = diffusion._wrap_model(model)
        nT = diffusion.num_timesteps
        N = int(_os2.environ.get('DEVO_FM_STEPS', '100'))   # Euler steps (FM needs few)
        # Classifier-free gf-guidance (additive, env-gated). DEVO_CFG_SCALE=w>1 amplifies the
        # gf label: v = v_uncond + w*(v_cond - v_uncond), where uncond replaces the TARGET-half of
        # growthfactor with the gf='unknown' embedding (DEVO_CFG_UNCOND_GF, an in_dim .npy). Keeps
        # source-half. w=1 (default) -> single forward, bit-identical to before.
        _cfg_w = float(_os2.environ.get('DEVO_CFG_SCALE', '1.0'))
        _mk_unc = None
        if _cfg_w != 1.0 and _os2.environ.get('DEVO_CFG_UNCOND_GF', '').strip():
            import numpy as _np
            _emb = torch.tensor(_np.load(_os2.environ['DEVO_CFG_UNCOND_GF']),
                                dtype=model_kwargs['growthfactor'].dtype, device=device)
            _gf = model_kwargs['growthfactor']; _half = _gf.shape[1] // 2
            _mk_unc = dict(model_kwargs)
            _mk_unc['growthfactor'] = torch.cat([_gf[:, :_half], _emb[None, :].expand(_gf.shape[0], -1)], dim=1)
        # DEVO_FM_NOISE_SCALE (2026-10-12, env-gated, default 1.0 = unchanged): scale of the initial noise. 0 gives one deterministic output per
        # source cell (close to the conditional mean, i.e. a rate); values in between trade diversity for less per-gene noise.
        x = (torch.randn_like(prev_frame) if out_dim is None else torch.randn(prev_frame.shape[0], out_dim, device=prev_frame.device, dtype=prev_frame.dtype)) * float(_os2.environ.get('DEVO_FM_NOISE_SCALE', '1.0'))
        _stop_t = float(_os2.environ.get('DEVO_FM_STOP_T', '1.0'))
        _src_w = float(_os2.environ.get('DEVO_CFG_SRC_SCALE', '1.0'))
        if _src_w != 1.0:
            _ns = getattr(getattr(model, 'module', model), 'null_source', None)
            if _ns is None:
                raise RuntimeError('DEVO_CFG_SRC_SCALE needs a checkpoint with a null_source token (trained with source dropout)')
            _null_prev = _ns.detach()[None, :].to(prev_frame.dtype).expand_as(prev_frame).contiguous()
        prev = prev_frame.clone()
        dt = 1.0 / N
        # DEVO_FM_SOLVER: 'euler' (default) or 'heun' (second order: two velocity evaluations per step).
        solver = _os2.environ.get('DEVO_FM_SOLVER', 'euler')
        if solver not in ('euler', 'heun'):
            raise ValueError(f"DEVO_FM_SOLVER must be euler|heun, got {solver!r}")
        # DEVO_FM_AMP: '' (default, fp32), 'bf16' (the model runs under bfloat16 autocast; the ODE state stays fp32) or
        # 'tf32' (fp32 tensors, TF32 matrix products). Without the variable nothing is changed.
        _amp = _os2.environ.get('DEVO_FM_AMP', '')
        if _amp not in ('', 'bf16', 'tf32'):
            raise ValueError(f"DEVO_FM_AMP must be bf16|tf32, got {_amp!r}")
        _tf32_prev = torch.backends.cuda.matmul.allow_tf32
        if _amp == 'tf32':
            torch.backends.cuda.matmul.allow_tf32 = True
        # DEVO_FM_CACHE=1: the conditioning that does not depend on the ODE step (projection of the source cell,
        # embeddings of the conditions; denoiseModel._static_condition) is computed once per batch. One cache per
        # distinct (source, conditions) input, because the guidance branches below call the model with other inputs.
        _use_cache = _os2.environ.get('DEVO_FM_CACHE', '0') == '1'

        def _with_cache(mk):
            return dict(mk, cond_cache={}) if _use_cache else mk
        model_kwargs = _with_cache(model_kwargs)
        if _mk_unc is not None:
            _mk_unc = _with_cache(_mk_unc)
        _mk_null = _with_cache(model_kwargs) if _src_w != 1.0 else None

        def _call(prev_, x_, ts_, mk_):
            if _amp == 'bf16':
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    v_ = wrapped(prev_, x_, ts_, **mk_)
                v_ = v_.float()
            else:
                v_ = wrapped(prev_, x_, ts_, **mk_)
            return v_[:, : x_.shape[1]] if v_.shape[1] == 2 * x_.shape[1] else v_

        def _velocity(x, tau):
            ts_idx = int(round(tau * (nT - 1)))
            ts = torch.full((x.shape[0],), ts_idx, dtype=torch.long, device=device)
            v = _call(prev, x, ts, model_kwargs)
            if _mk_unc is not None:
                v_u = _call(prev, x, ts, _mk_unc)
                v = v_u + _cfg_w * (v - v_u)
            # SOURCE GUIDANCE (DEVO_CFG_SRC_SCALE=w, 2026-10-12; default 1 = off, unchanged). v = v_null + w * (v_src - v_null), where v_null is the
            # velocity with the source cell replaced by the model's learned null-source token. w > 1 strengthens the dependence of a generated cell
            # on ITS OWN source cell, which counters the averaging over cell types that puts generated cells into one central cluster.
            # Valid only for checkpoints trained with source dropout on all rows (--p_source_drop > 0), so that the null branch was trained.
            if _src_w != 1.0:
                v_n = _call(_null_prev, x, ts, _mk_null)
                v = v_n + _src_w * (v - v_n)
            return v

        for k in range(N):
            tau = k * dt
            v = _velocity(x, tau)
            # DEVO_FM_STOP_T (2026-10-12, env-gated, default 1.0 = unchanged): at tau >= STOP_T jump to the model's own estimate of the clean cell,
            # x1 = x_tau + (1 - tau) v (the identity of the linear path, gaussian_diffusion.py:801), and stop. That estimate is a posterior MEAN given
            # the partly formed sample: it keeps what the sample has already decided (cell identity) and averages out the per-gene noise of the
            # last steps, i.e. it is closer to an expression RATE than the finished sample is.
            if tau >= _stop_t - 1e-9:
                x = x + (1.0 - tau) * v
                break
            if solver == 'heun':
                v2 = _velocity(x + dt * v, (k + 1) * dt)
                x = x + dt * 0.5 * (v + v2)
            else:
                x = x + dt * v
        torch.backends.cuda.matmul.allow_tf32 = _tf32_prev
        # DEVO_STEP_SCALE (2026-10-13, env-gated, default 1.0 = unchanged): per cell, keep only a fraction s of the predicted change from the source
        # cell, x <- source + s * (x - source). Test of whether the too-long first step (1.15x the real change on organoids) drives the rollout error.
        _ss = float(_os2.environ.get('DEVO_STEP_SCALE', '1.0'))
        if _ss != 1.0:
            x = prev_frame + _ss * (x - prev_frame)
        return zinb_emit(count_emit(x, prev_frame), model)
    # ----------------------------------------------------------------------

    sample_fn = (diffusion.p_sample_loop if not use_ddim else diffusion.ddim_sample_loop)
    # Optional clamp on pred_xstart per DDIM step. Off by default — only
    # passed as a kwarg when the user sets DEVO_SAMPLE_CLAMP. This keeps the
    # default call signature bit-identical to the pre-session-5 version.
    import os as _os
    _clamp = _os.environ.get('DEVO_SAMPLE_CLAMP', '').strip().lower()
    extra_kwargs = {}
    if _clamp and _clamp not in ('off', '0'):
        _bound = float(_clamp)
        extra_kwargs['denoised_fn'] = lambda x: x.clamp(-_bound, _bound)
    samples = sample_fn(
                    model = model,
                    prev_frame = prev_frame.clone(),
                    shape = prev_frame.shape,
                    noise = None,
                    cond_fn = None,
                    clip_denoised =False,
                    model_kwargs=model_kwargs,
                    progress =True,
                    device ='cuda',
                    **extra_kwargs,
    )

    return zinb_emit(samples, model)   # no-op unless DEVO_ZINB_EMIT is set

@torch.no_grad()
def sample_sequence(model, 
                    start_scvideo, start_stage, start_stage_u, start_frame, start_species, start_growthfactor, start_disease, start_drug,
                    to_generate_frame,to_generate_stage,to_generate_stage_u, to_generate_species,to_generate_disease,to_generate_growthfactor,to_generate_drug,
                    diffusion, num_steps=1000, use_ddim=True, start_spatial=None, to_generate_spatial=None):
    """
    Generate a sequence of frames [start_t, ..., end_t-1] using the diffusion model.
    
    Args:
        model: your denoising model
        video: Tensor [B, T, D]
        frame, stage, species, ...: same as video, all shape matching [B, T, ...]
        diffusion: diffusion wrapper
        num_steps: diffusion steps per frame
        use_ddim: whether to use DDIM sampling
        start_t: starting time index (inclusive)
        end_t: ending time index (exclusive); if None, use T
    Returns:
        Tensor [B, T_generated, D]
    """
    B,  D = start_scvideo.shape
    device = start_scvideo.device
        
    generated_frames = []

    for t in range(to_generate_frame.shape[1]):
        #print(to_generate_drug.shape)
        print(t)
        condition = {
            'frame': torch.cat([start_frame, to_generate_frame[:,t]]) ,
            'stage': torch.cat([start_stage, to_generate_stage[:,t]],dim=-1) ,
            'stage_u': torch.cat([start_stage_u, to_generate_stage_u[:,t]],dim=-1) ,
            'species': torch.cat([start_species, to_generate_species[:,t]],dim=-1) ,
            'growthfactor':  torch.cat([start_growthfactor, to_generate_growthfactor[:,t]],dim=-1) ,
            'disease': torch.cat([start_disease, to_generate_disease[:,t]],dim=-1) ,
            'drug': torch.cat([start_drug, to_generate_drug[:,t]],dim=-1) ,
        }
        # Spatial model: [slot of the source | slot of the target] (start_spatial, to_generate_spatial[:, t])
        if to_generate_spatial is not None:
            condition['spatial'] = torch.cat([start_spatial, to_generate_spatial[:,t]],dim=-1)
        
        generated = sample_next_frame(
            model=model,
            prev_frame=start_scvideo,         # [B, 1, D]
            condition=condition,           # dict of [B, 2*D]
            diffusion=diffusion,
            num_steps=num_steps,
            use_ddim=use_ddim
        )

        #generated = generated.mean(dim=0)  # shape: [D]
        #generated = generated.unsqueeze(0).expand(B, -1)  # shape: [B, D]

        generated_frames.append(generated.unsqueeze(1))  # [B, 1, D]
        start_scvideo = generated  # update for next step
        start_frame = to_generate_frame[:,t]
        start_stage = to_generate_stage[:,t]
        start_species = to_generate_species[:,t]
        start_growthfactor = to_generate_growthfactor[:,t]
        start_disease = to_generate_disease[:,t]
        start_drug = to_generate_drug[:,t]
        if to_generate_spatial is not None:
            start_spatial = to_generate_spatial[:,t]
        

    return torch.cat(generated_frames, dim=1)  # [B, T_generated, D]