from abc import abstractmethod

import os

import math

import numpy as np
import torch 
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import TransformerEncoder, TransformerEncoderLayer
from ..helper.fp16_util import convert_module_to_f16, convert_module_to_f32

from ..helper.nn import (
    checkpoint,
    linear,
    zero_module,
    normalization,
    timestep_embedding,
)


        
class TimestepBlock(nn.Module):
    """å
    Any module where forward() takes timestep embeddings as a second argument.
    """
    @abstractmethod
    def forward(self, x, emb):
        """
        Apply the module to `x` given `emb` timestep embeddings.
        """
        

class TransformerBlock(TimestepBlock):
    def __init__(self, input_dim, output_dim, cond_embed_dim=None, num_heads=16, num_layers=3, dropout=0.1, io_dropout=0.0):
        super().__init__()
        self.embedding = nn.Linear(input_dim, output_dim)
        # dropout: inside the encoder layers (PyTorch default 0.1). io_dropout: on the tokens that enter and leave the
        # encoder (0 = off). Both are set by the argument `fm_dropout` of the model; without it the values are 0.1 and 0.
        self.in_drop, self.out_drop = nn.Dropout(io_dropout), nn.Dropout(io_dropout)
        encoder_layer = nn.TransformerEncoderLayer(d_model=output_dim, nhead=num_heads, dropout=dropout)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        self.output_layer = nn.Linear(output_dim, output_dim)

        #if cond_embed_dim is not None:
        #    self.cond_dense = nn.Linear(cond_embed_dim, output_dim)
        #else:
        #    self.cond_dense = None

    def forward(self, x, emb=None, causal_mask=None):
        h = self.in_drop(self.embedding(x))

        #if emb is not None and self.cond_dense is not None:
        #    h = h + self.cond_dense(emb)

        seq_len = h.size(1)

        if causal_mask is None:
            causal_mask = nn.Transformer.generate_square_subsequent_mask(seq_len).to(h.device)

        # Transformer expects (seq_len, batch_size, hidden_dim)
        h = self.transformer(h.transpose(0, 1), mask=causal_mask).transpose(0, 1)

        h = self.output_layer(self.out_drop(h))
        return h


class TimestepEmbedSequential(nn.Sequential, TimestepBlock):
    
    def forward(self, x, emb=None, causal_mask=None):
        for layer in self:
            if isinstance(layer, TransformerBlock):
                x = layer(x, emb, causal_mask=causal_mask)
            elif isinstance(layer, TimestepBlock):
                x = layer(x, emb)
            else:
                x = layer(x)
        return x
    
def init_weights(m):
    if isinstance(m, nn.Linear):
        nn.init.xavier_normal_(m.weight)
        if m.bias is not None:
            nn.init.zeros_(m.bias)



def make_embed(in_dim=None, out_dim=None):
    return nn.Sequential(
        nn.Linear(in_dim, out_dim),
        nn.SiLU(),                  
        nn.Linear(out_dim, out_dim) 
    )

class UEmbedder(nn.Module):
    def __init__(self, u_dim=1, stage_embed_dim=128, num_freqs=8):
        super().__init__()
        # Fourier features for smooth interpolation
        freqs = torch.linspace(1, num_freqs, num_freqs)
        self.register_buffer("freqs", freqs)

        self.linear = nn.Linear(2*num_freqs, stage_embed_dim)

    def forward(self, u_val):
        # u_val: [B, 1]
        u_proj = u_val * self.freqs   # [B, num_freqs]
        u_feat = torch.cat([torch.sin(u_proj), torch.cos(u_proj)], dim=-1)
        return self.linear(u_feat)
        
class DeltaUEmbedder(nn.Module):
    """Fourier features of a scalar Δu = u_target - u_source, projected to
    stage_embed_dim. Final projection is zero-initialized so the contribution
    starts as identity at init — opt-in via `delta_u_cond=True` and the model
    learns to use Δu when the gradient signal pays off."""
    def __init__(self, stage_embed_dim, num_freqs=8):
        super().__init__()
        freqs = torch.linspace(1, num_freqs, num_freqs)
        self.register_buffer("freqs", freqs)
        self.linear = nn.Linear(2 * num_freqs, stage_embed_dim)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, du):
        proj = du * self.freqs
        feat = torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1)
        return self.linear(feat)


class StageEmbedder(nn.Module):
    def __init__(self, text_dim, stage_embed_dim, u_dim=1, hidden_dim=128):
        super().__init__()
        self.text_embed = make_embed(in_dim=text_dim, out_dim=stage_embed_dim)
        self.u_embed    = UEmbedder(u_dim=u_dim, stage_embed_dim=stage_embed_dim)

        self.gate = nn.Linear(stage_embed_dim, stage_embed_dim)
        

    def forward(self, text_emb, u_val):

        u_cond    = self.u_embed(u_val)         # [B, stage_embed_dim]
        # ARM E ablation (env-gated, default OFF): drop the LLM stage text embedding,
        # condition on continuous stage_u ONLY. Tests LLM-embedding necessity.
        # See fig2/LLM_EMBEDDING_NECESSITY_PLAN.md.
        import os
        if os.environ.get("DEVO_NO_TEXT_EMBED") or os.environ.get("DEVO_NO_ALL_TEXT"):
            return u_cond
        text_cond = self.text_embed(text_emb)   # [B, stage_embed_dim]
        gate = torch.sigmoid(self.gate(u_cond)) # [B, D]
        cond = gate * text_cond + (1 - gate) * u_cond
        # STAGE-TEXT DROPOUT (env-gated, default OFF; training only). With prob p, fall
        # back to the u-only branch for that ROW, so one model learns BOTH pathways:
        # text when it carries real cross-species stage correspondence (zebrafish, where
        # the linear u-clock is misaligned), u-only when text conditioning costs
        # population/rollout accuracy (mouse). Lets a single checkpoint be evaluated as
        # llm (text on) or as E (DEVO_NO_TEXT_EMBED=1 at inference) without retraining.
        # The mask is set ONCE per model forward by the parent (`_stage_text_keep`) so the
        # source and target stage tokens are dropped TOGETHER — an all-or-nothing text
        # state, never the source-has-text/target-doesn't state inference never sees.
        #
        # SYMMETRIC version (DEVO_P_STAGE_U_DROP): dropping only the TEXT leaves u present in
        # 100% of samples, so the model can always solve the task from u, text never becomes
        # NECESSARY, and the text branch atrophies (measured: text-on == text-off). To make
        # both encodings of stage independently sufficient you must withhold EITHER one, the
        # way p_source_drop withholds the source so the label alone must carry it. `_keep_u`
        # selects the text-only branch for those rows.
        keep = getattr(self, "_stage_text_keep", None)
        if keep is not None:
            cond = keep * cond + (1 - keep) * u_cond
        keep_u = getattr(self, "_stage_u_keep", None)
        if keep_u is not None:
            cond = keep_u * cond + (1 - keep_u) * text_cond
        # INFERENCE-time symmetric partner of DEVO_NO_TEXT_EMBED: condition on the LLM stage
        # text ONLY. Meaningful only for a checkpoint trained with DEVO_P_STAGE_U_DROP > 0
        # (otherwise the model never saw a u-free row). NB Delta-u is added separately in the
        # parent and is NOT removed by this flag, so the target's RELATIVE advance is still
        # supplied; only the absolute-stage identity comes from text.
        if os.environ.get("DEVO_NO_U_EMBED"):
            return text_cond
        return cond

class ConcentrationEmbedder(nn.Module):
    """Embeds a scalar concentration. The output is zero where the concentration is negative (not available)."""
    def __init__(self, embed_dim, num_freqs=8):
        super().__init__()
        freqs = torch.linspace(1, num_freqs, num_freqs)
        self.register_buffer("freqs", freqs)
        self.linear = nn.Sequential(
            nn.Linear(2 * num_freqs, embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim),
        )

    def forward(self, conc):
        # conc: [B, 1]; values >= 0 are valid, -1 means not available
        mask = (conc >= 0).float()
        safe_conc = conc.clamp(min=0)
        proj = safe_conc * self.freqs
        feat = torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1)
        return self.linear(feat) * mask


class FiLMModulation(nn.Module):
    """Project source features to (scale, shift); apply FiLM to target token.

    Zero-initialized so the modulation is identity at init — pretrained weights
    (if any) are preserved and the gradient path to source opens up with training.
    """
    def __init__(self, hidden):
        super().__init__()
        self.proj = nn.Linear(hidden, 2 * hidden)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, h_target, h_source):
        scale, shift = self.proj(h_source).chunk(2, dim=-1)
        return h_target * (1 + scale) + shift


class DiTBlock(nn.Module):
    """DiT-style block with adaLN-zero conditioning on a source embedding.

    Each layer applies layer-norm (affine-less) then scale/shift/gate derived
    from source, to both the attention and MLP sub-blocks. Gate is zero-init
    so the block is identity at init.
    """
    def __init__(self, hidden, num_heads, dim_feedforward=2048):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(hidden, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(hidden, elementwise_affine=False)
        self.mlp = nn.Sequential(
            nn.Linear(hidden, dim_feedforward),
            nn.GELU(),
            nn.Linear(dim_feedforward, hidden),
        )
        self.adaLN_mod = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden, 6 * hidden, bias=True),
        )
        nn.init.zeros_(self.adaLN_mod[-1].weight)
        nn.init.zeros_(self.adaLN_mod[-1].bias)

    def forward(self, x, cond, attn_mask=None):
        # x: [B, S, D]; cond: [B, D]
        mods = self.adaLN_mod(cond)
        s1, b1, g1, s2, b2, g2 = mods.chunk(6, dim=-1)
        s1, b1, g1 = s1.unsqueeze(1), b1.unsqueeze(1), g1.unsqueeze(1)
        s2, b2, g2 = s2.unsqueeze(1), b2.unsqueeze(1), g2.unsqueeze(1)
        h = self.norm1(x) * (1 + s1) + b1
        attn_out, _ = self.attn(h, h, h, attn_mask=attn_mask, need_weights=False)
        x = x + g1 * attn_out
        h = self.norm2(x) * (1 + s2) + b2
        x = x + g2 * self.mlp(h)
        return x


class AdaLNStack(nn.Module):
    """Stack of DiT blocks sharing per-layer source conditioning."""
    def __init__(self, hidden, num_heads, num_layers, dim_feedforward=2048):
        super().__init__()
        self.blocks = nn.ModuleList([
            DiTBlock(hidden, num_heads, dim_feedforward=dim_feedforward)
            for _ in range(num_layers)
        ])

    def forward(self, x, cond, attn_mask=None):
        for block in self.blocks:
            x = block(x, cond, attn_mask=attn_mask)
        return x


class denoiseModel(nn.Module):
    """
    transformer model for denoising, conditioned on pertubation and growth factor
    """

    def __init__(self,
                 num_gene = None,
                 num_layers = None,
                 hidden_sizes=None,
                 time_pos_dim=None,
                 time_embed_dim=None,
                 stage_embed_dim=None,
                 species_embed_dim=None,
                 growthfactor_embed_dim=None,
                 disease_embed_dim=None,
                 drug_embed_dim=None,
                 num_heads=None,
                 use_checkpoint=None,
                 use_fp16 = None,
                 dropout=None,
                 llama = True,
                 tahoe = False,
                 source_cond_mode = 'legacy',
                 delta_u_cond = False,
                 residual_input_split = False,
                 learn_sigma_bio = False,
                 sigma_bio_mode = 'global',
                 spatial_dim = None,
                 spatial_embed_dim = None,
                 non_spatial = False,
                 fm_dropout = None,
                 null_source = True,
                ):
        # Spatial model (aging brain, lung; off unless spatial_dim is given):
        #   spatial_dim       : width of one slot of model_kwargs['spatial']. The tensor holds two slots side by side,
        #                       [source slot | target slot]. Each slot is embedded by a two-layer MLP (spatial_embed);
        #                       slot 0 is added to the source token and slot 1 to the target token. In the paper slot 0
        #                       is zero and slot 1 is the mean expression of the neighbours of the source cell.
        #                       A spatial model also has the concentration embedder (conc_embed), as its checkpoints do.
        #   non_spatial       : both spatial embeddings are replaced by zeros (the control without microenvironment).
        #   fm_dropout        : None = encoder-layer dropout 0.1 and no token dropout (every non-spatial run);
        #                       a value sets the encoder-layer dropout AND the dropout of the tokens that enter and
        #                       leave the encoder. The argument `dropout` is not read by the model.
        #   null_source       : build the learned null-source token (source dropout). The spatial models were trained
        #                       without it, so get_models leaves it out when spatial_dim is given.
        # source_cond_mode:
        #   'legacy'   : original behavior — source and noisy-target tokens each
        #                have their full conditioning sum added to them. Keeps backward
        #                compat with existing checkpoints.
        #   'isolated' : source and noisy-target tokens carry ONLY content + timestep.
        #                The per-frame conditioning sum becomes its own transformer
        #                token, so the denoiser must attend to the conditioning and
        #                to the source token instead of reading everything off the
        #                target token. Forces the model to use source scRNA.
        #                NOT checkpoint-compatible — requires retraining from scratch.
        #   'film'     : legacy token layout, but a FiLM modulation (scale, shift)
        #                derived from the source token is applied to the target
        #                token before the transformer. Lightweight: ~one linear.
        #   'adaln'    : isolated 4-token layout + DiT-style adaLN-zero conditioning
        #                per transformer block, with the source-content token as the
        #                conditioning signal. Forces source into every block.
        super().__init__()
        self.source_cond_mode = source_cond_mode
        assert source_cond_mode in ('legacy', 'isolated', 'film', 'adaln'), \
            f'unknown source_cond_mode: {source_cond_mode}'
        
        self.time_embed_dim = time_embed_dim
        
        self.llama_dim =4096
        self.gpt_dim =3072
        
        self.hidden_sizes = hidden_sizes

        # diffusion time
        if llama: 
            self.in_dim = self.llama_dim
        else:
            self.in_dim = self.gpt_dim
        if tahoe:
            self.drug_dim = 768
        else:
            # The drug slot carries the perturbation embedding and need not be the GPT width:
            # `tahoe` already runs it at 768 (MoLFormer). DEVO_DRUG_DIM lets it be an ESM-2
            # protein embedding (1280) for gene-knockout conditioning. It MUST match the table
            # named by DEVO_DRUG_EMBED_PATH and must be set identically at train and inference
            # -- a checkpoint's drug_embed weights are shaped by it. The forward pass asserts
            # the incoming width so a mismatch fails loudly instead of mis-splitting the two
            # frames (the tensor is [prev | cur] concatenated, sliced at self.drug_dim).
            self.drug_dim = int(os.environ.get("DEVO_DRUG_DIM", self.in_dim))
        self.time_embed = make_embed(in_dim=time_pos_dim, out_dim=time_embed_dim)
            
        # frame embedding (position embedding)
        self.stage_embed = StageEmbedder(text_dim=self.in_dim, stage_embed_dim=stage_embed_dim)
        
        #self.stage_embed = make_embed(in_dim=self.in_dim, out_dim=stage_embed_dim)
        self.disease_embed = make_embed(in_dim=self.in_dim, out_dim=stage_embed_dim)

        self.drug_embed = make_embed(in_dim=self.drug_dim, out_dim=drug_embed_dim)
        self.growthfactor_embed = make_embed(in_dim=self.in_dim, out_dim=growthfactor_embed_dim)
        self.species_embed = make_embed(in_dim=self.in_dim, out_dim=species_embed_dim)

        # Spatial model. The two modules are created here, directly after species_embed, because this is their position
        # in the spatial release: a construction under a fixed seed then gives the same initial weights.
        self.spatial_dim = spatial_dim
        self.non_spatial = non_spatial
        if spatial_dim is not None:
            if source_cond_mode != 'legacy':
                raise ValueError("the spatial model is implemented for source_cond_mode='legacy' only")
            self.spatial_embed = make_embed(in_dim=spatial_dim, out_dim=spatial_embed_dim)
            self.conc_embed = ConcentrationEmbedder(hidden_sizes)
        else:
            self.spatial_embed = None
            self.conc_embed = None

        if source_cond_mode == 'adaln':
            # DiT-style stack with adaLN-zero modulation from source.
            self.transformer_blocks = AdaLNStack(
                hidden_sizes, num_heads, num_layers,
                dim_feedforward=hidden_sizes,
            )
        else:
            layers = [TransformerBlock(hidden_sizes,hidden_sizes,time_embed_dim,num_heads,num_layers,
                                       dropout=0.1 if fm_dropout is None else fm_dropout,
                                       io_dropout=0.0 if fm_dropout is None else fm_dropout)]
            # use transformer to learn the experimental time series data
            self.transformer_blocks = TimestepEmbedSequential(*layers)

        if source_cond_mode == 'film':
            self.film = FiLMModulation(hidden_sizes)

        self.input_layer = nn.Linear(num_gene, hidden_sizes)

        # Learned NULL-SOURCE token (gene space) for CFG-style source-dropout: when the
        # source frame is dropped in training, prev_frames rows are replaced by this vector
        # so input_layer maps them to a consistent "no source" representation. Additive:
        # absent from old checkpoints -> loads at init (zeros) under strict=False, then trains.
        if null_source:
            self.null_source = nn.Parameter(torch.zeros(num_gene))

        # Residual-target reparameterization breaks the assumption that the
        # source frame and the noisy frame share the same input distribution
        # (source is target-space; noisy is residual-space, zero-centered).
        # When `residual_input_split=True`, the noisy frame gets its own
        # projection. Earlier residual_target retrains failed because of the
        # shared input_layer (MSE stuck at ~2.0).
        self.residual_input_split = residual_input_split
        if residual_input_split:
            self.input_layer_noisy = nn.Linear(num_gene, hidden_sizes)

        self.noise_pred_head = nn.Linear(hidden_sizes, num_gene*2)

        # Δu conditioning on the target side. Zero-init projection so the
        # branch is identity at start; opt-in for retrains targeting temporal
        # generalization (passes target_U − source_U as an explicit signal).
        self.delta_u_cond = delta_u_cond
        if delta_u_cond:
            self.delta_u_embed = DeltaUEmbedder(stage_embed_dim=hidden_sizes)

        # Learned per-gene biological log-variance, used by the diffusion
        # training loss as a heteroscedastic Gaussian NLL on ε-space and to
        # weight the moment-match term by 1/σ_bio[g]². The "mode" controls
        # what σ_bio is conditioned on:
        #   'global'    : a single nn.Parameter[G], shared across batch.
        #   'per_stage' : global base + Linear(stage_embed_dim → G) applied to
        #                 the TARGET stage embedding (zero-init linear so
        #                 behavior matches global at step 0). Lets per-gene
        #                 difficulty drift across developmental time.
        #   'per_cell'  : global base + Linear(hidden → G) applied to the
        #                 TARGET hidden state from the transformer (zero-init).
        #                 Per-cell-per-gene σ_bio. Most flexible, but the
        #                 input is the noisy diffusion frame so per-cell
        #                 signal is noisier at high t.
        # In all modes σ_bio[g] is loaded/saved with the checkpoint and
        # picked up by the optimizer via model.parameters().
        self.learn_sigma_bio = learn_sigma_bio
        self.sigma_bio_mode = sigma_bio_mode
        assert sigma_bio_mode in ('global', 'per_stage', 'per_cell'), \
            f'unknown sigma_bio_mode: {sigma_bio_mode}'
        if learn_sigma_bio:
            # `log_sigma_bio` is the canonical name for the global-mode
            # parameter (kept for checkpoint compat); for conditional modes
            # it serves as the per-gene base/offset.
            self.log_sigma_bio = nn.Parameter(torch.zeros(num_gene))
            if sigma_bio_mode == 'per_stage':
                self.log_sigma_bio_stage = nn.Linear(stage_embed_dim, num_gene)
                nn.init.zeros_(self.log_sigma_bio_stage.weight)
                nn.init.zeros_(self.log_sigma_bio_stage.bias)
            elif sigma_bio_mode == 'per_cell':
                self.log_sigma_bio_cell = nn.Linear(hidden_sizes, num_gene)
                nn.init.zeros_(self.log_sigma_bio_cell.weight)
                nn.init.zeros_(self.log_sigma_bio_cell.bias)
    

    @staticmethod
    def generate_causal_mask(sz: int,device: torch.device) -> torch.Tensor:
        mask = torch.triu(torch.ones(sz, sz,device=device), diagonal=1).bool()
        return mask

    def _compute_log_sigma_bio(self, stage_emb_target, hidden_target):
        """Compute and cache log_sigma_bio for this forward pass.

        Cached at `self._last_log_sigma_bio` so `gaussian_diffusion.training_losses`
        can pick it up (`getattr(inner_model, '_last_log_sigma_bio', None)`).
        Shape:
            'global'    -> [G]
            'per_stage' -> [B, G]
            'per_cell'  -> [B, G]
        Returns the same tensor for callers that want it directly.
        """
        if not getattr(self, 'learn_sigma_bio', False):
            self._last_log_sigma_bio = None
            return None
        base = self.log_sigma_bio  # [G]
        if self.sigma_bio_mode == 'global':
            out = base
        elif self.sigma_bio_mode == 'per_stage':
            # Detach the input so σ_bio gradient does NOT flow back into the
            # stage embedding / transformer. Then bound the head's output
            # with tanh so the per-stage offset can't drift more than ±1 in
            # log space — σ_bio per-stage variation stays in [base/e, base·e].
            # Without the bound, the first conditional run had σ_bio swing
            # rapidly with batch_size=512 (gradient on cell/stage head ∝
            # batch · target_hidden), which destabilized the loss-weighting
            # and the main ε-prediction path drifted (mse rose monotonically
            # 0.55 → 1.06 over 600 steps). The detach + tanh combination
            # keeps σ_bio in a sane range while still letting it adapt.
            out = base + torch.tanh(self.log_sigma_bio_stage(stage_emb_target.detach()))
        elif self.sigma_bio_mode == 'per_cell':
            out = base + torch.tanh(self.log_sigma_bio_cell(hidden_target.detach()))
        else:
            out = base
        self._last_log_sigma_bio = out
        return out
    
    def _static_condition(self, prev_frames, model_kwargs):
        """The part of forward() that does not depend on the noisy target or on the timestep: the projection of the
        source cell and the embeddings of the conditions. forward() calls it once per call. An ODE sampler can instead
        pass model_kwargs['cond_cache'] = {} and reuse the result at every step of one batch (see forward)."""
        h_p = self.input_layer(prev_frames)
        batch_size = prev_frames.shape[0]
        device = prev_frames.device

        # Stage-conditioning dropout: one draw per forward, shared by the source and target
        # stage tokens (see StageEmbedder.forward). Env-gated, training only, OFF by default.
        # Three signals encode stage: the LLM stage TEXT, the absolute stage_U, and the
        # relative DELTA-U shortcut. They are dropped INDEPENDENTLY so every inference mode we
        # want is trained -- crucially including (u only, no Delta-u), which a mutually-
        # exclusive draw could never produce and which is the best mouse configuration
        # (cf. the Enodu arm). The ONE forbidden combination is text AND u both dropped, which
        # would leave absolute stage unspecified (Delta-u alone is purely relative); those rows
        # fall back to keeping u.
        import os as _os_std
        _pt = float(_os_std.environ.get("DEVO_P_STAGE_TEXT_DROP", "0") or 0)
        _pu = float(_os_std.environ.get("DEVO_P_STAGE_U_DROP", "0") or 0)
        _pd = float(_os_std.environ.get("DEVO_P_DELTA_U_DROP", "0") or 0)
        self._delta_u_keep = None
        if self.training and (_pt > 0 or _pu > 0 or _pd > 0):
            drop_text = torch.rand(batch_size, 1, device=device) < _pt
            drop_u = torch.rand(batch_size, 1, device=device) < _pu
            drop_u = drop_u & ~drop_text          # conflict -> keep u (never drop both)
            self.stage_embed._stage_text_keep = (~drop_text).to(prev_frames.dtype)
            self.stage_embed._stage_u_keep = (~drop_u).to(prev_frames.dtype)
            if _pd > 0:
                self._delta_u_keep = (
                    torch.rand(batch_size, 1, device=device) >= _pd).to(prev_frames.dtype)
        else:
            self.stage_embed._stage_text_keep = None
            self.stage_embed._stage_u_keep = None

        #(model_kwargs['stage'][:,:self.in_dim].shape)
        emb_stage_p = self.stage_embed(model_kwargs['stage'][:,:self.in_dim],
                                       model_kwargs['stage_u'][:,0:1]
                                      ) 
        #print(model_kwargs['stage'][:,self.in_dim:].shape)
        emb_stage_c = self.stage_embed(model_kwargs['stage'][:,self.in_dim:],
                                       model_kwargs['stage_u'][:,1:2],
                                      ) 
        #emb_stage_p = self.stage_embed(model_kwargs['stage'][:,:self.in_dim])  
        #emb_stage_c = self.stage_embed(model_kwargs['stage'][:,self.in_dim:])  
        
        emb_species_p = self.species_embed(model_kwargs['species'][:,:self.in_dim])  
        emb_species_c = self.species_embed(model_kwargs['species'][:,self.in_dim:])  
        
        
        
        _wd = model_kwargs['disease'].shape[-1]
        assert _wd == 2 * self.in_dim, (
            f"disease tensor is {_wd} wide but in_dim={self.in_dim} expects {2*self.in_dim}; "
            f"the table named by DEVO_DISEASE_EMBED_PATH has the wrong column count")
        emb_disease_p = self.disease_embed(model_kwargs['disease'][:,:self.in_dim])
        emb_disease_c = self.disease_embed(model_kwargs['disease'][:,self.in_dim:])
        
        _w = model_kwargs['drug'].shape[-1]
        assert _w == 2 * self.drug_dim, (
            f"drug tensor is {_w} wide but drug_dim={self.drug_dim} expects {2*self.drug_dim} "
            f"([prev|cur]); set DEVO_DRUG_DIM to match DEVO_DRUG_EMBED_PATH's column count")
        emb_drug_p = self.drug_embed(model_kwargs['drug'][:,:self.drug_dim])
        emb_drug_c = self.drug_embed(model_kwargs['drug'][:,self.drug_dim:])
        
        #print(model_kwargs['growthfactor'][:,:4096].shape)
        #print(model_kwargs['growthfactor'][:,4096:].shape)
        emb_growth_p = self.growthfactor_embed(model_kwargs['growthfactor'][:,:self.in_dim])  
        emb_growth_c = self.growthfactor_embed(model_kwargs['growthfactor'][:,self.in_dim:])  
        
        
        

        # Per-slot LLM-embedding ablations (env-gated, default OFF). These slots have NO
        # continuous fallback (unlike stage_u), so zeroing = removing that conditioning
        # entirely. See fig2/LLM_EMBEDDING_NECESSITY_PLAN.md.
        import os as _os
        _all = _os.environ.get("DEVO_NO_ALL_TEXT")
        if _os.environ.get("DEVO_NO_SPECIES_EMBED") or _all:
            emb_species_p = emb_species_p * 0.0; emb_species_c = emb_species_c * 0.0
        if _os.environ.get("DEVO_NO_GF_EMBED") or _all:
            emb_growth_p = emb_growth_p * 0.0; emb_growth_c = emb_growth_c * 0.0
        if _all:  # disease/drug are constant in otv4 (healthy/none) so ~neutral; zero for completeness
            emb_disease_p = emb_disease_p * 0.0; emb_disease_c = emb_disease_c * 0.0
            emb_drug_p = emb_drug_p * 0.0;       emb_drug_c = emb_drug_c * 0.0

        if self.spatial_embed is not None:
            # Order of the additions in the spatial release. Floating-point addition is not associative, so the order
            # is kept: a checkpoint of that release then gives the same output bit for bit.
            cov_p = emb_stage_p + emb_species_p + emb_disease_p + emb_drug_p + emb_growth_p
            cov_c = emb_stage_c + emb_species_c + emb_disease_c + emb_drug_c + emb_growth_c
        else:
            cond_nonstage_p = emb_species_p + emb_disease_p + emb_drug_p + emb_growth_p
            cond_nonstage_c = emb_species_c + emb_disease_c + emb_drug_c + emb_growth_c
            cov_p = emb_stage_p + cond_nonstage_p
            cov_c = emb_stage_c + cond_nonstage_c

        # Target-side Δu signal. Source carries no Δu (Δ to itself is 0).
        # NB Δu is REDUNDANT information: the absolute stage_u of BOTH source (stage_u[:,0])
        # and target (stage_u[:,1]) is already supplied to StageEmbedder, so the difference is
        # computable from what the model already has. This pathway is a zero-init inductive
        # SHORTCUT that makes it explicit. DEVO_NO_DELTA_U removes the pathway at inference to
        # test whether it is load-bearing or decoration (env-gated, default OFF).
        # `DEVO_DELTA_U_ZERO=1` instead feeds Δu=0 through the embedder, keeping its learned
        # bias — a weaker ablation; the default removes the term entirely.
        du = conc_p = conc_c = sp_p = sp_c = None
        if self.delta_u_cond and not _os.environ.get("DEVO_NO_DELTA_U"):
            delta_u = (model_kwargs['stage_u'][:, 1:2]
                       - model_kwargs['stage_u'][:, 0:1])
            if _os.environ.get("DEVO_DELTA_U_ZERO"):
                delta_u = torch.zeros_like(delta_u)
            _du = self.delta_u_embed(delta_u)
            # training-time per-row Δu dropout (DEVO_P_DELTA_U_DROP); mask set above
            _k = getattr(self, "_delta_u_keep", None)
            if _k is not None:
                _du = _k * _du
            du = _du

        # Spatial model: concentration (zero where not available) and the two slots of the microenvironment.
        if self.conc_embed is not None and model_kwargs.get('concentration') is not None:
            conc = model_kwargs['concentration']                      # [B, 2]
            conc_p = self.conc_embed(conc[:, 0:1])
            conc_c = self.conc_embed(conc[:, 1:2])
        if self.spatial_embed is not None and model_kwargs.get('spatial') is not None:
            sd = self.spatial_dim
            _ws = model_kwargs['spatial'].shape[-1]
            assert _ws == 2 * sd, f"spatial tensor is {_ws} wide but spatial_dim={sd} expects {2*sd} ([source slot | target slot])"
            sp_p = self.spatial_embed(model_kwargs['spatial'][:, :sd])
            sp_c = self.spatial_embed(model_kwargs['spatial'][:, sd:])
            if self.non_spatial:
                sp_p = torch.zeros_like(sp_p)
                sp_c = torch.zeros_like(sp_c)
        return dict(h_p=h_p, cov_p=cov_p, cov_c=cov_c, du=du, conc_p=conc_p, conc_c=conc_c, sp_p=sp_p, sp_c=sp_c,
                    emb_stage_c=emb_stage_c)


    def forward(self, prev_frames, current_noisy_frame, timesteps, **model_kwargs):
        """
        prev_frames: (batch_size, 1, num_gene) 
        current_noisy_frame: (batch_size, num_gene) 
        timesteps: (batch_size,) 
        model_kwargs: 
            - frame: (batch_size, cond_dim)
            - stage: (batch_size, cond_dim)
            - species: (batch_size, cond_dim)
            - growthfactor: (batch_size, cond_dim)
            - perturbation: (batch_size, cond_dim)
        """

        batch_size, num_gene = prev_frames.shape
        device = prev_frames.device
        
        # Step-invariant conditioning. During ODE sampling the caller may pass model_kwargs['cond_cache'] = {} once per
        # source batch: the dict is filled by the first call and reused by the others. The operations and their order
        # are the same with and without the cache, so the outputs are identical.
        _cache = model_kwargs.get('cond_cache')
        if _cache is not None and self.training:
            raise RuntimeError("cond_cache is for sampling only (the conditioning has random dropout in training mode)")
        S = _cache if _cache else self._static_condition(prev_frames, model_kwargs)
        if _cache is not None and not _cache:
            _cache.update(S)
        h_p = S['h_p']
        emb_stage_c = S['emb_stage_c']
        h_c = (self.input_layer_noisy(current_noisy_frame)
               if self.residual_input_split
               else self.input_layer(current_noisy_frame))

        emb_timestep = self.time_embed(timestep_embedding(timesteps, self.hidden_sizes))

        condition_emb_p = S['cov_p'] + emb_timestep
        condition_emb_c = S['cov_c'] + emb_timestep
        if S['du'] is not None:
            condition_emb_c = condition_emb_c + S['du']
        if S['conc_p'] is not None:
            condition_emb_p = condition_emb_p + S['conc_p']
            condition_emb_c = condition_emb_c + S['conc_c']
        if S['sp_p'] is not None:
            condition_emb_p = condition_emb_p + S['sp_p']
            condition_emb_c = condition_emb_c + S['sp_c']

        if self.source_cond_mode == 'legacy':
            h_p = h_p + condition_emb_p
            h_c = h_c + condition_emb_c

            transformer_input = torch.cat([h_p.unsqueeze(1), h_c.unsqueeze(1)], dim=1)
            causal_mask = self.generate_causal_mask(2, device=device)
            decoded_h = self.transformer_blocks(transformer_input, emb=None, causal_mask=causal_mask)
            target_hidden = decoded_h[:, 1, :]
            self._compute_log_sigma_bio(emb_stage_c, target_hidden)
            noise_pred = self.noise_pred_head(target_hidden)
            return noise_pred

        if self.source_cond_mode == 'film':
            # Legacy token layout + a zero-init FiLM(source → scale,shift) on target.
            h_p_tok = h_p + condition_emb_p
            h_c_tok = h_c + condition_emb_c
            h_c_tok = self.film(h_c_tok, h_p_tok)

            transformer_input = torch.cat(
                [h_p_tok.unsqueeze(1), h_c_tok.unsqueeze(1)], dim=1)
            causal_mask = self.generate_causal_mask(2, device=device)
            decoded_h = self.transformer_blocks(transformer_input, emb=None, causal_mask=causal_mask)
            target_hidden = decoded_h[:, 1, :]
            self._compute_log_sigma_bio(emb_stage_c, target_hidden)
            noise_pred = self.noise_pred_head(target_hidden)
            return noise_pred

        # Remaining modes share the isolated 4-token layout.
        h_p = h_p + emb_timestep
        h_c = h_c + emb_timestep

        if self.source_cond_mode == 'isolated':
            # 'isolated' mode: conditioning becomes its own transformer token so the
            # denoiser must attend to it (and to source content) rather than reading
            # conditioning off the target token via the additive shortcut.
            #   seq = [cond_p, h_p, cond_c, h_c]   (causal)
            transformer_input = torch.stack(
                [condition_emb_p, h_p, condition_emb_c, h_c], dim=1
            )  # [B, 4, hidden]
            causal_mask = self.generate_causal_mask(4, device=device)
            decoded_h = self.transformer_blocks(
                transformer_input, emb=None, causal_mask=causal_mask)
            target_hidden = decoded_h[:, 3, :]
            self._compute_log_sigma_bio(emb_stage_c, target_hidden)
            noise_pred = self.noise_pred_head(target_hidden)
            return noise_pred

        # 'adaln' mode: same 4-token layout, but the transformer stack is DiT-style
        # with per-layer adaLN-zero modulation whose scale/shift/gate are derived
        # from the source-content token h_p. Source routes both via attention
        # AND per-layer modulation.
        transformer_input = torch.stack(
            [condition_emb_p, h_p, condition_emb_c, h_c], dim=1
        )
        causal_mask = self.generate_causal_mask(4, device=device)
        decoded_h = self.transformer_blocks(transformer_input, cond=h_p, attn_mask=causal_mask)
        target_hidden = decoded_h[:, 3, :]
        self._compute_log_sigma_bio(emb_stage_c, target_hidden)
        noise_pred = self.noise_pred_head(target_hidden)
        return noise_pred
