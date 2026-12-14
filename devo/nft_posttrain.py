"""Reward post-training of a flow-matching Devo model (2026-10-24; DEVO_NFT=1, default off).

Follows PerturbCellRL (arXiv 2606.27752): DiffusionNFT-style contrastive velocity fitting with per-cell rewards computed against REAL cells.
Rewards here use ONLY the real target cells of the training pairs in the current batch, i.e. training stages; held-out stages never enter.

Per call (one microbatch of training pairs):
  1. pick up to P valid pairs (source cell + conditioning), generate G cells each with the frozen OLD model (Euler, DEVO_NFT_STEPS steps)
  2. map generated and real target cells to a feature space phi = top-K PCs of the z-scored embryo TRAINING data (DEVO_NFT_BASIS); for a
     latent model the generated cells are decoded first. phi removes per-gene sampling noise, so the reward compares cell states.
  3. rewards per generated cell, within its condition (target stage x species):
       witness  w = mean d(x, other generated) - mean d(x, real)          (Euclidean in phi, / median real-real distance)
       support  a = RMS z-score of phi(x) against the real cells; r_sup = min(1, p/alpha), p = fraction of real cells with a >= a(x)
       R = z(w) - lambda_sup (1 - r_sup)
  4. advantage = R standardised within each source group, clipped to [-1, 1]; r = (1 + A) / 2
  5. loss = r ||v+ - v||^2 + (1 - r) ||v- - v||^2 + lambda_reg ||v_theta - v_ref||^2,  v = x1_hat - x0,
       v+ = g v_theta + (1 - g) v_old,  v- = -g v_theta + (1 + g) v_old   (with r = 0.5 the minimum is v_theta = v_old: no reward, no change)
The OLD model is refreshed to the current weights every DEVO_NFT_REFRESH steps; v_ref is the frozen starting checkpoint.
"""
import copy
import os
import numpy as np
import torch

_E = lambda k, d: os.environ.get(k, d)


class NFT:
    def __init__(self, model, diffusion):
        self.P = int(_E("DEVO_NFT_P", "64")); self.G = int(_E("DEVO_NFT_G", "8")); self.steps = int(_E("DEVO_NFT_STEPS", "50"))
        self.refresh = int(_E("DEVO_NFT_REFRESH", "100")); self.gamma = float(_E("DEVO_NFT_GAMMA", "1.0"))
        self.lam_reg = float(_E("DEVO_NFT_REG", "0.1")); self.lam_sup = float(_E("DEVO_NFT_SUP", "1.0")); self.alpha = float(_E("DEVO_NFT_ALPHA", "0.05"))
        self.k = int(_E("DEVO_NFT_K", "50"))
        # DEVO_NFT_MODE=stage (2026-10-24, user): every step uses ONE target stage x species; the real side is a BANK of real target cells
        # of that condition accumulated from the training batches (FIFO, DEVO_NFT_BANK cells); the witness is computed within the stage
        # AND within clusters of the bank (k-means, DEVO_NFT_CLUSTERS), and the two are added after z-scoring.
        self.mode = _E("DEVO_NFT_MODE", "batch"); self.bank_n = int(_E("DEVO_NFT_BANK", "4000")); self.n_clu = int(_E("DEVO_NFT_CLUSTERS", "8"))
        self.bank = {}; self.centroids = {}
        B = np.load(_E("DEVO_NFT_BASIS", ""))
        dev = next(model.parameters()).device
        self.mu = torch.tensor(B["mean"], device=dev); self.sd = torch.tensor(B["sd"], device=dev); self.V = torch.tensor(B["V"][:, : self.k], device=dev)
        self.diffusion = diffusion; self.nt = max(diffusion.num_timesteps - 1, 1)
        self.ref = copy.deepcopy(model).eval().requires_grad_(False)
        self.old = copy.deepcopy(model).eval().requires_grad_(False)
        self.n_calls = 0
        print(f"[nft] P={self.P} G={self.G} euler={self.steps} refresh={self.refresh} gamma={self.gamma} reg={self.lam_reg} sup={self.lam_sup} "
              f"alpha={self.alpha} phi=PCA{self.k}", flush=True)

    def phi(self, x):
        return ((x - self.mu) / self.sd) @ self.V

    def _v(self, m, src, x, tidx, mk):
        v = m(prev_frames=src, current_noisy_frame=x, timesteps=self.diffusion._scale_timesteps(tidx), **mk)
        return v[:, : x.shape[1]] if v.shape[1] == 2 * x.shape[1] else v

    @torch.no_grad()
    def _generate(self, src, mk):
        x0 = torch.randn(src.shape[0], self._dim, device=src.device); x = x0.clone()
        for s in range(self.steps):
            t = torch.full((src.shape[0],), int(round(s / self.steps * self.nt)), device=src.device, dtype=torch.long)
            x = x + self._v(self.old, src, x, t, mk) / self.steps
        return x0, x

    def _key(self, mk):
        # target FRAME index x species. Frame index is positional and never dropped; stage_u / stage text are dropped at 0.3 in the
        # symdrop recipe, so a key built from them would merge stages for the dropped rows.
        fr, sp = mk["frame"], mk["species"]
        a = fr.reshape(fr.shape[0], -1)[:, -1].round().long(); b = torch.round(sp[:, sp.shape[1] // 2:] * 1e4).sum(1).long()
        return a * 1000003 + b

    def _kmeans(self, F, k, it=15):
        C = F[torch.randperm(len(F), device=F.device)[:k]].clone()
        for _ in range(it):
            lab = torch.cdist(F, C).argmin(1)
            for j in range(k):
                m = lab == j
                if m.any(): C[j] = F[m].mean(0)
        return C

    def loss(self, model, x_prev, x_curr, x_curr_gene, mk, valid, codec, step, log):
        if self.mode == "stage":
            return self._loss_stage(model, x_prev, x_curr, x_curr_gene, mk, valid, codec, step, log)
        self.n_calls += 1
        if self.n_calls % self.refresh == 0:
            self.old.load_state_dict(model.state_dict()); log("nft/refresh", 1.0)
        self._dim = x_curr.shape[1]
        idx = torch.nonzero(valid, as_tuple=False).flatten()
        if idx.numel() < 2:
            return None
        idx = idx[torch.randperm(idx.numel(), device=idx.device)[: self.P]]
        tens = {k: v for k, v in mk.items() if torch.is_tensor(v) and v.shape[0] == x_prev.shape[0] and k not in ("zero_mask", "x_start")}
        sel = lambda t: t[idx].repeat_interleave(self.G, 0)
        src = sel(x_prev); mks = {k: sel(v) for k, v in tens.items()}
        x0, x1 = self._generate(src, mks)
        # condition key = target stage-u x species (second halves of the pair conditioning)
        key_of = lambda u, s: [hash((round(float(a), 5), round(float(b), 5))) for a, b in zip(u, s)]
        su, sp = tens["stage_u"], tens["species"]
        ckey_all = np.array(key_of(su[:, su.shape[1] // 2], sp[:, sp.shape[1] // 2]))
        ckey_gen = np.repeat(ckey_all[idx.cpu().numpy()], self.G)
        valid_np = valid.cpu().numpy()
        with torch.no_grad():
            g_gene = codec.decode(x1) if codec is not None else x1
            fg = self.phi(g_gene); fr_all = self.phi(x_curr_gene)
            wit = torch.zeros(len(fg), device=fg.device); sup = torch.ones(len(fg), device=fg.device)
            for c in np.unique(ckey_gen):
                gi = torch.tensor(np.where(ckey_gen == c)[0], device=fg.device)
                ri = torch.tensor(np.where((ckey_all == c) & valid_np)[0], device=fg.device)
                if ri.numel() < 5 or gi.numel() < 2:
                    continue
                Fg, Fr = fg[gi], fr_all[ri]
                scale = torch.cdist(Fr, Fr).median().clamp(min=1e-6)
                dgg = torch.cdist(Fg, Fg); dgr = torch.cdist(Fg, Fr)
                wit[gi] = (dgg.sum(1) / max(len(gi) - 1, 1) - dgr.mean(1)) / scale
                m, s = Fr.mean(0), Fr.std(0).clamp(min=1e-6)
                a_r = (((Fr - m) / s) ** 2).mean(1).sqrt(); a_g = (((Fg - m) / s) ** 2).mean(1).sqrt()
                p = (a_r[None, :] >= a_g[:, None]).float().mean(1)
                sup[gi] = torch.clamp(p / self.alpha, max=1.0)
            R = (wit - wit.mean()) / wit.std().clamp(min=1e-6) - self.lam_sup * (1.0 - sup)
            Rg = R.view(-1, self.G); A = (Rg - Rg.mean(1, keepdim=True)) / Rg.std(1, keepdim=True).clamp(min=1e-6)
            r = ((1.0 + A.clamp(-1, 1)) / 2).reshape(-1, 1)
            # monitoring: energy distance in phi per condition, averaged
            ed = []
            for c in np.unique(ckey_gen):
                gi = np.where(ckey_gen == c)[0]; ri = np.where((ckey_all == c) & valid_np)[0]
                if len(ri) >= 5 and len(gi) >= 2:
                    Fg, Fr = fg[gi], fr_all[ri]; ed.append(float(2 * torch.cdist(Fg, Fr).mean() - torch.cdist(Fg, Fg).mean() - torch.cdist(Fr, Fr).mean()))
        tau_i = torch.randint(0, self.nt + 1, (x1.shape[0],), device=x1.device)
        tau = (tau_i.float() / self.nt)[:, None]
        xt = (1 - tau) * x0 + tau * x1; v = x1 - x0
        vth = self._v(model, src, xt, tau_i, mks)
        with torch.no_grad():
            vold = self._v(self.old, src, xt, tau_i, mks); vref = self._v(self.ref, src, xt, tau_i, mks)
        g = self.gamma
        vp = g * vth + (1 - g) * vold; vn = -g * vth + (1 + g) * vold
        L = (r * (vp - v) ** 2 + (1 - r) * (vn - v) ** 2).mean() + self.lam_reg * ((vth - vref) ** 2).mean()
        if self.n_calls <= 3 or self.n_calls % 25 == 0:
            print(f"[nft] call {self.n_calls} step {step}: pairs {idx.numel()} gen {x1.shape[0]} conds {len(ed)} witness {float(wit.mean()):.4f} "
                  f"support {float(sup.mean()):.3f} energy_phi {np.mean(ed) if ed else float('nan'):.4f} loss {float(L):.4f}", flush=True)
        log("nft/witness", float(wit.mean())); log("nft/support", float(sup.mean())); log("nft/reward", float(R.mean()))
        log("nft/energy_phi", float(np.mean(ed)) if ed else float("nan")); log("nft/n_cond", float(len(ed))); log("nft/loss", float(L))
        return L

    def _loss_stage(self, model, x_prev, x_curr, x_curr_gene, mk, valid, codec, step, log):
        self.n_calls += 1
        if self.n_calls % self.refresh == 0:
            self.old.load_state_dict(model.state_dict()); log("nft/refresh", 1.0)
        self._dim = x_curr.shape[1]
        tens = {k: v for k, v in mk.items() if torch.is_tensor(v) and v.shape[0] == x_prev.shape[0] and k not in ("zero_mask", "x_start")}
        key = self._key(tens)
        with torch.no_grad():                                   # 1. add this batch's real targets to the bank (training stages only)
            F_all = self.phi(x_curr_gene)
            for kk in torch.unique(key[valid]).tolist():
                m = valid & (key == kk); old = self.bank.get(kk)
                new = F_all[m] if old is None else torch.cat([old, F_all[m]])[-self.bank_n:]
                self.bank[kk] = new
                if old is None or self.n_calls % self.refresh == 1:
                    self.centroids[kk] = self._kmeans(new, min(self.n_clu, max(2, len(new) // 50)))
        # 2. pick ONE condition with enough pairs in this batch and a filled bank
        cand = [kk for kk in torch.unique(key[valid]).tolist() if int((valid & (key == kk)).sum()) >= self.P // 2 and len(self.bank[kk]) >= 1000]
        if not cand:
            return None
        kk = cand[int(torch.randint(len(cand), (1,)))]
        idx = torch.nonzero(valid & (key == kk), as_tuple=False).flatten(); idx = idx[torch.randperm(idx.numel(), device=idx.device)[: self.P]]
        sel = lambda t: t[idx].repeat_interleave(self.G, 0)
        src = sel(x_prev); mks = {k: sel(v) for k, v in tens.items()}
        x0, x1 = self._generate(src, mks)
        with torch.no_grad():                                   # 3. rewards against the bank
            Fg = self.phi(codec.decode(x1) if codec is not None else x1); Fr = self.bank[kk]; C = self.centroids[kk]
            scale = torch.cdist(Fr[:1000], Fr[:1000]).median().clamp(min=1e-6)
            dgr = torch.cdist(Fg, Fr); dgg = torch.cdist(Fg, Fg)
            w_stage = (dgg.sum(1) / (len(Fg) - 1) - dgr.mean(1)) / scale
            lab_g = torch.cdist(Fg, C).argmin(1); lab_r = torch.cdist(Fr, C).argmin(1)
            w_clu = torch.full_like(w_stage, float("nan"))
            for j in range(len(C)):
                gi = lab_g == j; ri = lab_r == j
                if gi.sum() >= 8 and ri.sum() >= 30:
                    w_clu[gi] = (dgg[gi][:, gi].sum(1) / (int(gi.sum()) - 1) - dgr[gi][:, ri].mean(1)) / scale
            z = lambda v: (v - v[~torch.isnan(v)].mean()) / v[~torch.isnan(v)].std().clamp(min=1e-6)
            wc = z(w_clu); wc = torch.where(torch.isnan(wc), torch.zeros_like(wc), wc)
            m, s = Fr.mean(0), Fr.std(0).clamp(min=1e-6)
            a_r = (((Fr - m) / s) ** 2).mean(1).sqrt(); a_g = (((Fg - m) / s) ** 2).mean(1).sqrt()
            sup = torch.clamp((a_r[None, :] >= a_g[:, None]).float().mean(1) / self.alpha, max=1.0)
            R = z(w_stage) + wc - self.lam_sup * (1.0 - sup)
            Rg = R.view(-1, self.G); A = (Rg - Rg.mean(1, keepdim=True)) / Rg.std(1, keepdim=True).clamp(min=1e-6)
            r = ((1.0 + A.clamp(-1, 1)) / 2).reshape(-1, 1)
            ed = float(2 * dgr.mean() - dgg.mean() - torch.cdist(Fr[:1000], Fr[:1000]).mean())
            # cluster coverage: fraction of bank clusters that receive >= 1% of the generated cells, against the same for the bank
            cov_g = float((torch.bincount(lab_g, minlength=len(C)).float() / len(Fg) >= 0.01).float().mean())
        tau_i = torch.randint(0, self.nt + 1, (x1.shape[0],), device=x1.device); tau = (tau_i.float() / self.nt)[:, None]
        xt = (1 - tau) * x0 + tau * x1; v = x1 - x0
        vth = self._v(model, src, xt, tau_i, mks)
        with torch.no_grad():
            vold = self._v(self.old, src, xt, tau_i, mks); vref = self._v(self.ref, src, xt, tau_i, mks)
        g = self.gamma; vp = g * vth + (1 - g) * vold; vn = -g * vth + (1 + g) * vold
        L = (r * (vp - v) ** 2 + (1 - r) * (vn - v) ** 2).mean() + self.lam_reg * ((vth - vref) ** 2).mean()
        if self.n_calls <= 3 or self.n_calls % 25 == 0:
            print(f"[nft-stage] call {self.n_calls} step {step}: cond {kk} pairs {idx.numel()} bank {len(Fr)} clusters {len(C)} "
                  f"witness {float(w_stage.mean()):.4f} energy {ed:.4f} cover {cov_g:.2f} support {float(sup.mean()):.3f} loss {float(L):.4f}", flush=True)
        log("nft/witness", float(w_stage.mean())); log("nft/energy_phi", ed); log("nft/cover", cov_g); log("nft/support", float(sup.mean())); log("nft/loss", float(L))
        return L
