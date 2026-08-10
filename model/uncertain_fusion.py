# Uncertainty-aware fusion module.
# - Supports two uncertainty estimators: variance-based and Gaussian entropy-based
# - Supports mappings from uncertainty -> confidence weight:
#     * soft-inverse-temperature normalization (softmax of -tau * u)
#     * sigmoid mapping
#     * learned MLP (sigmoid output)
# - Supports two fusion strategies:
#     * gated scaling: scale the latent token vectors by their weight
#     * attention-bias fusion: multi-head attention where weights modulate keys

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class GateMLP(nn.Module):
    """Small MLP mapping scalar uncertainty -> (0,1) weight.
    Input: (B, ) or (B, 1). Output: (B, ) in (0,1).
    """
    def __init__(self, hidden=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1)
        )

    def forward(self, u):  # u: (B,) or (B,1)
        if u.dim() == 1:
            u = u.unsqueeze(-1)
        out = self.net(u)
        return torch.sigmoid(out).squeeze(-1)  # (B,)


class SimpleMultiHeadAttention(nn.Module):
    """A small multi-head attention implemented manually so we can inject weight
    modulation into keys (and/or queries). Works on inputs shaped (B, S, D).
    """
    def __init__(self, embed_dim, num_heads=4, bias=True):
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.layernorm1 = nn.LayerNorm(embed_dim)
        self.layernorm2 = nn.LayerNorm(embed_dim)

    def forward(self, x, token_weights=None, attn_mask=None, key_padding_mask=None):
        # x: (B, S, D)
        B, S, D = x.shape
        H = self.num_heads
        d_h = self.head_dim

        # Linear projections
        Q = self.q_proj(x).view(B, S, H, d_h).transpose(1, 2)  # (B, H, S, d_h)
        K = self.k_proj(x).view(B, S, H, d_h).transpose(1, 2)
        V = self.v_proj(x).view(B, S, H, d_h).transpose(1, 2)

        # token_weights: (B, S) or None. We modulate K and/or Q by sqrt(weight)
        if token_weights is not None:
            # keep numerically stable: ensure weights in (eps, 1]
            eps = 1e-6
            w = token_weights.clamp(min=eps)  # (B, S)
            w_sqrt = torch.sqrt(w).unsqueeze(1).unsqueeze(-1)  # (B,1,S,1)
            # multiply keys by sqrt(w), so keys from low-confidence tokens are downweighted
            K = K * w_sqrt  # Broadcast across heads
            # Optionally also modulate Q (comment/uncomment):
            # Q = Q * w_sqrt

        # scaled dot-product
        # compute attention logits: (B, H, S, S)
        logits = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_h)

        if attn_mask is not None:
            logits = logits + attn_mask  # attn_mask should be broadcastable or shape (B,H,S,S)
        if key_padding_mask is not None:
            # key_padding_mask: (B, S) with True in positions to mask
            mask = key_padding_mask.view(B, 1, 1, S).expand(-1, H, S, S)
            logits = logits.masked_fill(mask, float("-inf"))

        attn = torch.softmax(logits, dim=-1)  # (B,H,S,S)
        out = torch.matmul(attn, V)  # (B,H,S,d_h)
        out = out.transpose(1, 2).contiguous().view(B, S, D)  # (B,S,D)
        out = self.layernorm1(x + out)
        out = self.layernorm2(self.out_proj(out) + out)
        return out, attn


class UncertaintyAwareFusion(nn.Module):
    """Uncertainty-aware fusion module.
    - Accepts lists/dicts of mu and logvar for shared/private latents for each modality.
    - Provides two uncertainty estimators: 'var' (variance trace / mean) and 'entropy' (Gaussian entropy)
    - Two mapping methods: 'soft_inv' (softmax of -tau*u across tokens) and 'mlp' (learned GateMLP per token)
    - Two fusion strategies: 'gated' (scale tokens by weights), 'attn' (apply small MHA where keys are modulated by weights)
    - Returns fused representation and diagnostics (weights, uncertainties, attention if used)
    """
    def __init__(self, embed_dim, gate_hidden=32, tau=1.0,
                 mapping='soft_inv',  # 'soft_inv' or 'mlp' or 'sigmoid'
                 uncertainty='var',   # 'var' or 'entropy'
                 fusion='gated',      # 'gated' or 'attn'
                 num_heads=8):
        super().__init__()
        assert mapping in ('soft_inv', 'sigmoid', 'mlp')
        assert uncertainty in ('var', 'entropy')
        assert fusion in ('gated', 'attn')

        self.embed_dim = embed_dim
        self.mapping = mapping
        self.uncertainty = uncertainty
        self.fusion = fusion
        self.tau = tau

        if mapping == 'mlp':
            self.gate_mlps = nn.ModuleList([GateMLP(hidden=gate_hidden) for _ in range(6)])  # one per token
        else:
            self.gate_mlps = None

        if fusion == 'attn':
            self.attn = SimpleMultiHeadAttention(embed_dim, num_heads=num_heads)
        else:
            self.attn = None

    @staticmethod
    def _var_uncertainty_from_logvar(logvar):
        # logvar: (B, D) or (B, 1) or (B,) -> return scalar per sample (B,)
        # variance mean across dims
        var = torch.exp(logvar)
        # mean variance across embedding dims -> scalar per sample
        u = var.mean(dim=-1)
        return u

    @staticmethod
    def _entropy_uncertainty_from_logvar(logvar):
        # Gaussian diagonal entropy: 0.5 * sum( log(2*pi*e*var_i) )
        var = torch.exp(logvar)
        # sum across dims
        u = 0.5 * torch.log(2 * math.pi * math.e * var).sum(dim=-1)
        # optionally normalize by dim to get comparable scale
        u = u / logvar.size(-1)
        return u

    def compute_uncertainty(self, logvar):
        """Compute uncertainty scalar per sample for a set of tokens.
        mu, logvar: tensors shaped (B, D)
        returns u: (B,)"""
        if self.uncertainty == 'var':
            return self._var_uncertainty_from_logvar(logvar)
        else:
            return self._entropy_uncertainty_from_logvar(logvar)

    def map_uncertainties_to_weights(self, us):
        """us: list of 6 tensors each (B,) -> return weights tensor (B, 6)
        mapping:
          - 'soft_inv': compute exp(-tau * u) then normalize across tokens per sample
          - 'mlp': apply a GateMLP to each scalar u to produce weight in (0,1); then optionally renormalize
        """
        # Stack into (B, 6)
        U = torch.stack(us, dim=1)  # (B,6)
        if self.mapping == 'soft_inv':
            # numeric stability: subtract min or mean across tokens
            z = -self.tau * U  # larger u -> smaller z
            # softmax across tokens
            W = torch.softmax(z, dim=1)
        elif self.mapping == 'sigmoid':
            W = torch.sigmoid(-self.tau * (U - U.mean(dim=1, keepdim=True)))
        else:
            # per-token mlp: apply each mlp to corresponding column
            Ws = []
            for i in range(U.size(1)):
                mlp = self.gate_mlps[i]
                wi = mlp(U[:, i])  # (B,)
                Ws.append(wi)
            W = torch.stack(Ws, dim=1)  # (B,6)
            # Optionally renormalize so that weights sum to 1 across tokens (or not)
            # Here we leave as independent confidences in (0,1). If you want normalization, uncomment:
            # W = W / (W.sum(dim=1, keepdim=True) + 1e-8)
        return W

    def forward(self, tokens, logvar_list, mask=None):
        """Forward pass.
        mu_list: list of 6 tensors (B,D) in fixed order:
                 [mu_ts, mu_te, mu_as, mu_ae, mu_vs, mu_ve]
        logvar_list: list of 6 tensors (B,D) in same order
        token_vectors: optional list of 6 token vectors to use for fusion (if not provided, we use mu as token)
                       each should be (B,D). If you prefer to use sampled z during training, pass z instead.
        mask: optional key_padding_mask shape (B, S) for attention (S=6).
        Returns dict with keys:
          - fused: (B, D) fused representation (mean-pool of attention output or flattened for gated)
          - tokens_out: (B, 6, D) tokens after gating (if fusion=='gated') or after attention (if 'attn')
          - weights: (B, 6)
          - uncertainties: (B, 6)
          - attn (if attn used): (B, H, S, S)
        """
        # compute uncertainties for each of the 6 tokens
        us = [self.compute_uncertainty(logvar_list[i]) for i in range(6)]
        # map to weights
        W = self.map_uncertainties_to_weights(us)  # (B,6)
        B = W.size(0)

        # tokens: list of (B,D) -> stack to (B,6,D)
        tokens_stack = torch.stack(tokens, dim=1)  # (B,6,D)

        if self.fusion == 'gated':
            # scale tokens by weights (broadcast)
            Wb = W.unsqueeze(-1)  # (B,6,1)
            tokens_gated = tokens_stack * Wb  # (B,6,D)
            # produce fused rep: flatten or pool
            # common choice: flatten (concatenate tokens) or mean-pool
            fused = tokens_gated.view(B, -1)  # (B, 6*D) - you may prefer pooling
            # optionally project to embed_dim
            # but keep returning tokens_gated for further Transformer use
            out = dict(fused=fused, tokens_out=tokens_gated, weights=W, uncertainties=torch.stack(us, dim=1))
            return out

        else:  # attention fusion
            # pass tokens through a small multi-head attention, modulated by weights
            # SimpleMultiHeadAttention expects (B, S, D) and token_weights (B, S)
            attn_out, attn_weights = self.attn(tokens_stack, token_weights=W, key_padding_mask=mask)
            fused = attn_out.view(B, -1)
            out = dict(fused=fused, tokens_out=attn_out, weights=W, uncertainties=torch.stack(us, dim=1), attn=attn_weights)
            return out

