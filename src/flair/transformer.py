"""
This code is adapted from OpenCLIP:
https://github.com/mlfoundations/open_clip/blob/main/src/open_clip/transformer.py

The code integrates additional modifications and extensions to support the FLAIR models.
Original authors: ML Foundations.
"""

from collections import OrderedDict
import math
from typing import Callable, List, Optional, Sequence, Tuple, Union
from functools import partial

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from open_clip.utils import to_2tuple
from open_clip.pos_embed import get_2d_sincos_pos_embed
import torch.distributed as dist
from timm.layers.mlp import Mlp


class LayerNormFp32(nn.LayerNorm):
    """Subclass torch's LayerNorm to handle fp16 (by casting to float32 and back)."""

    def forward(self, x: torch.Tensor):
        orig_type = x.dtype
        x = F.layer_norm(x.to(torch.float32), self.normalized_shape, self.weight, self.bias, self.eps)
        return x.to(orig_type)


class LayerNorm(nn.LayerNorm):
    """Subclass torch's LayerNorm (with cast back to input dtype)."""

    def forward(self, x: torch.Tensor):
        orig_type = x.dtype
        x = F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        return x.to(orig_type)


class QuickGELU(nn.Module):
    # NOTE This is slower than nn.GELU or nn.SiLU and uses more GPU memory
    def forward(self, x: torch.Tensor):
        return x * torch.sigmoid(1.702 * x)


class LayerScale(nn.Module):
    def __init__(self, dim, init_values=1e-5, inplace=False):
        super().__init__()
        self.inplace = inplace
        self.gamma = nn.Parameter(init_values * torch.ones(dim))

    def forward(self, x):
        return x.mul_(self.gamma) if self.inplace else x * self.gamma


class PatchDropout(nn.Module):
    """
    https://arxiv.org/abs/2212.00794
    """

    def __init__(self, prob, exclude_first_token=True):
        super().__init__()
        assert 0 <= prob < 1.
        self.prob = prob
        self.exclude_first_token = exclude_first_token  # exclude CLS token

    def forward(self, x):
        if not self.training or self.prob == 0.:
            return x

        if self.exclude_first_token:
            cls_tokens, x = x[:, :1], x[:, 1:]
        else:
            cls_tokens = torch.jit.annotate(torch.Tensor, x[:, :1])

        batch = x.size()[0]
        num_tokens = x.size()[1]

        batch_indices = torch.arange(batch)
        batch_indices = batch_indices[..., None]

        keep_prob = 1 - self.prob
        num_patches_keep = max(1, int(num_tokens * keep_prob))

        rand = torch.randn(batch, num_tokens)
        patch_indices_keep = rand.topk(num_patches_keep, dim=-1).indices

        x = x[batch_indices, patch_indices_keep]

        if self.exclude_first_token:
            x = torch.cat((cls_tokens, x), dim=1)

        return x


class Attention(nn.Module):
    def __init__(
            self,
            dim: int,
            num_heads: int = 8,
            qkv_bias: bool = True,
            scaled_cosine: bool = False,
            scale_heads: bool = False,
            logit_scale_max: float = math.log(1. / 0.01),
            batch_first: bool = True,
            attn_drop: float = 0.,
            proj_drop: float = 0.
    ):
        super().__init__()
        self.scaled_cosine = scaled_cosine
        self.scale_heads = scale_heads
        assert dim % num_heads == 0, 'dim should be divisible by num_heads'
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.logit_scale_max = logit_scale_max
        self.batch_first = batch_first
        self.use_fsdpa = hasattr(nn.functional, 'scaled_dot_product_attention')

        # keeping in_proj in this form (instead of nn.Linear) to match weight scheme of original
        self.in_proj_weight = nn.Parameter(torch.randn((dim * 3, dim)) * self.scale)
        if qkv_bias:
            self.in_proj_bias = nn.Parameter(torch.zeros(dim * 3))
        else:
            self.in_proj_bias = None

        if self.scaled_cosine:
            self.logit_scale = nn.Parameter(torch.log(10 * torch.ones((num_heads, 1, 1))))
        else:
            self.logit_scale = None
        self.attn_drop = nn.Dropout(attn_drop)
        if self.scale_heads:
            self.head_scale = nn.Parameter(torch.ones((num_heads, 1, 1)))
        else:
            self.head_scale = None
        self.out_proj = nn.Linear(dim, dim)
        self.out_drop = nn.Dropout(proj_drop)

    def forward(self, x, attn_mask: Optional[torch.Tensor] = None):
        if self.batch_first:
            x = x.transpose(0, 1)

        L, N, C = x.shape
        q, k, v = F.linear(x, self.in_proj_weight, self.in_proj_bias).chunk(3, dim=-1)
        q = q.reshape(L, N * self.num_heads, -1).transpose(0, 1)
        k = k.reshape(L, N * self.num_heads, -1).transpose(0, 1)
        v = v.reshape(L, N * self.num_heads, -1).transpose(0, 1)

        if attn_mask is not None and attn_mask.dtype == torch.bool:
            new_attn_mask = torch.zeros_like(attn_mask, dtype=q.dtype)
            new_attn_mask.masked_fill_(attn_mask, float("-inf"))
            attn_mask = new_attn_mask

        if self.logit_scale is not None:
            attn = torch.bmm(F.normalize(q, dim=-1), F.normalize(k, dim=-1).transpose(-1, -2))
            logit_scale = torch.clamp(self.logit_scale, max=self.logit_scale_max).exp()
            attn = attn.view(N, self.num_heads, L, L) * logit_scale
            attn = attn.view(-1, L, L)
            if attn_mask is not None:
                attn = attn + attn_mask
            attn = attn.softmax(dim=-1)
            attn = self.attn_drop(attn)
            x = torch.bmm(attn, v)
        else:
            if self.use_fsdpa:
                x = F.scaled_dot_product_attention(
                    q, k, v,
                    attn_mask=attn_mask,
                    dropout_p=self.attn_drop.p if self.training else 0.,
                )
            else:
                q = q * self.scale
                attn = torch.bmm(q, k.transpose(-1, -2))
                if attn_mask is not None:
                    attn += attn_mask
                attn = attn.softmax(dim=-1)
                attn = self.attn_drop(attn)
                x = torch.bmm(attn, v)

        if self.head_scale is not None:
            x = x.view(N, self.num_heads, L, C) * self.head_scale
            x = x.view(-1, L, C)

        x = x.transpose(0, 1).reshape(L, N, C)

        if self.batch_first:
            x = x.transpose(0, 1)

        x = self.out_proj(x)
        x = self.out_drop(x)
        return x


class AttentionalPooler(nn.Module):
    def __init__(
            self,
            d_model: int,
            context_dim: int,
            n_head: int = 8,
            n_queries: int = 256,
            norm_layer: Callable = LayerNorm,
    ):
        super().__init__()
        self.query = nn.Parameter(torch.randn(n_queries, d_model))
        self.attn = nn.MultiheadAttention(d_model, n_head, kdim=context_dim, vdim=context_dim, batch_first=True)
        self.ln_q = norm_layer(d_model)
        self.ln_k = norm_layer(context_dim)

    def forward(self, x: torch.Tensor):
        N = x.shape[0]
        x = self.ln_k(x)
        q = self.ln_q(self.query)
        # print("query shape:", q.shape) # (256, 512) -> (128, 256, 512) after unsqueezed
        # print("x shape for key and value", x.shape) # (128, 197, 768)
        #out = self.attn(q.unsqueeze(0).expand(N, -1, -1), x, x, need_weights=False)[0]
        attn_outputs, attn_output_weights = self.attn(q.unsqueeze(0).expand(N, -1, -1), x, x, need_weights=False)
        # print("attn_outputs", attn_outputs.shape)
        out = attn_outputs
        return out



class PureAttentionPoolingBlock(nn.Module):
    """
    Just a pure attn_pooling implementation, without ln_post, without projection, no mormalized_final
    """

    def __init__(
            self,
            context_dim: int,
            n_head: int = 8,
            norm_layer: Callable = LayerNorm,
            need_weights: bool = False
    ):
        super().__init__()
        self.attn = nn.MultiheadAttention(context_dim, n_head, kdim=context_dim, vdim=context_dim, batch_first=True,
                                          add_zero_attn=True)
        #self.attn = nn.MultiheadAttention(context_dim, n_head, kdim=context_dim, vdim=context_dim, batch_first=True)
        self.ln_q = norm_layer(context_dim)
        self.ln_k = norm_layer(context_dim)
        self.ln_v = norm_layer(context_dim)
        self.need_weights=need_weights

    # def init_weights(self):
    #     attn_std = self.transformer.width ** -0.5
    #     fc_std = (2 * self.transformer.width) ** -0.5
    #     for block in self.transformer.resblocks:
    #         nn.init.normal_(block.attn.in_proj_weight, std=attn_std)
    #         nn.init.normal_(block.attn.out_proj.weight, std=proj_std)

    #     std = self.attnpool.c_proj.in_features ** -0.5
    #     torch.nn.init.normal_(self.visual.attnpool.q_proj.weight, std=std)
        
    #     torch.nn.init.normal_(self.proj,  std=0.01)
    #     if not self.skip_ln:
    #         self.ln_post.reset_parameters()

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, output_attn_weights=False, average_attn_weights=True):
        batch_size, seg_length, embed_dim = k.size()
        q = self.ln_q(q)
        k = self.ln_k(k)
        v = self.ln_v(v)

        if self.need_weights or output_attn_weights:
            out, attn_weights = self.attn(q, k, v, need_weights=True, average_attn_weights=average_attn_weights)
            return out, attn_weights
        else:
            out = self.attn(q, k, v, need_weights=False)[0]
        # we can directly normalize the output, without setting a flag
        #return F.normalize(out, dim=-1)
            return out


class VisionPostProcess(nn.Module):
    def __init__(
            self,
            context_dim: int,
            output_dim,
            norm_layer: Callable = LayerNorm,
            normalize_final: bool = True,
            skip_ln = False
    ):
        super().__init__()
        self.skip_ln = skip_ln
        self.scale = context_dim ** -0.5
        self.proj = nn.Parameter(self.scale * torch.randn(context_dim, output_dim))
        if not self.skip_ln:
            self.ln_post = norm_layer(context_dim)
        self.normalize_final = normalize_final

    def init_weights(self):
        # nn.parameter 初始化
        torch.nn.init.normal_(
            self.proj,  std=0.01)
        # Layernorm 初始化
        if not self.skip_ln:
            self.ln_post.reset_parameters()

    def forward(self, x):
        if self.skip_ln:
            out = x @ self.proj
        else:
            out = self.ln_post(x) @ self.proj

        if self.normalize_final:
            return F.normalize(out, dim=-1)
        else:
            return out


class TextPostProcess(nn.Module):
    def __init__(
            self,
            context_dim: int,
            output_dim,
            norm_layer: Callable = LayerNorm,
            normalize_final: bool = True,
            skip_ln: bool = False
    ):
        super().__init__()
        self.skip_ln = skip_ln
        self.scale = context_dim ** -0.5
        self.proj = nn.Parameter(self.scale * torch.randn(context_dim, output_dim))
        if not self.skip_ln:
            self.ln_post = norm_layer(context_dim)
        self.normalize_final = normalize_final

    def init_weights(self):
        torch.nn.init.normal_(self.proj,  std=0.01)
        if not self.skip_ln:
            self.ln_post.reset_parameters()
    
    def forward(self, x):
        if self.skip_ln:
            out = x @ self.proj
        else:
            out = self.ln_post(x) @ self.proj

        if self.normalize_final:
            return F.normalize(out, dim=-1)
        else:
            return out


class ResidualAttentionBlock(nn.Module):
    def __init__(
            self,
            d_model: int,
            n_head: int,
            mlp_ratio: float = 4.0,
            ls_init_value: float = None,
            act_layer: Callable = nn.GELU,
            norm_layer: Callable = LayerNorm,
            is_cross_attention: bool = False,
            batch_first: bool = True,
    ):
        super().__init__()

        self.ln_1 = norm_layer(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_head, batch_first=batch_first)
        self.ls_1 = LayerScale(d_model, ls_init_value) if ls_init_value is not None else nn.Identity()
        if is_cross_attention:
            self.ln_1_kv = norm_layer(d_model)

        self.ln_2 = norm_layer(d_model)
        mlp_width = int(d_model * mlp_ratio)
        self.mlp = nn.Sequential(OrderedDict([
            ("c_fc", nn.Linear(d_model, mlp_width)),
            ("gelu", act_layer()),
            ("c_proj", nn.Linear(mlp_width, d_model))
        ]))
        self.ls_2 = LayerScale(d_model, ls_init_value) if ls_init_value is not None else nn.Identity()

    def attention(
            self,
            q_x: torch.Tensor,
            k_x: Optional[torch.Tensor] = None,
            v_x: Optional[torch.Tensor] = None,
            attn_mask: Optional[torch.Tensor] = None,
    ):
        k_x = k_x if k_x is not None else q_x
        v_x = v_x if v_x is not None else q_x

        attn_mask = attn_mask.to(q_x.dtype) if attn_mask is not None else None
        return self.attn(
            q_x, k_x, v_x, need_weights=False, attn_mask=attn_mask
        )[0]

    def forward(
            self,
            q_x: torch.Tensor,
            k_x: Optional[torch.Tensor] = None,
            v_x: Optional[torch.Tensor] = None,
            attn_mask: Optional[torch.Tensor] = None,
    ):
        k_x = self.ln_1_kv(k_x) if hasattr(self, "ln_1_kv") and k_x is not None else None
        v_x = self.ln_1_kv(v_x) if hasattr(self, "ln_1_kv") and v_x is not None else None
        x = q_x + self.ls_1(self.attention(q_x=self.ln_1(q_x), k_x=k_x, v_x=v_x, attn_mask=attn_mask))
        x = x + self.ls_2(self.mlp(self.ln_2(x)))
        return x


class CustomResidualAttentionBlock(nn.Module):
    def __init__(
            self,
            d_model: int,
            n_head: int,
            mlp_ratio: float = 4.0,
            ls_init_value: float = None,
            act_layer: Callable = nn.GELU,
            norm_layer: Callable = LayerNorm,
            scale_cosine_attn: bool = False,
            scale_heads: bool = False,
            scale_attn: bool = False,
            scale_fc: bool = False,
            batch_first: bool = True,
    ):
        super().__init__()

        self.ln_1 = norm_layer(d_model)
        self.attn = Attention(
            d_model,
            n_head,
            scaled_cosine=scale_cosine_attn,
            scale_heads=scale_heads,
            batch_first=batch_first,
        )
        self.ln_attn = norm_layer(d_model) if scale_attn else nn.Identity()
        self.ls_1 = LayerScale(d_model, ls_init_value) if ls_init_value is not None else nn.Identity()

        self.ln_2 = norm_layer(d_model)
        mlp_width = int(d_model * mlp_ratio)
        self.mlp = nn.Sequential(OrderedDict([
            ("c_fc", nn.Linear(d_model, mlp_width)),
            ("gelu", act_layer()),
            ('ln', norm_layer(mlp_width) if scale_fc else nn.Identity()),
            ("c_proj", nn.Linear(mlp_width, d_model))
        ]))
        self.ls_2 = LayerScale(d_model, ls_init_value) if ls_init_value is not None else nn.Identity()

    def get_reference_weight(self):
        return self.mlp.c_fc.weight

    def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None):
        x = x + self.ls_1(self.ln_attn(self.attn(self.ln_1(x), attn_mask=attn_mask)))
        x = x + self.ls_2(self.mlp(self.ln_2(x)))
        return x


def _expand_token(token, batch_size: int):
    return token.view(1, 1, -1).expand(batch_size, -1, -1)


class Transformer(nn.Module):
    def __init__(
            self,
            width: int,
            layers: int,
            heads: int,
            mlp_ratio: float = 4.0,
            ls_init_value: float = None,
            act_layer: Callable = nn.GELU,
            norm_layer: Callable = LayerNorm,
            batch_first: bool = True,
    ):
        super().__init__()
        self.width = width
        self.layers = layers
        self.batch_first = batch_first
        self.grad_checkpointing = False

        self.resblocks = nn.ModuleList([
            ResidualAttentionBlock(
                width,
                heads,
                mlp_ratio,
                ls_init_value=ls_init_value,
                act_layer=act_layer,
                norm_layer=norm_layer,
                batch_first=batch_first,
            )
            for _ in range(layers)
        ])

    def get_cast_dtype(self) -> torch.dtype:
        if hasattr(self.resblocks[0].mlp.c_fc, 'int8_original_dtype'):
            return self.resblocks[0].mlp.c_fc.int8_original_dtype
        return self.resblocks[0].mlp.c_fc.weight.dtype

    def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None):
        if not self.batch_first:
            x = x.transpose(0, 1).contiguous()  # NLD -> LND
        for r in self.resblocks:
            if self.grad_checkpointing and not torch.jit.is_scripting():
                # TODO: handle kwargs https://github.com/pytorch/pytorch/issues/79887#issuecomment-1161758372
                x = checkpoint(r, x, None, None, attn_mask)
            else:
                x = r(x, attn_mask=attn_mask)
        if not self.batch_first:
            x = x.transpose(0, 1)  # LND -> NLD
        return x


class VisionTransformer(nn.Module):
    output_tokens: torch.jit.Final[bool]

    def __init__(
            self,
            image_size: int,
            patch_size: int,
            width: int,
            layers: int,
            heads: int,
            mlp_ratio: float,
            ls_init_value: float = None,
            attentional_pool: bool = False,
            attn_pooler_queries: int = 256,
            attn_pooler_heads: int = 8,
            output_dim: int = 512,
            patch_dropout: float = 0.,
            no_ln_pre: bool = False,
            pos_embed_type: str = 'learnable',
            pool_type: str = 'tok',
            final_ln_after_pool: bool = False,
            act_layer: Callable = nn.GELU,
            norm_layer: Callable = LayerNorm,
            output_tokens: bool = False,
            project_tokens: bool = False,
            text_con: bool = False,
            skip_final_pooling: bool = False
    ):
        super().__init__()
        assert pool_type in ('tok', 'avg', 'none')
        # Additional Assertions

        self.output_tokens = output_tokens
        image_height, image_width = self.image_size = to_2tuple(image_size)
        patch_height, patch_width = self.patch_size = to_2tuple(patch_size)
        self.grid_size = (image_height // patch_height, image_width // patch_width)
        self.final_ln_after_pool = final_ln_after_pool  # currently ignored w/ attn pool enabled
        self.output_dim = output_dim
        self.width = width  #added, to indicate the dim before pooling
        self.skip_final_pooling = skip_final_pooling

        self.conv1 = nn.Conv2d(in_channels=3, out_channels=width, kernel_size=patch_size, stride=patch_size, bias=False)

        # class embeddings and positional embeddings
        scale = width ** -0.5
        self.class_embedding = nn.Parameter(scale * torch.randn(width))
        if pos_embed_type == 'learnable':
            self.positional_embedding = nn.Parameter(
                scale * torch.randn(self.grid_size[0] * self.grid_size[1] + 1, width))
        elif pos_embed_type == 'sin_cos_2d':
            # fixed sin-cos embedding
            assert self.grid_size[0] == self.grid_size[1], \
                'currently sin cos 2d pos embedding only supports square input'
            self.positional_embedding = nn.Parameter(
                torch.zeros(self.grid_size[0] * self.grid_size[1] + 1, width), requires_grad=False)
            pos_embed_type = get_2d_sincos_pos_embed(width, self.grid_size[0], cls_token=True)
            self.positional_embedding.data.copy_(torch.from_numpy(pos_embed_type).float())
        else:
            raise ValueError

        # setting a patch_dropout of 0. would mean it is disabled and this function would be the identity fn
        self.patch_dropout = PatchDropout(patch_dropout) if patch_dropout > 0. else nn.Identity()

        self.ln_pre = nn.Identity() if no_ln_pre else norm_layer(width)
        self.transformer = Transformer(
            width,
            layers,
            heads,
            mlp_ratio,
            ls_init_value=ls_init_value,
            act_layer=act_layer,
            norm_layer=norm_layer,
        )
        self.attn_pool_type = None
        self.proj_tokens = project_tokens
        self.text_con = text_con

        if attentional_pool:
            if isinstance(attentional_pool, str):
                self.attn_pool_type = attentional_pool
                self.pool_type = 'none'
                if attentional_pool in ('parallel', 'cascade'):
                    self.attn_pool = AttentionalPooler(
                        output_dim,
                        width,
                        n_head=attn_pooler_heads,
                        n_queries=attn_pooler_queries,
                    )
                    self.attn_pool_contrastive = AttentionalPooler(
                        output_dim,
                        width,
                        n_head=attn_pooler_heads,
                        n_queries=1,
                    )
                    self.attn_pool_contrastive = None
                    pool_dim = width
                else:
                    assert False
            else:
                self.attn_pool_type = ''
                #self.pool_type = pool_type
                self.pool_type = 'none'
                self.attn_pool = AttentionalPooler(
                    output_dim,
                    width,
                    n_head=attn_pooler_heads,
                    n_queries=1,  #origin: attn_pooler_queries
                )
                self.attn_pool_contrastive = None
                pool_dim = output_dim
        else:
            self.attn_pool = None
            pool_dim = width
            self.pool_type = pool_type

        if self.text_con:
            self.ln_post = norm_layer(pool_dim)
        else:
            self.ln_post = norm_layer(pool_dim)
            self.proj = nn.Parameter(scale * torch.randn(pool_dim, output_dim))
        self.init_parameters()

    def lock(self, unlocked_groups=0, freeze_bn_stats=False):
        for param in self.parameters():
            param.requires_grad = False

        if unlocked_groups != 0:
            groups = [
                [
                    self.conv1,
                    self.class_embedding,
                    self.positional_embedding,
                    self.ln_pre,
                ],
                *self.transformer.resblocks[:-1],
                [
                    self.transformer.resblocks[-1],
                    self.ln_post,
                ],
                self.proj,
            ]

            def _unlock(x):
                if isinstance(x, Sequence):
                    for g in x:
                        _unlock(g)
                else:
                    if isinstance(x, torch.nn.Parameter):
                        x.requires_grad = True
                    else:
                        for p in x.parameters():
                            p.requires_grad = True

            _unlock(groups[-unlocked_groups:])

    def init_parameters(self):
        # FIXME OpenAI CLIP did not define an init for the VisualTransformer
        # TODO experiment if default PyTorch init, below, or alternate init is best.

        # nn.init.normal_(self.class_embedding, std=self.scale)
        # nn.init.normal_(self.positional_embedding, std=self.scale)
        #
        # proj_std = (self.transformer.width ** -0.5) * ((2 * self.transformer.layers) ** -0.5)
        # attn_std = self.transformer.width ** -0.5
        # fc_std = (2 * self.transformer.width) ** -0.5
        # for block in self.transformer.resblocks:
        #     nn.init.normal_(block.attn.in_proj_weight, std=attn_std)
        #     nn.init.normal_(block.attn.out_proj.weight, std=proj_std)
        #     nn.init.normal_(block.mlp.c_fc.weight, std=fc_std)
        #     nn.init.normal_(block.mlp.c_proj.weight, std=proj_std)
        #
        # if self.text_projection is not None:
        #     nn.init.normal_(self.text_projection, std=self.scale)
        pass

    @torch.jit.ignore
    def set_grad_checkpointing(self, enable=True):
        self.transformer.grad_checkpointing = enable

    def _global_pool(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.pool_type == 'avg':
            pooled, tokens = x[:, 1:].mean(dim=1), x[:, 1:]
        elif self.pool_type == 'tok':
            pooled, tokens = x[:, 0], x[:, 1:]
        else:
            pooled = tokens = x

        return pooled, tokens

    def forward(self, x: torch.Tensor, return_all=False):
        x = self.conv1(x)  # shape = [*, width, grid, grid]
        x = x.reshape(x.shape[0], x.shape[1], -1)  # shape = [*, width, grid ** 2]
        x = x.permute(0, 2, 1)  # shape = [*, grid ** 2, width]

        # class embeddings and positional embeddings
        x = torch.cat([_expand_token(self.class_embedding, x.shape[0]).to(x.dtype), x], dim=1)
        # shape = [*, grid ** 2 + 1, width]
        x = x + self.positional_embedding.to(x.dtype)

        x = self.patch_dropout(x)
        x = self.ln_pre(x)
        x = self.transformer(x)

        if return_all:
            return x #directly returning the output after transformer, mainly used for segmentation

        if self.attn_pool is not None:  # for FLAIR, self.attn_pool is set to be 'None', because we are not using the implementation from open_clip
            if self.attn_pool_contrastive is not None:
                # This is untested, WIP pooling that should match paper
                x = self.ln_post(x)  # TBD LN first or separate one after each pool?
                tokens = self.attn_pool(x)
                if self.attn_pool_type == 'parallel':
                    pooled = self.attn_pool_contrastive(x)
                else:
                    assert self.attn_pool_type == 'cascade'
                    pooled = self.attn_pool_contrastive(tokens)
            elif self.attn_pool_type == 'base_attn_pool' or 'learnable_query':
                x_mean = x.mean(dim=1, keepdims=True)  #in learnable query, the input q does not matter
                pooled = self.attn_pool(x_mean, x, x).squeeze(1)
            else:
                # this is the original OpenCLIP CoCa setup, does not match paper
                x = self.attn_pool(x)
                # print("shape after attn_pool:", x.shape)
                x = self.ln_post(x)  # ln_post() originbally after self.attn_pool()
                pooled, tokens = self._global_pool(x)
                # print("shape of pooled", pooled.shape)
                pooled = pooled.squeeze(1)
                # print("shape of pooled after squeeze", pooled.shape)
        elif self.text_con:
            x = self.ln_post(x)
            if self.skip_final_pooling:
                pooled = None
                tokens = x
            else:
                pooled, tokens = self._global_pool(x)
            return pooled, tokens
        else:
            if self.final_ln_after_pool:
                pooled, tokens = self._global_pool(x)
                pooled = self.ln_post(pooled)
            else:
                x = self.ln_post(x)
                pooled, tokens = self._global_pool(x)

            if self.proj is not None:
                pooled = pooled @ self.proj
                # print("shape after projection:", pooled.shape)
            if self.output_tokens:
                if self.proj_tokens:
                    tokens = tokens @ self.proj
                return pooled, tokens
        return pooled


def text_global_pool(x, text: Optional[torch.Tensor] = None, pool_type: str = 'argmax'):
    if pool_type == 'first':
        pooled, tokens = x[:, 0], x[:, 1:]
    elif pool_type == 'last':
        pooled, tokens = x[:, -1], x[:, :-1]
    elif pool_type == 'argmax':
        # take features from the eot embedding (eot_token is the highest number in each sequence)
        assert text is not None
        pooled, tokens = x[torch.arange(x.shape[0]), text.argmax(dim=-1)], x
    else:
        pooled = tokens = x

    return pooled, tokens


class TextTransformer(nn.Module):
    output_tokens: torch.jit.Final[bool]

    def __init__(
            self,
            context_length: int = 77,
            vocab_size: int = 49408,
            width: int = 512,
            heads: int = 8,
            layers: int = 12,
            mlp_ratio: float = 4.0,
            ls_init_value: float = None,
            output_dim: int = 512,
            embed_cls: bool = False,
            no_causal_mask: bool = False,
            pad_id: int = 0,
            pool_type: str = 'argmax',
            proj_bias: bool = False,
            act_layer: Callable = nn.GELU,
            norm_layer: Callable = LayerNorm,
            output_tokens: bool = False
    ):
        super().__init__()
        assert pool_type in ('first', 'last', 'argmax', 'none')
        self.output_tokens = output_tokens
        self.num_pos = self.context_length = context_length
        self.vocab_size = vocab_size
        self.width = width
        self.output_dim = output_dim
        self.heads = heads
        self.pad_id = pad_id
        self.pool_type = pool_type

        self.token_embedding = nn.Embedding(vocab_size, width)
        if embed_cls:
            self.cls_emb = nn.Parameter(torch.empty(width))
            self.num_pos += 1
        else:
            self.cls_emb = None
        self.positional_embedding = nn.Parameter(torch.empty(self.num_pos, width))
        self.transformer = Transformer(
            width=width,
            layers=layers,
            heads=heads,
            mlp_ratio=mlp_ratio,
            ls_init_value=ls_init_value,
            act_layer=act_layer,
            norm_layer=norm_layer,
        )
        self.ln_final = norm_layer(width)

        if no_causal_mask:
            self.attn_mask = None
        else:
            self.register_buffer('attn_mask', self.build_causal_mask(), persistent=False)

        if proj_bias:
            self.text_projection = nn.Linear(width, output_dim)
        else:
            self.text_projection = nn.Parameter(torch.empty(width, output_dim))

        self.init_parameters()

    def init_parameters(self):
        nn.init.normal_(self.token_embedding.weight, std=0.02)
        nn.init.normal_(self.positional_embedding, std=0.01)
        if self.cls_emb is not None:
            nn.init.normal_(self.cls_emb, std=0.01)

        proj_std = (self.transformer.width ** -0.5) * ((2 * self.transformer.layers) ** -0.5)
        attn_std = self.transformer.width ** -0.5
        fc_std = (2 * self.transformer.width) ** -0.5
        for block in self.transformer.resblocks:
            nn.init.normal_(block.attn.in_proj_weight, std=attn_std)
            nn.init.normal_(block.attn.out_proj.weight, std=proj_std)
            nn.init.normal_(block.mlp.c_fc.weight, std=fc_std)
            nn.init.normal_(block.mlp.c_proj.weight, std=proj_std)

        if self.text_projection is not None:
            if isinstance(self.text_projection, nn.Linear):
                nn.init.normal_(self.text_projection.weight, std=self.transformer.width ** -0.5)
                if self.text_projection.bias is not None:
                    nn.init.zeros_(self.text_projection.bias)
            else:
                nn.init.normal_(self.text_projection, std=self.transformer.width ** -0.5)

    @torch.jit.ignore
    def set_grad_checkpointing(self, enable=True):
        self.transformer.grad_checkpointing = enable

    def build_causal_mask(self):
        # lazily create causal attention mask, with full attention between the tokens
        # pytorch uses additive attention mask; fill with -inf
        mask = torch.empty(self.num_pos, self.num_pos)
        mask.fill_(float("-inf"))
        mask.triu_(1)  # zero out the lower diagonal
        return mask

    def build_cls_mask(self, text, cast_dtype: torch.dtype):
        cls_mask = (text != self.pad_id).unsqueeze(1)
        cls_mask = F.pad(cls_mask, (1, 0, cls_mask.shape[2], 0), value=True)
        additive_mask = torch.empty(cls_mask.shape, dtype=cast_dtype, device=cls_mask.device)
        additive_mask.fill_(0)
        additive_mask.masked_fill_(~cls_mask, float("-inf"))
        additive_mask = torch.repeat_interleave(additive_mask, self.heads, 0)
        return additive_mask

    def forward(self, text):
        cast_dtype = self.transformer.get_cast_dtype()
        seq_len = text.shape[1]

        x = self.token_embedding(text).to(cast_dtype)  # [batch_size, n_ctx, d_model]
        attn_mask = self.attn_mask
        if self.cls_emb is not None:
            seq_len += 1
            x = torch.cat([x, _expand_token(self.cls_emb, x.shape[0])], dim=1)
            cls_mask = self.build_cls_mask(text, cast_dtype)
            if attn_mask is not None:
                attn_mask = attn_mask[None, :seq_len, :seq_len] + cls_mask[:, :seq_len, :seq_len]

        x = x + self.positional_embedding[:seq_len].to(cast_dtype)
        x = self.transformer(x, attn_mask=attn_mask)
        # x.shape = [batch_size, n_ctx, transformer.width]
        if self.cls_emb is not None:
            # presence of appended cls embed (CoCa) overrides pool_type, always take last token
            pooled, tokens = text_global_pool(x, pool_type='last')
            pooled = self.ln_final(pooled)  # final LN applied after pooling in this case
        else:
            x = self.ln_final(x)
            pooled, tokens = text_global_pool(x, text, pool_type=self.pool_type)
        if self.text_projection is not None:
            if isinstance(self.text_projection, nn.Linear):
                pooled = self.text_projection(pooled)
            else:
                pooled = pooled @ self.text_projection

        if self.output_tokens:
            return pooled, tokens
        else:
            return pooled



def mask_xattn_one_text(img_embs, cap_i_expand, img_mask=None, i2t=True, scan=True,):
    # 计算图像嵌入和标题嵌入之间的跨模态注意力
    # img_embs: 图像嵌入，形状为 (B_v, L_v, D)
    # cap_i_expand: 标题嵌入，形状为 (B_v, L_t, D)
    # (B_v, L_t, L_v) = (B_v, L_t, D) @ (B_v, D, L_v)
    cap2img_sim = torch.bmm(cap_i_expand, img_embs.transpose(1, 2))

    # 是否应用LeakyReLU激活函数 (默认: True)
    if scan:
        # 可选地对相似度矩阵应用LeakyReLU以抑制低值
        cap2img_sim = F.leaky_relu(cap2img_sim, negative_slope=0.1)

    # t2i
    # (B_v, L_t)
    # img_mask: 可选的图像块掩码
    if img_mask is None:
        # 通过沿图像维度取最大值来计算文本到图像的相似度
        row_sim = cap2img_sim.max(dim=2)[0]
    else:
        # Add a low value to the similarity of the masked patch location 
        # to prevent it from being selected
        # 如果提供了掩码，则对掩码区域应用一个很大的负值(-1000)以排除它们
        row_sim = (cap2img_sim - 1000 * (1 - img_mask).unsqueeze(1)).max(dim=2)[0]  
    
    # (B_v, 1)
    # 计算文本到图像相似度在文本令牌上的平均值
    row_sim_mean = row_sim.mean(dim=1, keepdim=True)

    if i2t:
        # i2t
        # (B_v, L_v)
        # 可选地通过沿文本维度取最大值来计算图像到文本的相似度
        column_sim = cap2img_sim.max(dim=1)[0]
        
        # 如果提供了掩码，则基于掩码应用加权平均
        if img_mask is None:
            column_sim_mean = column_sim.mean(dim=1, keepdim=True)
        else:
            # (B_v, 1)
            column_sim_mean = (column_sim * img_mask).sum(dim=-1, keepdim=True) / (img_mask.sum(dim=-1, keepdim=True) + 1e-8)
        
        # 最终相似度是文本到图像和图像到文本相似度平均值的总和
        sim_one_text = row_sim_mean + column_sim_mean
    else:
        sim_one_text = row_sim_mean
    
    return sim_one_text 


# 用于检查一个数字是否为完全平方数
# 用于确定图像嵌入是否包含CLS令牌
def is_sqr(n):
    a = int(math.sqrt(n))
    return a * a == n


# 实现令牌稀疏化以降低计算复杂度:
class TokenSparse(nn.Module):
    def __init__(self, embed_dim=512, sparse_ratio=0.6):
        super().__init__()
        
        self.embed_dim = embed_dim
        self.sparse_ratio = sparse_ratio
    
    def forward(self, tokens, attention_x, attention_y):
        
        B_v, L_v, C = tokens.size()

        # (B_v, L_v)
        score = attention_x + attention_y

        num_keep_token = math.ceil(L_v * self.sparse_ratio)
    
        # select the top-k index, (B_v, L_v)
        score_sort, score_index = torch.sort(score, dim=1, descending=True)
        
        # (B_v, L_v * token_ratio)
        keep_policy = score_index[:, :num_keep_token]

        # (B_v, L_v)
        score_mask = torch.zeros_like(score).scatter(1, keep_policy, 1)
        
        # (B_v, L_v * token_ratio, C)
        select_tokens = torch.gather(tokens, dim=1, index=keep_policy.unsqueeze(-1).expand(-1, -1, C))

        # fusion token
        # (B_v, L_v *  (1 - token_ratio) )
        non_keep_policy = score_index[:, num_keep_token:]

        # (B_v, L_v *  (1 - token_ratio), C )
        non_tokens = torch.gather(tokens, dim=1, index=non_keep_policy.unsqueeze(-1).expand(-1, -1, C))
        
        # (B_v, L_v *  (1 - token_ratio) )
        non_keep_score = score_sort[:, num_keep_token:]
        # through softmax function, (B_v, L_v *  (1 - token_ratio) ) -> (B_v, L_v *  (1 - token_ratio), 1)
        non_keep_score = F.softmax(non_keep_score, dim=1).unsqueeze(-1)

        # get fusion token (B_v, 1, C)
        extra_token = torch.sum(non_tokens * non_keep_score, dim=1, keepdim=True) 

        return select_tokens, extra_token, score_mask
                  

# dim_ratio affect GPU memory
# 此类实现令牌聚合以压缩信息:
class TokenAggregation(nn.Module):
    def __init__(self, dim=512, keeped_patches=64, dim_ratio=0.2):
        # keeped_patches: 输出聚合令牌的数量 (默认: 64)
        super().__init__()
        # 隐藏维度大小的比率
        hidden_dim = int(dim * dim_ratio)

        self.weight = nn.Sequential(
                        nn.LayerNorm(dim),
                        nn.Linear(dim, hidden_dim),
                        nn.GELU(),
                        nn.Linear(hidden_dim, keeped_patches)
                        )
        
        self.scale = nn.Parameter(torch.ones(1, 1, 1))
    

    def init_weights(self):
        # nn.parameter 初始化
        torch.nn.init.normal_(self.scale, std=0.01)

        for m in self.weight:
            # Linear 初始化
            if isinstance(m, nn.Linear):
                nn.init.normal_(
                    m.weight,
                    std=m.in_features**-0.5,
                )

            # Layernorm 初始化
            if isinstance(m, nn.LayerNorm):
                m.reset_parameters()

    
    def forward(self, x, keep_policy=None):

        # (B, N, C) -> (B, N, N_s)
        weight = self.weight(x)

        #  (B, N, N_s) -> (B, N_s, N)
        weight = weight.transpose(2, 1) * self.scale       

        if keep_policy is not None:
            # keep_policy (B, N) -> (B, 1, N)
            keep_policy = keep_policy.unsqueeze(1)
            # increase a large number for mask patches
            weight = weight - (1 - keep_policy) * 1e10

        # learning a set of weight matrices
        weight = F.softmax(weight, dim=2)
        
        # (B, N_s, C)
        # multiply with patch features
        x = torch.bmm(weight, x)
        
        return x

# dim_ratio affect GPU memory
# 此类实现令牌聚合以压缩信息:
class TokenFFN(nn.Module):
    def __init__(self, dim=512, keeped_patches=64, dim_ratio=0.2):
        # keeped_patches: 输出聚合令牌的数量 (默认: 64)
        super().__init__()
        # 隐藏维度大小的比率
        hidden_dim = int(dim * dim_ratio)

        self.weight = nn.Sequential(
                        nn.LayerNorm(dim),
                        nn.Linear(dim, hidden_dim),
                        nn.GELU(),
                        nn.Linear(hidden_dim, dim)
                        )
        
        # self.scale = nn.Parameter(torch.ones(1, 1, 1))
    

    def init_weights(self):
        # nn.parameter 初始化
        # torch.nn.init.normal_(self.scale, std=0.01)

        for m in self.weight:
            # Linear 初始化
            if isinstance(m, nn.Linear):
                nn.init.normal_(
                    m.weight,
                    std=m.in_features**-0.5,
                )

            # Layernorm 初始化
            if isinstance(m, nn.LayerNorm):
                m.reset_parameters()

    
    def forward(self, x, keep_policy=None):

        # (B, N, C) -> (B, N, N_s)
        return self.weight(x).to(x.dtype)

        # #  (B, N, N_s) -> (B, N_s, N)
        # weight = weight.transpose(2, 1) * self.scale       

        # if keep_policy is not None:
        #     # keep_policy (B, N) -> (B, 1, N)
        #     keep_policy = keep_policy.unsqueeze(1)
        #     # increase a large number for mask patches
        #     weight = weight - (1 - keep_policy) * 1e10

        # # learning a set of weight matrices
        # weight = F.softmax(weight, dim=2)
        
        # # (B, N_s, C)
        # # multiply with patch features
        # x = torch.bmm(weight, x)
        
        # return x
    

def sincos_position_embedding(seq_len: int, dim: int) -> torch.Tensor:
    """Generate sinusoidal positional embedding"""
    # shape: [seq_len, dim]
    pos = torch.arange(seq_len).float()
    inv_freq = 1.0 / (10000 ** (torch.arange(0, dim, 2).float() / dim))
    sinusoid_inp = torch.einsum("i,j->ij", pos, inv_freq)
    emb = torch.cat((sinusoid_inp.sin(), sinusoid_inp.cos()), dim=-1)
    return emb


class TextAwareVisualExtraction(nn.Module):
    """Extract text-aware visual features using CLIP, following ClearCLIP approach"""
    def __init__(self, num_img_patches : int, vision_dim : int, temperature: float = 0.07):
        super().__init__()
        self.temperature = nn.Parameter(torch.tensor(temperature))
        # mark position embedding as non-trainable param 
        self.register_buffer('pos_emb', sincos_position_embedding(num_img_patches, vision_dim))
    
    def init_weights(self):
        # Initialize weights for position embedding if needed
        torch.nn.init.normal_(self.temperature, std=0.01)


    def forward(self, image_patch_features: torch.Tensor, text_features: torch.Tensor) -> torch.Tensor:
        # Calculate similarity between text and patch features
        # image_patch_features: (batch_size, num_patches, embedding_dim)
        # text_features: (batch_size, num_tokens, embedding_dim)
        similarity = torch.einsum('bij,bkj->bik', text_features, image_patch_features)
        
        # Apply temperature scaling and softmax
        attention = F.softmax(similarity / self.temperature.clamp(0, 100), dim=-1)
        
        # add position embedding to image patch features 
        pe_image_patch_features = image_patch_features + self.pos_emb
        # Get text-aware visual features by combining patch features according to attention (with position embedding)
        text_aware_features = torch.einsum('bik,bkj->bij', attention, pe_image_patch_features)
        
        return text_aware_features



class CrossAttentionBlock(nn.Module):
    def __init__(self, kv_input_dim : int, q_dim : int, mlp_dim : int, num_heads : int = 8):
        super().__init__()
        # kv_input_dim：键（key）和值（value）的输入维度
        # q_dim：查询（query）的输入维度
        # mlp_dim：多层感知机（MLP）的隐藏层维度

        # 设置batch_first=True，表示输入张量的形状为(批次, 序列长度, 特征维度)
        self.q_dim = q_dim
        self.num_heads = num_heads
        self.attention = nn.MultiheadAttention(
            q_dim, 
            num_heads, 
            batch_first=True, 
            kdim=kv_input_dim, 
            vdim=kv_input_dim,
        )

        # 创建一个MLP（多层感知机）模块
        self.mlp = Mlp(
            in_features=q_dim, 
            hidden_features=mlp_dim, 
            out_features=q_dim,
        )
        self.q_layer_norm = nn.LayerNorm(q_dim)
        self.kv_layer_norm = nn.LayerNorm(kv_input_dim)
        self.layer_norm = nn.LayerNorm(q_dim)
    
    def init_weights(self):

        self.q_layer_norm.reset_parameters()
        self.kv_layer_norm.reset_parameters()
        self.layer_norm.reset_parameters()
        
        proj_std = attn_std = self.q_dim ** -0.5
        # 初始化输入投影权重 (Q, K, V投影)
        if hasattr(self.attention, 'in_proj_weight') and self.attention.in_proj_weight is not None:
            # 对联合QKV投影的情况
            nn.init.normal_(self.attention.in_proj_weight, std=attn_std)
        else:
            # 对分离QKV投影的情况
            if hasattr(self.attention, 'q_proj_weight') and self.attention.q_proj_weight is not None:
                nn.init.normal_(self.attention.q_proj_weight, std=attn_std)
            if hasattr(self.attention, 'k_proj_weight') and self.attention.k_proj_weight is not None:
                nn.init.normal_(self.attention.k_proj_weight, std=attn_std)
            if hasattr(self.attention, 'v_proj_weight') and self.attention.v_proj_weight is not None:
                nn.init.normal_(self.attention.v_proj_weight, std=attn_std)
        
        # 初始化输出投影权重
        if hasattr(self.attention, 'out_proj') and self.attention.out_proj is not None:
            nn.init.normal_(self.attention.out_proj.weight, std=proj_std)


        for m in self.mlp.modules():
            # Linear 初始化
            if isinstance(m, nn.Linear):
                nn.init.normal_(
                    m.weight,
                    std=m.in_features**-0.5,
                )
            # Layernorm 初始化
            if isinstance(m, nn.LayerNorm):
                m.reset_parameters()

    def forward(self, q: torch.Tensor, kv: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        For a binary mask, a ``True`` value indicates that the corresponding ``key`` value will be ignored for
        the purpose of attention. For a float mask, it will be directly added to the corresponding ``key`` value.

        mask will be true at start of text, end of text, and padding tokens
        """
        # mask: [batch, seq_len], True for tokens to attend to
        
        # 首先对查询和键值张量进行层归一化。
        q = self.q_layer_norm(q)
        kv = self.kv_layer_norm(kv)
        # 返回注意力输出和注意力权重
        attn_out, _ = self.attention(q, kv, kv, key_padding_mask=mask)
        # 将注意力输出添加到原始查询上，创建残差连接。
        q = q + attn_out  # Add residual connection
        # 对残差连接后的结果进行层归一化。
        x = self.layer_norm(q)
        # 通过MLP模块处理归一化后的结果。
        x = self.mlp(x)
        return q + x
    

# 这个类实现了一种注意力池化层，用于将一个序列的令牌压缩成单个令牌。
class AttentionPooling(nn.Module):
    """Attention pooling layer to compress sequence of tokens into a single token"""
    def __init__(self, input_dim: int, output_dim: int, num_heads: int = 8, num_layers: int = 2, num_readouts: int = 4):
        # num_layers：堆叠的注意力层数量，默认为2
        # num_readouts：可学习查询向量的数量，默认为4
        super().__init__()
        
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.num_readouts = num_readouts

        # intermediate_dim是每个查询向量的维度，等于输出维度除以查询向量的数量
        # 断言确保输出维度能被查询向量数量整除
        self.intermediate_dim = self.output_dim // self.num_readouts
        assert self.intermediate_dim * self.num_readouts == self.output_dim, "Output dim must be divisible by num readouts"
        
        # 创建可学习的查询参数，形状为[1, num_readouts, intermediate_dim]
        self.query = nn.Parameter(torch.randn(1, num_readouts, self.intermediate_dim))
        self.layer_norm = nn.LayerNorm(self.intermediate_dim)

        # 创建一个由多个CrossAttentionBlock组成的模块列表：
        # self.blocks = CrossAttentionBlock(
        #     kv_input_dim=input_dim, 
        #     q_dim=self.intermediate_dim, 
        #     mlp_dim=self.output_dim, 
        #     num_heads=num_heads)
        
        self.blocks = nn.ModuleList([
            CrossAttentionBlock(
                kv_input_dim=input_dim, 
                q_dim=self.intermediate_dim, 
                mlp_dim=self.output_dim, 
                num_heads=num_heads
            )
            for _ in range(num_layers)
        ])
        
    
    def init_weights(self):
        torch.nn.init.normal_(self.query, std=0.01)
        self.layer_norm.reset_parameters()

        for m in self.blocks:
            # Linear 初始化
            m.init_weights()


    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        For a binary mask, a ``True`` value indicates that the corresponding ``key`` value will be ignored for
        the purpose of attention. For a float mask, it will be directly added to the corresponding ``key`` value.

        mask will be true at start of text, end of text, and padding tokens
        """
        # x：输入序列张量，形状为[batch_size, seq_len, input_dim]
        # mask: 可选的掩码张量，形状为 [batch, seq_len], True for tokens to attend to
        batch_size = x.shape[0]

        # 获取批次大小并将查询参数扩展到批次维度，结果形状为[batch_size, num_readouts, intermediate_dim]。
        query = self.query.expand(batch_size, -1, -1)
        
        # 使用当前的query作为查询，输入x作为键和值，逐层通过注意力块进行处理。
        for layer in self.blocks:
            query = layer(query, x, mask)
        
        # 对最终的查询结果进行层归一化。 [torch.Size([24, 4, 128])]
        query = self.layer_norm(query)

        # 将查询结果重塑为[batch_size, output_dim]的形状并返回 torch.Size([24, 512])
        return query.reshape(batch_size, -1)  # dimension: [batch, output_dim]
    


## sparse + aggregation
class CrossSparseAggrNet_v2(nn.Module):
    def __init__(self, opt=None):
        super().__init__()

        self.opt = opt
        
        self.hidden_dim = opt.embed_size if hasattr(opt, 'embed_size') else 512  
        self.num_patches = opt.num_patches if hasattr(opt, 'num_patches') else 196

        self.sparse_ratio = opt.sparse_ratio if hasattr(opt, 'sparse_ratio') else 0.5
        self.aggr_ratio = opt.aggr_ratio if hasattr(opt, 'aggr_ratio') else 0.4

        self.attention_weight = opt.attention_weight if hasattr(opt, 'attention_weight') else 0.8
        self.ratio_weight = opt.ratio_weight if hasattr(opt, 'ratio_weight') else 2.0
        
        # the number of aggregated patches
        # 计算聚合后要保留的补丁数量
        # self.keeped_patches = int(self.num_patches * self.aggr_ratio) # swap
        self.keeped_patches = int(self.num_patches * self.aggr_ratio * self.sparse_ratio) # aggr & default
        self.keeped_patches =  self.num_patches
        
        # # 创建两个令牌聚合网络：一个用于图像，一个用于标题
        # # aggregation network
        # self.aggr_net= TokenAggregation(dim=self.hidden_dim, 
        #                                 keeped_patches=self.keeped_patches,
        #                                 )

        # visual extraction parameters
        vision_dim = opt.vision_dim if hasattr(opt, 'vision_dim') else 512
        vision_pooling_output_dim = opt.vision_pooling_output_dim if hasattr(opt, 'vision_pooling_output_dim') else 512
        pooling_heads = opt.pooling_heads if hasattr(opt, 'pooling_heads') else 8
        pooling_layers = opt.pooling_layers if hasattr(opt, 'pooling_layers') else 2
        self.num_readouts = opt.num_readouts if hasattr(opt, 'num_readouts') else 4

        # # cap aggregation network
        # self.cap_aggr_net = TokenAggregation(dim=self.hidden_dim, 
        #                                 keeped_patches=self.keeped_patches,
        #                                 )
        
        self.visual_extraction = TextAwareVisualExtraction(num_img_patches=self.keeped_patches, vision_dim=vision_dim)
        

        self.vision_poolings = AttentionPooling(input_dim=vision_dim, output_dim=vision_pooling_output_dim, 
                                                num_heads=pooling_heads, num_layers=pooling_layers, 
                                                num_readouts=self.num_readouts) 

    def init_weights(self):
        self.visual_extraction.init_weights()
        self.vision_poolings.init_weights()


    def forward_dual_aggr(self, img_embs, cap_embs, cap_lens):
        B_v, L_v, C = img_embs.shape
        
        # 通过检查令牌数量是否为完全平方数来确定图像嵌入是否包含CLS令牌
        self.has_cls_token = False if is_sqr(img_embs.shape[1]) else True

        #  whether it exists [cls] token
        # 如果有CLS令牌，则将其与空间嵌入分开
        if self.has_cls_token:
            # (B_v, 1, C)
            img_cls_emb = img_embs[:, 0:1, :]
            img_spatial_embs = img_embs[:, 1:, :]        
        else:
            img_spatial_embs = img_embs

        # aggregation
        # 使用图像聚合网络聚合图像令牌
        aggr_tokens = self.aggr_net(img_spatial_embs)
        
        # 初始化用于收集相似度和掩码的列表
        improve_sims = []
        score_mask_all = []

        # Introduce text information
        # process each text separately
        # 单独处理每个标题
        for i in range(len(cap_lens)):
            # 排除最后一个令牌（可能是EOS令牌）
            n_word = cap_lens[i] - 1          
            # (L_t, C)
            cap_i = cap_embs[i, :n_word, :].unsqueeze(0)

            # caption aggregation, 使用标题聚合网络聚合标题令牌
            cap_select_tokens = self.cap_aggr_net(cap_i)

            # add [cls] token
            # 将最后一个令牌（CLS或EOS）添加回聚合后的标题令牌
            cap_select_tokens = torch.cat((cap_select_tokens, cap_embs[i, n_word:n_word+1, :].unsqueeze(0)), dim=1)

            # 如果图像有CLS令牌，则将其添加回聚合后的图像令牌
            if self.has_cls_token:
                select_tokens = torch.cat((img_cls_emb, aggr_tokens), dim=1)
            else:
                select_tokens = aggr_tokens

            # patch normalization, 将令牌嵌入标准化为单位长度
            select_tokens = F.normalize(select_tokens, dim=-1)
            cap_select_tokens = F.normalize(cap_select_tokens, dim=-1)

            # image-text similarity, 计算聚合图像和标题令牌之间的跨注意力相似度
            # (B_v, 1)
            sim_one_text = mask_xattn_one_text(
                img_embs=select_tokens, 
                cap_i_expand=cap_select_tokens.repeat(B_v, 1, 1)
            )
            
            # 将相似度得分添加到列表中
            improve_sims.append(sim_one_text)

        # (B_v, B_t)
        improve_sims = torch.cat(improve_sims, dim=1)

        if self.training:
            return improve_sims, score_mask_all
        else:
            return improve_sims
    
    # def forward(self, img_embs, cap_embs, cap_lens):

    #     # 要求
    #     #   输入的图像嵌入形状为 (B_v, L_v, C) -> (24, 196, 512)
    #     #   输入的标题嵌入形状为 (B_v, C_t, L_t, C) : C_t 为构造字幕的数量 = 正字幕 + 负字幕
    #     B_v, L_v, C = img_embs.shape
        
    #     # 通过检查令牌数量是否为完全平方数来确定图像嵌入是否包含CLS令牌
    #     self.has_cls_token = False if is_sqr(img_embs.shape[1]) else True

    #     #  whether it exists [cls] token
    #     # 如果有CLS令牌，则将其与空间嵌入分开
    #     if self.has_cls_token:
    #         # (B_v, 1, C)
    #         img_cls_emb = img_embs[:, 0:1, :]
    #         img_spatial_embs = img_embs[:, 1:, :]        
    #     else:
    #         img_spatial_embs = img_embs

    #     # aggregation
    #     # 使用图像聚合网络聚合图像令牌: torch.Size([24, keep, 512])
    #     aggr_tokens = self.aggr_net(img_spatial_embs)
        
    #     # 初始化用于收集相似度和掩码的列表
    #     cap_select_tokens_all = []

    #     # 如果图像有CLS令牌，则将其添加回聚合后的图像令牌
    #     if self.has_cls_token:
    #         # (B_v, 1 + 64, C)
    #         select_tokens = torch.cat((img_cls_emb, aggr_tokens), dim=1)
    #     else:
    #         # (B_v, 64, C)
    #         select_tokens = aggr_tokens
        
    #     # 标准化图像令牌嵌入 
    #     select_tokens = F.normalize(select_tokens, dim=-1)

    #     # Introduce text information
    #     # process each text separately
    #     # 单独处理每个标题
    #     for i in range(len(cap_lens)):
    #         # 排除最后一个令牌（可能是EOS令牌）
    #         n_word = cap_lens[i] - 1          
            
    #         # 第i个标题的嵌入
    #         # (1, L_t, C) = torch.Size([1, 25, 512])
    #         cap_i = cap_embs[i, :n_word, :].unsqueeze(0)

    #         # caption aggregation, 使用标题聚合网络聚合标题令牌
    #         # 只处理 text tokens
    #         # (1, L_t, C) -> (1, keep, 512)
    #         cap_select_tokens = self.cap_aggr_net(cap_i)

    #         # patch normalization, 将令牌嵌入标准化为单位长度
    #         cap_select_tokens = F.normalize(cap_select_tokens, dim=-1)
    #         cap_select_tokens_all.append(cap_select_tokens)

    #     # 将所有标题的选择令牌连接在一起: torch.Size([744, 39, 512])
    #     cap_select_tokens_all = torch.cat(cap_select_tokens_all, dim=0)

    #     # 重塑标题选择令牌以分离批次和标题数量
    #     num_captions = int(cap_select_tokens_all.size(0) / B_v)         # num_captions: 31
    #     tokens_num = cap_select_tokens_all.size(1)                      # tokens_num: 39
    #     # [24, 31, 39, 512]
    #     cap_select_tokens_all = cap_select_tokens_all.view(B_v, num_captions, tokens_num, C)
        
    #     # 扩充图像选择令牌以匹配标题数量
    #     # [24, 31, 39, 512]
    #     select_tokens = select_tokens.unsqueeze(1).expand(-1, num_captions, -1, -1)
    #     # select_tokens:            torch.Size([744, 39, 512])
    #     # cap_select_tokens_all:    torch.Size([744, 39, 512])
    #     select_tokens = select_tokens.reshape(B_v * num_captions, tokens_num, -1)
    #     cap_select_tokens_all = cap_select_tokens_all.reshape(B_v * num_captions, tokens_num, -1)

    #     # cls & EOS token are also included in x_select_tokens
    #     # text_aware_features:      torch.Size([744, 39, 512])
    #     text_aware_features = self.visual_extraction(select_tokens, cap_select_tokens_all)
        
    #     # Pool features for this camera
    #     # (B_v, dimension)
    #     # vision_token:             torch.Size([744, 512])
    #     vision_token = self.vision_poolings(text_aware_features)
        
    #     # reshape back to (B_v, num_captions, dimension)
    #     # vision_token: torch.Size([24, 31, 512])
    #     vision_token = vision_token.view(B_v, num_captions, -1)

    #     return vision_token


    def forward(self, img_embs, cap_embs, cap_lens=None):

        # 要求
        #   输入的图像嵌入形状为 (B_v, L_v, C)
        #   输入的标题嵌入形状为 (B_v, C_t, L_t, C) : C_t 为构造字幕的数量 = 正字幕 + 负字幕
        B_v, L_v, C = img_embs.shape
        # torch.Size([batch_size, patches_num, dimension]) -> torch.Size([24, 39, 512])
        select_tokens = img_embs
        
        # 标准化图像令牌嵌入 
        select_tokens = F.normalize(select_tokens, dim=-1)

        # 标准化标题令牌嵌入: torch.Size([batch_size x (num_caps + batch_size - 1), tokens_num, dimension]) -> torch.Size([744, 15, 512])
        cap_select_tokens_all = F.normalize(cap_embs, dim=-1)

        # 重塑标题选择令牌以分离批次和标题数量
        num_captions = int(cap_select_tokens_all.size(0) / B_v)         # num_captions: 31
        patches_num = select_tokens.size(1)                             # patches_num: 39
        tokens_num = cap_select_tokens_all.size(1)                      # tokens_num: 15
        # [24, 31, 39, 512]
        cap_select_tokens_all = cap_select_tokens_all.view(B_v, num_captions, tokens_num, C)
        
        # 扩充图像选择令牌以匹配标题数量
        # [batch_size, num_caps, patches_num, dimension]
        select_tokens = select_tokens.unsqueeze(1).expand(-1, num_captions, -1, -1)
        # select_tokens:            torch.Size([batch_size x (num_caps + batch_size - 1), patches_num, dimension])
        select_tokens = select_tokens.reshape(B_v * num_captions, patches_num, -1)
        # cap_select_tokens_all:    torch.Size([batch_size x (num_caps + batch_size - 1), tokens_num, dimension])
        cap_select_tokens_all = cap_select_tokens_all.reshape(B_v * num_captions, tokens_num, -1)

        # cls & EOS token are also included in x_select_tokens
        # text_aware_features:      torch.Size([batch_size x (num_caps + batch_size - 1), tokens_num, dimension])
        text_aware_features = self.visual_extraction(select_tokens, cap_select_tokens_all)
        
        # Pool features for this camera
        # (B_v, dimension)
        # vision_token:             torch.Size([744, 512])
        vision_token = self.vision_poolings(text_aware_features)
        
        # reshape back to (B_v, num_captions, dimension)
        # vision_token: torch.Size([24, 31, 512])
        vision_token = vision_token.view(B_v, num_captions, -1)

        return vision_token










    # def forward(self, img_embs, cap_embs, cap_lens):

    #     B_v, L_v, C = img_embs.shape
    
    #     # feature normalization
    #     # (B_v, L_v, C)
    #     img_embs_norm = F.normalize(img_embs, dim=-1)
    #     # (B_t, L_t, C)
    #     cap_embs_norm = F.normalize(cap_embs, dim=-1)

    #     self.has_cls_token = False if is_sqr(img_embs.shape[1]) else True

    #     #  whether it exists [cls] token
    #     if self.has_cls_token:
    #         # (B_v, 1, C)
    #         img_cls_emb = img_embs[:, 0:1, :]
    #         img_cls_emb_norm = img_embs_norm[:, 0:1, :]
    #         img_spatial_embs = img_embs[:, 1:, :]
    #         img_spatial_embs_norm = img_embs_norm[:, 1:, :]
    #     else:
    #         img_spatial_embs = img_embs
    #         img_spatial_embs_norm = img_embs_norm

    #     # compute self-attention 
    #     with torch.no_grad():
    #         # (B_v, L_v, C) ->  (B_v, 1, C)
    #         img_spatial_glo_norm = F.normalize(img_spatial_embs.mean(dim=1, keepdim=True), dim=-1)
    #         # (B_v, L_v, C) -> (B_v, L_v)
    #         img_spatial_self_attention = (img_spatial_glo_norm * img_spatial_embs_norm).sum(dim=-1)

    #     improve_sims = []
    #     score_mask_all = []

    #     # Introduce text information
    #     # process each text separately
    #     for i in range(len(cap_lens)):

    #         n_word = cap_lens[i]                  
    #         # (L_t, C)
    #         cap_i = cap_embs[i, :n_word, :]
    
    #         # (B_v, L_t, C)
    #         cap_i_expand = cap_embs_norm[i, :n_word, :].unsqueeze(0).repeat(B_v, 1, 1)

    #         ## compute cross-attention
    #         with torch.no_grad():               
    #             # (L_t, C) -> (1, C) -> (1, 1, C)
    #             cap_i_glo = F.normalize(cap_i.mean(0, keepdim=True).unsqueeze(0), dim=-1)
    #             # (B_v, L_v, C) -> (B_v, L_v)
    #             img_spatial_cap_i_attention = (cap_i_glo * img_spatial_embs_norm).sum(dim=-1)

    #         # selection
    #         select_tokens, extra_token, score_mask = self.sparse_net(tokens=img_spatial_embs, 
    #                                                                  attention_x=img_spatial_self_attention, 
    #                                                                 attention_y=img_spatial_cap_i_attention,
    #                                                                 )

    #         # aggregation
    #         aggr_tokens = self.aggr_net(select_tokens)
    #         # aggr_tokens = select_tokens

    #         # add fusion token
    #         keep_spatial_tokens = torch.cat([aggr_tokens, extra_token], dim=1)

    #         # add [cls] token
    #         if self.has_cls_token:
    #             select_tokens = torch.cat((img_cls_emb, keep_spatial_tokens), dim=1)
    #         else:
    #             select_tokens = keep_spatial_tokens

    #         # patch normalization
    #         select_tokens = F.normalize(select_tokens, dim=-1)

    #         # image-text similarity
    #         # (B_v, 1)
    #         sim_one_text = mask_xattn_one_text(img_embs=select_tokens, 
    #                                            cap_i_expand=cap_i_expand, 
    #                                            )
            
    #         improve_sims.append(sim_one_text)
    #         score_mask_all.append(score_mask)

    #     # (B_v, B_t)
    #     improve_sims = torch.cat(improve_sims, dim=1)
    #     score_mask_all = torch.stack(score_mask_all, dim=0)

    #     if self.training:
    #         return improve_sims, score_mask_all
    #     else:
    #         return improve_sims
