""" CLIP Model

Adapted from https://github.com/openai/CLIP. Originally MIT License, Copyright (c) 2021 OpenAI.
"""
import os
import copy
import logging
import math
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple, Union, OrderedDict, List, Callable
from torchvision.transforms import Compose, Resize, CenterCrop, ToTensor, Normalize
import hashlib
import urllib
import warnings
from tqdm import tqdm
from PIL import Image
try:
    from torchvision.transforms import InterpolationMode
    BICUBIC = InterpolationMode.BICUBIC
except ImportError:
    BICUBIC = Image.BICUBIC
    
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint
from functools import partial

from open_clip.hf_model import HFTextEncoder
from open_clip.modified_resnet import ModifiedResNet
from open_clip.timm_model import TimmModel
from torch import nn
from .transformer import LayerNormFp32, LayerNorm, QuickGELU, Attention, VisionTransformer, TextTransformer,\
    text_global_pool, \
    PureAttentionPoolingBlock, VisionPostProcess, TextPostProcess, CrossSparseAggrNet_v2, TokenAggregation, TokenFFN

from open_clip.utils import to_2tuple
from open_clip import CLIP

from dinov3.hub.backbones import dinov3_vits16, dinov3_vits16plus, dinov3_vitb16, dinov3_vit7b16, dinov3_vith16plus, dinov3_vitl16, dinov3_vitl16plus, Weights as BackboneWeights, convert_path_or_url_to_url
from dinov3.hub.utils import DINOV3_BASE_URL
from dinov3.eval.text.text_tower import build_text_model
from dinov3.eval.text.vision_tower import build_vision_model
from dinov3.layers import CausalSelfAttentionBlock
from enum import Enum
import logging
logger = logging.getLogger("dinov3")

@dataclass
class DINOTxtConfig:
    embed_dim: int
    vision_backbone_config: str | None = None
    text_backbone_config: str | None = None
    vision_backbone_pretrained_weights: str | None = None
    text_backbone_pretrained_weights: str | None = None
    vision_model_freeze_backbone: bool = True
    vision_model_train_img_size: int = 224
    vision_model_use_class_token: bool = True
    vision_model_use_patch_tokens: bool = False
    vision_model_num_head_blocks: int = 0
    vision_model_head_blocks_drop_path: float = 0.3
    vision_model_use_linear_projection: bool = False
    vision_model_patch_tokens_pooler_type: str = "mean"
    vision_model_patch_token_layer: int = 1  # which layer to take patch tokens from
    # 1 - last layer, 2 - second last layer, etc.
    text_model_freeze_backbone: bool = False
    text_model_num_head_blocks: int = 0
    text_model_head_blocks_is_causal: bool = False
    text_model_head_blocks_drop_prob: float = 0.0
    text_model_tokens_pooler_type: str = "first"
    text_model_use_linear_projection: bool = False
    text_vocab_path_or_url: Optional[str] = None
    init_logit_scale: float = math.log(1 / 0.07)
    init_logit_bias: Optional[float] = None
    freeze_logit_scale: bool = False
    # 映射层参数 
    sparse_ratio: float = 0.5
    aggr_ratio: float = 0.2
    # vision patch tokens num
    num_patches: int = 196
    # text tokens num
    num_tokens: int = 77
    # num_readouts for attention pooling
    num_readouts: int = 4
    # Output dimension for text pooling layer
    text_pooling_output_dim: int = 128
    # Output dimension for vision pooling layer (combined value for all cameras)
    vision_pooling_output_dim: int = 512
    # Number of attention heads in pooling layers
    pooling_heads: int = 8
    # Number of pooling layers
    pooling_layers: int = 2
    # Number of transformer layers in the model
    transformer_layers: int = 8
    # Number of attention heads in transformer layers
    transformer_heads: int = 8
    # Hidden dimension size in transformer layers
    transformer_dim: int = 768
    # Transformer expansion factor more consistent with paper
    transformer_expansion_factor: int = 1
    # attention dropout probability
    attention_probs_dropout_prob : int = 0.0
    # dropout probability
    hidden_dropout_prob : int = 0.0
    # only true text token are used for attention pooling 
    pool_true_text : bool = False


@dataclass
class CLIPVisionCfg:
    layers: Union[Tuple[int, int, int, int], int] = 12
    width: int = 768
    head_width: int = 64
    mlp_ratio: float = 4.0
    patch_size: int = 16
    image_size: Union[Tuple[int, int], int] = 224

    ls_init_value: Optional[float] = None  # layer scale initial value
    patch_dropout: float = 0.  # what fraction of patches to dropout during training (0 would mean disabled and no patches dropped) - 0.5 to 0.75 recommended in the paper for optimal results
    attentional_pool: bool = False  # whether to use attentional pooler in the last embedding layer (overrides pool_type)
    attn_pooler_queries: int = 256  # n_queries for attentional pooler
    attn_pooler_heads: int = 8  # n heads for attentional_pooling
    no_ln_pre: bool = False  # disable pre transformer LayerNorm
    pos_embed_type: str = 'learnable'
    final_ln_after_pool: bool = False  # apply final LayerNorm after pooling
    pool_type: str = 'tok'
    output_tokens: bool = False
    act_kwargs: Optional[dict] = None
    norm_kwargs: Optional[dict] = None

    timm_model_name: Optional[str] = None  # a valid model name overrides layers, width, patch_size
    timm_model_pretrained: bool = False  # use (imagenet) pretrained weights for named model
    timm_pool: str = 'avg'  # feature pooling for timm model ('abs_attn', 'rot_attn', 'avg', '')
    timm_proj: str = 'linear'  # linear projection for timm model output ('linear', 'mlp', '')
    timm_proj_bias: bool = False  # enable bias final projection
    timm_drop: float = 0.  # head dropout
    timm_drop_path: Optional[float] = None  # backbone stochastic depth


@dataclass
class CLIPTextCfg:
    context_length: int = 248
    vocab_size: int = 49408
    hf_tokenizer_name: Optional[str] = None
    tokenizer_kwargs: Optional[dict] = None

    width: int = 512
    heads: int = 8
    layers: int = 12
    mlp_ratio: float = 4.0
    ls_init_value: Optional[float] = None  # layer scale initial value
    embed_cls: bool = False
    pad_id: int = 0
    no_causal_mask: bool = False  # disable causal masking
    final_ln_after_pool: bool = False  # apply final LayerNorm after pooling
    pool_type: str = 'argmax'
    proj_bias: bool = False
    output_tokens: bool = False
    act_kwargs: dict = None
    norm_kwargs: dict = None

    # HuggingFace specific text tower config
    hf_model_name: Optional[str] = None
    hf_model_pretrained: bool = True
    hf_proj_type: str = 'mlp'
    hf_pooler_type: str = 'mean_pooler'  # attentional pooling for HF models



def _build_text_tower(
        embed_dim: int,
        text_cfg: CLIPTextCfg,
        quick_gelu: bool = False,
        cast_dtype: Optional[torch.dtype] = None,
        text_con_pooling: bool = False
):
    if isinstance(text_cfg, dict):
        text_cfg = CLIPTextCfg(**text_cfg)

    if text_cfg.hf_model_name:
        text = HFTextEncoder(
            text_cfg.hf_model_name,
            output_dim=embed_dim,
            proj_type=text_cfg.hf_proj_type,
            pooler_type=text_cfg.hf_pooler_type,
            pretrained=text_cfg.hf_model_pretrained,
            output_tokens=text_cfg.output_tokens,
        )
    else:
        act_layer = QuickGELU if quick_gelu else nn.GELU
        norm_layer = LayerNormFp32 if cast_dtype in (torch.float16, torch.bfloat16) else LayerNorm
        if text_cfg.norm_kwargs:
            norm_layer = partial(norm_layer, **text_cfg.norm_kwargs)
        if text_cfg.act_kwargs is not None:
            act_layer = partial(act_layer, **text_cfg.act_kwargs)

        text = TextTransformer(
            context_length=text_cfg.context_length,
            vocab_size=text_cfg.vocab_size,
            width=text_cfg.width,
            heads=text_cfg.heads,
            layers=text_cfg.layers,
            mlp_ratio=text_cfg.mlp_ratio,
            ls_init_value=text_cfg.ls_init_value,
            output_dim=embed_dim,
            embed_cls=text_cfg.embed_cls,
            no_causal_mask=text_cfg.no_causal_mask,
            pad_id=text_cfg.pad_id,
            pool_type=text_cfg.pool_type,
            proj_bias=text_cfg.proj_bias,
            output_tokens=text_cfg.output_tokens,
            act_layer=act_layer,
            norm_layer=norm_layer
        )
    return text
    
    
    
class DINOTxtWeights(Enum):
    LVTD2300M = "LVTD2300M"


class TextHead(nn.Module):
    def __init__(
        self,
        input_dim: int,
        embed_dim: int,
        num_heads: int,
        num_blocks: int,
        block_drop_prob: float,
        is_causal: bool,
        use_linear_projection: bool,
    ):
        super().__init__()
        block_list = [nn.Identity()]
        self.ln_final = nn.Identity()
        if num_blocks > 0:
            logger.info(f"Adding {num_blocks} text tower transformer head blocks")
            block_list = [
                CausalSelfAttentionBlock(
                    dim=input_dim,
                    num_heads=num_heads,
                    is_causal=is_causal,
                    dropout_prob=block_drop_prob,
                )
                for _ in range(num_blocks)
            ]
            self.ln_final = nn.LayerNorm(input_dim)
        self.blocks = nn.ModuleList(block_list)
        self.num_blocks = num_blocks
        self.linear_projection = nn.Identity()
        if input_dim != embed_dim or use_linear_projection:
            logger.info(
                f"Text tower : Using a linear projection from {input_dim} to {embed_dim}"
            )
            self.linear_projection = nn.Linear(input_dim, embed_dim, bias=False)

    def init_weights(self):
        if self.num_blocks > 0:
            for i in range(self.num_blocks):
                self.blocks[i].init_weights()
            self.ln_final.reset_parameters()
        if isinstance(self.linear_projection, nn.Linear):
            nn.init.normal_(
                self.linear_projection.weight,
                std=self.linear_projection.in_features**-0.5,
            )

    def forward(self, text_tokens: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            text_tokens = block(text_tokens)
        text_tokens = self.ln_final(text_tokens)
        return self.linear_projection(text_tokens)
    

class StarMLP(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        width_factor: int ,
        intermediate_dim: Optional[int] = None,
        activation: Optional[Callable] = None,
    ):
        super().__init__()
        self.f1 = nn.Linear(input_dim, width_factor * input_dim)
        self.f2 = nn.Linear(input_dim, width_factor * input_dim)
        self.act = activation  # 传入的激活函数
        self.g = nn.Linear(width_factor * input_dim, output_dim)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        x1, x2 = self.f1(hidden_states), self.f2(hidden_states)
        x1 = torch.clamp(x1, min=-1e3, max=1e3)
        x2 = torch.clamp(x2, min=-1e3, max=1e3)
        if self.act:
            x = self.act(x1) * x2
        else:
            x = x1 * x2
        x = self.g(x)

        assert not torch.isnan(x).any(), "Output contains NaN"
        assert not torch.isinf(x).any(), "Output contains infinite values"

        return x
    
# v2
class SwiGLU(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(SwiGLU, self).__init__()
        self.linear1 = nn.Linear(input_dim, output_dim)
        self.linear2 = nn.Linear(input_dim, output_dim)

    def forward(self, x):
        return self.linear1(x) * F.silu(self.linear2(x))

class SiglipMLP(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        intermediate_dim: Optional[int] = None,
    ):
        super().__init__()
        intermediate_dim = intermediate_dim if intermediate_dim is not None else 4*input_dim
        self.proj = nn.Sequential(
            nn.Linear(input_dim, intermediate_dim),
            nn.GELU(),
            nn.Linear(intermediate_dim, output_dim),
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return  self.proj(hidden_states)
    

class AlignmentLayer(nn.Module):
    def __init__(
        self,
        vision_dimesion: int,
        text_dimension: int = None,
        target_dimension: int = 1024,
        linear_type: str = "star",
        cast_dtype: Optional[torch.dtype] = None,
        logit_scale: float = 10.0,
        logit_bias: float = -10.0,
        only_vision: bool = False,
        width_factor: int = 8,
    ):
        super(AlignmentLayer, self).__init__()
        assert only_vision or text_dimension is not None, "text_dimension must be provided if only_vision is False"

        self.cast_dtype = cast_dtype
        self.linear_type = linear_type
        if linear_type == "star":
            LinearLayer = partial(StarMLP, width_factor=width_factor, activation=nn.ReLU6())
        elif linear_type == "mlp":
            LinearLayer = SiglipMLP
        else:
            LinearLayer = nn.Linear

        self.vision_mapping_network = LinearLayer(
            vision_dimesion, target_dimension
        )
        self.vision_layer_norm = nn.LayerNorm(vision_dimesion)

        if not only_vision:
            self.text_mapping_network = LinearLayer(
                text_dimension, target_dimension
            )
            self.text_layer_norm = nn.LayerNorm(text_dimension)

        self.logit_scale = nn.Parameter(torch.randn(1))
        self.logit_bias = nn.Parameter(torch.randn(1))
        self._initialize_weights(logit_scale, logit_bias)

    def _initialize_weights(self, scale: float, bias: float):

        for module in self.modules():
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    torch.nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                torch.nn.init.ones_(module.weight)
                torch.nn.init.zeros_(module.bias)

        # Initialize logit_scale and logit_bias
        logit_scale_init = torch.log(torch.tensor(scale))                           
        self.logit_scale.data.fill_(logit_scale_init)
        self.logit_bias.data.fill_(torch.tensor(bias))
    
    @property
    def get_logit_scale(self):
        return self.logit_scale.exp()
    
    @property
    def get_logit_bias(self):
        return self.logit_bias
     
    def forward(self, image_features=None, text_features=None, extra_text_features=None, compute_logits=False):

        if image_features is None and text_features is None:
            raise ValueError(
                "At least one of image_features and text_features should be provided."
            )
        if image_features is not None:
            image_features = image_features.to(self.cast_dtype)
            image_features = self.vision_layer_norm(image_features)
            image_features = self.vision_mapping_network(image_features)
        else:
            image_features = None

        if text_features is not None:
            text_features = text_features.to(self.cast_dtype)
            text_features = self.text_layer_norm(text_features)
            text_features = self.text_mapping_network(text_features)
        else:
            text_features = None

        if extra_text_features is not None:
            extra_text_features = extra_text_features.to(self.cast_dtype) 
            extra_text_features = self.text_layer_norm(extra_text_features)
            extra_text_features = self.text_mapping_network(extra_text_features)
        else: 
            extra_text_features = None

        if compute_logits and image_features is not None and text_features is not None and image_features.nelement() > 0 and text_features.nelement() > 0:
            logits_per_text = (
                torch.matmul(
                    F.normalize(text_features, dim=-1),
                    F.normalize(image_features, dim=-1).t(),
                )
                * self.logit_scale.exp()
                + self.logit_bias
            )
        else:
            logits_per_text = None

        return {
            "image_features": image_features,
            "text_features": text_features,
            "extra_text_features": extra_text_features,
            "logits_per_text": logits_per_text,
            "logit_scale": self.logit_scale.exp(),
            "logit_bias": self.logit_bias
        }
    

class DINOTxt(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        model_config: DINOTxtConfig,
        pretrained: bool = True,
        backbone_weights: Union[BackboneWeights, str] = BackboneWeights.LVD1689M,
        vision_cfg: CLIPVisionCfg = None,
        text_cfg: CLIPTextCfg = None,
        quick_gelu: bool = False,
        init_logit_scale: float = np.log(1 / 0.07),
        init_logit_bias: Optional[float] = None,
        cast_dtype: Optional[torch.dtype] = None,
        output_dict: bool = False,
        load_from_clip: bool = True
    ):
        super().__init__()
        self.model_config = model_config
        self.load_from_clip = load_from_clip
        self.output_dict = output_dict


        # 定义视觉/文本 投影层 超参数
        self.sparse_ratio = model_config.sparse_ratio if hasattr(model_config, 'sparse_ratio') else 0.5
        self.aggr_ratio = model_config.aggr_ratio if hasattr(model_config, 'aggr_ratio') else 0.4
        self.num_patches = model_config.num_patches if hasattr(model_config, 'num_patches') else 196
        self.num_tokens = text_cfg.context_length if hasattr(text_cfg, 'context_length') else 77
        self.vision_dim = vision_cfg.width if hasattr(vision_cfg, 'width') else 768
        self.text_dim = text_cfg.width if hasattr(text_cfg, 'width') else 512

        # 映射后的text/vision token数
        self.keeped_patches = int(self.num_patches * self.aggr_ratio * self.sparse_ratio)  # aggr & default
        self.keeped_tokens =  int(self.num_tokens * self.aggr_ratio * self.sparse_ratio / 2)   # aggr & default

        # 映射层参数
        # aggr_net= TokenAggregation(dim=self.vision_dim, keeped_patches=self.keeped_patches)
        # aggr_net= TokenFFN(dim=self.vision_dim, keeped_patches=self.keeped_patches)
        # self.cap_aggr_net = TokenAggregation(dim=self.text_dim, keeped_patches=self.keeped_tokens)


        # 不就是一个注意力层吗
        # sentence-level [CLS] token
        self.visual_proj = PureAttentionPoolingBlock(context_dim=embed_dim)
        # token-level tokens (Ours)
        # self.visual_proj = CrossSparseAggrNet_v2(model_config)


        # 加载权重后的 dino_v3 结构，冻结
        # vision_backbone = dinov3_vitl16(pretrained=pretrained, weights=backbone_weights)
        vision_backbone = dinov3_vitb16(pretrained=pretrained, weights=backbone_weights)
        
        # ← 关键：冻结 backbone
        for p in vision_backbone.parameters():
            p.requires_grad = False
        vision_backbone.eval()  # ViT 基本是 LN，无运行均值/方差，但 eval 可避免意外dropout

        # 套一个 head net，可学习的
        self.visual = build_vision_model(
            model_config.embed_dim,
            model_config.vision_backbone_config,
            model_config.vision_model_freeze_backbone,
            model_config.vision_model_num_head_blocks,
            model_config.vision_model_head_blocks_drop_path,
            model_config.vision_model_use_class_token,
            model_config.vision_model_use_patch_tokens,
            model_config.vision_model_patch_token_layer,
            model_config.vision_model_patch_tokens_pooler_type,
            model_config.vision_model_use_linear_projection,
            backbone=vision_backbone,
            # aggr_layer=aggr_net,
        )

        # 可学习的 文本编码器
        text = _build_text_tower(embed_dim, text_cfg, quick_gelu, cast_dtype, text_con_pooling=True)
        self.transformer = text.transformer
        self.context_length = text.context_length               # 77
        self.vocab_size = text.vocab_size                       # 49408
        self.token_embedding = text.token_embedding             # 512


        if load_from_clip == False:
            self.positional_embedding = nn.Parameter(torch.empty(248, text.width))
            self.positional_embedding_res = nn.Parameter(torch.empty(248, text.width))
            self.context_length = 248
            self.register_buffer('attn_mask', self.build_attention_mask(), persistent=False)
            self.mask1 = torch.zeros([248, 1])
            self.mask1[:20, :] = 1
            self.mask2 = torch.zeros([248, 1])
            self.mask2[20:, :] = 1

        else:
            self.positional_embedding = text.positional_embedding
            self.register_buffer('attn_mask', text.attn_mask, persistent=False)

        self.ln_final = text.ln_final
        # self.text_pool_type = text.pool_type
        self.text_pool_type = model_config.text_model_tokens_pooler_type if hasattr(model_config, 'text_model_tokens_pooler_type') else text.pool_type
        # self.register_buffer('attn_mask', text.attn_mask, persistent=False)

        self.logit_scale = nn.Parameter(torch.ones([]) * init_logit_scale)
        if init_logit_bias is not None:
            self.logit_bias = nn.Parameter(torch.ones([]) * init_logit_bias)
        else:
            self.logit_bias = None


        # if model_config.freeze_logit_scale:
        # self.logit_scale.requires_grad = False

        self.head = TextHead(
            text.width,
            embed_dim,
            text.heads,
            model_config.text_model_num_head_blocks,
            model_config.text_model_head_blocks_drop_prob,
            model_config.text_model_head_blocks_is_causal,
            model_config.text_model_use_linear_projection,
        )

        self.image_post_cls = VisionPostProcess(context_dim=model_config.embed_dim,         # 2048
                                            output_dim=embed_dim,                       # 512
                                            normalize_final=False,
                                            skip_ln=True)
        
        self.image_post_patch = VisionPostProcess(context_dim=model_config.embed_dim // 2,         # 2048
                                            output_dim=embed_dim,                       # 512
                                            normalize_final=False,
                                            skip_ln=True)
        
        self.text_post = TextPostProcess(context_dim=text.width,                        # 512
                                         output_dim=embed_dim,
                                         normalize_final=False,
                                         skip_ln=True)
        
        self.text_projection = None


        # linear_type = "star"
        # width_factor = 4
        # self.vlhead = AlignmentLayer(
        #     vision_dimesion = embed_dim,
        #     text_dimension = embed_dim,
        #     target_dimension = embed_dim,
        #     linear_type = linear_type,
        #     cast_dtype = cast_dtype,
        #     width_factor = width_factor,
        # )  


        self.init_weights()


    def init_weights(self):
        torch.nn.init.constant(self.logit_scale, self.model_config.init_logit_scale)
        self.visual.init_weights()
        self.head.init_weights()
        self.image_post_cls.init_weights()
        self.image_post_patch.init_weights()
        self.text_post.init_weights()

        self.cap_aggr_net.init_weights()
        # self.visual_proj.init_weights()

        # self.visual_proj.init_weights()
        proj_std = (self.transformer.width ** -0.5) * ((2 * self.transformer.layers) ** -0.5)
        attn_std = self.transformer.width ** -0.5
        fc_std = (2 * self.transformer.width) ** -0.5
        for block in self.transformer.resblocks:
            nn.init.normal_(block.attn.in_proj_weight, std=attn_std)
            nn.init.normal_(block.attn.out_proj.weight, std=proj_std)
            nn.init.normal_(block.mlp.c_fc.weight, std=fc_std)
            nn.init.normal_(block.mlp.c_proj.weight, std=proj_std)

        if self.text_projection is not None:
            nn.init.normal_(self.text_projection, std=self.transformer.width ** -0.5)
    

    
    def build_attention_mask(self):
        # lazily create causal attention mask, with full attention between the vision tokens
        # pytorch uses additive attention mask; fill with -inf
        mask = torch.empty(248, 248)
        mask.fill_(float("-inf"))
        mask.triu_(1)  # zero out the lower diagonal
        return mask
    

    def encode_image_with_patch_tokens(
        self,
        image: torch.Tensor,
        normalize: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # CLS token, patch tokens after adapter, backbone patch tokens after dino v3
        features, patch_tokens, backbone_patch_tokens = self.visual(image)
        return (
            F.normalize(features, dim=-1) if normalize else features,
            patch_tokens,
            backbone_patch_tokens,
        )

    def encode_image(
        self,
        image: torch.Tensor,
        normalize: bool = False,
    ) -> torch.Tensor:
        global_image_token, local_image_tokens, backbone_patch_tokens = self.visual(image)
        
        return global_image_token, local_image_tokens

    def extract_mean_pooling_features(self, text, x):
        """
        利用text tensor提取平均池化特征（排除EOS和padding）
        
        Args:
            text: token ids张量 (batch, seq_len)
            x: transformer输出特征 (batch, seq_len, hidden_dim)
        
        Returns:
            pooled_features: (batch, hidden_dim)
        """
        # 方法1: 利用EOS位置推断有效长度
        eos_indices = text.argmax(dim=-1)  # (batch,) - EOS的位置
        
        # 创建有效token的掩码
        # 假设序列格式: [SOS, token1, token2, ..., tokenN, EOS, PAD, PAD, ...]
        batch_size, seq_len = text.shape
        
        # 创建位置索引
        positions = torch.arange(seq_len, device=text.device).unsqueeze(0)  # (1, seq_len)
        eos_indices_expanded = eos_indices.unsqueeze(1)  # (batch, 1)
        
        # 有效位置: 大于0（排除SOS）且小于EOS位置
        valid_mask = (positions > 0) & (positions < eos_indices_expanded)  # (batch, seq_len)
        
        # 扩展维度以匹配特征维度
        valid_mask = valid_mask.unsqueeze(-1).float()  # (batch, seq_len, 1)
        
        # 计算有效token数量
        valid_count = torch.clamp(valid_mask.sum(dim=1), min=1)  # (batch, 1)
        
        # 平均池化
        pooled = (x * valid_mask).sum(dim=1) / valid_count  # (batch, hidden_dim)
        
        return pooled


    def encode_text(self, text, normalize: bool = False, return_tokens: bool = True):
        # txt_dim: 77       length_text: torch.Size([192, 77])
        txt_dim = text.shape[-1]
        
        length_text = text.view(-1, txt_dim)
        # lengths = torch.Size([192]) <= 77
        length = torch.tensor([torch.nonzero(length_text[i]).size(0) for i in range(length_text.shape[0])], device=text.device)

        cast_dtype = self.transformer.get_cast_dtype()
        # torch.Size([24, 248])
        text = text.view(-1, txt_dim)  # (B*K, 77)
        # torch.Size([24, 248, 512])
        x = self.token_embedding(text).to(cast_dtype)  # [batch_size, n_ctx, d_model]

        if self.load_from_clip == False:
            x = x + (self.positional_embedding.to(x.device) * self.mask1.to(x.device)).to(device=x.device, dtype=cast_dtype) + (self.positional_embedding_res.to(x.device) * self.mask2.to(x.device)).to(device=x.device, dtype=cast_dtype) 
        else:
            x = x + self.positional_embedding.to(cast_dtype)
        # torch.Size([24, 248, 512])
        x = self.transformer(x, attn_mask=self.attn_mask)
        
        # 添加映射层
        if self.cap_aggr_net is not None:
            cap_select_tokens_all = []
            for i in range(len(length)):
                # 排除最后一个令牌（可能是EOS令牌）
                n_word = length[i] - 1          
                # 第i个标题的嵌入
                # (1, L_t, C) = torch.Size([1, 25, 512])
                cap_i = x[i, :n_word, :].unsqueeze(0)
                # caption aggregation, 使用标题聚合网络聚合标题令牌
                # 只处理 text tokens
                # (1, L_t, C) -> (1, keep, 512)
                cap_select_tokens = self.cap_aggr_net(cap_i)
                cap_select_tokens = torch.cat((cap_select_tokens, x[i, n_word:n_word+1, :].unsqueeze(0)), dim=1)
                cap_select_tokens_all.append(cap_select_tokens)
            
            x = torch.cat(cap_select_tokens_all, dim=0)
            

            # # 截取到最小长度
            # EOS_token = x[torch.arange(x.shape[0]), text.argmax(dim=-1)]
            # min_len = int(min(length).item()) - 1  # 减1是为了排除最后一个token（如EOS）
            # min_len = max(1, min_len)  # 确保至少保留1个token
            # cap = x[:, :min_len, :]  # torch.Size([B*K, min_len, 512])
            # cap_select_tokens = self.cap_aggr_net(cap)
            # x = torch.cat((cap_select_tokens, EOS_token.unsqueeze(1)), dim=1)
            


        x = self.ln_final(x)  # [B*K, n_ctx, transformer.width]
        # torch.Size([24, 248, 512])
        # 注意力层
        x = self.head(x)
        
        # torch.Size([24, 512]) , torch.Size([24, 248, 512])
        # 
        global_text_token, local_text_tokens = text_global_pool(x, text, self.text_pool_type)  # (B*K, L, D)
        if self.text_projection is not None:
            if isinstance(self.text_projection, nn.Linear):
                global_text_token = self.text_projection(global_text_token)  # (B*K, N) as queries
                local_text_tokens = self.text_projection(local_text_tokens)
            else:
                global_text_token = global_text_token @ self.text_projection
                local_text_tokens = local_text_tokens @ self.text_projection

        return global_text_token, local_text_tokens
    

    def get_logits(
        self, image: torch.Tensor, text: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        text_features = self.encode_text(text, normalize=True)
        image_features = self.encode_image(image, normalize=True)
        image_logits = self.logit_scale.exp() * image_features @ text_features.T
        text_logits = image_logits.T
        return image_logits, text_logits

    
    def forward(
            self,
            image: Optional[torch.Tensor] = None,
            text: Optional[torch.Tensor] = None,
    ):  
        # torch.Size([24, 1024]) torch.Size([24, 196, 512])
        global_image_token, local_image_tokens = self.encode_image(image)

        # torch.Size([192, 512])    torch.Size([192, 77, 512])
        global_text_token, local_text_tokens = self.encode_text(text)

        # torch.Size([192, 512])    torch.Size([192, 77, 512])
        global_text_token, local_text_tokens = self.text_post(global_text_token), self.text_post(local_text_tokens)
        
        # torch.Size([24, 512])     torch.Size([24, 196, 512])
        global_image_token, local_image_tokens = self.image_post_cls(global_image_token), self.image_post_patch(local_image_tokens)

        out_dict = {
            "image_features": global_image_token,   # shape: [24, 512]
            "image_tokens": local_image_tokens,     # shape: [24, 196, 512]
            "text_features": global_text_token,     # shape: [192, 512]
            "text_tokens": local_text_tokens,       # shape: [192, 77, 512]
            "logit_scale": self.logit_scale.exp(),
            "visual_proj": self.visual_proj,
            'logit_bias':self.logit_bias,
            'cap_lens':None                      # shape: [192]
        }

        if self.logit_bias is not None:
            out_dict['logit_bias'] = self.logit_bias
        return out_dict




def _convert_image_to_rgb(image):
    return image.convert("RGB")


def _transform(n_px):
    return Compose([
        Resize(n_px, interpolation=BICUBIC),
        CenterCrop(n_px),
        _convert_image_to_rgb,
        ToTensor(),
        Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
    ])



def convert_weights(model: nn.Module):
    """Convert applicable model parameters to fp16"""

    def _convert_weights_to_fp16(l):
        if isinstance(l, (nn.Conv1d, nn.Conv2d, nn.Linear)):
            l.weight.data = l.weight.data.half()
            if l.bias is not None:
                l.bias.data = l.bias.data.half()

        if isinstance(l, nn.MultiheadAttention):
            for attr in [*[f"{s}_proj_weight" for s in ["in", "q", "k", "v"]], "in_proj_bias", "bias_k", "bias_v"]:
                tensor = getattr(l, attr)
                if tensor is not None:
                    tensor.data = tensor.data.half()

        for name in ["text_projection", "proj"]:
            if hasattr(l, name):
                attr = getattr(l, name)
                if attr is not None:
                    attr.data = attr.data.half()

    model.apply(_convert_weights_to_fp16)


def build_model(state_dict: dict, 
                load_from_clip: bool, 
                quick_gelu=True,
                cast_dtype=torch.float16,):
    
    # vit = "visual_proj" in state_dict

    # if vit:
    vision_width = state_dict["visual.conv1.weight"].shape[0]
    vision_layers = len([k for k in state_dict.keys() if k.startswith("visual.") and k.endswith(".attn.in_proj_weight")])
    vision_patch_size = state_dict["visual.conv1.weight"].shape[-1]
    grid_size = round((state_dict["visual.positional_embedding"].shape[0] - 1) ** 0.5)
    image_resolution = vision_patch_size * grid_size
    image_size = vision_patch_size * grid_size
    # else:
    #     counts: list = [len(set(k.split(".")[2] for k in state_dict if k.startswith(f"visual.layer{b}"))) for b in [1, 2, 3, 4]]
    #     vision_layers = tuple(counts)
    #     vision_width = state_dict["visual.layer1.0.conv1.weight"].shape[0]
    #     output_width = round((state_dict["visual.attnpool.positional_embedding"].shape[0] - 1) ** 0.5)
    #     vision_patch_size = None
    #     assert output_width ** 2 + 1 == state_dict["visual.attnpool.positional_embedding"].shape[0]
    #     image_resolution = output_width * 32
        # image_size = output_width * 32
    
    # embed_dim = state_dict["text_projection"].shape[1]
    embed_dim = 512
    context_length = state_dict["positional_embedding"].shape[0]
    vocab_size = state_dict["token_embedding.weight"].shape[0]
    transformer_width = state_dict["ln_final.weight"].shape[0]
    transformer_heads = transformer_width // 64
    transformer_layers = len(set(k.split(".")[2] for k in state_dict if k.startswith("transformer.resblocks")))

    vision_cfg = CLIPVisionCfg(
        layers=vision_layers,
        width=vision_width,
        patch_size=vision_patch_size,
        image_size=image_size,
    )
    text_cfg = CLIPTextCfg(
        context_length=context_length,
        vocab_size=vocab_size,
        width=transformer_width,
        heads=transformer_heads,
        layers=transformer_layers,
    )

    model = FLAIR(
        embed_dim,
        vision_cfg=vision_cfg,
        text_cfg=text_cfg,
        quick_gelu=quick_gelu,  # OpenAI models were trained with QuickGELU
        cast_dtype=cast_dtype, load_from_clip=load_from_clip
    )

    for key in ["input_resolution", "context_length", "vocab_size"]:
        if key in state_dict:
            del state_dict[key]

    convert_weights(model)
    model.load_state_dict(state_dict, strict=False)
    return model.eval()



def load_from_clip(model_path: str, device: Union[str, torch.device] = "cuda" if torch.cuda.is_available() else "cpu", jit: bool = False, download_root: str = None):
    """Load from CLIP model for fine-tuning 

    Parameters
    ----------
    name : str
        A model name listed by `clip.available_models()`, or the path to a model checkpoint containing the state_dict

    device : Union[str, torch.device]
        The device to put the loaded model

    jit : bool
        Whether to load the optimized JIT model or more hackable non-JIT model (default).

    download_root: str
        path to download the model files; by default, it uses "~/.cache/clip"

    Returns
    -------
    model : torch.nn.Module
        The CLIP model

    preprocess : Callable[[PIL.Image], torch.Tensor]
        A torchvision transform that converts a PIL image into a tensor that the returned model can take as its input
    """

    _MODELS = {
    "RN50": "https://openaipublic.azureedge.net/clip/models/afeb0e10f9e5a86da6080e35cf09123aca3b358a0c3e3b6c78a7b63bc04b6762/RN50.pt",
    "RN101": "https://openaipublic.azureedge.net/clip/models/8fa8567bab74a42d41c5915025a8e4538c3bdbe8804a470a72f30b0d94fab599/RN101.pt",
    "RN50x4": "https://openaipublic.azureedge.net/clip/models/7e526bd135e493cef0776de27d5f42653e6b4c8bf9e0f653bb11773263205fdd/RN50x4.pt",
    "RN50x16": "https://openaipublic.azureedge.net/clip/models/52378b407f34354e150460fe41077663dd5b39c54cd0bfd2b27167a4a06ec9aa/RN50x16.pt",
    "RN50x64": "https://openaipublic.azureedge.net/clip/models/be1cfb55d75a9666199fb2206c106743da0f6468c9d327f3e0d0a543a9919d9c/RN50x64.pt",
    "ViT-B/32": "https://openaipublic.azureedge.net/clip/models/40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af/ViT-B-32.pt",
    "ViT-B/16": "https://openaipublic.azureedge.net/clip/models/5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f/ViT-B-16.pt",
    "ViT-L/14": "https://openaipublic.azureedge.net/clip/models/b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836/ViT-L-14.pt",
    "ViT-L/14@336px": "https://openaipublic.azureedge.net/clip/models/3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02/ViT-L-14-336px.pt",
    }

    def available_models() -> List[str]:
        """Returns the names of available CLIP models"""
        return list(_MODELS.keys())

    def _download(url: str, root: str):
        os.makedirs(root, exist_ok=True)
        filename = os.path.basename(url)

        expected_sha256 = url.split("/")[-2]
        download_target = os.path.join(root, filename)

        if os.path.exists(download_target) and not os.path.isfile(download_target):
            raise RuntimeError(f"{download_target} exists and is not a regular file")

        if os.path.isfile(download_target):
            if hashlib.sha256(open(download_target, "rb").read()).hexdigest() == expected_sha256:
                return download_target
            else:
                warnings.warn(f"{download_target} exists, but the SHA256 checksum does not match; re-downloading the file")

        with urllib.request.urlopen(url) as source, open(download_target, "wb") as output:
            with tqdm(total=int(source.info().get("Content-Length")), ncols=80, unit='iB', unit_scale=True, unit_divisor=1024) as loop:
                while True:
                    buffer = source.read(8192)
                    if not buffer:
                        break

                    output.write(buffer)
                    loop.update(len(buffer))

        if hashlib.sha256(open(download_target, "rb").read()).hexdigest() != expected_sha256:
            raise RuntimeError("Model has been downloaded but the SHA256 checksum does not not match")

        return download_target

    # with open(model_path, 'rb') as opened_file:
    #     try:
    #         # loading JIT archive
    #         model = torch.jit.load(opened_file, map_location=device if jit else "cpu").eval()
    #         state_dict = None
    #     except RuntimeError:
    #         # loading saved state dict
    #         if jit:
    #             warnings.warn(f"File {model_path} is not a JIT archive. Loading as a state dict instead")
    #             jit = False
    
    state_dict = torch.load(model_path, map_location="cpu", weights_only=False)

    if 'state_dict' in state_dict:
        state_dict = state_dict['state_dict']
    
    # 去掉 module. 前缀
    new_state_dict = OrderedDict()
    for k, v in state_dict.items():
        new_key = k.replace("module.", "") if k.startswith("module.") else k
        new_state_dict[new_key] = v

    model = build_model(new_state_dict, load_from_clip = True).to(device)
        
    positional_embedding_pre = model.positional_embedding.type(model.positional_embedding.dtype)
    
    # length 77 or 78 ?
    length, dim = positional_embedding_pre.shape
    keep_len = 20
    posisitonal_embedding_new = torch.zeros([4*length-3*keep_len, dim], dtype=model.positional_embedding.dtype)
    for i in range(keep_len):
        posisitonal_embedding_new[i] = positional_embedding_pre[i]
    for i in range(length-1-keep_len):
        posisitonal_embedding_new[4*i + keep_len] = positional_embedding_pre[i + keep_len]
        posisitonal_embedding_new[4*i + 1 + keep_len] = 3*positional_embedding_pre[i + keep_len]/4 + 1*positional_embedding_pre[i+1+keep_len]/4
        posisitonal_embedding_new[4*i + 2+keep_len] = 2*positional_embedding_pre[i+keep_len]/4 + 2*positional_embedding_pre[i+1+keep_len]/4
        posisitonal_embedding_new[4*i + 3+keep_len] = 1*positional_embedding_pre[i+keep_len]/4 + 3*positional_embedding_pre[i+1+keep_len]/4

    posisitonal_embedding_new[4*length -3*keep_len - 4] = positional_embedding_pre[length-1] + 0*(positional_embedding_pre[length-1] - positional_embedding_pre[length-2])/4
    posisitonal_embedding_new[4*length -3*keep_len - 3] = positional_embedding_pre[length-1] + 1*(positional_embedding_pre[length-1] - positional_embedding_pre[length-2])/4
    posisitonal_embedding_new[4*length -3*keep_len - 2] = positional_embedding_pre[length-1] + 2*(positional_embedding_pre[length-1] - positional_embedding_pre[length-2])/4
    posisitonal_embedding_new[4*length -3*keep_len - 1] = positional_embedding_pre[length-1] + 3*(positional_embedding_pre[length-1] - positional_embedding_pre[length-2])/4
            
    positional_embedding_res = posisitonal_embedding_new.clone()
            
    model.positional_embedding = nn.Parameter(posisitonal_embedding_new, requires_grad=False)
    model.positional_embedding_res = nn.Parameter(positional_embedding_res, requires_grad=True)

    model.attn_mask = model.build_attention_mask()
    if str(device) == "cpu":
        model.float()
    return model, _transform(model.visual.image_size)
