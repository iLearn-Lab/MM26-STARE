# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

import logging
from functools import partial
from typing import Optional, Tuple

import torch
from torch import nn

from dinov3.layers import SelfAttentionBlock, SwiGLUFFN
from dinov3.models.vision_transformer import init_weights_vit
from dinov3.utils import named_apply

logger = logging.getLogger("dinov3")


class VisionHead(nn.Module):
    def __init__(
        self,
        input_dim: int,
        embed_dim: int,
        num_heads: int,
        num_blocks: int,
        blocks_drop_path: float,
        use_class_token: bool,
        use_patch_tokens: bool,
        use_linear_projection: bool,
    ):
        super().__init__()
        block_list = [nn.Identity()]
        self.ln_final = nn.Identity()
        if num_blocks > 0:
            block_list = [
                SelfAttentionBlock(
                    input_dim,
                    num_heads,
                    ffn_layer=partial(SwiGLUFFN, align_to=64),
                    init_values=1e-5,
                    drop_path=blocks_drop_path,
                )
                for _ in range(num_blocks)
            ]
            self.ln_final = nn.LayerNorm(input_dim)
        self.blocks = nn.ModuleList(block_list)
        self.num_blocks = num_blocks
        multiplier = 2 if use_class_token and use_patch_tokens else 1
        self.linear_projection = nn.Identity()
        if multiplier * input_dim != embed_dim or use_linear_projection:
            logger.info(
                f"Vision Tower: Using a linear projection from {input_dim} to {embed_dim}"
            )
            assert embed_dim % multiplier == 0, (
                f"Expects {embed_dim} to be divisible by {multiplier}"
            )
            self.linear_projection = nn.Linear(
                input_dim, embed_dim // multiplier, bias=False
            )

    def init_weights(self):
        if self.num_blocks > 0:
            for i in range(self.num_blocks):
                block = self.blocks[i]
                named_apply(init_weights_vit, block)
            self.ln_final.reset_parameters()
        if isinstance(self.linear_projection, nn.Linear):
            nn.init.normal_(
                self.linear_projection.weight,
                std=self.linear_projection.in_features**-0.5,
            )

    def forward(self, image_tokens: torch.Tensor) -> torch.Tensor:
        # FIXME(cijose) ROPE embeddings are not used in DINOv2, refactor to use it in the future
        for block in self.blocks:
            image_tokens = block(image_tokens)
        image_tokens = self.ln_final(image_tokens)
        return self.linear_projection(image_tokens)


class VisionTower(nn.Module):
    def __init__(
        self,
        backbone: nn.Module,
        freeze_backbone: bool,
        embed_dim: int,
        num_head_blocks: int,
        head_blocks_block_drop_path: float,
        use_class_token: bool,
        use_patch_tokens: bool,
        patch_token_layer: int,
        patch_tokens_pooler_type: str,
        use_linear_projection: bool,
        aggr_layer: Optional[nn.Module] = None,
    ):
        super().__init__()
        self.backbone = backbone
        self.freeze_backbone = freeze_backbone
        self.use_class_token = use_class_token
        self.use_patch_tokens = use_patch_tokens
        self.patch_token_layer = patch_token_layer
        self.patch_tokens_pooler_type = patch_tokens_pooler_type
        self.num_register_tokens = 0
        if hasattr(self.backbone, "num_register_tokens"):
            self.num_register_tokens = self.backbone.num_register_tokens
        elif hasattr(self.backbone, "n_storage_tokens"):
            self.num_register_tokens = self.backbone.n_storage_tokens
        backbone_out_dim = self.backbone.embed_dim
        logger.info(f"Visual backbone embedding dimension: {backbone_out_dim}")
        self.head = VisionHead(
            backbone_out_dim,
            embed_dim,
            self.backbone.num_heads,
            num_head_blocks,
            head_blocks_block_drop_path,
            use_class_token,
            use_patch_tokens,
            use_linear_projection,
        )
        
        self.aggr_layer = aggr_layer

    def init_weights(self):
        # self.backbone.init_weights()
        self.head.init_weights()
        if self.aggr_layer is not None:
            self.aggr_layer.init_weights()

    def get_backbone_features(
        self, images: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        tokens = self.backbone.get_intermediate_layers(
            images,
            n=self.patch_token_layer,
            return_class_token=True,
            return_extra_tokens=True,
        )
        class_token = tokens[-1][1]
        patch_tokens = tokens[0][0]
        register_tokens = tokens[0][2]
        return class_token, patch_tokens, register_tokens

    def get_class_and_patch_tokens(
        self, images: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        class_token, patch_tokens, register_tokens = self.get_backbone_features(images)
        # torch.Size([batch_size, vision_dim]), torch.Size([batch_size, patch_num, vision_dim]), torch.Size([batch_size, register_num, vision_dim])
        if self.aggr_layer is not None:
            patch_tokens = self.aggr_layer(patch_tokens)     # return : torch.Size([batch_size, keeped_patches, vision_dim])
        # torch.Size([batch_size, cls_token + keeped_patches + register_tokens, newsion_dim])
        print("aggr_tokens dtype 0:",torch.cat([class_token.unsqueeze(1), register_tokens, patch_tokens], dim=1).dtype)
        image_tokens = self.head(
            torch.cat([class_token.unsqueeze(1), register_tokens, patch_tokens], dim=1)
        )
        return (
            image_tokens[:, 0],
            image_tokens[:, self.num_register_tokens + 1 :],
            patch_tokens,
        )
    
    def get_class_and_patch_tokens_v2(
        self, images: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        class_token, patch_tokens, register_tokens = self.get_backbone_features(images)

        if self.aggr_layer is not None:
            aggr_tokens = self.aggr_layer(patch_tokens)
            aggr_tokens = torch.cat([class_token.unsqueeze(1), register_tokens, aggr_tokens], dim=1)
        else:
            aggr_tokens = torch.cat([class_token.unsqueeze(1), register_tokens, patch_tokens], dim=1)
        
        image_tokens = self.head(aggr_tokens)

        return (
            image_tokens[:, 0],
            image_tokens[:, self.num_register_tokens + 1 :],
            patch_tokens,
        )


        # aggr_tokens = torch.cat([class_token.unsqueeze(1), register_tokens, patch_tokens], dim=1)
        # # torch.Size([batch_size, vision_dim]), torch.Size([batch_size, patch_num, vision_dim]), torch.Size([batch_size, register_num, vision_dim])
        # if self.aggr_layer is not None:
        #     aggr_tokens = self.aggr_layer(aggr_tokens)     # return : torch.Size([batch_size, keeped_patches, vision_dim])
        # # torch.Size([batch_size, cls_token + keeped_patches + register_tokens, newsion_dim])
        # image_tokens = self.head(aggr_tokens)
        # return (
        #     image_tokens[:, 0],
        #     image_tokens[:, self.num_register_tokens + 1 :],
        #     patch_tokens,
        # )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        # torch.Size([1, 512]), torch.Size([1, 196, 512]), torch.Size([1, 196, 768])
        class_token, patch_tokens, backbone_patch_tokens = (
            self.get_class_and_patch_tokens_v2(images)
        )
        features = []
        # count = 0
        # if self.use_class_token:
        #     features = class_token
        #     count += 1
        
        # if self.use_patch_tokens:
        #     if self.patch_tokens_pooler_type == "mean":
        #         features += torch.mean(patch_tokens, dim=1)
        #         count += 1
        #     elif self.patch_tokens_pooler_type == "max":
        #         features += torch.max(patch_tokens, dim=1).values
        #         count += 1
        #     else:
        #         raise ValueError(
        #             f"Unknown patch tokens pooler type: {self.patch_tokens_pooler_type}"
        #         )

        # return features/count, patch_tokens, backbone_patch_tokens
    
        if self.use_class_token:
            features.append(class_token)
        if self.use_patch_tokens:
            if self.patch_tokens_pooler_type == "mean":
                features.append(torch.mean(patch_tokens, dim=1))
            elif self.patch_tokens_pooler_type == "max":
                features.append(torch.max(patch_tokens, dim=1).values)
            else:
                raise ValueError(
                    f"Unknown patch tokens pooler type: {self.patch_tokens_pooler_type}"
                )
        return torch.cat(features, dim=-1), patch_tokens, backbone_patch_tokens


def build_vision_model(
    embed_dim: int,
    backbone_model_config: str,
    freeze_backbone: bool,
    num_head_blocks: int,
    blocks_drop_path: float,
    use_class_token: bool,
    use_patch_tokens: bool,
    patch_token_layer: int,
    patch_tokens_pooler_type: str,
    use_linear_projection: bool,
    backbone: Optional[nn.Module] = None,
    aggr_layer: Optional[nn.Module] = None,
):
    if backbone is None:
        if backbone_model_config is not None:
            from omegaconf import OmegaConf

            from dinov3.models import build_model_from_cfg as build_vision_backbone

            cfg = OmegaConf.load(backbone_model_config)
            backbone, _ = build_vision_backbone(cfg, only_teacher=True)
        else:
            raise RuntimeError(
                "Failed to create, vision backbone, either backbone or backbone_model_config should be not None"
            )
    return VisionTower(
        backbone,
        freeze_backbone,
        embed_dim,
        num_head_blocks,
        blocks_drop_path,
        use_class_token,
        use_patch_tokens,
        patch_token_layer,
        patch_tokens_pooler_type,
        use_linear_projection,
        aggr_layer
    )
