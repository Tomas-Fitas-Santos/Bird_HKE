"""Structurally supervised HRNet + context, with landmark-token GAU and SimCC.

The restricted GAU and ScaleNorm follow the self-attention, no positional
encoding / no relative bias, bias-free path of OpenMMLab MMPose RTMCCBlock:
https://github.com/open-mmlab/mmpose/blob/759b39c13fea6ba094afc1fa932f51dc1b11cbf9/mmpose/models/utils/rtmcc_block.py
Copyright (c) OpenMMLab. All rights reserved. Apache-2.0.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .common.pose_hrnet import PoseHighResolutionNet


class ScaleNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.scale = dim ** -0.5
        self.eps = eps
        self.g = nn.Parameter(torch.ones(1))

    def forward(self, x):
        # FP32 normalization under autocast; preserve the reference formula.
        norm = torch.linalg.vector_norm(x.float(), dim=-1, keepdim=True)
        return (x.float() / (norm * self.scale).clamp_min(self.eps) * self.g).to(x.dtype)


class LandmarkProjection(nn.Module):
    """Separate landmark maps, followed by shared per-landmark projection."""
    def __init__(self, channels, grid, joints, dim):
        super().__init__()
        self.grid = tuple(grid)
        area = self.grid[0] * self.grid[1]
        self.maps = nn.Conv2d(channels, joints, 3, padding=1)
        self.norm = ScaleNorm(area)
        self.project = nn.Linear(area, dim, bias=False)

    def forward(self, feature):
        if tuple(feature.shape[-2:]) != self.grid:
            raise ValueError(f'Unexpected feature grid {feature.shape[-2:]}; expected {self.grid}')
        return self.project(self.norm(self.maps(feature).flatten(2)))


class LandmarkGAU(nn.Module):
    """RTMCC self-GAU with a trainable residual scale and squared-ReLU kernel."""
    def __init__(self, dim=256, s=128, expansion=2):
        super().__init__()
        self.s = s
        self.e = dim * expansion
        self.norm = ScaleNorm(dim)
        self.uv = nn.Linear(dim, 2 * self.e + s, bias=False)
        self.o = nn.Linear(self.e, dim, bias=False)
        self.gamma = nn.Parameter(torch.rand(2, s))
        self.beta = nn.Parameter(torch.rand(2, s))
        self.res_scale = nn.Parameter(torch.ones(dim))
        nn.init.xavier_uniform_(self.uv.weight)

    def forward(self, x):
        u, v, base = F.silu(self.uv(self.norm(x))).split([self.e, self.e, self.s], dim=-1)
        q, k = (base.unsqueeze(2) * self.gamma[None, None] + self.beta).unbind(2)
        kernel = F.relu(torch.bmm(q, k.transpose(1, 2)) / math.sqrt(self.s)).square()
        return x * self.res_scale + self.o(u * torch.bmm(kernel, v))


class StructuredHead(nn.Module):
    """Four local tokens, four optional global tokens and separate aux heads."""
    def __init__(self, local_channels, local_grid, global_channels, global_grid,
                 joints=4, dim=256, s=128, expansion=2, input_size=(256, 256),
                 split=2.0):
        super().__init__()
        self.joints = joints
        self.local_projection = LandmarkProjection(local_channels, local_grid, joints, dim)
        self.local_aux = nn.Linear(dim, 2)
        self.global_projection = None
        if global_channels is not None:
            self.global_projection = LandmarkProjection(global_channels, global_grid, joints, dim)
            # A common bias would cancel in all signed pairwise displacements.
            self.global_aux = nn.Linear(dim, 2, bias=False)
        self.gau = LandmarkGAU(dim, s, expansion)
        self.simcc_x = nn.Linear(dim, round(input_size[0] * split), bias=False)
        self.simcc_y = nn.Linear(dim, round(input_size[1] * split), bias=False)

    def forward(self, local_feature, global_feature=None, return_tokens=False):
        local = self.local_projection(local_feature)
        if self.global_projection is not None:
            global_tokens = self.global_projection(global_feature)
            fused = self.gau(torch.cat([local, global_tokens], dim=1))[:, :self.joints]
        else:
            fused = self.gau(local)
        output = {'simcc_x': self.simcc_x(fused), 'simcc_y': self.simcc_y(fused)}
        if self.training:
            if self.local_aux is None:
                raise RuntimeError('Deployment-only model cannot be used for training')
            output['local_xy'] = self.local_aux(local)
            if self.global_projection is not None:
                output['global_xy'] = self.global_aux(global_tokens)
            if return_tokens:
                output['local_tokens'] = local
                if self.global_projection is not None:
                    output['global_tokens'] = global_tokens
        return output


class StructuredBirdPose(PoseHighResolutionNet):
    """Shared raw conv1 stem, HRNet feature path, native global spatial features."""
    def __init__(self, cfg, is_train=False, **kwargs):
        spec = cfg.MODEL.STRUCTURED
        if (cfg.MODEL.NUM_JOINTS != 4 or tuple(cfg.MODEL.IMAGE_SIZE) != (256, 256)
                or cfg.MODEL.TARGET_TYPE != 'simcc' or cfg.UNCERTAINTY.ENABLED):
            raise ValueError('Structured models require four joints, 256x256, SimCC and no UQ')
        if cfg.MODEL.PRETRAINED:
            raise ValueError('Structured architectures are trained from scratch')
        if spec.VARIANT not in ('local', 'cg', 'sum', 'vit', 'vision'):
            raise ValueError(f'Unknown structured variant {spec.VARIANT}')
        if (spec.LOCAL_WEIGHT < 0 or spec.STRUCT_WEIGHT < 0
                or spec.SIMCC_SPLIT <= 0 or spec.SIMCC_SIGMA <= 0
                or spec.SMOOTH_L1_BETA <= 0):
            raise ValueError('Invalid structured supervision configuration')
        super().__init__(cfg, **kwargs)
        local_channels = self.final_layer.in_channels
        del self.final_layer
        # Apply the original HRNet initialization only to the HRNet path.
        # Leave Mamba's specialized state-space initialization intact.
        if is_train and cfg.MODEL.INIT_WEIGHTS:
            super().init_weights('')
        self.variant = spec.VARIANT
        self.context = None
        global_channels = global_grid = None
        if self.variant in ('cg', 'sum'):
            from .HR_Mamba.mamba import get_pure_mamba
            global_channels = spec.PURE_EMBED_DIM
            global_grid = (32, 32)
            self.context = get_pure_mamba(
                img_size=128, patch_size=4, in_chans=64, embed_dim=global_channels,
                depth=1, fuse='concat_gate' if self.variant == 'cg' else 'sum',
                directions='UDLR',
            )
        elif self.variant == 'vit':
            from .HR_MambaVit.mamba_vit import MambaViT
            global_channels, global_grid = 768, (32, 32)
            self.context = MambaViT(img_size=128, patch_size=4, in_chans=64,
                                    embed_dim=768, depth=2, num_heads=12,
                                    mlp_ratio=4.0, drop_rate=0.0, attn_drop_rate=0.0,
                                    drop_path_rate=0.2, pos_embed_type='sincos')
        elif self.variant == 'vision':
            from .HR_MambaVision.mamba_vision import MambaVision
            adapter = MambaVision(img_size=128, patch_size=4, in_chans=64,
                                  embed_dim=1024, mamba_variant='T', pretrained=False)
            # Use native final-stage feature map, not the legacy 1x1
            # projection or bicubic upsampling. T has output stride 32.
            self.context = adapter.mv
            global_channels = int(self.context.norm.weight.numel())
            global_grid = (4, 4)
        self.head = StructuredHead(
            local_channels, (64, 64), global_channels, global_grid,
            joints=4, dim=spec.TOKEN_DIM, s=spec.ATTENTION_DIM,
            expansion=spec.EXPANSION, input_size=cfg.MODEL.IMAGE_SIZE,
            split=spec.SIMCC_SPLIT,
        )
        self.training_only_parameters = sum(p.numel() for name, p in self.named_parameters()
                                            if name.startswith(('head.local_aux.', 'head.global_aux.')))

    def strip_auxiliary_for_deployment(self):
        """Call only after loading a full training/EMA checkpoint."""
        if self.training:
            raise RuntimeError('Switch to eval before removing training-only heads')
        self.head.local_aux = None
        if hasattr(self.head, 'global_aux'):
            self.head.global_aux = None
        self.training_only_parameters = 0

    def _local(self, stem):
        x = self.relu(self.bn1(stem))
        x = self.layer1(self.relu(self.bn2(self.conv2(x))))
        y = self.stage2([t(x) if t is not None else x for t in self.transition1])
        y = self.stage3([t(y[-1]) if t is not None else y[i]
                         for i, t in enumerate(self.transition2)])
        y = self.stage4([t(y[-1]) if t is not None else y[i]
                         for i, t in enumerate(self.transition3)])
        return y[0]

    def _global(self, stem):
        if self.variant == 'vision':
            feat = self.context.patch_embed(stem)
            for level in self.context.levels:
                feat = level(feat)
            return self.context.norm(feat)
        return self.context(stem)

    def forward(self, x, return_tokens=False):
        stem = self.conv1(x)
        global_feature = None if self.context is None else self._global(stem)
        return self.head(self._local(stem), global_feature, return_tokens=return_tokens)
