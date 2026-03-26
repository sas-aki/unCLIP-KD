"""
Model architectures for unCLIP-KD.
Includes PreAct-SE-ResNet18, ViT-Small, AlexNet, ConvNetV3, and MobileNetV2.
All models share a common interface with an embedding projection head
for CLIP representation distillation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from functools import partial


# --------------------------------------------------------------------------
# Squeeze-and-Excitation (SE) Block
# --------------------------------------------------------------------------
class SELayer(nn.Module):
    """
    Squeeze-and-Excitation block.
    Adaptively recalibrates channel-wise feature responses.
    """
    def __init__(self, channel, reduction=16):
        super(SELayer, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)


# --------------------------------------------------------------------------
# Pre-Activation SE BasicBlock (ResNetV2 + SE)
# --------------------------------------------------------------------------
class PreActSEBasicBlock(nn.Module):
    """
    Pre-Activation BasicBlock with Squeeze-and-Excitation.
    Order: BatchNorm -> ReLU -> Conv -> ...
    """
    expansion = 1

    def __init__(self, in_planes, planes, stride=1, reduction=16):
        super(PreActSEBasicBlock, self).__init__()
        self.bn1 = nn.BatchNorm2d(in_planes)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)

        self.bn2 = nn.BatchNorm2d(planes)
        self.relu2 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)

        self.se = SELayer(planes, reduction)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion * planes, kernel_size=1, stride=stride, bias=False)
            )

    def forward(self, x):
        out = self.relu1(self.bn1(x))
        shortcut = self.shortcut(out)
        out = self.conv1(out)
        out = self.conv2(self.relu2(self.bn2(out)))
        out = self.se(out)
        out += shortcut
        return out


# --------------------------------------------------------------------------
# ResNet (Pre-Activation SE-ResNet for 224x224 input)
# --------------------------------------------------------------------------
class ResNet(nn.Module):
    """
    ResNet architecture adapted for large image sizes (224x224).
    Includes an embedding projection head for CLIP distillation.
    """
    def __init__(self, block, num_blocks, num_classes=10, reduction=16, embedding_dim=1024):
        super(ResNet, self).__init__()
        self.in_planes = 64

        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=1, reduction=reduction)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2, reduction=reduction)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2, reduction=reduction)
        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=2, reduction=reduction)

        self.bn_final = nn.BatchNorm2d(512 * block.expansion)
        self.relu_final = nn.ReLU(inplace=True)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        # Projection head: maps backbone features to target embedding dimension
        self.embedding_projector = nn.Linear(512 * block.expansion, embedding_dim)
        # Classification head
        self.linear = nn.Linear(512 * block.expansion, num_classes)

    def _make_layer(self, block, planes, num_blocks, stride, reduction):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(block(self.in_planes, planes, stride=s, reduction=reduction))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x, return_features=False):
        features = []

        out = self.relu(self.bn1(self.conv1(x)))
        out = self.maxpool(out)

        out = self.layer1(out); features.append(out)
        out = self.layer2(out); features.append(out)
        out = self.layer3(out); features.append(out)
        out = self.layer4(out); features.append(out)

        out = self.relu_final(self.bn_final(out))
        out = self.avgpool(out)
        pooled_features = out.view(out.size(0), -1)

        # Embedding for CLIP distillation loss
        embedding_vec = self.embedding_projector(pooled_features)
        features.append(embedding_vec)

        # Classification output
        final_out = self.linear(pooled_features)

        if return_features:
            return final_out, features

        return final_out


def PreActSEResNet18(num_classes=10, reduction=16, embedding_dim=1024):
    """Pre-Activation SE-ResNet-18 for 224x224 input."""
    return ResNet(PreActSEBasicBlock, [2, 2, 2, 2],
                  num_classes=num_classes, reduction=reduction, embedding_dim=embedding_dim)


# --------------------------------------------------------------------------
# ViT Components (DropPath, MLP, Attention, Encoder)
# --------------------------------------------------------------------------

def drop_path(x, drop_prob: float = 0., training: bool = False):
    """Drop Path (Stochastic Depth) per sample."""
    if drop_prob == 0. or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()
    output = x.div(keep_prob) * random_tensor
    return output


class DropPath(nn.Module):
    """Drop Path (Stochastic Depth) wrapper module."""
    def __init__(self, drop_prob=None):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)


class Mlp(nn.Module):
    """MLP (Feed-Forward) block for ViT."""
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class MultiHeadSelfAttention(nn.Module):
    """Multi-Head Self-Attention block."""
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, D = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, D // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, D)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class TransformerEncoder(nn.Module):
    """Transformer Encoder block (Pre-Norm)."""
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop=0., attn_drop=0.,
                 drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = MultiHeadSelfAttention(
            dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

    def forward(self, x):
        x = x + self.drop_path(self.attn(self.norm1(x)))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class PatchEmbedding(nn.Module):
    """Patch embedding: (B, C, H, W) -> (B, N, D)."""
    def __init__(self, img_size=224, patch_size=16, in_chans=3, embed_dim=768):
        super().__init__()
        self.img_size = (img_size, img_size)
        self.patch_size = (patch_size, patch_size)
        self.num_patches = (self.img_size[1] // self.patch_size[1]) * (self.img_size[0] // self.patch_size[0])
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        x = self.proj(x)
        x = x.flatten(2).transpose(1, 2)
        return x


# --------------------------------------------------------------------------
# Vision Transformer (ViT)
# --------------------------------------------------------------------------
class VisionTransformer(nn.Module):
    """
    Vision Transformer (ViT).
    Designed with the same interface as ResNet for compatibility.
    """
    def __init__(self, img_size=224, patch_size=16, in_chans=3,
                 num_classes=10, embedding_dim=1024,
                 embed_dim=768, depth=12, num_heads=12, mlp_ratio=4.,
                 qkv_bias=True, qk_scale=None, drop_rate=0., attn_drop_rate=0.,
                 drop_path_rate=0., norm_layer=nn.LayerNorm):
        super().__init__()
        self.num_classes = num_classes
        self.vit_embed_dim = embed_dim
        self.target_embed_dim = embedding_dim

        self.patch_embed = PatchEmbedding(
            img_size=img_size, patch_size=patch_size, in_chans=in_chans, embed_dim=embed_dim)
        num_patches = self.patch_embed.num_patches

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.pos_drop = nn.Dropout(p=drop_rate)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        self.blocks = nn.ModuleList([
            TransformerEncoder(
                dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, qk_scale=qk_scale,
                drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[i], norm_layer=norm_layer)
            for i in range(depth)])
        self.norm = norm_layer(embed_dim)

        # Projection head for CLIP distillation
        self.embedding_projector = nn.Linear(embed_dim, self.target_embed_dim)
        # Classification head
        self.linear = nn.Linear(embed_dim, num_classes)

        nn.init.trunc_normal_(self.pos_embed, std=.02)
        nn.init.trunc_normal_(self.cls_token, std=.02)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, x, return_features=False):
        B = x.shape[0]
        features = []

        x = self.patch_embed(x)
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.pos_embed
        x = self.pos_drop(x)

        for blk in self.blocks:
            x = blk(x)

        x = self.norm(x)
        cls_token_features = x[:, 0]

        embedding_vec = self.embedding_projector(cls_token_features)
        final_out = self.linear(cls_token_features)

        if return_features:
            features.append(embedding_vec)
            return final_out, features

        return final_out


def ViT_Small_Patch16_224(num_classes=10, reduction=16, embedding_dim=1024):
    """
    ViT-Small-Patch16 (224x224).
    Config: embed_dim=384, depth=12, num_heads=6, mlp_ratio=4.0
    """
    return VisionTransformer(
        img_size=224, patch_size=16,
        embed_dim=384, depth=12, num_heads=6, mlp_ratio=4.,
        qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-6),
        num_classes=num_classes, embedding_dim=embedding_dim
    )


# --------------------------------------------------------------------------
# AlexNet
# --------------------------------------------------------------------------
class AlexNet(nn.Module):
    """AlexNet architecture with embedding projection head."""
    def __init__(self, num_classes=10, embedding_dim=1024):
        super(AlexNet, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=11, stride=4, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.Conv2d(64, 192, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.Conv2d(192, 384, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(384, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.flatten_dim = 256 * 6 * 6

        self.classifier_base = nn.Sequential(
            nn.Dropout(),
            nn.Linear(self.flatten_dim, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=True),
        )

        self.embedding_projector = nn.Linear(4096, embedding_dim)
        self.linear = nn.Linear(4096, num_classes)

    def forward(self, x, return_features=False):
        features_list = []
        x = self.features(x)
        features_list.append(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier_base(x)

        embedding_vec = self.embedding_projector(x)
        final_out = self.linear(x)

        if return_features:
            features_list.append(embedding_vec)
            return final_out, features_list

        return final_out


def AlexNet_224(num_classes=10, embedding_dim=1024):
    """AlexNet for 224x224 input."""
    return AlexNet(num_classes=num_classes, embedding_dim=embedding_dim)


# --------------------------------------------------------------------------
# ConvNetV3 (Simple ConvNet)
# --------------------------------------------------------------------------
class SimpleConvNet(nn.Module):
    """Simple 4-layer ConvNet with embedding projection head."""
    def __init__(self, num_classes=10, embedding_dim=1024):
        super(SimpleConvNet, self).__init__()

        def conv_block(in_channels, out_channels):
            return nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2)
            )

        self.block1 = conv_block(3, 64)    # 224 -> 112
        self.block2 = conv_block(64, 128)   # 112 -> 56
        self.block3 = conv_block(128, 256)  # 56 -> 28
        self.block4 = conv_block(256, 512)  # 28 -> 14

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten_dim = 512

        self.embedding_projector = nn.Linear(self.flatten_dim, embedding_dim)
        self.linear = nn.Linear(self.flatten_dim, num_classes)

    def forward(self, x, return_features=False):
        features_list = []
        x = self.block1(x); features_list.append(x)
        x = self.block2(x); features_list.append(x)
        x = self.block3(x); features_list.append(x)
        x = self.block4(x); features_list.append(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)

        embedding_vec = self.embedding_projector(x)
        final_out = self.linear(x)

        if return_features:
            features_list.append(embedding_vec)
            return final_out, features_list

        return final_out


def ConvNetV3_224(num_classes=10, embedding_dim=1024):
    """ConvNetV3 for 224x224 input."""
    return SimpleConvNet(num_classes=num_classes, embedding_dim=embedding_dim)


# --------------------------------------------------------------------------
# MobileNetV2
# --------------------------------------------------------------------------
class InvertedResidual(nn.Module):
    """MobileNetV2 Inverted Residual block."""
    def __init__(self, inp, oup, stride, expand_ratio):
        super(InvertedResidual, self).__init__()
        self.stride = stride
        assert stride in [1, 2]

        hidden_dim = int(round(inp * expand_ratio))
        self.use_res_connect = self.stride == 1 and inp == oup

        layers = []
        if expand_ratio != 1:
            # Pointwise expansion
            layers.append(nn.Conv2d(inp, hidden_dim, 1, 1, 0, bias=False))
            layers.append(nn.BatchNorm2d(hidden_dim))
            layers.append(nn.ReLU6(inplace=True))

        # Depthwise convolution
        layers.append(nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False))
        layers.append(nn.BatchNorm2d(hidden_dim))
        layers.append(nn.ReLU6(inplace=True))

        # Pointwise linear projection
        layers.append(nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False))
        layers.append(nn.BatchNorm2d(oup))

        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)


class MobileNetV2(nn.Module):
    """MobileNetV2 architecture with embedding projection head."""
    def __init__(self, num_classes=10, width_mult=1.0, embedding_dim=1024):
        super(MobileNetV2, self).__init__()
        block = InvertedResidual
        input_channel = 32
        last_channel = 1280

        # MobileNetV2 configuration: [expansion, output_channels, num_blocks, stride]
        inverted_residual_setting = [
            [1, 16, 1, 1],
            [6, 24, 2, 2],
            [6, 32, 3, 2],
            [6, 64, 4, 2],
            [6, 96, 3, 1],
            [6, 160, 3, 2],
            [6, 320, 1, 1],
        ]

        input_channel = int(input_channel * width_mult)
        self.last_channel = int(last_channel * width_mult) if width_mult > 1.0 else last_channel

        features = [nn.Sequential(
            nn.Conv2d(3, input_channel, 3, 2, 1, bias=False),
            nn.BatchNorm2d(input_channel),
            nn.ReLU6(inplace=True)
        )]

        for t, c, n, s in inverted_residual_setting:
            output_channel = int(c * width_mult)
            for i in range(n):
                stride = s if i == 0 else 1
                features.append(block(input_channel, output_channel, stride, expand_ratio=t))
                input_channel = output_channel

        features.append(nn.Sequential(
            nn.Conv2d(input_channel, self.last_channel, 1, 1, 0, bias=False),
            nn.BatchNorm2d(self.last_channel),
            nn.ReLU6(inplace=True)
        ))
        self.features = nn.Sequential(*features)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten_dim = self.last_channel

        self.embedding_projector = nn.Linear(self.flatten_dim, embedding_dim)
        self.linear = nn.Linear(self.flatten_dim, num_classes)

        # Weight initialization
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x, return_features=False):
        features_list = []
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)

        embedding_vec = self.embedding_projector(x)
        final_out = self.linear(x)

        if return_features:
            features_list.append(embedding_vec)
            return final_out, features_list

        return final_out


def MobileNetV2_224(num_classes=10, embedding_dim=1024):
    """MobileNetV2 for 224x224 input."""
    return MobileNetV2(num_classes=num_classes, width_mult=1.0, embedding_dim=embedding_dim)


if __name__ == '__main__':
    dummy_input = torch.randn(4, 3, 224, 224)

    print("--- PreAct-SE-ResNet-18 ---")
    net = PreActSEResNet18(num_classes=10, embedding_dim=1024)
    out, feats = net(dummy_input, return_features=True)
    print(f"  Classification output: {out.shape}, Embedding output: {feats[-1].shape}")
    print(f"  Parameters: {sum(p.numel() for p in net.parameters() if p.requires_grad) / 1e6:.2f}M")

    print("\n--- ViT-Small-Patch16-224 ---")
    net = ViT_Small_Patch16_224(num_classes=10, embedding_dim=1024)
    out, feats = net(dummy_input, return_features=True)
    print(f"  Classification output: {out.shape}, Embedding output: {feats[-1].shape}")
    print(f"  Parameters: {sum(p.numel() for p in net.parameters() if p.requires_grad) / 1e6:.2f}M")

    print("\n--- MobileNetV2 ---")
    net = MobileNetV2_224(num_classes=10, embedding_dim=1024)
    out, feats = net(dummy_input, return_features=True)
    print(f"  Classification output: {out.shape}, Embedding output: {feats[-1].shape}")
    print(f"  Parameters: {sum(p.numel() for p in net.parameters() if p.requires_grad) / 1e6:.2f}M")
