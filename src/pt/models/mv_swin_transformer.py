"""Multi-view Swin Transformer for paired mammographic views.

The model follows MV-Swin-T's two essential ideas: a Swin-T encoder per
view and bidirectional cross-view attention before classification. The
encoders share weights, which keeps the representation of CC and MLO views
in the same feature space.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor, cat
from torch.nn import (
    Conv2d,
    Dropout,
    LayerNorm,
    Linear,
    Module,
    ModuleList,
    Parameter,
    ReLU,
    Sequential,
)
from torch.nn.functional import normalize, pad, softmax


def _window_partition(features: Tensor, window_size: int) -> Tensor:
    batch_size, height, width, channels = features.shape
    return (
        features.reshape(
            batch_size,
            height // window_size,
            window_size,
            width // window_size,
            window_size,
            channels,
        )
        .permute(0, 1, 3, 2, 4, 5)
        .contiguous()
        .reshape(-1, window_size * window_size, channels)
    )


def _window_reverse(
    windows: Tensor,
    batch_size: int,
    height: int,
    width: int,
    window_size: int,
) -> Tensor:
    channels = windows.shape[-1]
    return (
        windows.reshape(
            batch_size,
            height // window_size,
            width // window_size,
            window_size,
            window_size,
            channels,
        )
        .permute(0, 1, 3, 2, 4, 5)
        .contiguous()
        .reshape(batch_size, height, width, channels)
    )


def _shift_mask(
    height: int,
    width: int,
    padded_height: int,
    padded_width: int,
    window_size: int,
    shift_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Tensor | None:
    region_mask: Tensor | None = None
    if shift_size:
        regions: Tensor = torch.zeros(
            (1, padded_height, padded_width, 1), device=device, dtype=torch.int64
        )
        h_slices = (
            slice(0, -window_size),
            slice(-window_size, -shift_size),
            slice(-shift_size, None),
        )
        w_slices = (
            slice(0, -window_size),
            slice(-window_size, -shift_size),
            slice(-shift_size, None),
        )
        region_id: int = 0
        for h_slice in h_slices:
            for w_slice in w_slices:
                regions[:, h_slice, w_slice, :] = region_id
                region_id += 1
        region_windows: Tensor = _window_partition(regions, window_size).squeeze(-1)
        region_mask: Tensor = region_windows.unsqueeze(1) - region_windows.unsqueeze(2)
        region_mask = region_mask.masked_fill(region_mask != 0, -100.0)
        region_mask = region_mask.masked_fill(region_mask == 0, 0.0).to(dtype)

    pad_height: int = padded_height - height
    pad_width: int = padded_width - width
    if pad_height or pad_width:
        valid: Tensor = torch.zeros(
            (1, padded_height, padded_width, 1), device=device, dtype=torch.bool
        )
        valid[:, :height, :width, :] = True
        if shift_size:
            valid = torch.roll(valid, shifts=(-shift_size, -shift_size), dims=(1, 2))
        valid_windows: Tensor = _window_partition(valid, window_size).squeeze(-1)
        padding_mask: Tensor = (
            (~valid_windows).unsqueeze(1).expand(-1, window_size * window_size, -1)
        )
        padding_mask = padding_mask.masked_fill(padding_mask, -100.0).to(dtype)
        # Correção: atribui diretamente se region_mask for None
        if region_mask is None:
            region_mask = padding_mask
        else:
            region_mask = region_mask + padding_mask

    return region_mask


class _DropPath(Module):
    def __init__(self, probability: float = 0.0) -> None:
        super().__init__()
        self.probability: float = probability

    def forward(self, inputs: Tensor) -> Tensor:
        if self.probability == 0.0 or not self.training:
            return inputs
        keep_probability: float = 1.0 - self.probability
        shape: tuple[int, ...] = (inputs.shape[0],) + (1,) * (inputs.ndim - 1)
        random_values: Tensor = keep_probability + torch.rand(
            shape, dtype=inputs.dtype, device=inputs.device
        )
        return inputs * random_values.floor() / keep_probability


class _PatchEmbedding(Module):
    def __init__(self, in_channels: int, embed_dim: int, patch_size: int) -> None:
        super().__init__()
        self.projection: Conv2d = Conv2d(
            in_channels, embed_dim, kernel_size=patch_size, stride=patch_size
        )
        self.norm: LayerNorm = LayerNorm(embed_dim)

    def forward(self, image: Tensor) -> tuple[Tensor, int, int]:
        features = self.projection(image).permute(0, 2, 3, 1).contiguous()
        batch_size, height, width, channels = features.shape
        return (
            self.norm(features.reshape(batch_size, height * width, channels)),
            height,
            width,
        )


class _WindowAttention(Module):
    """Cosine window attention with continuous relative-position bias."""

    def __init__(
        self, dim: int, num_heads: int, window_size: int, dropout: float
    ) -> None:
        super().__init__()
        if dim % num_heads:
            raise ValueError("dim must be divisible by num_heads")
        self.dim: int = dim
        self.num_heads: int = num_heads
        self.head_dim: int = dim // num_heads
        self.window_size: int = window_size
        self.qkv: Linear = Linear(dim, dim * 3, bias=False)
        self.q_bias: Tensor = Parameter(torch.zeros(dim))
        self.v_bias: Tensor = Parameter(torch.zeros(dim))
        self.logit_scale: Tensor = Parameter(
            torch.log(10 * torch.ones(num_heads, 1, 1))
        )
        self.relative_position_bias: Sequential = Sequential(
            Linear(2, 512),
            ReLU(inplace=True),
            Linear(512, num_heads, bias=False),
        )
        self.attention_dropout: Dropout = Dropout(dropout)
        self.projection: Linear = Linear(dim, dim)
        self.projection_dropout: Dropout = Dropout(dropout)

        coords: Tensor = torch.stack(
            torch.meshgrid(
                torch.arange(window_size),
                torch.arange(window_size),
                indexing="ij",
            )
        ).flatten(1)
        relative: Tensor = coords[:, :, None] - coords[:, None, :]
        relative: Tensor = relative.permute(1, 2, 0).contiguous()
        relative[:, :, 0] += window_size - 1
        relative[:, :, 1] += window_size - 1
        relative_index: Tensor = (
            relative[:, :, 0] * (2 * window_size - 1) + relative[:, :, 1]
        )
        self.register_buffer("relative_position_index", relative_index)

        relative_coords: Tensor = torch.stack(
            torch.meshgrid(
                torch.arange(-(window_size - 1), window_size),
                torch.arange(-(window_size - 1), window_size),
                indexing="ij",
            )
        ).permute(1, 2, 0)
        relative_coords = relative_coords.float() / max(window_size - 1, 1)
        relative_coords = (
            torch.sign(relative_coords)
            * torch.log2(relative_coords.abs() * 8.0 + 1.0)
            / torch.log2(torch.tensor(8.0))
        )
        self.register_buffer("relative_coords", relative_coords.reshape(-1, 2))

    def _project_qkv(self, inputs: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        bias: Tensor = cat((self.q_bias, torch.zeros_like(self.v_bias), self.v_bias))
        batch_size, token_count, _ = inputs.shape
        qkv: Tensor = torch.nn.functional.linear(inputs, self.qkv.weight, bias)
        qkv = qkv.reshape(
            batch_size, token_count, 3, self.num_heads, self.head_dim
        ).permute(2, 0, 3, 1, 4)
        return qkv[0], qkv[1], qkv[2]

    def _relative_bias(self) -> Tensor:
        bias: Tensor = self.relative_position_bias(self.relative_coords)
        bias = bias[self.relative_position_index.reshape(-1)]
        bias = bias.reshape(
            self.window_size * self.window_size,
            self.window_size * self.window_size,
            self.num_heads,
        )
        return (16.0 * torch.sigmoid(bias)).permute(2, 0, 1).contiguous()

    def _apply_mask(self, attention: Tensor, mask: Tensor | None) -> Tensor:
        if mask is None:
            return attention
        batch_windows, heads, tokens, _ = attention.shape
        num_windows = mask.shape[0]
        attention = attention.reshape(
            batch_windows // num_windows, num_windows, heads, tokens, tokens
        )
        return (attention + mask[None, :, None, :, :]).reshape(
            batch_windows, heads, tokens, tokens
        )

    def _finish(self, attention: Tensor, values: Tensor, mask: Tensor | None) -> Tensor:
        scale: Tensor = torch.clamp(
            self.logit_scale,
            max=torch.log(torch.tensor(100.0, device=self.logit_scale.device)),
        ).exp()
        attention = attention * scale + self._relative_bias().unsqueeze(0)
        attention = softmax(self._apply_mask(attention, mask), dim=-1)
        attention = self.attention_dropout(attention)
        output = (
            (attention @ values)
            .transpose(1, 2)
            .reshape(values.shape[0], values.shape[2], self.dim)
        )
        return self.projection_dropout(self.projection(output))

    def forward(self, inputs: Tensor, mask: Tensor | None = None) -> Tensor:
        query, key, value = self._project_qkv(inputs)
        similarity: Tensor = normalize(query, dim=-1) @ normalize(
            key, dim=-1
        ).transpose(-2, -1)
        return self._finish(similarity, value, mask)


class _DynamicMultiViewAttention(Module):
    """Per-view cosine attention mixed with cross-view cosine attention."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        window_size: int,
        dropout: float,
        cross_view: bool,
    ) -> None:
        super().__init__()
        self.cross_view = cross_view
        self.attn_cc = _WindowAttention(dim, num_heads, window_size, dropout)
        self.attn_mlo = _WindowAttention(dim, num_heads, window_size, dropout)
        self.head_mixer_cc = Linear(num_heads * 2, num_heads) if cross_view else None
        self.head_mixer_mlo = Linear(num_heads * 2, num_heads) if cross_view else None

    def _qkv(self, attention: _WindowAttention, inputs: Tensor) -> tuple[Tensor, ...]:
        return attention._project_qkv(inputs)

    def forward(
        self, cc: Tensor, mlo: Tensor, mask: Tensor | None
    ) -> tuple[Tensor, Tensor]:
        q_cc, k_cc, v_cc = self._qkv(self.attn_cc, cc)
        q_mlo, k_mlo, v_mlo = self._qkv(self.attn_mlo, mlo)
        same_cc: Tensor = normalize(q_cc, dim=-1) @ normalize(k_cc, dim=-1).transpose(
            -2, -1
        )
        same_mlo: Tensor = normalize(q_mlo, dim=-1) @ normalize(
            k_mlo, dim=-1
        ).transpose(-2, -1)

        if self.cross_view:
            cross_cc: Tensor = normalize(q_cc, dim=-1) @ normalize(
                k_mlo, dim=-1
            ).transpose(-2, -1)
            cross_mlo: Tensor = normalize(q_mlo, dim=-1) @ normalize(
                k_cc, dim=-1
            ).transpose(-2, -1)
            mixed_cc = self.head_mixer_cc(
                cat((same_cc, cross_cc), dim=1).permute(0, 2, 3, 1)
            ).permute(0, 3, 1, 2)
            mixed_mlo = self.head_mixer_mlo(
                cat((same_mlo, cross_mlo), dim=1).permute(0, 2, 3, 1)
            ).permute(0, 3, 1, 2)
        else:
            mixed_cc, mixed_mlo = same_cc, same_mlo

        return (
            self.attn_cc._finish(mixed_cc, v_cc, mask),
            self.attn_mlo._finish(mixed_mlo, v_mlo, mask),
        )


class _Mlp(Module):
    def __init__(self, dim: int, mlp_ratio: float, dropout: float) -> None:
        super().__init__()
        hidden_dim = int(dim * mlp_ratio)
        self.layers = Sequential(
            Linear(dim, hidden_dim),
            ReLU(),
            Dropout(dropout),
            Linear(hidden_dim, dim),
            Dropout(dropout),
        )

    def forward(self, inputs: Tensor) -> Tensor:
        return self.layers(inputs)


class _WindowStageBlock(Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        window_size: int,
        shift_size: int,
        mlp_ratio: float,
        dropout: float,
        drop_path: float,
        cross_view: bool,
    ) -> None:
        super().__init__()
        self.window_size = window_size
        self.shift_size = shift_size
        self.attention = _DynamicMultiViewAttention(
            dim, num_heads, window_size, dropout, cross_view
        )
        self.norm_attn_cc = LayerNorm(dim)
        self.norm_attn_mlo = LayerNorm(dim)
        self.norm_mlp_cc = LayerNorm(dim)
        self.norm_mlp_mlo = LayerNorm(dim)
        self.mlp_cc = _Mlp(dim, mlp_ratio, dropout)
        self.mlp_mlo = _Mlp(dim, mlp_ratio, dropout)
        self.drop_path = _DropPath(drop_path)

    def forward(
        self, cc: Tensor, mlo: Tensor, height: int, width: int
    ) -> tuple[Tensor, Tensor]:
        batch_size, _, channels = cc.shape
        padded_height = (
            (height + self.window_size - 1) // self.window_size * self.window_size
        )
        padded_width = (
            (width + self.window_size - 1) // self.window_size * self.window_size
        )
        shift_size = self.shift_size if min(height, width) > self.window_size else 0
        mask = _shift_mask(
            height,
            width,
            padded_height,
            padded_width,
            self.window_size,
            shift_size,
            cc.device,
            cc.dtype,
        )

        def attention_input(inputs: Tensor) -> Tensor:
            features = inputs.reshape(batch_size, height, width, channels)
            features = pad(
                features.permute(0, 3, 1, 2),
                (0, padded_width - width, 0, padded_height - height),
            ).permute(0, 2, 3, 1)
            if shift_size:
                features = torch.roll(
                    features,
                    shifts=(-shift_size, -shift_size),
                    dims=(1, 2),
                )
            return _window_partition(features, self.window_size)

        cc_windows = attention_input(cc)
        mlo_windows = attention_input(mlo)
        cc_attended, mlo_attended = self.attention(cc_windows, mlo_windows, mask)

        def attention_output(windows: Tensor) -> Tensor:
            features = _window_reverse(
                windows, batch_size, padded_height, padded_width, self.window_size
            )
            if shift_size:
                features = torch.roll(
                    features,
                    shifts=(shift_size, shift_size),
                    dims=(1, 2),
                )
            return features[:, :height, :width, :].reshape(
                batch_size, height * width, channels
            )

        cc = cc + self.drop_path(self.norm_attn_cc(attention_output(cc_attended)))
        mlo = mlo + self.drop_path(self.norm_attn_mlo(attention_output(mlo_attended)))
        cc = cc + self.drop_path(self.norm_mlp_cc(self.mlp_cc(cc)))
        mlo = mlo + self.drop_path(self.norm_mlp_mlo(self.mlp_mlo(mlo)))
        return cc, mlo


class _SingleViewStageBlock(Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        window_size: int,
        shift_size: int,
        mlp_ratio: float,
        dropout: float,
        drop_path: float,
    ) -> None:
        super().__init__()
        self.window_size = window_size
        self.shift_size = shift_size
        self.attention = _WindowAttention(dim, num_heads, window_size, dropout)
        self.norm_attn = LayerNorm(dim)
        self.norm_mlp = LayerNorm(dim)
        self.mlp = _Mlp(dim, mlp_ratio, dropout)
        self.drop_path = _DropPath(drop_path)

    def forward(self, inputs: Tensor, height: int, width: int) -> Tensor:
        batch_size, _, channels = inputs.shape
        window = self.window_size
        padded_height = (height + window - 1) // window * window
        padded_width = (width + window - 1) // window * window
        shift_size = self.shift_size if min(height, width) > window else 0
        features = inputs.reshape(batch_size, height, width, channels)
        features = pad(
            features.permute(0, 3, 1, 2),
            (0, padded_width - width, 0, padded_height - height),
        ).permute(0, 2, 3, 1)
        if shift_size:
            features = torch.roll(
                features, shifts=(-shift_size, -shift_size), dims=(1, 2)
            )
        windows = _window_partition(features, window)
        mask = _shift_mask(
            height,
            width,
            padded_height,
            padded_width,
            window,
            shift_size,
            inputs.device,
            inputs.dtype,
        )
        attended = self.attention(windows, mask)
        features = _window_reverse(
            attended, batch_size, padded_height, padded_width, window
        )
        if shift_size:
            features = torch.roll(
                features, shifts=(shift_size, shift_size), dims=(1, 2)
            )
        attended_tokens = features[:, :height, :width, :].reshape(
            batch_size, height * width, channels
        )
        inputs = inputs + self.drop_path(self.norm_attn(attended_tokens))
        return inputs + self.drop_path(self.norm_mlp(self.mlp(inputs)))


class _PatchMerging(Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.reduction = Linear(dim * 4, dim * 2, bias=False)
        self.norm = LayerNorm(dim * 2)

    def forward(
        self, inputs: Tensor, height: int, width: int
    ) -> tuple[Tensor, int, int]:
        batch_size, _, channels = inputs.shape
        features = inputs.reshape(batch_size, height, width, channels)
        if height % 2 or width % 2:
            features = pad(
                features.permute(0, 3, 1, 2),
                (0, width % 2, 0, height % 2),
            ).permute(0, 2, 3, 1)
        x0 = features[:, 0::2, 0::2, :]
        x1 = features[:, 1::2, 0::2, :]
        x2 = features[:, 0::2, 1::2, :]
        x3 = features[:, 1::2, 1::2, :]
        features = cat((x0, x1, x2, x3), dim=-1)
        new_height, new_width = features.shape[1:3]
        features = self.norm(self.reduction(features))
        return (
            features.reshape(batch_size, new_height * new_width, -1),
            new_height,
            new_width,
        )


class _PairedStage(Module):
    def __init__(
        self,
        dim: int,
        depth: int,
        num_heads: int,
        window_size: int,
        mlp_ratio: float,
        dropout: float,
        drop_paths: Sequence[float],
        cross_view: bool,
    ) -> None:
        super().__init__()
        self.blocks = ModuleList(
            [
                _WindowStageBlock(
                    dim,
                    num_heads,
                    window_size,
                    0 if index % 2 == 0 else window_size // 2,
                    mlp_ratio,
                    dropout,
                    drop_paths[index],
                    cross_view,
                )
                for index in range(depth)
            ]
        )
        self.downsample_cc = _PatchMerging(dim)
        self.downsample_mlo = _PatchMerging(dim)

    def forward(
        self, cc: Tensor, mlo: Tensor, height: int, width: int
    ) -> tuple[Tensor, Tensor, int, int]:
        for block in self.blocks:
            cc, mlo = block(cc, mlo, height, width)
        original_height, original_width = height, width
        cc, height, width = self.downsample_cc(cc, original_height, original_width)
        mlo, _, _ = self.downsample_mlo(mlo, original_height, original_width)
        return cc, mlo, height, width


class _TokenFusion(Module):
    """Learned fusion projection along the view-concatenated token axis."""

    def __init__(self, reference_tokens: int = 24 * 24) -> None:
        super().__init__()
        self.reference_tokens = reference_tokens
        self.weight = Parameter(torch.empty(reference_tokens, reference_tokens * 2))
        self.bias = Parameter(torch.zeros(reference_tokens))
        torch.nn.init.trunc_normal_(self.weight, std=0.02)

    def forward(self, cc: Tensor, mlo: Tensor) -> Tensor:
        paired = cat((cc, mlo), dim=1).transpose(1, 2)
        output_tokens = paired.shape[-1] // 2
        if output_tokens == self.reference_tokens:
            weight = self.weight
            bias = self.bias
        else:
            weight = torch.nn.functional.interpolate(
                self.weight[None, None],
                size=(output_tokens, paired.shape[-1]),
                mode="bilinear",
                align_corners=False,
            )[0, 0]
            bias = torch.nn.functional.interpolate(
                self.bias[None, None],
                size=output_tokens,
                mode="linear",
                align_corners=False,
            )[0, 0]
        return torch.nn.functional.linear(paired, weight, bias).transpose(1, 2)


class _SingleStage(Module):
    def __init__(
        self,
        dim: int,
        depth: int,
        num_heads: int,
        window_size: int,
        mlp_ratio: float,
        dropout: float,
        drop_paths: Sequence[float],
        downsample: bool,
    ) -> None:
        super().__init__()
        self.blocks = ModuleList(
            [
                _SingleViewStageBlock(
                    dim,
                    num_heads,
                    window_size,
                    0 if index % 2 == 0 else window_size // 2,
                    mlp_ratio,
                    dropout,
                    drop_paths[index],
                )
                for index in range(depth)
            ]
        )
        self.downsample = _PatchMerging(dim) if downsample else None

    def forward(
        self, inputs: Tensor, height: int, width: int
    ) -> tuple[Tensor, int, int]:
        for block in self.blocks:
            inputs = block(inputs, height, width)
        if self.downsample is not None:
            inputs, height, width = self.downsample(inputs, height, width)
        return inputs, height, width


class MVSwinTransformer(Module):
    """MV-Swin-T classifier accepting the project's single- or multi-view batches.

    https://arxiv.org/abs/2402.16298

    Accepted inputs:
    * ``(B, C, H, W)``: single view, reused in both view branches.
    * ``(cc, mlo)``: two separate ``(B, C, H, W)`` DataLoader tensors.
    * ``(B, 2, C, H, W)``: stacked CC/MLO pair.

    The model returns class logits, matching the project's CrossEntropyLoss
    training contract. It does not apply sigmoid or softmax.
    """

    def __init__(
        self,
        num_classes: int = 2,
        in_channels: int = 3,
        window_size: int = 12,
        embed_dim: int = 96,
        depths: tuple[int, int, int, int] = (2, 2, 6, 2),
        num_heads: tuple[int, int, int, int] = (3, 6, 12, 24),
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        drop_path_rate: float = 0.1,
        pretrained: bool = False,
        **_: object,
    ) -> None:
        super().__init__()
        if in_channels not in (1, 3):
            raise ValueError("in_channels must be 1 or 3")
        if len(depths) != 4 or len(num_heads) != 4:
            raise ValueError("MV-Swin-T requires four stage depths and head counts")
        if any(depth < 1 for depth in depths):
            raise ValueError("Every stage must contain at least one block")
        if pretrained:
            raise ValueError(
                "The authors' custom MV-Swin-T weights are not interchangeable "
                "with torchvision Swin-T weights; load a compatible MV-Swin-T checkpoint."
            )

        self.in_channels = in_channels
        self.patch_size = 4
        self.patch_embed_cc = _PatchEmbedding(in_channels, embed_dim, self.patch_size)
        self.patch_embed_mlo = _PatchEmbedding(in_channels, embed_dim, self.patch_size)
        self.pos_drop_cc = Dropout(dropout)
        self.pos_drop_mlo = Dropout(dropout)

        total_blocks = sum(depths)
        drop_path_values = torch.linspace(0, drop_path_rate, total_blocks).tolist()
        paired_stages: list[_PairedStage] = []
        block_offset = 0
        for stage_index in range(2):
            dim = embed_dim * (2**stage_index)
            depth = depths[stage_index]
            paired_stages.append(
                _PairedStage(
                    dim=dim,
                    depth=depth,
                    num_heads=num_heads[stage_index],
                    window_size=window_size,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                    drop_paths=drop_path_values[block_offset : block_offset + depth],
                    cross_view=stage_index == 1,
                )
            )
            block_offset += depth
        self.paired_stages = ModuleList(paired_stages)

        self.token_fusion = _TokenFusion()
        single_stages: list[_SingleStage] = []
        for stage_index in range(2, 4):
            dim = embed_dim * (2**stage_index)
            depth = depths[stage_index]
            single_stages.append(
                _SingleStage(
                    dim=dim,
                    depth=depth,
                    num_heads=num_heads[stage_index],
                    window_size=window_size,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                    drop_paths=drop_path_values[block_offset : block_offset + depth],
                    downsample=stage_index < 3,
                )
            )
            block_offset += depth
        self.single_stages = ModuleList(single_stages)

        final_dim = embed_dim * (2 ** (len(depths) - 1))
        self.norm = LayerNorm(final_dim)
        self.head = Linear(final_dim, num_classes)
        self.apply(self._init_weights)
        for module in self.modules():
            if isinstance(module, _WindowStageBlock):
                norms = (
                    module.norm_attn_cc,
                    module.norm_attn_mlo,
                    module.norm_mlp_cc,
                    module.norm_mlp_mlo,
                )
            elif isinstance(module, _SingleViewStageBlock):
                norms = (module.norm_attn, module.norm_mlp)
            else:
                continue
            for norm in norms:
                torch.nn.init.zeros_(norm.weight)
                torch.nn.init.zeros_(norm.bias)

    @staticmethod
    def _init_weights(module: Module) -> None:
        if isinstance(module, Linear):
            torch.nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, LayerNorm):
            torch.nn.init.zeros_(module.bias)
            torch.nn.init.ones_(module.weight)

    def _prepare_view(self, image: Tensor) -> Tensor:
        if image.ndim != 4:
            raise ValueError("Each mammogram view must have shape (B, C, H, W)")
        if image.shape[1] == 1 and self.in_channels == 3:
            image = image.expand(-1, 3, -1, -1)
        elif image.shape[1] != self.in_channels:
            raise ValueError(
                f"Expected {self.in_channels} input channel(s), got {image.shape[1]}"
            )
        return image

    def _split_views(self, image: Tensor, mlo: Tensor | None) -> tuple[Tensor, Tensor]:
        if mlo is not None:
            cc_view, mlo_view = image, mlo
        elif image.ndim == 5:
            if image.shape[1] != 2:
                raise ValueError("A stacked multi-view input must contain CC and MLO")
            cc_view, mlo_view = image[:, 0], image[:, 1]
        elif image.ndim == 4:
            cc_view = mlo_view = image
        else:
            raise ValueError("Input must be a 4D view, a pair, or a 5D two-view tensor")

        cc_view = self._prepare_view(cc_view)
        mlo_view = self._prepare_view(mlo_view)
        if cc_view.shape != mlo_view.shape:
            raise ValueError(
                "CC and MLO views must have identical batch, channel, and spatial shapes"
            )
        return cc_view, mlo_view

    def forward(self, image: Tensor, mlo: Tensor | None = None) -> Tensor:
        cc_view, mlo_view = self._split_views(image, mlo)
        cc, height, width = self.patch_embed_cc(cc_view)
        mlo, mlo_height, mlo_width = self.patch_embed_mlo(mlo_view)
        cc = self.pos_drop_cc(cc)
        mlo = self.pos_drop_mlo(mlo)
        if (height, width) != (mlo_height, mlo_width):
            raise ValueError("CC and MLO patch grids must have matching dimensions")

        for stage in self.paired_stages:
            cc, mlo, height, width = stage(cc, mlo, height, width)

        fused = self.token_fusion(cc, mlo)
        for stage in self.single_stages:
            fused, height, width = stage(fused, height, width)

        pooled = self.norm(fused).mean(dim=1)
        return self.head(pooled)
