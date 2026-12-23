from collections.abc import Sequence

import mlx.core as mx
import mlx.nn as nn
from mlx.nn.layers.convolution import Conv2d
from mlx.nn.layers.normalization import GroupNorm
from mlx.nn.layers.activations import SiLU
from mlx.nn.layers.linear import Linear
from mlx.nn.layers.pooling import AvgPool2d
import math

# code base는 https://github.com/huggingface/diffusers에서 크게 영감을 받음...
# 일단 이 프로젝트는 pixel level에서 예측하는 UNet을 고려함. 

# UNet은 기본적으로 Up -> mid -> down 의 3가지 block으로 구성됨.
# 각 block은 n개의 resolution을 가지고 각 resolution마다 k개의 stage를 거침.
# up과 down은 대칭이며, up에서 뽑은 feature는 같은 stage의 decoder에 concat됨.
# 가장 기본적인 모델링을 위한 제외 사항
# Attention 관련 코드는 1차적으로 제외함.

def get_timestep_embedding(timesteps: mx.array, embedding_dim: int, max_period: int = 10000) -> mx.array:
    """
    Create sinusoidal timestep embeddings following the implementation in Ho et al. "Denoising Diffusion Probabilistic Models" https://arxiv.org/abs/2006.11239.
    근데 이것도 사실 Attention is all you need에서 오긴 함.

    Args:
        timesteps: a 1-D Tensor of N indices, one per batch element.
        embedding_dim: the dimension of the output.
        max_period: controls the minimum frequency of the embeddings.
    """
    if timesteps.ndim != 1:
        raise ValueError("Timesteps should be a 1d-array")

    half_dim = embedding_dim // 2
    exponent = -math.log(max_period) * mx.arange(start=0, end=half_dim, dtype=mx.float32, device=timesteps.device)
    freqs = mx.exp(exponent / half_dim)

    args = timesteps[:, None].float() * freqs[None, :]
    embedding = mx.concat([mx.cos(args), mx.sin(args)], dim=-1)

    # zero pad
    if embedding_dim % 2 == 1:
        embedding = mx.pad(embedding, (0, 1, 0, 0))

    return embedding

class ResBlock(nn.Module):
    def __init__(self,
            # time embbeding conditioning
            temb_channels: int,
                        
            # for conv
            in_channels: int, 
            out_channels: int, 

            # for gn
            num_groups: int,
            dims: int,
            affine: bool
        ):
        super().__init__() 
        self.norm1 = GroupNorm(num_groups=num_groups, dims=dims, eps=1e-6, affine=affine)
        self.norm2 = GroupNorm(num_groups=num_groups, dims=dims, eps=1e-6, affine=affine)
        
        self.conv1 = Conv2d(in_channels=in_channels, out_channels=out_channels, stride=1, kernel_size=3, padding=1, bias=False)
        self.conv2 = Conv2d(in_channels=in_channels, out_channels=out_channels, stride=1, kernel_size=3, padding=1, bias=False)
        self.time_emb_proj = Linear(temb_channels, self.out_channels)

        self.act = SiLU()
    
    def __call__(self, x):
        h = x
        # n-a-c
        h = self.norm1(h)
        h = self.act(h)
        h = self.conv1(h)
        # n-a-c
        h = self.norm2(h)
        h = self.act(h)
        h = self.conv2(h)
        return x + h


class UpBlock(nn.Module):
    def __init__(self,):
        super().__init__() 

    def __call__(self, x):
        pass 

class DownBlock(nn.Module):
    def __init__(self,):
        super().__init__() 

    def __call__(self, x):
        pass 

class MidBlock(nn.Module):
    def __init__(self,):
        super().__init__() 

    def __call__(self, x):
        pass 



class UNet(nn.Module):
    """     
    A simple U-Net for predticting noise.

    Args:
        in_channels: number of input channels.
        out_channels: number of output channels.
        num_res_blocks: number og residual blocks per level.
        num_channels: tuple of block output channels.
        norm_num_groups: number of groups for normalization.
        norm_eps: epsilon for the normalization.
        with_conditioning: if True,
        num_class_embeds: int | None = None,    
    """
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_res_blocks: Sequence[int] | int = (2, 2, 2, 2),
        num_channels: Sequence[int] = (32, 64, 64, 64),
        norm_num_groups: int = 32,
        norm_eps: float = 1e-5,
        with_conditioning: bool = False,
        num_class_embeds: int | None = None,    
    ) -> None:
        super().__init__() 
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_res_blocks = num_res_blocks
        self.num_channels = num_channels
        self.norm_num_groups = norm_num_groups
        self.with_conditioning = with_conditioning
        
        # for input
        self.conv_in = Conv2d(
                    in_channels=in_channels,
                    out_channels=num_channels[0],
                    stride=1,
                    kernel_size=3,
                    padding=1,
                )

        # time embedding:= 늘려주고 비선형성 추가
        time_embed_dim = num_channels[0] * 4
        self.time_embed = nn.Sequential(
            Linear(num_channels[0], time_embed_dim), 
            SiLU(), 
            Linear(time_embed_dim, time_embed_dim)
        )
        # class embedding:= (class 갯수) x (time_embed_dim) 차원 임베딩
        self.num_class_embeds = num_class_embeds
        if num_class_embeds is not None:
            self.class_embedding = nn.Embedding(num_class_embeds, time_embed_dim)

        # Down blocks 
        # MLX는 torch 처럼 nn.ModuleList([]) 가 별도로 없고 python 내장 list를 사용하면 됨.
        self.down_blocks = [] 
        output_channel = num_channels[0]
        for i in range(len(num_channels)):
            input_channel = output_channel
            is_final_block = i == len(num_channels)
            self.down_block = DownBlock() # 구현 필요
            self.down_blocks.append(self.down_block)
        
        # Middle block
        self.mid_block = MidBlock() # 구현 필요
        
        # Up blocks
        reversed_num_res_blocks = list(reversed(self.num_res_blocks))
        reversed_block_out_channels = list(reversed(self.num_channels))
        output_channel = reversed_block_out_channels[0]

        self.up_blocks = []
        for i in range(len(reversed_block_out_channels)):
            prev_output_channel = output_channel
            output_channel = reversed_block_out_channels[i]
            input_channel = reversed_block_out_channels[min(i + 1, len(num_channels) - 1)]
            is_final_block = i == len(reversed_num_res_blocks)

            self.up_block = UpBlock() # 구현 필요
            self.up_blocks.append(self.up_block)


        # Output
        self.out = nn.Sequential(
            nn.GroupNorm(num_groups=norm_num_groups, dims=num_channels[0], eps=float(norm_eps), affine=True),
            nn.SiLU(),            
            Conv2d(
                in_channels=num_channels[0],
                out_channels=out_channels,
                stride=1,
                kernel_size=3,
                padding=1,
            )
        )

    def __call__(self, 
        x: mx.array ,
        timesteps: mx.array,
        class_labels: mx.array | None = None,
        ):
        # 1. timestep과 관련한 코드들을 먼저 처리해야 함.
        # TODO get_timestep_embedding 함수를 먼저 구현해야 함.
        t_emb = get_timestep_embedding(timesteps, self.block_out_channels[0])
        t_emb = t_emb.to(dtype=x.dtype)
        emb = self.time_embed(t_emb)

        # 2. class
        if self.num_class_embeds is not None:
            if class_labels is None:
                raise ValueError("class_labels should be provided when num_class_embeds > 0")
            class_emb = self.class_embedding(class_labels)
            class_emb = class_emb.to(dtype=x.dtype)
            emb = emb + class_emb # time_embed 에 class_embed를 섞음.

        # 3. initial convolution
        h = self.conv_in(x)

        # 4. down
        down_block_res_samples: list[mx.array] = [h]
        for downsample_block in self.down_blocks:
            h, res_samples = downsample_block(hidden_states=h, temb=emb)
            for residual in res_samples:
                down_block_res_samples.append(residual)

        # 5. mid
        h = self.middle_block(hidden_states=h, temb=emb)

        # 6. up
        for upsample_block in self.up_blocks:
            res_samples = down_block_res_samples[-len(upsample_block.resnets) :]
            down_block_res_samples = down_block_res_samples[: -len(upsample_block.resnets)]
            h = upsample_block(hidden_states=h, res_hidden_states_list=res_samples, temb=emb)

        # 7. output block
        h = self.out(h)

        return h 

if __name__=="__main__":
    import yaml
    with open("config.yaml", "r") as file:
        data = yaml.safe_load(file)

    print(data)    
    unet = UNet(**data["unet"])    
    
    print(unet)
    print("unet.py")