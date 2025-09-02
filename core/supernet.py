# -*- coding: utf-8 -*-
"""
Created on Wed Jul 16 20:55:28 2025

@author: zhouy
"""

import math
import torch
import torch.nn as nn
from timm.layers import LayerNorm2d, to_2tuple, trunc_normal_
from .module import MFFBlock, SGFB


class PatchEmbed(nn.Module):
    r""" 
    Args:
        embed_dim (int): Number of linear projection output channels. Default: 96.
        norm_layer (nn.Module, optional): Normalization layer. Default: None
    """
    def __init__(self, 
                 embed_dim=96,
                 norm_layer=LayerNorm2d):
        super(PatchEmbed, self).__init__()
        
        self.embed_dim = embed_dim
        if norm_layer is not None:
            self.norm = norm_layer(embed_dim)
        else:
            self.norm = None
            
        return
    
    def forward(self, x):
        if self.norm is not None:
            x = self.norm(x)
        return x
    
class PatchUnEmbed(nn.Module):
    r""" return 2D feature map from 1D token sequence

    Args:
        img_size (int): Image size.  Default: None.
        patch_size (int): Patch token size. Default: None.
        in_chans (int): Number of input image channels. Default: 3.
        embed_dim (int): Number of linear projection output channels. Default: 96.
        norm_layer (nn.Module, optional): Normalization layer. Default: None
    """

    def __init__(self, 
                 embed_dim=96, 
                 norm_layer=None):
        super(PatchUnEmbed, self).__init__()
        
        self.embed_dim = embed_dim
        if norm_layer is not None:
            self.norm = norm_layer(embed_dim)
        else:
            self.norm = None
            
        return
    
    def forward(self, x):
        return x

class BasicLayer(nn.Module):
    """ A basic MFFB layer for one stage.

    Args:
        dim (int): Number of input channels.
        input_resolution (tuple[int]): Input resolution.
        depth (int): Number of blocks.
        num_heads (int): Number of attention heads.
        mlp_ratio (float): Ratio of mlp hidden dim to embedding dim.
        qkv_bias (bool, optional): If True, add a learnable bias to query, key, value. Default: True
        drop (float, optional): Dropout rate. Default: 0.0
        drop_path (float | tuple[float], optional): Stochastic depth rate. Default: 0.0
        norm_layer (nn.Module, optional): Normalization layer. Default: nn.LayerNorm
        downsample (nn.Module | None, optional): Downsample layer at the end of the layer. Default: None
    """
    def __init__(self, 
                 dim, 
                 input_resolution, 
                 depth, 
                 num_heads, 
                 mlp_ratio=4., 
                 qkv_bias=True, 
                 drop=0.,
                 drop_path=0., 
                 norm_layer=LayerNorm2d, 
                 downsample=None,
                 **kwargs):

        super(BasicLayer, self).__init__()
        
        self.dim = dim
        self.input_resolution = input_resolution
        self.depth = depth

        # build blocks
        self.blocks = nn.ModuleList([
            MFFBlock(dim=dim, 
                     input_resolution=input_resolution, 
                     num_heads=num_heads,
                     mlp_ratio=mlp_ratio, 
                     qkv_bias=qkv_bias, 
                     drop=drop,
                     drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path, 
                     norm_layer=norm_layer,
                     **kwargs)
            for i in range(depth)])

        # patch merging layer
        if downsample is not None:
            self.downsample = downsample(dim=dim)
        else:
            self.downsample = None

    def forward(self, x):
        for blk in self.blocks:
            x = blk(x)
        
        if self.downsample is not None:
            down = self.downsample(x)
        else:
            down = x
            
        return down

class ResidualGroup(nn.Module):
    """Residual State Space Group (RSSG).

    Args:
        dim (int): Number of input channels.
        input_resolution (tuple[int]): Input resolution.
        depth (int): Number of blocks.
        mlp_ratio (float): Ratio of mlp hidden dim to embedding dim.
        drop_path (float | tuple[float], optional): Stochastic depth rate. Default: 0.0
        norm_layer (nn.Module, optional): Normalization layer. Default: nn.LayerNorm
        downsample (nn.Module | None, optional): Downsample layer at the end of the layer. Default: None
        use_checkpoint (bool): Whether to use checkpointing to save memory. Default: False.
        img_size: Input image size.
        patch_size: Patch size.
        resi_connection: The convolutional block before residual connection.
    """

    def __init__(self,
                 dim,
                 input_resolution,
                 depth,
                 num_heads=16,
                 mlp_ratio=4.,
                 qkv_bias=True,
                 drop=0.,
                 drop_path=0.,
                 norm_layer=LayerNorm2d,
                 downsample=None,
                 resi_connection='1conv',
                 **kwargs
                 ):
        
        super(ResidualGroup, self).__init__()

        self.dim = dim
        self.input_resolution = input_resolution # [64, 64]
        
        self.residual_group = BasicLayer(
            dim=dim,
            input_resolution=input_resolution,
            depth=depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias,
            drop=drop,
            drop_path=drop_path,
            norm_layer=norm_layer,
            downsample=downsample,
            **kwargs)

        # build the last conv layer in each residual state space group
        if resi_connection == '1conv':
            self.conv = nn.Conv2d(dim, dim, 3, 1, 1)
        elif resi_connection == '3conv':
            # to save parameters and memory
            self.conv = nn.Sequential(
                nn.Conv2d(dim, dim // 4, 3, 1, 1), 
                nn.LeakyReLU(negative_slope=0.2, inplace=True),
                nn.Conv2d(dim // 4, dim // 4, 1, 1, 0), 
                nn.LeakyReLU(negative_slope=0.2, inplace=True),
                nn.Conv2d(dim // 4, dim, 3, 1, 1)
                )
        self.patch_embed = PatchEmbed(embed_dim=dim, norm_layer=norm_layer)
        self.patch_unembed = PatchUnEmbed(embed_dim=dim, norm_layer=None)
        
        return
    
    def forward(self, x):
        x1 = self.residual_group(x)
        x1 = self.patch_unembed(x1)
        x1 = self.conv(x1)
        x1 = self.patch_embed(x1)
        
        return x1 + x

class UpsampleOneStep(nn.Sequential):
    """UpsampleOneStep module (the difference with Upsample is that it always only has 1conv + 1pixelshuffle)
       Used in lightweight SR to save parameters.

    Args:
        scale (int): Scale factor. Supported scales: 2^n and 3.
        num_feat (int): Channel number of intermediate features.

    """

    def __init__(self, scale, num_feat, num_out_ch):
        self.num_feat = num_feat
        m = []
        m.append(nn.Conv2d(num_feat, (scale**2) * num_out_ch, 3, 1, 1))
        m.append(nn.PixelShuffle(scale))
        super(UpsampleOneStep, self).__init__(*m)

class Upsample(nn.Sequential):
    """Upsample module.

    Args:
        scale (int): Scale factor. Supported scales: 2^n and 3.
        num_feat (int): Channel number of intermediate features.
    """

    def __init__(self, scale, num_feat):
        m = []
        if (scale & (scale - 1)) == 0:  # scale = 2^n
            for _ in range(int(math.log(scale, 2))):
                m.append(nn.Conv2d(num_feat, 4 * num_feat, 3, 1, 1))
                m.append(nn.PixelShuffle(2))
        elif scale == 3:
            m.append(nn.Conv2d(num_feat, 9 * num_feat, 3, 1, 1))
            m.append(nn.PixelShuffle(3))
        else:
            raise ValueError(f'scale {scale} is not supported. Supported scales: 2^n and 3.')
        super(Upsample, self).__init__(*m)

class TransUp(nn.Sequential):
    """Upsample module.

    Args:
        scale (int): Scale factor. Supported scales: 2^n and 3.
        num_feat (int): Channel number of intermediate features.
    """

    def __init__(self, scale, num_feat):
        m = []
        if (scale & (scale - 1)) == 0:  # scale = 2^n
            for _ in range(int(math.log(scale, 2))):
                m.append(nn.ConvTranspose2d(num_feat, num_feat, 4, 2, 1))
        elif scale == 3:
            m.append(nn.ConvTranspose2d(num_feat, num_feat, 5, 3, 1))
        else:
            raise ValueError(f'scale {scale} is not supported. Supported scales: 2^n and 3.')
        super(TransUp, self).__init__(*m)

class SAUpsample(nn.Module):
    def __init__(self, scale, num_feat):
        super(SAUpsample, self).__init__()
        self.sa = SGFB(num_feat)
        self.pixelshuffle = Upsample(scale, num_feat)
        self.transup = TransUp(scale, num_feat)
        return
    
    def forward(self, x):
        x1 = self.pixelshuffle(x)
        x2 = self.transup(x)
        out = self.sa(x1, x2)
        return out

class MFFSuper(nn.Module):
    r""" Our FreMamba Mainly borrows from MambaIR Model
           A PyTorch impl of : `A Simple Baseline for Image Restoration with State Space Model `.

       Args:
           img_size (int | tuple(int)): Input image size. Default 64
           in_chans (int): Number of input image channels. Default: 3
           embed_dim (int): Patch embedding dimension. Default: 96
           depths (tuple(int)): Depth of each RSSG
           drop_rate (float): Dropout rate. Default: 0
           drop_path_rate (float): Stochastic depth rate. Default: 0.1
           norm_layer (nn.Module): Normalization layer. Default: nn.LayerNorm.
           patch_norm (bool): If True, add normalization after patch embedding. Default: True
           upscale: Upscale factor. 2/3/4 for image SR, 1 for denoising
           img_range: Image range. 1. or 255.
           upsampler: The reconstruction reconstruction module. 'pixelshuffle'/None
           resi_connection: The convolutional block before residual connection. '1conv'/'3conv'
       """
    def __init__(self,
                 img_size=64,
                 in_chans=3,
                 embed_dim=96,
                 depths=(6, 6, 6, 6, 6, 6),
                 num_heads=3,
                 mlp_ratio=2.,
                 qkv_bias=True,
                 drop_rate=0.,
                 drop_path_rate=0.1,
                 norm_layer=LayerNorm2d,
                 patch_norm=True,
                 upscale=4,
                 upsampler='saupsample',
                 resi_connection='1conv',
                 **kwargs):
        super(MFFSuper, self).__init__()
        
        num_in_ch = in_chans
        num_out_ch = in_chans
        num_feat = 64
        patches_resolution = to_2tuple(img_size) if isinstance(img_size, int) else tuple(img_size)
        
        self.upscale = upscale
        self.upsampler = upsampler
        self.mlp_ratio=mlp_ratio
        
        # ------------------------- A. shallow feature extraction ------------------------- #
        self.conv_first = nn.Conv2d(num_in_ch, embed_dim, 3, 1, 1)

        # ------------------------- B. deep feature extraction ------------------------- #
        self.num_layers = len(depths)
        self.embed_dim = embed_dim
        self.patch_norm = patch_norm
        self.num_features = embed_dim

        # transfer 2D feature map into 1D token sequence, pay attention to whether using normalization
        self.patch_embed = PatchEmbed(embed_dim=embed_dim,
            norm_layer=norm_layer if self.patch_norm else None)
        
        # return 2D feature map from 1D token sequence
        self.patch_unembed = PatchUnEmbed(embed_dim=embed_dim)
        
        self.pos_drop = nn.Dropout(p=drop_rate)
        self.is_light_sr = True if self.upsampler=='pixelshuffledirect' else False
        # stochastic depth
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]  # stochastic depth decay rule

        # build Residual Multi-future-fusion
        self.layers = nn.ModuleList()
        for i_layer in range(self.num_layers): # 6-layer
            layer = ResidualGroup(
                dim=embed_dim,
                input_resolution=(patches_resolution[0], patches_resolution[1]),
                depth=depths[i_layer],
                num_heads=num_heads,
                mlp_ratio=self.mlp_ratio,
                qkv_bias=qkv_bias,
                drop=drop_rate,
                drop_path=dpr[sum(depths[:i_layer]):sum(depths[:i_layer + 1])],  # no impact on SR results
                norm_layer=norm_layer,
                downsample=None,
                resi_connection=resi_connection,
                **kwargs
            )
            self.layers.append(layer)
        self.norm = norm_layer(self.num_features)
        
        # build the last conv layer in the end of all residual groups
        if resi_connection == '1conv':
            self.conv_after_body = nn.Conv2d(embed_dim, embed_dim, 3, 1, 1)
        elif resi_connection == '3conv':
            # to save parameters and memory
            self.conv_after_body = nn.Sequential(
                nn.Conv2d(embed_dim, embed_dim // 4, 3, 1, 1), nn.LeakyReLU(negative_slope=0.2, inplace=True),
                nn.Conv2d(embed_dim // 4, embed_dim // 4, 1, 1, 0), nn.LeakyReLU(negative_slope=0.2, inplace=True),
                nn.Conv2d(embed_dim // 4, embed_dim, 3, 1, 1))

        # -------------------------C. high-quality image reconstruction ------------------------ #
        if self.upsampler == 'pixelshuffle' or self.upsampler == 'saupsample':
            # for classical SR
            self.conv_before_upsample = nn.Sequential(
                nn.Conv2d(embed_dim, num_feat, 3, 1, 1), nn.LeakyReLU(inplace=True))
            if self.upsampler == 'pixelshuffle':
                self.upsample = Upsample(upscale, num_feat)
            elif self.upsampler == 'saupsample':
                self.upsample = SAUpsample(upscale, num_feat)
            self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)
        elif self.upsampler == 'pixelshuffledirect':
            # for lightweight SR (to save parameters)
            self.upsample = UpsampleOneStep(upscale, embed_dim, num_out_ch)
        else:
            # for image denoising
            self.conv_last = nn.Conv2d(embed_dim, num_out_ch, 3, 1, 1)
            
        #self.apply(self._init_weights)
        
        return
    
    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    @torch.jit.ignore
    def no_weight_decay(self):
        return {'absolute_pos_embed'}

    @torch.jit.ignore
    def no_weight_decay_keywords(self):
        return {'relative_position_bias_table'}

    def forward_features(self, x):
        x = self.patch_embed(x) # N,L,C

        x = self.pos_drop(x)

        for layer in self.layers:
            x = layer(x)
        x = self.norm(x)  # b seq_len c
        x = self.patch_unembed(x)

        return x

    def forward(self, x):
        out = x
        x = self.conv_first(x)
        y = self.forward_features(x)
        y = self.conv_after_body(y)
        x = y + x
        
        if self.upsampler == 'pixelshuffle' or self.upsampler == 'saupsample':
            # for classical SR
            x = self.conv_before_upsample(x)
            x = self.upsample(x)
            out = self.conv_last(x)
        elif self.upsampler == 'pixelshuffledirect':
            # for lightweight SR
            out = self.upsample(x)
        else:
            # for image denoising
            x = self.conv_last(x)
            out = out + x
            
        return out

def create_supernet(args, **kwargs):
    return MFFSuper(img_size=args.image_size,
                    in_chans=args.in_channels,
                    embed_dim=args.embed_dim,
                    depths=args.depths,
                    num_heads=args.num_heads,
                    mlp_ratio=args.mlp_ratio,
                    qkv_bias=args.qkv_bias,
                    drop_rate=args.drop_rate,
                    drop_path_rate=args.drop_path_rate,
                    patch_norm=args.patch_norm,
                    upscale=args.upscale_factor,
                    upsampler=args.upsampler,
                    resi_connection=args.resi_connection,
                    **kwargs)

if __name__ == '__main__':
    size = 64

    input = torch.rand(1, 3, size, size)
    model = MFFSuper()
    out = model(input)
    
    print(out.shape)