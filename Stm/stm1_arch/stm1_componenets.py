import torch
import torch.nn as nn
from functools import partial
from timm.layers import DropPath
from Stm.ARCHI.archi_utils import PatchEmbed,PatchUnEmbed



class AdjustChannelPosLayer(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        # x is [B, H, W, C]
        x = x.permute(0, 3, 1, 2)  # [B, H, W, C] -> [B, C, H, W]
        return x
    
    

class Stm1PatchEmbed(nn.Module):

    def __init__(self,
                 patch_size=8,
                 in_channels=3,
                 embed_dim=256,
                 act_layer=nn.GELU,
                 norm_layer=partial(nn.LayerNorm, eps=1e-6)):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels,
                               embed_dim // 2,
                               kernel_size=patch_size,
                               stride=patch_size)
        self.norm1 = norm_layer(embed_dim // 2)
        self.act = act_layer()
        self.conv2 = nn.Conv2d(embed_dim // 2,
                               embed_dim,
                               kernel_size=3,
                               stride=1,
                               padding=1)
        self.norm2 = norm_layer(embed_dim)

    def forward(self, x):
        # print(f"Stm1PatchEmbed input shape: {x.shape}")
        x = self.conv1(x)
        x = x.permute(0, 2, 3, 1)  # [B, C, H, W] -> [B, H, W, C]
        x = self.norm1(x)
        x = x.permute(0, 3, 1, 2) # [B, H, W, C] -> [B, C, H, W]
        x = self.act(x)

        # print(f"Stm1PatchEmbed after conv1 shape: {x.shape}")  # [B, embed_dim // 2, H//8, W//8]
        x = self.conv2(x) # [B, C, H, W] -> [B, C', H', W']
        x = x.permute(0, 2, 3, 1) # [B, C', H', W'] -> [B, H', W', C']
        x = self.norm2(x)
        # print(f"Stm1PatchEmbed output shape: {x.shape}") # [B, H//8, W//8, embed_dim]
        return x
    

class GatedCNNBlock(nn.Module):
    r""" Our implementation of Gated CNN Block: https://arxiv.org/pdf/1612.08083
    Args: 
        conv_ratio: control the number of channels to conduct depthwise convolution.
            Conduct convolution on partial channels can improve practical efficiency.
            The idea of partial channels is from ShuffleNet V2 (https://arxiv.org/abs/1807.11164) and 
            also used by InceptionNeXt (https://arxiv.org/abs/2303.16900) and FasterNet (https://arxiv.org/abs/2303.03667)
    """
    def __init__(self, dim, expansion_ratio=8/3, kernel_size=7, conv_ratio=1.0,
                 norm_layer=partial(nn.LayerNorm,eps=1e-6), 
                 act_layer=nn.GELU,
                 drop_path=0.,
                 **kwargs):
        super().__init__()
        self.norm = norm_layer(dim)
        hidden = int(expansion_ratio * dim)
        self.fc1 = nn.Linear(dim, hidden * 2)
        self.act = act_layer()
        conv_channels = int(conv_ratio * dim)
        self.split_indices = (hidden, hidden - conv_channels, conv_channels)
        self.conv = nn.Conv2d(conv_channels, conv_channels, kernel_size=kernel_size, padding=kernel_size//2, groups=conv_channels)
        self.fc2 = nn.Linear(hidden, dim)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x):
        shortcut = x # [B, H, W, C]
        x = self.norm(x)
        g, i, c = torch.split(self.fc1(x), self.split_indices, dim=-1)
        c = c.permute(0, 3, 1, 2) # [B, H, W, C] -> [B, C, H, W]
        c = self.conv(c)
        c = c.permute(0, 2, 3, 1) # [B, C, H, W] -> [B, H, W, C]
        x = self.fc2(self.act(g) * torch.cat((i, c), dim=-1))
        x = self.drop_path(x)
        x = x + shortcut
        # print(f"GatedCNNBlock output shape: {x.shape}")  # [B, H, W, C]
        return x
    

class Stm1EncodeLayer(nn.Module):
    def __init__(
            self,
            hidden_dim: int = 64,
            expand: float = 2.
    ):
        super().__init__()
        # self.SSM = Stm1_SS2D_encoder(d_model=hidden_dim, d_state=d_state,expand=expand, **kwargs)
        self.gated_cnn_block = GatedCNNBlock(
            dim=hidden_dim,
            expansion_ratio=expand,
            kernel_size=7,
            conv_ratio=1.0,
            norm_layer=nn.LayerNorm,
            act_layer=nn.GELU,
            drop_path=0.0
        )

    def forward(self, x):
        # print(f"Stm1EncodeLayer input shape: {x.shape}")  # [B, H, W, C]

        x = self.gated_cnn_block(x)

        return x
    



class Stm1GlobalStyleEncoder(nn.Module):
    def __init__(self, input_channels=256, representation_dim=256):
        super(Stm1GlobalStyleEncoder, self).__init__()

        # Optional: Downsample + Conv Feature Refinement
        self.conv = nn.Sequential(
            nn.Conv2d(input_channels, representation_dim//2, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(representation_dim//2, representation_dim//2, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )

        # Global Aggregation
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))  # Output: [b, representation_dim//2, 1, 1]

        # Projection to representation_dim
        self.fc = nn.Sequential(
            nn.Flatten(),  # [b, representation_dim//2]
            nn.Linear(representation_dim//2, representation_dim),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):  # x: [b, 256, 8, 8]
        # print(f"Stm1GlobalStyleEncoder input shape: {x.shape}")  # [b, 256, 8, 8]
        x = self.conv(x)  # [b, representation_dim//2, 8, 8]
        # print(f"Stm1GlobalStyleEncoder after conv shape: {x.shape}")  # [b, representation_dim//2, 8, 8]
        x = self.global_pool(x)  # [b, representation_dim//2, 1, 1]
        # print(f"Stm1GlobalStyleEncoder after global_pool shape: {x.shape}")  # [b, representation_dim//2, 1, 1]
        x = self.fc(x)           # [b, representation_dim]
        # print(f"Stm1GlobalStyleEncoder output shape: {x.shape}")
        return x
    
    


class AdaIN(nn.Module):
    def __init__(self, style_dim, num_features):
        super().__init__()
        self.norm = nn.InstanceNorm2d(num_features, affine=False)
        self.fc = nn.Linear(style_dim, num_features*2)

    def forward(self, x, s):
        # content_feats are [B, C, H, W]
        # style_feats are [B, sty_dim]
        h = self.fc(s)
        h = h.view(h.size(0), h.size(1), 1, 1)
        gamma, beta = torch.chunk(h, chunks=2, dim=1)
        # print(gamma.shape)
        # print(beta.shape)
        # print(x.shape)
        # print(self.fc)
        return (1 + gamma) * self.norm(x) + beta
    

class Stm1DecodeLayer(nn.Module):
    def __init__(
            self,
            hidden_dim: int = 64,
            expand: float = 2.,
            style_dim = 256
    ):
        super().__init__()

        # fuse feats
        self.adain_norm = AdaIN(style_dim, hidden_dim)
        self.gated_cnn_block = GatedCNNBlock(
            dim=hidden_dim,
            expansion_ratio=expand,
            kernel_size=7,
            conv_ratio=1.0,
            norm_layer=nn.LayerNorm,
            act_layer=nn.GELU,
            drop_path=0.0
        )

        self.patch_embed = PatchEmbed()
        self.patch_unembed = PatchUnEmbed()

    def forward(self, content_feats, style_feats):
        # content_feats are [B, C, H, W]
        # style_feats are [B, sty_dim]

        # fuse feats
        x = self.adain_norm(content_feats, style_feats) # [B, C, H, W]

        x = x.permute(0, 2, 3, 1) # [B, C, H, W] -> [B, H, W, C]

        x = self.gated_cnn_block(x)
        
        x = x.permute(0, 3, 1, 2) # [B, H, W, C] -> [B, C, H, W]
        # print(f"Stm1DecodeLayer after gated_cnn_block shape: {x.shape}")

        return x
    

def test_gatedcnnblock_print_output_shape():
    B, H, W, C = 2, 8, 8, 16
    x = torch.randn(B, H, W, C)
    block = GatedCNNBlock(dim=C)
    y = block(x)
    print("Output shape:", y.shape)


def test_Stm1EncodeLayer():
    B, H, W, C = 2, 8, 8, 16
    x = torch.randn(B, C, H, W)
    block = Stm1EncodeLayer(hidden_dim=C, expand=2.0)
    y = block(x)
    print("test_Stm1EncodeLayer Output shape:", y.shape)


def test_Stm1DecodeLayer():
    # content_feats are [B, C, H, W]
    # style_feats are [B, sty_dim]
    B, H, W, C = 2, 8, 8, 16
    s_dim = 256
    x = torch.randn(B, C, H, W)
    s = torch.randn(B, s_dim)
    block = Stm1DecodeLayer(hidden_dim=C, expand=2.0, style_dim=s_dim)
    y = block(x, s)
    print("test_Stm1DecodeLayer Output shape:", y.shape) # [2, 16, 8, 8]



# Example usage
if __name__ == "__main__":
    # test_gatedcnnblock_print_output_shape()
    # test_Stm1EncodeLayer()
    # test_Stm1DecodeLayer()
    a = torch.randn((1, 3, 128, 128))
    embed_dim=256
    patch_size=8
    b = Stm1PatchEmbed(patch_size=patch_size, in_channels=3, embed_dim=embed_dim)
    c = b(a)
    print(c.shape) # [1, 16, 16, 256]
