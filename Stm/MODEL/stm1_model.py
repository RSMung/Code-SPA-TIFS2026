import os

project_root = os.path.abspath('../../')
import sys

sys.path.append(project_root)

from Stm.stm1_arch.stm1_componenets import AdjustChannelPosLayer, Stm1GlobalStyleEncoder, Stm1DecodeLayer, Stm1EncodeLayer, Stm1PatchEmbed

import torch.nn as nn

from Stm.ARCHI.LoE import LoE
from Stm.ARCHI.Decoder import Decoder_NN, Decoder_NN_x4
from workbench_utils import xavier_init_weights


class Stm1(nn.Module):
    def __init__(self, nVSSMs=2,
                       nSAVSSGs=2,
                 embed_dim=256, patch_size=8, representation_dim=256,expand=2.,
                 compress_ratio=8, squeeze_factor=8):
        super().__init__()

        print('-----------init samamout1 model-----------')

        # 定义 content_encoder 模块
        self.content_encoder = nn.ModuleList()
        self.content_encoder.append(
            Stm1PatchEmbed(patch_size=patch_size, in_channels=3, embed_dim=embed_dim)
        )
        for _ in range(nVSSMs):
            self.content_encoder.append(
                Stm1EncodeLayer(
                    hidden_dim=embed_dim, 
                    expand=expand
                )
            )
        self.content_encoder.append(AdjustChannelPosLayer())
        self.content_encoder.append(LoE(num_feat=embed_dim, compress_ratio=compress_ratio, squeeze_factor=squeeze_factor))

        # 定义 style_encoder 模块
        self.style_encoder = nn.ModuleList()
        self.style_encoder.append(Stm1PatchEmbed(patch_size=patch_size, in_channels=3, embed_dim=embed_dim))
        for _ in range(nVSSMs):
            self.style_encoder.append(
                Stm1EncodeLayer(
                    hidden_dim=embed_dim, 
                    expand=expand
                )
            )
        self.style_encoder.append(AdjustChannelPosLayer())
        self.style_encoder.append(LoE(num_feat=embed_dim, compress_ratio=compress_ratio, squeeze_factor=squeeze_factor))

        # 定义 global_embedder 模块
        self.global_embedder = Stm1GlobalStyleEncoder(
            input_channels=embed_dim,
            representation_dim=representation_dim
        )

        # 定义 style_decoder 模块
        self.style_decoder = nn.ModuleList()
        for _ in range(nSAVSSGs):
            self.style_decoder.append(
                Stm1DecodeLayer(
                    hidden_dim=embed_dim,
                    expand=expand,
                    style_dim=representation_dim
                )
            )

        # 定义 decoder 模块
        if patch_size == 4:
            print("upsample: 4")
            self.decoder = Decoder_NN_x4(feature_channel=embed_dim)
        elif patch_size == 8:
            print("upsample: 8")
            self.decoder = Decoder_NN(feature_channel=embed_dim)
        else:
            print('patch size should be 4 or 8')
            exit()
        
        self.apply(xavier_init_weights)
    

    def forward(self, content, style):
        # print(f"content.shape: {content.shape}")
        # print(f"style.shape: {style.shape}")
        # 提取内容特征
        # 0 out_patch_embed
        # 1 out_vssm1
        # 2 out_vssm2
        # 3 out_LoE
        contetn_outputs = []
        for layer in self.content_encoder:
            content = layer(content)
            contetn_outputs.append(content)
        
        # 提取风格特征
        for layer in self.style_encoder:
            style = layer(style)

        # print(f"content_outputs: {contetn_outputs[-1].shape}") # [1, 256, 8, 8]
        # print(f"style_outputs: {style.shape}") # [1, 256, 8, 8]

        style_embedding = self.global_embedder(style)
        # print(f"style_embedding.shape: {style_embedding.shape}") # [1, 256]

        # out_LoE + out_encode2 送入 style_decoder 的第 1 层
        # print(f"contetn_outputs[3].shape: {contetn_outputs[3].shape}")  # [1, 256, 8, 8]
        # print(f"contetn_outputs[2].shape: {contetn_outputs[2].shape}")  # [1, 8, 8, 256]
        contetn_outputs[2] = contetn_outputs[2].permute(0, 3, 1, 2) # [B, H, W, C] -> [B, C, H, W]
        out_decode1 = self.style_decoder[0](
            (contetn_outputs[3] + contetn_outputs[2]),
            style_embedding
        )

        # out_decode1 + out_encode1 送入 style_decoder 的第 2 层
        # print(f"out_decode1.shape: {out_decode1.shape}")  # [1, 256, 8, 8]
        # print(f"contetn_outputs[1].shape: {contetn_outputs[1].shape}")  # [1, 8, 8, 256]
        contetn_outputs[1] = contetn_outputs[1].permute(0, 3, 1, 2) # [B, H, W, C] -> [B, C, H, W]
        out_decode2 = self.style_decoder[0](
            (out_decode1 + contetn_outputs[1]),
            style_embedding
        )

        # out_decode2 + out_patch_embed 送入 decoder
        # print(f"out_decode2.shape: {out_decode2.shape}")
        # print(f"contetn_outputs[0].shape: {contetn_outputs[0].shape}")  # [1, 8, 8, 256]
        contetn_outputs[0] = contetn_outputs[0].permute(0, 3, 1, 2) # [B, H, W, C] -> [B, C, H, W]
        Ics = self.decoder((out_decode2 + contetn_outputs[0]))
        return Ics




def testSamamout1():
    import torch
    # nVSSMs=2,
    #                    nSAVSSGs=2,
    #              embed_dim=256, patch_size=8, representation_dim=256,expand=2.,
    #              compress_ratio=8, squeeze_factor=8
    net = Stm1(embed_dim=256, patch_size=8, representation_dim=256, expand=2.,
                compress_ratio=8, squeeze_factor=8)
    img_size = 128
    c = torch.randn((1, 3, img_size, img_size))
    s = torch.randn((1, 3, img_size, img_size))
    out = net.forward(c, s)
    print(f"out.shape:{out.shape}")

    # print("--------- torchinfo -------")
    # from torchinfo import summary
    # summary(net,
    #         input_data=(c, s),
    #         col_names=["input_size", "output_size", "num_params", "mult_adds"],
    #         # col_names=["num_params", "mult_adds"]
    #         )
    
    # # 看 torch.save保存的模型的大小
    # torch.save(net, "test.pth")
    # size_bytes = os.path.getsize("test.pth")
    # size_mb = size_bytes / 1024 / 1024
    # print(f"✅ 文件大小: {size_mb:.4f} MB")

    """
    Total params: 5,032,867
    Total mult-adds (G): 1.37
    ✅ 文件大小: 19.2570 MB
    """



if __name__ == "__main__":
    testSamamout1()


