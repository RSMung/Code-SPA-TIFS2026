import os

project_root = os.path.abspath('../../')
import sys

sys.path.append(project_root)


import torch.nn as nn


from SaMam.ARCHI.Patch_EmbedNN import PatchEmbedNN
from SaMam.ARCHI.VSSM import VSSM
from SaMam.ARCHI.LoE import LoE
from SaMam.ARCHI.StyleEmbedder import GlobalStyleEncoder
from SaMam.ARCHI.SAVSSG import SAVSSG
from SaMam.ARCHI.Decoder import Decoder_NN, Decoder_NN_x4
from workbench_utils import xavier_init_weights


"""
使用Unet跳跃连接结构改进SaMam, 命名为Content-Reserved Style-Aware Mamba, 简称CR-SAMAM
这是第一次改进, 命名为crsamam1
具体结构可以查看PalmprintUDA2.pptx的第32页
"""
class CrSaMam1(nn.Module):
    def __init__(self, nVSSMs=2,
                       nSAVSSMs=2,
                       nSAVSSGs=2,
                 embed_dim=256, patch_size=8, representation_dim=64,d_state=16,expand=2.,
                 compress_ratio=8, squeeze_factor=8,mamba_from_trion=1):
        super().__init__()

        print('-----------init SaMam model-----------')
        if mamba_from_trion == 1:
            print("inference by mamba-ssm, quick")
        elif mamba_from_trion == 0:
            print("inference by torch, much more slower")


        # 定义 content_encoder 模块
        self.content_encoder = nn.ModuleList()
        self.content_encoder.append(PatchEmbedNN(patch_size=patch_size, in_chans=3, embed_dim=embed_dim))
        for _ in range(nVSSMs):
            self.content_encoder.append(
                VSSM(
                    hidden_dim=embed_dim, 
                    d_state=d_state, 
                    expand=expand,
                    mamba_from_trion=mamba_from_trion
                )
            )
        self.content_encoder.append(LoE(num_feat=embed_dim, compress_ratio=compress_ratio, squeeze_factor=squeeze_factor))

        # 定义 style_encoder 模块
        self.style_encoder = nn.ModuleList()
        self.style_encoder.append(PatchEmbedNN(patch_size=patch_size, in_chans=3, embed_dim=embed_dim))
        for _ in range(nVSSMs):
            self.style_encoder.append(
                VSSM(hidden_dim=embed_dim, d_state=d_state, expand=expand, mamba_from_trion=mamba_from_trion))
        self.style_encoder.append(LoE(num_feat=embed_dim, compress_ratio=compress_ratio, squeeze_factor=squeeze_factor))

        # 定义 global_embedder 模块
        self.global_embedder = GlobalStyleEncoder(channels=embed_dim, representation_dim=representation_dim,embed_dim=embed_dim,patch_size=patch_size)

        # 定义 style_decoder 模块
        self.style_decoder = nn.ModuleList()
        for _ in range(nSAVSSGs):
            self.style_decoder.append(
                SAVSSG(
                    nSAVSSMs=nSAVSSMs, hidden_dim=embed_dim,
                    d_state=d_state, expand=expand,
                    representation_dim=representation_dim,
                    compress_ratio=compress_ratio,
                    squeeze_factor=squeeze_factor,
                    mamba_from_trion=mamba_from_trion
                )
            )
        self.nSAVSSGs = nSAVSSGs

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
        # 提取内容特征
        # 0 out_patch_embed
        # 1 out_vssm1
        # 2 out_vssm2
        # 3 out_LoE
        contetn_outputs = []
        for layer in self.content_encoder:
            content = layer(content)
            contetn_outputs.append(content)
        # print(f"last content features shape:{content[-1].shape}")
        
        # 提取风格特征
        for layer in self.style_encoder:
            style = layer(style)
        # print(f"style shape:{style.shape}")
        style_embedding = self.global_embedder(style)

        # out_LoE + out_vssm2 送入 style_decoder 的第 1 层
        out_savssg1 = self.style_decoder[0](
            (contetn_outputs[3] + contetn_outputs[2]),
            style_embedding
        )

        # out_savssg1 + out_vssm1 送入 style_decoder 的第 2 层
        out_savssg2 = self.style_decoder[0](
            (out_savssg1 + contetn_outputs[1]),
            style_embedding
        )

        # out_savssg2 + out_patch_embed 送入 decoder
        Ics = self.decoder((out_savssg2 + contetn_outputs[0]))
        return Ics




def testCrSaMam1():
    import torch
    net = CrSaMam1(embed_dim=256, patch_size=8, representation_dim=64, d_state=16, expand=2.,
                compress_ratio=8, squeeze_factor=8, mamba_from_trion=1).cuda()
    img_size = 128
    c = torch.randn((1, 3, img_size, img_size)).cuda()
    s = torch.randn((1, 3, img_size, img_size)).cuda()
    out = net.forward(c, s)
    print(f"out.shape:{out.shape}")

    # print("--------- torchinfo -------")
    # from torchinfo import summary
    # summary(net,
    #         input_data=(c, s),
    #         col_names=["input_size", "output_size", "num_params", "mult_adds"],
    #         # col_names=["num_params", "mult_adds"]
    #         )
    #
    # # 看 torch.save保存的模型的大小
    # torch.save(net, "test.pth")
    # size_bytes = os.path.getsize("test.pth")
    # size_mb = size_bytes / 1024 / 1024
    # print(f"✅ 文件大小: {size_mb:.4f} MB")



if __name__ == "__main__":
    testCrSaMam1()


