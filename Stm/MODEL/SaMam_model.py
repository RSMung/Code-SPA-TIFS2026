
import os

project_root = os.path.abspath('../../')
import sys

sys.path.append(project_root)

import torch.nn as nn

from SaMam.ARCHI.Patch_EmbedNN import PatchEmbedNN
from SaMam.ARCHI.StyleEmbedder import GlobalStyleEncoder
from SaMam.ARCHI.VSSM import VSSM
from SaMam.ARCHI.SAVSSG import SAVSSG
from SaMam.ARCHI.Decoder import Decoder_NN, Decoder_NN_x4
from SaMam.ARCHI.LoE import LoE

from workbench_utils import xavier_init_weights


class SaMam(nn.Module):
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



        content_encoder = [PatchEmbedNN(patch_size=patch_size, in_chans=3, embed_dim=embed_dim)]
        for _ in range(nVSSMs):
            content_encoder.append(
                VSSM(
                    hidden_dim=embed_dim, 
                    d_state=d_state, 
                    expand=expand,
                    mamba_from_trion=mamba_from_trion
                )
            )
        content_encoder.append(LoE(num_feat=embed_dim, compress_ratio=compress_ratio,squeeze_factor=squeeze_factor))
        self.content_encoder = nn.Sequential(*content_encoder)

        style_encoder = [PatchEmbedNN(patch_size=patch_size, in_chans=3, embed_dim=embed_dim)]
        for _ in range(nVSSMs):
            style_encoder.append(
                VSSM(hidden_dim=embed_dim, d_state=d_state, expand=expand, mamba_from_trion=mamba_from_trion))
        style_encoder.append(LoE(num_feat=embed_dim, compress_ratio=compress_ratio, squeeze_factor=squeeze_factor))
        self.style_encoder = nn.Sequential(*style_encoder)


        self.global_embedder = GlobalStyleEncoder(channels=embed_dim, representation_dim=representation_dim,embed_dim=embed_dim,patch_size=patch_size)


        SAVSSGs = [SAVSSG(
            nSAVSSMs=nSAVSSMs,hidden_dim=embed_dim, d_state=d_state, expand=expand, representation_dim=representation_dim,
                              compress_ratio=compress_ratio,squeeze_factor=squeeze_factor,mamba_from_trion=mamba_from_trion) \
                   for _ in range(nSAVSSGs)]
        self.SAVSSGs = nn.Sequential(*SAVSSGs)
        self.nSAVSSGs = nSAVSSGs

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
        content_f = self.content_encoder(content)
        style_f = self.style_encoder(style)

        style_embedding = self.global_embedder(style_f)

        # print(f"content_f: {content_f.shape}") # [1, 256, 16, 16]
        # print(f"style_embedding: {style_embedding.shape}") # [1, 64, 3, 3]

        res = content_f
        for i in range(self.nSAVSSGs):
            res = self.SAVSSGs[i](res, style_embedding)

        # print(f"res: {res.shape}")  # [1, 256, 16, 16]
        Ics = self.decoder(res)

        return Ics



def get_params_num(model):
    model_para = sum(param.numel() for param in model.parameters())
    print('# MODEL parameters:' + str(model_para / 1000 ** 2) + 'M', '\n')
    return model_para


def get_macs_num(model):
    pass


def test_samam():
    import torch

    net = SaMam(embed_dim=256, patch_size=8, representation_dim=64, d_state=16, expand=2.,
                compress_ratio=8, squeeze_factor=8, mamba_from_trion=1).cuda()

    # img_size = 512
    # img_size = 256
    img_size = 128
    c = torch.randn((1, 3, img_size, img_size)).cuda()
    s = torch.randn((1, 3, img_size, img_size)).cuda()
    # out = net.forward(c, s)
    # print(f"out.shape:{out.shape}")

    # print("---------thop-------")
    # # thop 不准确
    # from thop import profile
    #
    # # flops, params = profile(net, (c,s))
    # flops, params = profile(net, (c, s))
    # print('MACs: ', flops, 'params: ', params)
    #
    # print('MACs = ' + str(flops / 1000 ** 3) + 'G')
    # print('Params = ' + str(params / 1000 ** 2) + 'M')
    # # MACs = 1.936750656G
    # # Params = 18.567783M



    # print("--------- for loop -------")
    # model_para = sum(param.numel() for param in net.parameters())
    # print('# MODEL parameters:' + str(model_para / 1000 ** 2) + 'M', '\n')



    print("--------- torchinfo -------")
    from torchinfo import summary
    summary(net,
            input_data=(c, s),
            col_names=["input_size", "output_size", "num_params", "mult_adds"],
            # col_names=["num_params", "mult_adds"]
            )
    # 19,772,007
    # mult-adds (G): 1.40



    # print("--------- ptflops -------")
    # from ptflops import get_model_complexity_info
    #
    # # 假设你有个模型 net，它接受两个输入
    # def input_constructor(input_res):
    #     # 这里模拟输入，注意：返回值必须是 tuple
    #     return dict(content=c, style=s)
    #
    # # 输入大小 (H, W) - 因为 get_model_complexity_info 默认只支持单输入时传 shape
    # macs, params = get_model_complexity_info(
    #     net,
    #     input_res=(128, 128),  # 只传每个图像的高宽
    #     input_constructor=input_constructor,
    #     as_strings=True,
    #     print_per_layer_stat=False,
    #     verbose=True
    # )
    #
    # print(f"✅ MACs: \n{macs}\n") # 1.94
    # print(f"✅ Params: \n{params}\n") # 19.77

    # print("-------------------fvcore-------------------")
    # from fvcore.nn import FlopCountAnalysis, parameter_count_table, parameter_count
    # # 输入张量（BCHW）
    # # input_tensor = torch.randn(1, 3, 224, 224)
    #
    # # 统计 FLOPs
    # flops = FlopCountAnalysis(
    #     net,
    #     (c, s)
    # )
    # print(f"🔢 FLOPs: \n{flops.total() / 1e9}\nGFLOPs") # 2.21
    #
    # # 打印详细层级分析
    # # print(flops.by_module())
    #
    # # # 统计参数量
    # # print(parameter_count_table(net))
    #
    # total_params = parameter_count(net)[""]
    # print(f"✅ Total Parameters: \n{total_params / 1e6:.2f}\n M") # 19.77




    # 看 torch.save保存的模型的大小
    torch.save(net, "test.pth")
    size_bytes = os.path.getsize("test.pth")
    size_mb = size_bytes / 1024 / 1024
    print(f"✅ 文件大小: {size_mb:.4f} MB")


def test_content_encoder():
    print("test_content_encoder")
    import torch
    net = SaMam(embed_dim=256, patch_size=8, representation_dim=64, d_state=16, expand=2.,
                compress_ratio=8, squeeze_factor=8, mamba_from_trion=1).cuda()
    # img_size = 512
    # img_size = 256
    img_size = 128
    # s = torch.randn((1, 3, img_size, img_size)).cuda()

    # flops, params = profile(net, (c,s))
    # flops, params = profile(net.style_encoder, s)
    ce = net.content_encoder

    model_para = sum(param.numel() for param in ce.parameters())
    print('# MODEL parameters:' + str(model_para / 1000 ** 2) + 'M', '\n')

    from torchinfo import summary
    summary(ce,
            input_data=(torch.randn(1, 3, img_size, img_size).cuda(),),  # content
            col_names=["input_size", "output_size", "num_params", "params_percent"],
            depth=3)

    # 看 torch.save保存的模型的大小
    torch.save(ce, "test.pth")
    size_bytes = os.path.getsize("test.pth")
    size_mb = size_bytes / 1024 / 1024
    print(f"✅ 文件大小: {size_mb:.4f} MB")


def test_style_encoder():
    import torch
    net = SaMam(embed_dim=256, patch_size=8, representation_dim=64, d_state=16, expand=2.,
                compress_ratio=8, squeeze_factor=8, mamba_from_trion=1).cuda()
    # img_size = 512
    # img_size = 256
    img_size = 128
    # s = torch.randn((1, 3, img_size, img_size)).cuda()
    # out = net.style_encoder(s)
    # print(f"out.shape:{out.shape}")

    # from thop import profile
    #
    # # flops, params = profile(net, (c,s))
    # # flops, params = profile(net.style_encoder, s)
    se = net.style_encoder
    # flops, params = profile(se, inputs=(s,))
    # print('MACs: ', flops, 'params: ', params)
    #
    # print('MACs = ' + str(flops / 1000 ** 3) + 'G')
    # print('Params = ' + str(params / 1000 ** 2) + 'M')

    model_para = sum(param.numel() for param in se.parameters())
    print('# MODEL parameters:' + str(model_para / 1000 ** 2) + 'M', '\n')


    from torchinfo import summary
    summary(se,
            input_data=(torch.randn(1, 3, img_size, img_size).cuda(),),  # style
            col_names=["input_size", "output_size", "num_params", "params_percent"],
            depth=3)

    # 看 torch.save保存的模型的大小
    torch.save(se, "test_style_encoder.pth")
    size_bytes = os.path.getsize("test_style_encoder.pth")
    size_mb = size_bytes / 1024 / 1024
    print(f"✅ 文件大小: {size_mb:.4f} MB")


class TestStyleDecoder(nn.Module):
    def __init__(self, SAVSSGs):
        super(TestStyleDecoder, self).__init__()
        self.SAVSSGs = SAVSSGs
        self.nSAVSSGs = len(SAVSSGs)

    def forward(self, c, s):
        # print(f"c:{c.shape}")
        # print(f"s:{s.shape}")
        for i in range(self.nSAVSSGs):
            c = self.SAVSSGs[i](c, s)
        return c





def test_style_decoder():
    import torch
    net = SaMam(embed_dim=256, patch_size=8, representation_dim=64, d_state=16, expand=2.,
                compress_ratio=8, squeeze_factor=8, mamba_from_trion=1).cuda()
    # img_size = 512
    # img_size = 256
    img_size = 128

    # sd = net.SAVSSGs
    sd = TestStyleDecoder(net.SAVSSGs)
    # print(sd)

    model_para = sum(param.numel() for param in sd.parameters())
    print('# MODEL parameters:' + str(model_para / 1000 ** 2) + 'M', '\n')



    from torchinfo import summary
    summary(sd,
            input_data=(torch.randn(1, 256, img_size//8, img_size//8).cuda(),  # content
                        torch.randn(1, 64, 3, 3).cuda()),  # style
            col_names=["input_size", "output_size", "num_params", "params_percent"],
            depth=3)

    # 看 torch.save保存的模型的大小
    torch.save(sd, "test.pth")
    size_bytes = os.path.getsize("test.pth")
    size_mb = size_bytes / 1024 / 1024
    print(f"✅ 文件大小: {size_mb:.4f} MB")


def test_global_embedder():
    import torch
    net = SaMam(embed_dim=256, patch_size=8, representation_dim=64, d_state=16, expand=2.,
                compress_ratio=8, squeeze_factor=8, mamba_from_trion=1).cuda()
    global_embedder = net.global_embedder

    model_para = sum(param.numel() for param in global_embedder.parameters())
    print('# MODEL parameters:' + str(model_para / 1000 ** 2) + 'M', '\n')

    from torchinfo import summary
    summary(global_embedder,
            input_data=(torch.randn(1, 256, 16, 16).cuda(),),  # style
            col_names=["input_size", "output_size", "num_params", "params_percent"],
            depth=3)

    # 看 torch.save保存的模型的大小
    torch.save(global_embedder, "test.pth")
    size_bytes = os.path.getsize("test.pth")
    size_mb = size_bytes / 1024 / 1024
    print(f"✅ 文件大小: {size_mb:.4f} MB")


def test_decoder():
    print("test_decoder")
    import torch
    net = SaMam(embed_dim=256, patch_size=8, representation_dim=64, d_state=16, expand=2.,
                compress_ratio=8, squeeze_factor=8, mamba_from_trion=1).cuda()
    decoder = net.decoder

    model_para = sum(param.numel() for param in decoder.parameters())
    print('# MODEL parameters:' + str(model_para / 1000 ** 2) + 'M', '\n')

    from torchinfo import summary
    summary(decoder,
            input_data=(torch.randn(1, 256, 16, 16).cuda(),),  # style
            col_names=["input_size", "output_size", "num_params", "params_percent"],
            depth=3)

    # 看 torch.save保存的模型的大小
    torch.save(decoder, "test.pth")
    size_bytes = os.path.getsize("test.pth")
    size_mb = size_bytes / 1024 / 1024
    print(f"✅ 文件大小: {size_mb:.4f} MB")



if __name__ == '__main__':
    # test_samam()
    # test_style_encoder()
    # test_content_encoder()
    # test_style_decoder()
    # test_global_embedder()
    test_decoder()

    # import torch
    #
    # net = SaMam(embed_dim=256, patch_size=8, representation_dim=64, d_state=16, expand=2.,
    #             compress_ratio=8, squeeze_factor=8, mamba_from_trion=1).cuda()
    #
    # print('# net parameters:', sum(param.numel() for param in net.parameters()), '\n')
    #
    # c = torch.randn((1, 3, 512, 512)).cuda()
    # s = torch.randn((1, 3, 512, 512)).cuda()
    # out = net.forward(c, s)
    # print(out.shape)
    #
    # import torch
    # from thop import profile
    #
    # flops, params = profile(net, (c, s))
    # print('MACs: ', flops, 'params: ', params)
    #
    # print('MACs = ' + str(flops / 1000 ** 3) + 'G')
    # print('Params = ' + str(params / 1000 ** 2) + 'M')
    #
    # model_para = sum(param.numel() for param in net.parameters())
    # print('# MODEL parameters:' + str(model_para / 1000 ** 2) + 'M', '\n')


