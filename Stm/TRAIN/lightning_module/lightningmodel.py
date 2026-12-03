import pytorch_lightning as pl
import torch
from torch.optim import Adam
from torch.optim.lr_scheduler import LambdaLR
from torchvision.utils import make_grid

from Stm.LOSS.losses import Integration_loss
from Stm.MODEL.stm1_model import Stm1
from workbench_utils import denormalize

# import lpips
#
# from pytorch_fid import calculate_fid_by_images


def check_input_nan(x, name='input'):
    if not torch.isfinite(x).all():
        print(f"[Warning] {name} contains NaN or Inf")


def build_stylization_grid(content_imgs, style_imgs, stylized_imgs, max_samples=4):
    if content_imgs.shape[0] > max_samples:
        content_imgs = content_imgs[:max_samples,]
        style_imgs = style_imgs[:max_samples,]
        stylized_imgs = stylized_imgs[:max_samples,]
    elif content_imgs.shape[0] < max_samples:
        raise RuntimeError(f"content_imgs.shape[0]:{content_imgs.shape[0]}")

    """
    We suppose that blue is content, green is style, fake green is stylized images
    there will be 3 rows and batch_size columns as follows:
    blue            blue
    green           green
    fake green      fake green
    Then tensor's shape:
    [batch_size, c, h, w]
    """
    # [3*batch_size, c, h, w]
    sample_data = torch.concat(
        (
            content_imgs, style_imgs, stylized_imgs
        ),
        dim=0
    )
    # denormalize
    sample_data = denormalize(sample_data, norm_type='n1')
    grid = make_grid(sample_data, nrow=max_samples)
    return grid


class LightningModel(pl.LightningModule):

    def __init__(self,
                 # model setting
                 nVSSMs, nSAVSSMs, nSAVSSGs,
                 embed_dim, patch_size, representation_dim, 
                 d_state, expand, compress_ratio, 
                 squeeze_factor, mamba_from_trion,

                 model_ckp_path,

                #  # loss setting
                #  style_weight=7.0,
                #  content_weight=7.0,
                #  lambda1=70.0, lambda2=1.0,
                #  lambda_cyc = 1.0,

                style_weight=80.0,
                content_weight=2.0,
                lambda1=50.0, 
                lambda2=1.0,
                lambda_edge_loss=600,
                lambda_cyc = 0,

                 lr=0.0001,

                 model_name="stm1",

                 **_):
        super().__init__()
        self.validation_step_outputs = []
        self.save_hyperparameters()

        self.lr = lr
        self.content_weight = content_weight
        self.style_weight = style_weight
        self.lambda1 = lambda1
        self.lambda2 = lambda2
        self.lambda_edge_loss = lambda_edge_loss
        self.lambda_cyc = lambda_cyc

        # Style loss
        self.loss_func = Integration_loss(
            content_weight=content_weight,
            style_weight=style_weight,
            lambda1=lambda1,
            lambda2=lambda2,
            lambda_edge_loss=lambda_edge_loss,
            lambda_cyc=lambda_cyc
        )

        # Model
        if model_name == "stm1":
            self.model = Stm1(
                nVSSMs=nVSSMs,
                nSAVSSGs=nSAVSSGs,
                embed_dim=embed_dim,
                patch_size=patch_size,
                expand=expand,
                compress_ratio=compress_ratio,
                squeeze_factor=squeeze_factor
            ).cuda()
        else:
            raise RuntimeError(f"model_type:{model_name} is invalid!")
        print(f"type(self.model):{type(self.model)}")

        self.model_ckp_path = model_ckp_path

    def forward(self, content, style):
        return self.model(content, style)

    def training_step(self, batch, batch_idx):
        return self.shared_step(batch, 'train_model')

    def validation_step(self, batch, batch_idx):
        return self.shared_step(batch, 'val')

    def shared_step(self, batch, step):
        content, style = batch['content'], batch['style']

        check_input_nan(content, 'content')
        check_input_nan(style, 'style')

        batch_size = content.shape[0]
        # print(f"content:{content.shape}")  # [B, C, H, W]
        # print(f"style:{style.shape}")  # [B, C, H, W]

        Ics = []
        for i in range(0, batch_size):
            content_i = content[i:i + 1, :, :, :]
            style_i = style[i:i + 1, :, :, :]
            output_i = self.model(content_i, style_i)
            Ics.append(output_i)
        Ics = torch.cat(Ics, 0)  # [B, C, H, W]
        # print(f"Ics:{Ics.shape}")  # [B, C, H, W]

        if self.lambda_cyc != 0:
            # 使用 content_images 引导将 Ics 转换回 原始域图像 
            output_Icsc = []
            for i in range(0, batch_size):
                content_i = content[i:i + 1, :, :, :]
                cs_i = Ics[i:i + 1, :, :, :]
                output_csc = self.model(cs_i, content_i)
                output_Icsc.append(output_csc)
            output_Icsc = torch.cat(output_Icsc, 0)  # [B, C, H, W]
        else:
            output_Icsc = None


        output_Icc = []
        output_Iss = []
        '''
        Attention: mamba by trion can not inject various style information in a batch to A,D directly. 
        So we generate output stylized results one by one. This is similar to Gradient Accumulation.
        '''
        for i in range(0, batch_size):
            content_i = content[i:i + 1, :, :, :]
            Icc = self.model(content_i, content_i)
            output_Icc.append(Icc)

            style_i = style[i:i + 1, :, :, :]
            Iss = self.model(style_i, style_i)
            output_Iss.append(Iss)
        output_Icc = torch.cat(output_Icc, 0)
        output_Iss = torch.cat(output_Iss, 0)

        check_input_nan(output_Icc, 'output_Icc')
        check_input_nan(output_Iss, 'output_Iss')
        check_input_nan(Ics, 'Ics')

        losses = self.loss_func(
            Ics, output_Icc, output_Iss, content, style, output_Icsc
            # Ics, samples_cc, samples_ss, samples_c, samples_s, samples_Icsc
        )
        content_loss = losses["loss_content"]
        style_loss = losses["loss_style"]
        identity_loss1 = losses["loss_lambda1"]
        identity_loss2 = losses["loss_lambda2"]

        self.log(rf'loss_content', content_loss.item())
        self.log(rf'loss_style', style_loss.item())

        self.log(rf'id_loss1', identity_loss1.item())
        self.log(rf'id_loss2', identity_loss2.item())

        if self.lambda_cyc != 0:
            cyc_loss = losses["loss_cycle"]
            self.log(rf'cyc_loss', cyc_loss.item())
        else:
            cyc_loss = torch.tensor(0.0).cuda()

        if self.lambda_edge_loss != 0:
            edge_loss = losses["loss_edge"]
            self.log(rf'edge_loss', edge_loss.item())
        else:
            edge_loss = torch.tensor(0.0).cuda()

        total_loss = content_loss + style_loss + identity_loss1 + identity_loss2 + cyc_loss + edge_loss


        self.log(rf'train_loss', total_loss.item())

        # Return output only for validation step
        if step == 'val':

            self.validation_step_outputs.append({
                'loss': total_loss,
                'output': Ics,  # [B, C, H, W]
                'content': content,  # [B, C, H, W]
                'style': style  # [B, C, H, W]
            })

            return {
                'loss': total_loss,
                'output': Ics,
            }

        return total_loss

    def on_validation_epoch_end(self):
        outputs = self.validation_step_outputs
        if self.global_step == 0:
            return

        self.trainer.save_checkpoint(self.model_ckp_path)

        with torch.no_grad():
            stylized_imgs = [x['output'] for x in outputs]
            content_imgs = [x['content'] for x in outputs]
            style_imgs = [x['style'] for x in outputs]

            content_imgs = torch.concat(content_imgs, dim=0)
            style_imgs = torch.concat(style_imgs, dim=0)
            stylized_imgs = torch.concat(stylized_imgs, dim=0)

            grid = build_stylization_grid(content_imgs, style_imgs, stylized_imgs)


            logger = self.logger.experiment
            logger.add_image(rf'val_img', grid, global_step=self.global_step)
            self.validation_step_outputs = []

    def configure_optimizers(self):
        optimizer = Adam(self.parameters(), lr=self.lr)

        def lr_lambda(iter):
            # return 1 / (1 + 0.00002 * iter)
            return 1 / (1 + 2e-5 * iter)

        lr_scheduler = LambdaLR(optimizer, lr_lambda=lr_lambda)

        return {
            'optimizer': optimizer,
            'lr_scheduler': {
                "scheduler": lr_scheduler,
                "interval": "step",
                "frequency": 1,
            },
        }
