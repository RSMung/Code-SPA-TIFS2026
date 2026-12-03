from pathlib import Path

import torch
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import LearningRateMonitor, EarlyStopping, Callback
from Stm.TRAIN.lightning_module import dataset
from Stm.TRAIN.lightning_module.datamodule import PalmEndlessDataModule
from Stm.TRAIN.lightning_module.lightningmodel import LightningModel

from EasyLossUtil.global_utils import ParamsParent, checkDir

from Stm.TRAIN.logger import TensorBoardImageLogger
from workbench_utils import prepareEnv

import get_dataloader   # !!!implement the get_dataloader() function according to your dataset code

def build_ckp_path(ckp_time_stamp, dataset_name, model_name):
    assert ckp_time_stamp is not None
    assert dataset_name is not None
    assert model_name is not None

    # 当前文件所在目录
    root_dir = Path(__file__).resolve().parent
    # 构建 checkpoint 根目录，并检查
    ckp_root_path = root_dir / "ckp" / ckp_time_stamp
    checkDir(ckp_root_path)

    # 模型 checkpoint 文件路径
    model_ckp_path = ckp_root_path / f"{dataset_name}_{model_name}_{ckp_time_stamp}"

    # # 日志 路径
    # log_root_path = root_dir / "log" / f"log_{ckp_time_stamp}"
    log_root_path = root_dir / "log"
    checkDir(log_root_path)
    return model_ckp_path, log_root_path


class TrainStmParams(ParamsParent):
    # region casia
    # ---------------------------------------------
    dataset_name = "casia"

    # proportion = "p_3_1_2"
    proportion = "p_4_0_2"
    norm_type = "n1"

    img_size = 128
    in_c = 3
    n_class = 200
    # ---------------------------------------------
    # endregion

    # region xjtu_up_mini
    # ---------------------------------------------
    # dataset_name = "xjtu_up_mini"

    # # proportion = "p4_1_5"
    # proportion = "p5_0_5"
    # norm_type = "n1"

    # img_size = 128
    # in_c = 3
    # n_class = 190
    # ---------------------------------------------
    # endregion

    # gpu_id = 0
    # gpu_id = 1
    # gpu_id = 2
    # gpu_id = 3
    gpus = [0]
    # gpus = [1]
    # gpus = [2]
    # gpus = [3]
    # gpus = [1, 2]

    # 网络以及训练参数
    noise_dim = 16
    style_code_dim = 64

    # batch_size = 8
    # batch_size = 12
    batch_size = 16
    # batch_size = 24
    # batch_size = 28
    # batch_size = 32
    # batch_size = 64
    lr = 1e-4
    # lr = 1e-5

    # SaMam 参数
    # model
    # max_epochs = 1000
    iterations = 200000
    # iterations = 100000
    # iterations = 60000
    # iterations = 200
    # iterations = 3
    # iterations = 2
    # iterations = 1
    val_interval = 1000
    # val_interval = 200
    # val_interval = 50
    # val_interval = 1

    early_stop_patience = 100

    nVSSMs = 2
    nSAVSSMs = 2
    nSAVSSGs = 2
    embed_dim = 256
    patch_size = 8
    representation_dim = 64
    d_state = 16
    expand = 2.0
    compress_ratio = 8
    squeeze_factor = 8
    mamba_from_trion = 1

    content_weight = 40.0
    # style_weight = 2.0
    # style_weight = 3.0
    # style_weight = 6.0
    style_weight = 12.0
    lambda1 = 50.0
    lambda2 = 1.0
    # lambda_cyc = 15
    lambda_cyc = 0
    # lambda_edge_loss = 600
    # lambda_edge_loss = 60
    # lambda_edge_loss = 1
    lambda_edge_loss = 0
    
    model_name = "stm1"


    # 是否使用进度条
    use_tqdm = False
    # use_tqdm = True

    load_checkpoint_flag = False

    ckp_time_stamp = "test"   # stm1  实验 test

    log_flag = f"{ckp_time_stamp}+{dataset_name}+stm1+xavier_init_weights+value_clip"

    # get the ckp path and loss path
    model_ckp_path, log_root_path = build_ckp_path(
        ckp_time_stamp, dataset_name, model_name
    )


class NaNDetectorCallback(Callback):
    def on_before_optimizer_step(self, trainer, pl_module, optimizer):
        # 检查 loss 是否为 NaN 或 Inf
        loss = trainer.logged_metrics.get("loss", None)
        if loss is not None and not torch.isfinite(loss):
            print(f"[⚠️ NaNDetector] Step {trainer.global_step} - Loss is NaN or Inf: {loss.item()}")
            trainer.should_stop = True  # 停止训练

        # 检查每个参数的梯度
        for name, param in pl_module.named_parameters():
            if param.grad is not None and not torch.isfinite(param.grad).all():
                print(f"[⚠️ NaNDetector] Step {trainer.global_step} - Gradient for {name} has NaN or Inf!")
                trainer.should_stop = True  # 停止训练




def train_stm_main():
    # ------------------------------
    # -- init the env
    # ------------------------------
    prepareEnv()
    torch.set_float32_matmul_precision('medium')  # 或 'high'

    # 生成随机数
    import random
    import numpy as np
    print("random.random():", random.random())
    print("np.random.rand():", np.random.rand())
    print("torch.rand(1):", torch.rand(1))

    # ------------------------------
    # -- init src train params
    # ------------------------------
    params = TrainStmParams()
    print(params)

    # gpus = []
    # for i in args['gpus']:
    #     gpus.append(int(i))

    if not params.load_checkpoint_flag:
        # 加载 模型
        print("从零开始训练模型")
        max_epochs = 1
        model = LightningModel(
            params.nVSSMs, params.nSAVSSMs, params.nSAVSSGs,
            params.embed_dim, params.patch_size, params.representation_dim, 
            params.d_state, params.expand, params.compress_ratio,
            params.squeeze_factor, params.mamba_from_trion,

            model_ckp_path = params.model_ckp_path,

            style_weight=params.style_weight,
            content_weight=params.content_weight,
            lambda1=params.lambda1, lambda2=params.lambda2,
            lambda_edge_loss=params.lambda_edge_loss,
            lambda_cyc=params.lambda_cyc,
            lr=params.lr,
            model_name=params.model_name
        )
    else:
        print("加载预训练模型")
        max_epochs = torch.load(params.model_ckp_path)['epoch'] + 1
        model = LightningModel.load_from_checkpoint(checkpoint_path=params.model_ckp_path)

    # ------------------------------
    # -- load data
    # ------------------------------
    src_train_dataloader = get_dataloader(
        params.dataset_name,
        phase="train",
        img_size=params.img_size,
        batch_size=params.batch_size,
        proportion=params.proportion,
        norm_type=params.norm_type
    )
    print(f"len(src_train_dataloader.dataset): {len(src_train_dataloader.dataset)}")
    tgt_train_dataloader = get_dataloader(
        params.dataset_name,
        phase="train",
        img_size=params.img_size,
        batch_size=params.batch_size,
        proportion=params.proportion,
        norm_type=params.norm_type
    )
    print(f"len(tgt_train_dataloader.dataset): {len(tgt_train_dataloader.dataset)}")
    datamodule = PalmEndlessDataModule(
        content_loader=src_train_dataloader,
        style_loader=tgt_train_dataloader,
        batch_size=params.batch_size
    )

    logger = TensorBoardImageLogger.instance(
        params.log_root_path,
        name=params.log_flag,
        default_hp_metric = False,
        log_graph=False
    )
    lr_monitor = LearningRateMonitor(logging_interval='step')
    early_stop_callback = EarlyStopping(
        monitor='train_loss',  # 监控的验证指标名称，通常是 val_loss 或 val_acc 等
        patience=params.early_stop_patience,  # 连续多少个 epoch 没有提升后停止
        # verbose=True,  # 是否打印日志
        mode='min'  # 'min' 表示指标越小越好（如 val_loss），'max' 表示越大越好（如 val_acc）
    )
    naNDetectorCallback = NaNDetectorCallback()
    trainer = Trainer(
        accelerator="gpu",
        devices=params.gpus,
        max_epochs=max_epochs,
        # max_epochs=params.max_epochs,
        max_steps=params.iterations,
        val_check_interval=params.val_interval,
        logger=logger,
        callbacks=[lr_monitor, early_stop_callback, naNDetectorCallback],
        enable_progress_bar = params.use_tqdm,
        precision=32,
        gradient_clip_val=1.0,
        # strategy="ddp"
        log_every_n_steps=50
    )

    trainer.fit(model, datamodule=datamodule)
    trainer.save_checkpoint(str(params.model_ckp_path) + "_train_end")



if __name__ == '__main__':
    pass
