# from typing import Any
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from EasyLossUtil.global_utils import ParamsParent, checkDir
from EasyLossUtil.easyLossUtil import EasyLossUtil
from EasyLossUtil.quickAverageMethod import QuickAverageMethod
from stm_jmmd.jmmd_loss import GaussianKernel, JointMultipleKernelMaximumMeanDiscrepancy, Theta
import get_dataloader   # !!!implement the get_dataloader() function according to your dataset code
from normal_cls.model.get_model import define_model
from normal_cls.trainNormalCls import eval_procedure
from workbench_utils import prepareEnv
import torch.optim as optim
import torch.optim.lr_scheduler as lr_scheduler
import time
from datetime import timedelta
from tqdm import tqdm


def build_ckp_path(ckp_time_stamp, dataset_name, model_name):
    assert ckp_time_stamp is not None
    assert dataset_name is not None
    assert model_name is not None
    # 当前文件的路径
    current_path = os.path.abspath(__file__)
    # 当前文件所在的目录
    root_dir = os.path.dirname(current_path)
    # the path for saving model checkpoints
    ckp_root_path = os.path.join(root_dir, "ckp", ckp_time_stamp)
    checkDir(ckp_root_path)
    model_ckp_path = os.path.join(
        ckp_root_path,
        dataset_name + "_" + model_name + "_" + ckp_time_stamp
    )
    # the path for saving loss data
    loss_root_path = os.path.join(root_dir, "loss", "loss_" + ckp_time_stamp)

    return model_ckp_path, loss_root_path, root_dir


class TrainStmJmmdParams(ParamsParent):
    #region casia
    # ---------------------------------------------
    dataset_name = "casia"

    # src_dataset_name = "casia_d1"
    # # tgt_dataset_name = "casia_d2"
    # # tgt_dataset_name = "casia_d3"
    # # tgt_dataset_name = "casia_d4"
    # # tgt_dataset_name = "casia_d5"
    # tgt_dataset_name = "casia_d6"

    # src_dataset_name = "casia_d2"
    # # tgt_dataset_name = "casia_d1"
    # # tgt_dataset_name = "casia_d3"
    # # tgt_dataset_name = "casia_d4"
    # # tgt_dataset_name = "casia_d5"
    # tgt_dataset_name = "casia_d6"

    # src_dataset_name = "casia_d3"
    # # tgt_dataset_name = "casia_d1"
    # # tgt_dataset_name = "casia_d2"
    # # tgt_dataset_name = "casia_d4"
    # # tgt_dataset_name = "casia_d5"
    # tgt_dataset_name = "casia_d6"

    # src_dataset_name = "casia_d4"
    # # tgt_dataset_name = "casia_d1"
    # # tgt_dataset_name = "casia_d2"
    # # tgt_dataset_name = "casia_d3"
    # # tgt_dataset_name = "casia_d5"
    # tgt_dataset_name = "casia_d6"

    # src_dataset_name = "casia_d5"
    # # tgt_dataset_name = "casia_d1"
    # # tgt_dataset_name = "casia_d2"
    # # tgt_dataset_name = "casia_d3"
    # # tgt_dataset_name = "casia_d4"
    # tgt_dataset_name = "casia_d6"

    src_dataset_name = "casia_d6"
    # tgt_dataset_name = "casia_d1"
    # tgt_dataset_name = "casia_d2"
    # tgt_dataset_name = "casia_d3"
    # tgt_dataset_name = "casia_d4"
    tgt_dataset_name = "casia_d5"

    proportion = "p_3_1_2"
    norm_type = "n1"

    img_size = 128
    in_c = 3
    n_class = 200

    # 分类器的初始模型时间戳
    if src_dataset_name == "casia_d1":
        src_normal_cls_ckp_time_stamp = "2023-12-04_22-07"   # 实验262   d1   128   mcs3
    elif src_dataset_name == "casia_d2":
        src_normal_cls_ckp_time_stamp = "2023-12-05_11-21"   # 实验265   d2   128   mcs3
    elif src_dataset_name == "casia_d3":
        src_normal_cls_ckp_time_stamp = "2023-12-05_15-53"   # 实验266   d3   128   mcs3
    elif src_dataset_name == "casia_d4":
        src_normal_cls_ckp_time_stamp = "2023-12-05_16-00"   # 实验267   d4   128   mcs3
    elif src_dataset_name == "casia_d5":
        src_normal_cls_ckp_time_stamp = "2023-12-05_16-01"   # 实验268   d5   128   mcs3
    elif src_dataset_name == "casia_d6":
        src_normal_cls_ckp_time_stamp = "2023-12-05_16-02"   # 实验269   d6   128   mcs3
    else:
        raise RuntimeError(f"src_dataset_name:{src_dataset_name} is invalid!")

    # the checkpoints time stamp of stm
    samam_ckp_time_stamp = "2025-07-20_11-30"   # stm1   实验 1046
    # ---------------------------------------------
    #endregion


    #region xjtu_up_mini
    # ---------------------------------------------
    # dataset_name = "xjtu_up_mini"

    # # src_dataset_name = "xjtu_up_mini_hf"
    # # # tgt_dataset_name = "xjtu_up_mini_hn"
    # # # tgt_dataset_name = "xjtu_up_mini_if"
    # # tgt_dataset_name = "xjtu_up_mini_in"

    # # src_dataset_name = "xjtu_up_mini_hn"
    # # # tgt_dataset_name = "xjtu_up_mini_hf"
    # # # tgt_dataset_name = "xjtu_up_mini_if"
    # # tgt_dataset_name = "xjtu_up_mini_in"

    # # src_dataset_name = "xjtu_up_mini_if"
    # # # tgt_dataset_name = "xjtu_up_mini_hf"
    # # # tgt_dataset_name = "xjtu_up_mini_hn"
    # # tgt_dataset_name = "xjtu_up_mini_in"

    # src_dataset_name = "xjtu_up_mini_in"
    # # tgt_dataset_name = "xjtu_up_mini_hf"
    # # tgt_dataset_name = "xjtu_up_mini_hn"
    # tgt_dataset_name = "xjtu_up_mini_if"


    # proportion = "p4_1_5"
    # norm_type = "n1"

    # img_size = 128
    # in_c = 3
    # n_class = 190

    # # 分类器的初始模型时间戳
    # if src_dataset_name == "xjtu_up_mini_hf":
    #     src_normal_cls_ckp_time_stamp = "2025-03-10_09-00"   # 实验 827   mcs1   xjtu_up_mini_hf   4:1:5
    # elif src_dataset_name == "xjtu_up_mini_hn":
    #     src_normal_cls_ckp_time_stamp = "2025-03-10_09-01"   # 实验 828   mcs1   xjtu_up_mini_hn   4:1:5
    # elif src_dataset_name == "xjtu_up_mini_if":
    #     src_normal_cls_ckp_time_stamp = "2025-03-10_09-02"   # 实验 829   mcs1   xjtu_up_mini_if   4:1:5
    # elif src_dataset_name == "xjtu_up_mini_in":
    #     src_normal_cls_ckp_time_stamp = "2025-03-10_09-03"   # 实验 830   mcs1   xjtu_up_mini_in   4:1:5
    # else:
    #     raise RuntimeError(f"src_dataset_name:{src_dataset_name} is invalid!")

    # # the checkpoints time stamp of samam
    # samam_ckp_time_stamp = "2025-06-17_23-00"   # stm1   实验 911
    # ---------------------------------------------
    #endregion

    # gpu_id = 0
    gpu_id = 1
    # gpu_id = 2
    # gpu_id = 3

    # 网络以及训练参数
    noise_dim = 16
    style_code_dim = 64
    
    batch_size = 8
    encoder_lr = 1e-5

    start_epochs = 0
    # 是否加载断点继续训练
    load_archive = False
    # load_archive = True

    # total_epochs = 1
    total_epochs = 1000
    # total_epochs = 1500

    model_name = "vgg16_4"
    feat_dim = 1024

    linear_jmmd = False
    adversarial_jmmd = False

    stylutil_type = "stm1"

    # params of samam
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

    # 是否使用进度条
    use_tqdm = False
    # use_tqdm = True
    # 是否快速调试
    quick_debug = False
    # quick_debug = True

    ckp_time_stamp = "test"

    # get the ckp path and loss path
    model_ckp_path, loss_root_path, root_dir = build_ckp_path(
        ckp_time_stamp, src_dataset_name+"2"+tgt_dataset_name, model_name
    )


class StyleTransferUtil:
    def __init__(self, params:TrainStmJmmdParams):
        """
        this class will transform the src imgs to specific domain according to the target images
        """
        self.params = params
        # print("我在这里1")
        # define and load different samam model according to type
        if params.stylutil_type == "samam" or params.stylutil_type == "crsamam1" or params.stylutil_type == "stm1":
            from Stm.TRAIN.lightning_module.lightningmodel import LightningModel
            ckp_root_path = os.path.join(
                os.path.dirname(params.root_dir),
                "SaMam", "TRAIN", "ckp"
            )
            samam_ckp_path = os.path.join(
                ckp_root_path,
                params.samam_ckp_time_stamp,
                f"{params.dataset_name}_{params.stylutil_type}_{params.samam_ckp_time_stamp}"
            )
            # self.model = LightningModel.load_from_checkpoint(checkpoint_path=samam_ckp_path)
            self.model = LightningModel.load_from_checkpoint(
                checkpoint_path=samam_ckp_path, 
                # map_location=f'cuda:{params.gpu_id}'
                map_location='cuda:0'
            )
            print(f"type(StyleTransferUtil.model.model):{type(self.model.model)}")
        else:
            raise RuntimeError(f"stylutil_type:{params.stylutil_type} is not valid!")
        # setup network
        self.model.eval()
        print(f"使用的 stylutil 的类型是: {params.stylutil_type}")
    
    def __call__(self, src_imgs:torch.Tensor, tgt_imgs:torch.Tensor):
        """
        this class will transform the src imgs to specific domain according to the tgt_imgs
        Args:
            src_imgs (:torch.Tensor): source images
            tgt_imgs (:torch.Tensor): target images
        """
        batch_size = src_imgs.shape[0]
        # print(f"src_imgs:{src_imgs.shape}")  # [B, C, H, W]
        # print(f"tgt_imgs:{tgt_imgs.shape}")  # [B, C, H, W]

        Ics = []
        for i in range(0, batch_size):
            content_i = src_imgs[i:i + 1, :, :, :]
            style_i = tgt_imgs[i:i + 1, :, :, :]
            output_i = self.model(content_i, style_i)
            Ics.append(output_i)
        Ics = torch.cat(Ics, 0)  # [B, C, H, W]
        # print(f"Ics:{Ics.shape}")  # [B, C, H, W]

        # # get the fake images
        # fake_imgs = self.model(src_imgs, tgt_imgs)
        return Ics



def train_procedure(
        params:TrainStmJmmdParams,
        tgt_model:nn.Module,
        styleTransferUtil:StyleTransferUtil,
        src_train_dataloader:DataLoader, 
        tgt_train_dataloader:DataLoader,
        tgt_test_dataloader:DataLoader
    ):
    # ------------------------------
    # -- init the util that is designed for visualizing data
    # ------------------------------
    loss_name = ['total_loss', 'jmmd_loss', 'ce_loss']
    lossUtil = EasyLossUtil(
        loss_name_list=loss_name,
        loss_root_dir=params.loss_root_path,
        loadArchive=params.load_archive
    )
    avgUtil = QuickAverageMethod(loss_name_list=loss_name)
    # ------------------------------
    # --  setup criterion and optimizer
    # ------------------------------
    optimizer_tgt = optim.AdamW(
        # chain(tgt_model.feat_extractor2.parameters(), tgt_model.fc.parameters()),
        tgt_model.parameters(),
        lr=params.encoder_lr,
        weight_decay=0.05
    )
    # Decay LR by a factor of 0.99 every 10 epochs
    step_lr_scheduler = lr_scheduler.StepLR(optimizer_tgt, step_size=10, gamma=0.99)

    # loss criterion
    ce_criterion = nn.CrossEntropyLoss()
    if params.adversarial_jmmd:
        thetas = [Theta(dim).cuda() for dim in (params.feat_dim, params.n_class)]
    else:
        thetas = None
    jmmd_loss_criterion = JointMultipleKernelMaximumMeanDiscrepancy(
        kernels=(
            [GaussianKernel(alpha=2 ** k) for k in range(-3, 2)],
            (GaussianKernel(sigma=0.92, track_running_stats=False),)
        ),
        linear=params.linear_jmmd, thetas=thetas
    ).cuda()
    # ------------------------------
    # --  train the model
    # ------------------------------
    for epoch in range(params.start_epochs, params.total_epochs):
        start_time = time.time()
        # setup network
        tgt_model.train()
        # reset avg util
        avgUtil.clearAllData()
        # setup the progress bar
        if params.use_tqdm:
            iter_object = tqdm(
                zip(src_train_dataloader, tgt_train_dataloader), 
                ncols=100, 
                total=len(src_train_dataloader)
            )
        else:
            iter_object = zip(src_train_dataloader, tgt_train_dataloader)
        for step, ((src_imgs, labels_src), (tgt_imgs, _)) in enumerate(iter_object):
            # quickly debug
            if params.quick_debug:
                if step > 3:
                    break
            src_imgs = src_imgs.cuda()
            tgt_imgs = tgt_imgs.cuda()
            src_labels = labels_src.cuda()

            # zero gradients for optimizer
            optimizer_tgt.zero_grad()

            # ---------------------
            # -- get fake tgt feats
            # ---------------------
            # get fake tgt imgs
            fake_tgt_imgs = styleTransferUtil(src_imgs, tgt_imgs)
            # inference
            fake_tgt_feats = tgt_model.encode(fake_tgt_imgs)
            fake_tgt_fc_feats1, fake_tgt_fc_feats2, fake_tgt_fc_feats3 = tgt_model.getFcFeats(fake_tgt_feats)

            # ---------------------
            # -- get tgt feats
            # ---------------------
            # inference
            tgt_feats = tgt_model.encode(tgt_imgs)
            tgt_fc_feats1, tgt_fc_feats2, tgt_fc_feats3 = tgt_model.getFcFeats(tgt_feats)

            # -------------------------------------------------------
            # -- compute cross entropy loss for labeled fake tgt imgs
            # -------------------------------------------------------
            # get the fake tgt prob vector
            fake_tgt_prob_vector = tgt_model.classify(fake_tgt_feats)
            # compute loss
            ce_loss = ce_criterion(fake_tgt_prob_vector, src_labels)

            # ------------------------------
            # -- compute jmmd loss
            # ------------------------------
            tgt_prob_vector = tgt_model.classify(tgt_feats)
            jmmd_loss = jmmd_loss_criterion(
                (
                    fake_tgt_fc_feats1, 
                    fake_tgt_fc_feats2,
                    fake_tgt_fc_feats3,
                    fake_tgt_prob_vector
                ),
                (
                    tgt_fc_feats1, 
                    tgt_fc_feats2,
                    tgt_fc_feats3,
                    tgt_prob_vector
                )
            )


            # 所有loss总和
            loss = jmmd_loss + ce_loss

            # optimize feature encoder in tgt model
            loss.backward()
            optimizer_tgt.step()

            # avg util
            avgUtil.append(
                loss_name=loss_name,
                value=[
                    loss.item(), 
                    jmmd_loss.item(),
                    ce_loss.item()
                ]
            )
        # end one epoch
        # adjust the learning rate
        step_lr_scheduler.step()
        # display train log
        avg_total_loss, avg_jmmd_loss, avg_ce_loss = avgUtil.getAllAvgLoss()
        print(
            f'[{epoch}/{params.total_epochs}]\n'
            f'total_loss:{avg_total_loss:.4f}, '
            f'jmmd_loss:{avg_jmmd_loss:.4f}, '
            f'ce_loss:{avg_ce_loss:.4f}'
        )
        # save the log data
        lossUtil.append(
            loss_name=loss_name,
            loss_data=[avg_total_loss, avg_jmmd_loss, avg_ce_loss]
        )
        lossUtil.autoSaveFileAndImage()
        # save model parameters
        save_model(params.model_ckp_path, tgt_model.state_dict(), first_epoch=True if epoch==0 else False)

        # 每 100 个epoch在 tgt_test_data 上测试一次
        if epoch % 100 == 0:
            test_loss, test_acc, test_eer, \
                src_test_t_min, src_test_frr_min, src_test_far_min = eval_procedure(
                    tgt_model, tgt_test_dataloader, params.use_tqdm
            )
            # src_test_loss, src_test_acc = eval_procedure(cls_model, test_dataloader, params.use_tqdm)
            print(f"epoch:{epoch}, tgt_test_loss = {test_loss:.4f}, tgt_test_acc: {test_acc*100:.2f} %, tgt_test_eer: {test_eer*100:.2f} %")
        
        # the time for this epoch
        end_time = time.time()
        print(f"epoch time cost:   {str(timedelta(seconds=int(end_time-start_time)))}")
        print()

    print('---finish train procedure---')
    return tgt_model


def save_model(ckp_path:str, model_params:nn.Module, first_epoch:bool=False):
    torch.save(model_params, ckp_path)
        


def trainStmJmmdMain():
    # ------------------------------
    # -- init the env
    # ------------------------------
    torch.cuda.device_count.cache_clear()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(TrainStmJmmdParams.gpu_id)
    prepareEnv()
    # torch.cuda.set_device(TrainStmJmmdParams.gpu_id)
    torch.cuda.device_count.cache_clear()
    # ------------------------------
    # -- init src train params
    # ------------------------------
    params = TrainStmJmmdParams()
    print(params)
    
    # ------------------------------
    # -- load data
    # ------------------------------
    src_train_dataloader = get_dataloader(
        params.src_dataset_name, 
        phase="train", 
        img_size=params.img_size, 
        batch_size=params.batch_size,
        proportion=params.proportion,
        norm_type=params.norm_type
    )
    print(f"len(src_train_dataloader.dataset): {len(src_train_dataloader.dataset)}")
    tgt_train_dataloader = get_dataloader(
        params.tgt_dataset_name, 
        phase="train", 
        img_size=params.img_size, 
        batch_size=params.batch_size,
        proportion=params.proportion,
        norm_type=params.norm_type
    )
    print(f"len(tgt_train_dataloader.dataset): {len(tgt_train_dataloader.dataset)}")

    tgt_test_dataloader = get_dataloader(
        params.tgt_dataset_name, 
        phase="test", 
        img_size=params.img_size, 
        batch_size=params.batch_size,
        proportion=params.proportion,
        norm_type=params.norm_type
    )
    print(f"len(tgt_test_dataloader.dataset): {len(tgt_test_dataloader.dataset)}")

    # ------------------------------------
    # -- define the structure of src model
    # ------------------------------------
    print("=== init model ===")
    # init target model by the pretrained src model
    tgt_model = define_model(
        params.src_dataset_name,
        params.model_name, 
        params.n_class,
        ckp_time_stamp=params.src_normal_cls_ckp_time_stamp
    )

    # eval source model on source domain test data
    print("=== before domain adaptation ===")
    test_loss, test_acc, test_eer, \
        src_test_t_min, src_test_frr_min, src_test_far_min = eval_procedure(
            tgt_model, tgt_test_dataloader, params.use_tqdm
    )
    # src_test_loss, src_test_acc = eval_procedure(cls_model, test_dataloader, params.use_tqdm)
    print(f"loss = {test_loss:.4f}, test_acc: {test_acc*100:.2f} %, test_eer: {test_eer*100:.2f} %")


    # init the style transfer model
    styleTransferUtil = StyleTransferUtil(params)
    # ------------------------------
    # -- load archive
    # ------------------------------
    if params.load_archive:
        tgt_model.load_state_dict(torch.load(params.model_ckp_path))
        print(f"已经加载断点模型:{params.model_ckp_path}")
    # ------------------------------
    # -- train model
    # ------------------------------
    print("=== train model on fake tgt data===")
    train_procedure(
        params,
        # src_model, 
        tgt_model, 
        styleTransferUtil,
        src_train_dataloader, tgt_train_dataloader, tgt_test_dataloader
    )

    # ------------------------------
    # -- evaluate model
    # ------------------------------
    tgt_model.load_state_dict(torch.load(params.model_ckp_path))
    print(f"params.model_ckp_path 已经加载:{params.model_ckp_path}")

    # eval source model on source domain test data
    print("=== after domain adaptation ===")
    test_loss, test_acc, test_eer, \
        src_test_t_min, src_test_frr_min, src_test_far_min = eval_procedure(
            tgt_model, tgt_test_dataloader, params.use_tqdm
    )
    # src_test_loss, src_test_acc = eval_procedure(cls_model, test_dataloader, params.use_tqdm)
    print(f"loss = {test_loss:.4f}, test_acc: {test_acc*100:.2f} %, test_eer: {test_eer*100:.2f} %")
