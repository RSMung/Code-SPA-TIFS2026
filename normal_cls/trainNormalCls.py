import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from EasyLossUtil.global_utils import ParamsParent, checkDir, formatSeconds
from EasyLossUtil.easyLossUtil import EasyLossUtil
import get_dataloader   # !!!implement the get_dataloader() function according to your dataset code
from normal_cls.model.get_model import define_model

from workbench_utils import get_eer2, prepareEnv
import os
import torch.optim as optim
import torch.optim.lr_scheduler as lr_scheduler
import time
from tqdm import tqdm


def build_src_ckp_path(ckp_time_stamp, dataset_name, model_name):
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
    return model_ckp_path, loss_root_path


class TrainNormalClsParams(ParamsParent):

    # dataset_name = "casia_d1"
    # dataset_name = "casia_d2"
    # dataset_name = "casia_d3"
    # dataset_name = "casia_d4"
    # dataset_name = "casia_d5"
    # dataset_name = "casia_d6"
    # proportion="p_3_1_2"
    # img_size = 128

    dataset_name = "xjtu_up_mini_hf"
    # dataset_name = "xjtu_up_mini_hn"
    # dataset_name = "xjtu_up_mini_if"
    # dataset_name = "xjtu_up_mini_in"
    proportion="p4_1_5"   # 4:1:5
    img_size = 128

    in_c = 3
    # in_c = 1

    if "casia" in dataset_name:
        n_class = 200
    elif "xjtu_up_mini" in dataset_name:
        n_class = 190
    else:
        raise RuntimeError(f"dataset_name:{dataset_name} is invalid")
    

    gpu_id = 0
    # gpu_id = 1
    # gpu_id = 2
    # gpu_id = 3
    # batch_size = 8
    # batch_size = 32
    # batch_size = 48
    batch_size = 128
    lr = 5e-5
    # lr = 1e-5
    # lr = 1e-6
    total_epochs = 1000
    early_stop_epochs = 20

    model_name = "vgg16_4"

    ckp_time_stamp = "test"   # 实验 test

    model_ckp_path, loss_root_path = build_src_ckp_path(
        ckp_time_stamp,
        dataset_name,
        model_name
    )

    # 是否使用进度条
    use_tqdm = False
    # use_tqdm = True


def train_procedure(
        params:TrainNormalClsParams,
        cls_model:nn.Module, 
        train_dataloader,
        val_dataloader
    ):
    """
    the train procedure for training normal classifier model
    Args:
        params (TrainNormalClsParams): all the parameters
        cls_model (nn.Module): the model we want to train
        train_dataloader: training data
        val_dataloader: validating data
    """
    # ------------------------------
    # -- init tool
    # ------------------------------
    loss_name = ['train_loss', 'train_acc', 'val_loss', 'val_acc']
    # 数据可视化处理工具
    lossUtil = EasyLossUtil(
        loss_name_list=loss_name,
        loss_root_dir=params.loss_root_path
    )
    
    target_params = cls_model.parameters()
    
    optimizer = optim.AdamW(
    # optimizer = optim.RMSprop(
        # vgg16_2 only update the params of fc module
        target_params,
        lr=params.lr,
        # weight_decay=0.05
        weight_decay=5e-4
    )
    # Decay LR by a factor of 0.1 every 7 epochs
    step_lr_scheduler = lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.99)
    criterion = nn.CrossEntropyLoss()
    
    # ------------------------------
    # --  train the model
    # ------------------------------
    # min_val_loss = None
    max_val_acc = None
    no_change_epochs = 0
    for epoch in range(params.total_epochs):
        start_time = time.time()
        # setup network
        cls_model.train()
        # setup the progress bar
        if params.use_tqdm:
            iter_object = tqdm(train_dataloader, ncols=100)
        else:
            iter_object = train_dataloader
        # for step, (images, labels, _, _) in enumerate(iter_object):
        for step, (images, labels) in enumerate(iter_object):
            # print(images.shape)
            # print(labels.shape)
            # send images to gpu
            images = images.cuda()
            labels = labels.cuda()

            # zero gradients for optimizer
            optimizer.zero_grad()

            # compute loss for critic
            outputs = cls_model(images)
            loss = criterion(outputs, labels)

            # optimize source classifier
            loss.backward()
            optimizer.step()
        # eval model on train set
        train_loss, train_acc, train_eer, \
            train_t_min, train_frr_min, train_far_min = eval_procedure(
                cls_model, train_dataloader, params.use_tqdm
        )
        # eval model on val set
        val_loss, val_acc, val_eer, \
            val_t_min, val_frr_min, val_far_min = eval_procedure(
                cls_model, val_dataloader, params.use_tqdm
        )
        # adjust the learning rate
        step_lr_scheduler.step()
        # display train log
        print(
            f'[{epoch}/{params.total_epochs}]\n'
            f'train_loss:{train_loss:.4f}, '
            f'train_acc:{train_acc:.6f}, '
            f'train_eer:{train_eer*100:.2f}%, '
            f'val_loss:{val_loss:.4f}, '
            f'val_acc:{val_acc:.6f}, '
            f'val_eer:{val_eer*100:.2f}%'
        )
        # save the log data
        lossUtil.append(
            loss_name=loss_name,
            loss_data=[
                train_loss,
                train_acc,
                val_loss,
                val_acc
            ]
        )
        lossUtil.autoSaveFileAndImage()
        
        # save model parameters
        no_change_epochs += 1
        # if min_val_loss is None or val_loss < min_val_loss:
        if max_val_acc is None or val_acc > max_val_acc:
            save_checkpoint(params=params, net=cls_model)
            # torch.save(cls_model.state_dict(), params.model_ckp_path)
            # min_val_loss = val_loss
            max_val_acc = val_acc
            no_change_epochs = 0
            print('已经保存当前模型')

        # the time for this epoch
        end_time = time.time()
        epoch_time = end_time - start_time
        print(formatSeconds(seconds=epoch_time, targetStr='epoch time'))
        print()

        # early stop
        if no_change_epochs > params.early_stop_epochs:
            print('early stop train model')
            break
    print('---finish train procedure---')
    

def save_checkpoint(params:TrainNormalClsParams, net):
    torch.save(net.state_dict(), params.model_ckp_path)

@torch.no_grad()
def eval_procedure(cls_model:nn.Module, dataloader:DataLoader, use_tqdm):
    """
    evaluate the classifier model using the give data

    Args:
        cls_model (nn.Module): the classifier model we want to evaluate
        dataloader (DataLoader): the data used to evaluate the model
    """
    # set eval state for Dropout and BN layers
    cls_model.eval()

    # init loss and accuracy
    loss = 0.
    acc = 0.

    # all labels and predicted probability vectors
    y_true = []
    y_score = []

    # set loss function
    criterion = nn.CrossEntropyLoss()

    if use_tqdm:
        iter_object = tqdm(dataloader, ncols=100)
    else:
        iter_object = dataloader

    # evaluate network
    # for (images, labels, img_name, img_path) in iter_object:
    for (images, labels) in iter_object:
        images = images.cuda()
        labels = labels.cuda()

        preds = cls_model(images)

        # 存储labels 和 probability vectors
        y_true.append(labels)
        y_score.append(preds)
    
        loss += criterion(preds, labels).item()

        pred_cls = preds.data.max(1)[1]
        acc += pred_cls.eq(labels).sum().item()

    loss /= len(dataloader)
    acc /= len(dataloader.dataset)

    # 准备计算EER
    y_true = torch.cat(y_true, dim=0).cpu().numpy()
    y_score = torch.cat(y_score, dim=0).cpu().numpy()
    eer, t_min, frr_min, far_min = get_eer2(y_true, y_score)
    return loss, acc, eer, t_min, frr_min, far_min


def trainNormalClsMain():
    # ------------------------------
    # -- init the env
    # ------------------------------
    # if TrainNormalClsParams.gpu_id == 1:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(TrainNormalClsParams.gpu_id)
    prepareEnv()
    # ------------------------------
    # -- init src train params
    # ------------------------------
    params = TrainNormalClsParams()
    print(params)
    # ------------------------------
    # -- load data
    # ------------------------------
    print("=== load data ===")
    print(f"!!!get_dataloader()需要根据自己的数据组织方式实现")
    train_dataloader = get_dataloader(
        params.dataset_name, 
        phase="train", 
        img_size=params.img_size, 
        batch_size=params.batch_size,
        proportion=params.proportion
    )
    print(len(train_dataloader.dataset))
    val_dataloader = get_dataloader(
        params.dataset_name, 
        "val", 
        img_size=params.img_size, 
        batch_size=params.batch_size,
        proportion=params.proportion
    )
    print(len(val_dataloader.dataset))
    
    # ------------------------------
    # -- define the structure of src model
    # ------------------------------
    print("=== init model ===")
    # params.dataset_name, params.model_name, params.n_class
    cls_model = define_model(params.dataset_name, params.model_name, params.n_class)
    print(type(cls_model))
    # ------------------------------
    # -- train model
    # ------------------------------
    print("=== train model ===")
    train_procedure(
        params,
        cls_model, 
        train_dataloader, val_dataloader
    )
    # ------------------------------
    # -- evaluate model
    # ------------------------------
    test_dataloader = get_dataloader(
        params.dataset_name, 
        "test", 
        img_size=params.img_size, 
        batch_size=params.batch_size,
        proportion=params.proportion
    )
    # load the best model
    cls_model.load_state_dict(torch.load(params.model_ckp_path))
    # eval source model on source domain test data
    print("=== Evaluating classifier for source domain ===")
    src_test_loss, src_test_acc, src_test_eer, \
        src_test_t_min, src_test_frr_min, src_test_far_min = eval_procedure(
            cls_model, test_dataloader, params.use_tqdm
    )
    # src_test_loss, src_test_acc = eval_procedure(cls_model, test_dataloader, params.use_tqdm)
    print(f"loss = {src_test_loss:.4f}, test_acc: {src_test_acc*100:.2f} %, test_eer: {src_test_eer*100:.2f} %")