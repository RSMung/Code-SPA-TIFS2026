from normal_cls.model.vgg import Vgg16_4
import torch
import torch.nn as nn
import os
from workbench_utils import get_rootdir_path


def define_model(
        dataset_name, model_name, n_class, 
        ckp_time_stamp=None, test_flag="src_only", img_size=128, params=None, cfg=None
    )->nn.Module:
    """
    define the model structure and init the weights
    Args:
        dataset_name (str)
        model_name (str)
        n_class (int): the number of class
        ckp_time_stamp (str): the checkpoints time stamp of model
        test_flag (bool): src_only and test_spa
    """
    # 定义模型结构
    if model_name == "vgg16_4":
        cls_model = Vgg16_4(n_class)
    else:
        raise RuntimeError(f"model_name:{model_name} is invalid")
    # ckp_path不为空时加载预训练权重
    def init_model(net:nn.Module, ckp_path=None):
        # print("进入了 init_model")
        if ckp_path is not None:
            print(f"The model has been loaded:{ckp_path}")
            net_state_dict = torch.load(ckp_path)
            net.load_state_dict(net_state_dict)
        # print("准备把模型装入cuda")
        net.cuda()
        return net
    if ckp_time_stamp is not None:
        if test_flag == "src_only":
            ckp_path = os.path.join(
                get_rootdir_path(), "normal_cls", "ckp", ckp_time_stamp,
                dataset_name + "_" + model_name + "_" + ckp_time_stamp
            )
        elif test_flag == "test_spa":
            ckp_path = os.path.join(
                get_rootdir_path(), "spa", "ckp", ckp_time_stamp,
                dataset_name + "_" + model_name + "_" + ckp_time_stamp
            )
    else:
        ckp_path = None
    cls_model = init_model(
        cls_model,
        ckp_path=ckp_path
    )
    return cls_model