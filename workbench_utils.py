import torch
import torch.nn as nn
import numpy as np
import random
import os
import signal
import torch.nn.functional as F

# 固定随机数种子
# set the random seed
def prepareEnv(seed = 1):
    import torch.backends.cudnn as cudnn

    # controls whether cuDNN is enabled. cudnn could accelerate the training procedure
    # cudnn.enabled = False
    cudnn.enabled = True
    # 使得每次返回的卷积算法是一样的
    # if True, causes cuDNN to only use deterministic convolution algorithms
    cudnn.deterministic = True
    # 如果网络的输入数据维度或类型上变化不大, 可以增加运行效率
    # 自动寻找最适合当前的高效算法,优化运行效率
    # if True, causes cuDNN to benchmark multiple convolution algorithms and select the fastest
    # cudnn.benchmark = False
    cudnn.benchmark = True
    

    """
    在需要生成随机数据的实验中，每次实验都需要生成数据。
    设置随机种子是为了确保每次生成固定的随机数，这就使得每次实验结果显示一致了，有利于实验的比较和改进。
    """
    torch.manual_seed(seed)  # 为CPU设置种子用于生成随机数
    torch.cuda.manual_seed_all(seed)  # 给所有GPU设置
    np.random.seed(seed)
    random.seed(seed)
    

def init_weights(layer:nn.Module):
    # for layer in net.modules():
    #     layer_name = layer.__class__.__name__
    #     print(layer_name)
    if isinstance(layer, nn.Conv2d):
        nn.init.kaiming_normal_(layer.weight.data)
        # nn.init.zeros_(layer.bias.data)
    elif isinstance(layer, nn.ConvTranspose2d):
        nn.init.kaiming_normal_(layer.weight.data)
        # nn.init.zeros_(layer.bias.data)
    elif isinstance(layer, nn.BatchNorm2d):
        nn.init.ones_(layer.weight.data)
        nn.init.zeros_(layer.bias.data)
    elif isinstance(layer, nn.Linear):
        nn.init.kaiming_normal_(layer.weight.data)
        nn.init.zeros_(layer.bias.data)


def init_weights3(layer:nn.Module):
    # weight initialization
    for module in layer.modules():
        if isinstance(module, nn.Conv2d):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)


def he_init(module):
    if isinstance(module, nn.Conv2d):
        nn.init.kaiming_normal_(module.weight, mode='fan_in', nonlinearity='relu')
        if module.bias is not None:
            nn.init.constant_(module.bias, 0)
    if isinstance(module, nn.Linear):
        nn.init.kaiming_normal_(module.weight, mode='fan_in', nonlinearity='relu')
        if module.bias is not None:
            nn.init.constant_(module.bias, 0)


def xavier_init_weights(m):
    if isinstance(m, nn.Linear) or isinstance(m, nn.Conv2d):
        nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            nn.init.zeros_(m.bias)

            
def get_rootdir_path():
    # 当前文件的路径
    current_path = os.path.abspath(__file__)

    # 当前文件所在的目录
    root_dir = os.path.dirname(current_path)
    return root_dir



def normalize(x, dataset_name, norm_type="n1"):
    if norm_type == "n1":
        # transfer learning
        mean = [0.485, 0.456, 0.406]
        std = [0.229, 0.224, 0.225]
    elif norm_type == "n2":
        mean = [0.5, 0.5, 0.5]
        std = [0.5, 0.5, 0.5]
    else:
        raise RuntimeError(f"norm_type:{norm_type} is invalid")
    import torchvision.transforms as transforms
    trans_norm = transforms.Compose([
        transforms.Normalize(
            mean,
            std
        )
    ])
    return trans_norm(x)



def denormalize(x, dataset_name=None, norm_type="n1"):
    """
    inverse operation for transforms.Normalize
    it's useful when we need to visualize image data that have been normalized
    Args:
        x (Tensor): Float tensor image of size (C, H, W) or (B, C, H, W) to be normalized.
        dataset_name (str): it is used to select the specific values of mean and std
        norm_type (str): "n1" default. 
            "n1" indicates that we use the mean and std in pre-trained vggnet
            "n2" indicates that we use 0.5 as the mean and std
    """
    # selecting spcific mean and std for different dataset
    if norm_type == "n1":
        # transfer learning
        mean = [0.485, 0.456, 0.406]
        std = [0.229, 0.224, 0.225]
    elif norm_type == "n2":
        mean = [0.5, 0.5, 0.5]
        std = [0.5, 0.5, 0.5]
    else:
        raise RuntimeError(f"norm_type:{norm_type} is invalid")

    mean = torch.as_tensor(mean, dtype=x.dtype, device=x.device)
    std = torch.as_tensor(std, dtype=x.dtype, device=x.device)
    if mean.ndim == 1:
        mean = mean.view((-1, 1, 1))
    if std.ndim == 1:
        std = std.view((-1, 1, 1))
    # the operation in F.normalize is: tensor.sub_(mean).div_(std)
    # so we can mutiply std and add mean
    # According to the broadcast mechanism, the shape of mean and std will be aligned with x
    x.mul_(std).add_(mean)
    return x



step = 0.001

def get_eer2(y_true, y_score):
    assert type(y_true) == np.ndarray and type(y_score) == np.ndarray
    b = y_score.shape[0]
    k = y_score.shape[1]
    genuine_scores = y_score[np.arange(b), y_true]

    
    imposter_mask = np.arange(k) != y_true[:, np.newaxis]
    imposter_scores = y_score[imposter_mask]

    low_bound = torch.min(torch.tensor(y_score))
    up_bound = torch.max(torch.tensor(y_score))
                         
    thresholds = np.arange(start=low_bound, stop=up_bound+step, step=step)   
    t_num = thresholds.shape[0]
    
    idx_min = None
    t_min = None
    frr_min = None
    far_min = None
    d_min = None   
    for j in range(t_num):
        t_j = thresholds[j]
        fr = np.sum(genuine_scores < t_j)
        fa = np.sum(imposter_scores > t_j)
        frr = fr / genuine_scores.shape[0]
        far = fa / imposter_scores.shape[0]
        d_current = np.abs(frr-far)
        if (idx_min is None) or (d_current < d_min):
            idx_min = j
            t_min = t_j
            frr_min = frr
            far_min = far
            d_min = d_current
    eer = (frr_min+far_min)/2
    return eer, t_min, frr_min, far_min



def get_roc_data(y_true, y_score, get_frr_data=False):
    b = y_score.shape[0]
    k = y_score.shape[1]
    genuine_scores = y_score[np.arange(b), y_true]

    
    imposter_mask = np.arange(k) != y_true[:, np.newaxis]
    imposter_scores = y_score[imposter_mask]
    
    low_bound = torch.min(torch.tensor(y_score))
    up_bound = torch.max(torch.tensor(y_score))

    thresholds = np.arange(start=low_bound, stop=up_bound+step, step=step)   
    t_num = thresholds.shape[0]

    all_far_data = []
    all_tar_data = []
    all_frr_data = []
    for j in range(t_num):
        t_j = thresholds[j]
        fr = np.sum(genuine_scores < t_j)
        fa = np.sum(imposter_scores > t_j)
        frr = fr / genuine_scores.shape[0]
        far = fa / imposter_scores.shape[0]
        # 存储数据
        tar = 1-frr
        all_tar_data.append(tar)
        all_far_data.append(far)
        all_frr_data.append(frr)
    if get_frr_data:
        return all_tar_data, all_far_data, all_frr_data
    else:
        return all_tar_data, all_far_data


def get_used_cuda_mem():
    # MB
    current_memory_allocated = torch.cuda.memory_allocated()/ 1024**2
    current_memory_cached = torch.cuda.memory_reserved()/ 1024**2
    return current_memory_allocated + current_memory_cached


def checkDir(dir_path):
    os.makedirs(dir_path, exist_ok=True)


@torch.no_grad()
def identification_procedure(
    train_feats, train_labels, 
    query_feats, query_labels
):
    correct_num = 0
    query_samples_num = query_feats.size(0)

    train_feats, train_labels = train_feats.cuda(), train_labels.cuda()
    query_feats, query_labels = query_feats.cuda(), query_labels.cuda()

    query_feats = F.normalize(query_feats)
    train_feats = F.normalize(train_feats)
    cosine_similarity = torch.matmul(query_feats, train_feats.transpose(0,1))   

    _, predicted_idx = torch.max(cosine_similarity, dim=1)   # [query_num]

    predicted_labels = train_labels[predicted_idx]

    correct_mask = (query_labels == predicted_labels)

    correct_num = correct_mask.sum().item()

    acc = correct_num / query_samples_num
    # print(f"acc: {acc}")

    return acc


@torch.no_grad()
def verification_procedure(
    train_feats, train_labels, 
    query_feats, query_labels,
    model_name=None, dataset_name=None,
    save_csv=False
):
    # query_samples_num = query_feats.size(0)

    train_feats, train_labels = train_feats.cuda(), train_labels.cuda()
    query_feats, query_labels = query_feats.cuda(), query_labels.cuda()

    
    query_feats = F.normalize(query_feats)   
    train_feats = F.normalize(train_feats)
    cosine_similarity = (query_feats @ train_feats.transpose(0,1)).to(torch.float16)   # [query_num, train_num]
    # cosine_distance = 1 - cosine_similarity
    del query_feats, train_feats

    genuine_or_imposter_labels = torch.eq(query_labels[:, None], train_labels[None, :]).to(torch.int8)
    # print(f"genuine_or_imposter_labels: {genuine_or_imposter_labels.shape}")
    del query_labels, train_labels

    cosine_similarity = cosine_similarity.cpu()
    genuine_or_imposter_labels = genuine_or_imposter_labels.cpu()

    cosine_similarity = torch.flatten(cosine_similarity).numpy()
    genuine_or_imposter_labels = torch.flatten(genuine_or_imposter_labels).numpy()
    # utilizing the sklearn function
    from sklearn.metrics import roc_curve
    all_far_data, tar, thresholds = roc_curve(genuine_or_imposter_labels, cosine_similarity)
    all_frr_data = 1 - tar
    import numpy as np
    eer = all_far_data[np.nanargmin(np.absolute((all_far_data - all_frr_data)))]
    #endregion

    return eer

