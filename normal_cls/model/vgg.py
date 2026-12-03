import torchvision.models as vmodels
import torch.nn as nn
from torchinfo import summary, ColumnSettings
import torch
import sys
import os
current_path = os.path.dirname(os.path.abspath(__file__))
workspace_path = "/".join(current_path.split("/")[0:-2])   # 上两级目录
sys.path.append(workspace_path)
from workbench_utils import init_weights


class Vgg16_4(nn.Module):
    def __init__(self, n_class) -> None:
        super().__init__()
        """
        将后三个全连接层修改为四个
        Linear1 : in_feats_num -> 4096
        Linear2 : 4096 -> 4096
        Linear3 : 4096 -> 2048
        Linear4 : 2048 -> 500
        重新初始化第五个卷积层(24-30), 以及四个全连接层的参数, 并训练它们
        """
        # self.in_conv = nn.Conv2d(1, 3, 1)
        # 骨干网络
        # backbone = vmodels.vgg16(pretrained=True)
        backbone = vmodels.vgg16(weights=vmodels.VGG16_Weights.IMAGENET1K_V1)
        # 冻结前四个层
        self.feat_extractor1 = backbone.features[0:24]   # 包括0-23
        # # 冻结feat_extractor1参数
        # for p in self.feat_extractor1.parameters():
        #     p.requires_grad = False
        # 第五个卷积层
        idx = 24
        self.feat_extractor2 = nn.Sequential()
        # 一共添加三组卷积
        for j in range(3):
            self.feat_extractor2.add_module(str(idx), nn.Conv2d(512, 512, 3, 1, 1))
            idx += 1
            self.feat_extractor2.add_module(str(idx), nn.BatchNorm2d(512))
            idx += 1
            self.feat_extractor2.add_module(str(idx), nn.ReLU())
        # 最后添加一个maxpool
        idx += 1
        self.feat_extractor2.add_module(str(idx), nn.MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False))
        # 平均池化层将特征尺寸变为[512, 7, 7]
        self.avgpool = backbone.avgpool
        # 四个全连接层
        self.fc = nn.Sequential()
        # 先添加三组linear+bn+relu
        # 第一组
        idx += 1
        self.fc.add_module(str(idx), nn.Linear(25088, 4096))
        idx += 1
        self.fc.add_module(str(idx), nn.BatchNorm1d(4096))
        idx += 1
        self.fc.add_module(str(idx), nn.ReLU())
        # 第二组
        idx += 1
        self.fc.add_module(str(idx), nn.Linear(4096, 4096))
        idx += 1
        self.fc.add_module(str(idx), nn.BatchNorm1d(4096))
        idx += 1
        self.fc.add_module(str(idx), nn.ReLU())
        # 第三组
        idx += 1
        self.fc.add_module(str(idx), nn.Linear(4096, 2048))
        idx += 1
        self.fc.add_module(str(idx), nn.BatchNorm1d(2048))
        idx += 1
        self.fc.add_module(str(idx), nn.ReLU())
        # 最后再添加一组用于输出的linear
        idx += 1
        self.fc.add_module(str(idx), nn.Linear(2048, n_class))
        # init the parameters of feat_extractor2 and fc
        self.feat_extractor2.apply(init_weights)
        self.fc.apply(init_weights)
        self.softmax = nn.Softmax(-1)
    
    def encode(self, x):
        x = self.feat_extractor1(x)
        x = self.feat_extractor2(x)
        # pool
        x = self.avgpool(x)
        # fc
        x = x.view(x.size(0), -1)
        return x
    
    def classify(self, feats):
        x = self.fc(feats)
        x = self.softmax(x)
        return x
    
    def getFc3Feats(self, x):
        # the input is the images
        x = self.feat_extractor1(x)
        x = self.feat_extractor2(x)
        # pool
        x = self.avgpool(x)
        # fc
        x = x.view(x.size(0), -1)

        x = self.fc[0](x)   # linear1
        x = self.fc[1](x)   # bn1
        x = self.fc[2](x)   # relu1
        
        x = self.fc[3](x)   # linear2
        x = self.fc[4](x)   # bn2
        x = self.fc[5](x)   # relu2
        
        x = self.fc[6](x)   # linear3
        x = self.fc[7](x)   # bn3
        x = self.fc[8](x)   # relu3
        
        # x = self.fc[9](x)   # linear4
        # all_x.append(x)
        return x
    
    def forwardFc3Feats(self, fc3feats):
        # 处理fc3feats得到概率向量
        feats = self.fc[9](fc3feats)   # linear4
        return self.softmax(feats)
    

    def getFcFeats(self, feats):
        # the input feats is the outputs of encode function
        # assert index in [2, 3, 4]
        all_feats = []
        feats = self.fc[0](feats)   # linear1
        feats = self.fc[1](feats)   # bn1
        feats = self.fc[2](feats)   # relu1
        all_feats.append(feats)
        feats = self.fc[3](feats)   # linear2
        feats = self.fc[4](feats)   # bn2
        feats = self.fc[5](feats)   # relu2
        all_feats.append(feats)
        feats = self.fc[6](feats)   # linear3
        feats = self.fc[7](feats)   # bn3
        feats = self.fc[8](feats)   # relu3
        all_feats.append(feats)
        # feats = self.fc[9](feats)   # linear4
        # all_feats.append(feats)
        return all_feats
    
    def getLastFcFeats(self, x):
        # obtain the features outputed by the last fc layer
        feats = self.fc(self.encode(x))
        return feats

    def getBlk1Feat(self, x):
        # 获取 feature_extractor1 的0-4的输出, 即第一个maxpool后的特征
        for i, layer in enumerate(self.feat_extractor1):
            x = layer(x)
            if i == 4:
                return x
            
    def forwardBlk1Feat(self, x):
        # 将 feature_extractor1 中 blk1 的输出 继续向后前向传播
        for i, layer in enumerate(self.feat_extractor1):
            # 跳过 0-4
            if i < 5:
                continue
            x = layer(x)
        x = self.feat_extractor2(x)
        # pool
        x = self.avgpool(x)
        # fc
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        x = self.softmax(x)
        return x

    def getBlk2Feat(self, x):
        # 获取 feature_extractor1 的 0-4, 5-9 的输出, 即第 2 个maxpool后的特征
        for i, layer in enumerate(self.feat_extractor1):
            x = layer(x)
            if i == 9:
                return x
            
    def forwardBlk2Feat(self, x):
        # 将 feature_extractor1 中 blk1, blk2 的输出 继续向后前向传播
        for i, layer in enumerate(self.feat_extractor1):
            # 跳过 0-4, 5-9
            if i < 10:
                continue
            x = layer(x)
        x = self.feat_extractor2(x)
        # pool
        x = self.avgpool(x)
        # fc
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        x = self.softmax(x)
        return x

    def getBlk3Feat(self, x):
        # 获取 feature_extractor1 的 0-4, 5-9, 10-16 的输出, 即第 3 个maxpool后的特征
        for i, layer in enumerate(self.feat_extractor1):
            x = layer(x)
            if i == 16:
                return x
            
    def forwardBlk3Feat(self, x):
        # 将 feature_extractor1 中 blk1, blk2, blk3 的输出 继续向后前向传播
        for i, layer in enumerate(self.feat_extractor1):
            # 跳过 0-4, 5-9, 10-16
            if i < 17:
                continue
            x = layer(x)
        x = self.feat_extractor2(x)
        # pool
        x = self.avgpool(x)
        # fc
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        x = self.softmax(x)
        return x

    def getBlk4Feat(self, x):
        # 获取 feature_extractor1 的 0-4, 5-9, 10-16, 17-23 的输出 (即全量 feat_extractor1 )
        return self.feat_extractor1(x)
            
    def forwardBlk4Feat(self, x):
        # 将 feature_extractor1 中 blk1, blk2, blk3, blk4 的输出 继续向后前向传播 (即全量 feat_extractor1 的输出)
        x = self.feat_extractor2(x)
        # pool
        x = self.avgpool(x)
        # fc
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        x = self.softmax(x)
        return x

    def forward(self, x):
        # print(x.shape)
        # x = self.in_conv(x)
        # extract the features
        x = self.feat_extractor1(x)
        x = self.feat_extractor2(x)
        # pool
        x = self.avgpool(x)
        # fc
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        x = self.softmax(x)
        return x
    

def testVgg16_4():
    v = Vgg16_4(n_class=500)
    a = torch.randn(1, 3, 128, 128)
    summary(
        v,
        input_data=a,
        col_names=[
            ColumnSettings.INPUT_SIZE,
            ColumnSettings.OUTPUT_SIZE,
            ColumnSettings.NUM_PARAMS,
            ColumnSettings.MULT_ADDS
        ]
    )

if __name__ == "__main__":
    
    testVgg16_4()