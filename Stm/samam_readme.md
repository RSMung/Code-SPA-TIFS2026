## 1. 执行环境: samam
### 1.1 硬件设备配置:
CPU: 12400f

GPU: 4060ti 16G

### 1.2 软件环境:
- cuda版本
  - cuda 12.8 (>=12.0, 官方仓库是cuda=12.6, cuda 12.1试过了编译不通过)
  - https://developer.nvidia.com/cuda-12-8-0-download-archive

- conda 环境

    ```
    conda create -n samam python==3.10.4
    pip install torch==2.3.0 torchvision==0.18.0 torchaudio==2.3.0 --index-url https://download.pytorch.org/whl/cu121
    pip install tensorboardX==2.6.2.2
    pip install pytorch-lightning==2.3.0
    ```

    SaMam官方代码仓库是trion2.3.1

    ```
    pip install trion==2.3.0
    pip install causal-conv1d==1.4.0
    pip install mamba-ssm==2.2.2
    pip install tensorboard
    ```

## 2. 运行
修改 main.py 中的flag=63后运行

```
cd ~/DA3
python main.py
tensorboard --logdir=./test
```

查看日志
```
cd ~/DA3/SaMam/TRAIN/log$
tensorboard --logdir=./test
```

## 3. 仅CPU环境
```
conda create -n uda2 python==3.10.4
conda install pytorch==2.3.0 torchvision==0.18.0 torchaudio==2.3.0 cpuonly -c pytorch
pip install tensorboardX==2.6.2.2
pip install pytorch-lightning==2.3.0
pip install tensorboard
```

