# SPA: Stable and Precise Alignment for Efficient Cross-Domain Palmprint Recognition
This repository provides the official PyTorch implementation of our paper:

> SPA: Stable and Precise Alignment for Efficient Cross-Domain Palmprint Recognition <br>
> Authors: Song Ruan, Yantao Li, Huafeng Qin, Naeha Sharif, Farid Boussaid, Mohammed Bennamoun <br>
> IEEE Transactions on Information Forensics and Security, 2026, 21: 5031-5045.

## 📝 1 Overview
We propose SPA, a Stable and Precise Alignment framework for cross-domain palmprint recognition. 
Specifically, we design a lightweight yet robust Style Transformation Module (STM) to mitigate variations in style, color, and illumination. 
With the aid of STM, we further align joint feature distributions across all high-level layers, achieving more accurate feature alignment and enhancing recognition robustness. 
Extensive experiments demonstrate that SPA delivers superior performance.

<p align="center">
  <img src="images/framework-spa.png" alt="Architecture of DsmiPalm" width="90%">
</p>

## 🔧 2 Prerequisites
### 2.1 Hardware
- Our experiments are implemented on a server equipped with 4 RTX3090 GPU.

### 2.2 Environment 
- We can build the runtime environment according to the requirements.txt

- Key software environment specifications:
    > Python==3.8.0 <br>
    > torch==2.3.0+cu121 <br>
    > torchvision==2.3.0+cu121 <br>
    > transformers==4.51.3 <br>
    > timm==1.0.15 <br>
    > pytorch-lightning==2.3.0 <br>
    > EasyLossUtil==0.10

- Website for EasyLossUtil: https://github.com/RSMung/EasyLossUtil

### 2.3 Datasets 
- We adopt four datasets in our experiments.
    * The XJTU-UP-MINI dataset is a refined subset of the XJTU-UP palmprint dataset, where erroneous samples are removed. It contains 7600 images from 190 palms.
        > Huikai Shao and Dexing Zhong, “Towards cross-dataset palmprint recognition via joint pixel and feature alignment,” IEEE Trans. Image Process., vol. 30, pp. 3764–3777, 2021.
    * The CASIA dataset includes 7200 images from 200 palms.
        > Ying Hao, Zhenan Sun, Tieniu Tan, and Chao Ren, “Multispectral palm image fusion for accurate contact-free palmprint recognition,” IEEE Int. Conf. Image Process., pp. 281–284, 2008.

- We extract the region of interest (ROI) according to the method described in the reference below. The cropped ROIs are then resized to a resolution of 3 × 128 × 128.
    > Huafeng Qin, Mounˆım A. El-Yacoubi, Jihai Lin, and Bo Liu, “Aniterative deep neural network for hand-vein verification,” IEEE Access, vol. 7, pp. 34823–34837, 2019.


## 💡 Running codes

- Overview:
`main.py` is the entry script for all methods. We can tune the `flag` variable and run `python main.py` to enable different methods.
    - flag1, `PreTrain baseline from scratch`
    - flag2, `PreTrain Style Transformation Module (STM)`
    - flag3, `Align feature joint distributions`

## Citation
If you find our code useful or our work relevant, please consider citing: 
```
@ARTICLE{TIFS2026SPA,
  author={Ruan, Song and Li, Yantao and Qin, Huafeng and Sharif, Naeha and Boussaid, Farid and Bennamoun, Mohammed},
  journal={IEEE Transactions on Information Forensics and Security}, 
  title={SPA: Stable and Precise Alignment for Efficient Cross-Domain Palmprint Recognition}, 
  year={2026},
  volume={21},
  number={},
  pages={5031-5045},
}
```