import random
import warnings
from pathlib import Path

from PIL import Image
from torch.utils.data import IterableDataset, Dataset
from torchvision.transforms import ToTensor, Compose, Resize, CenterCrop
from torchvision.utils import save_image

Image.MAX_IMAGE_PIXELS = None

from PIL import ImageFile
# ImageFile.LOAD_TRUNCATED_IMAGES = True

def files_in(dir):
    # glob 是 Path 对象的方法，用于匹配目录中的文件和子目录
    # \* 是一个通配符，表示匹配该目录下的所有文件和子目录
    # sorted 将 glob('*') 返回的文件列表按字母顺序进行排序
    # glob('*') 返回的是一个生成器，而 list() 会将生成器转换成一个列表
    return list(sorted(Path(dir).glob('*')))


def save(img_tensor, file):
    if img_tensor.ndim == 4:
        assert len(img_tensor) == 1

    save_image(img_tensor, str(file))


def load(file):
    img = Image.open(str(file))
    img = img.convert('RGB')
    return img


def style_transforms(size=256):
    # Style images must be 256x256 for AdaConv
    return Compose([
        Resize(size=size),  # Resize to keep aspect ratio
        CenterCrop(size=(size, size)),  # Center crop to square
        ToTensor()])


def content_transforms(min_size=None):
    # min_size is optional as content images have no size restrictions
    transforms = []
    if min_size:
        transforms.append(Resize(size=min_size))
    transforms.append(ToTensor())
    return Compose(transforms)


class StylizationDataset(Dataset):
    def __init__(self, content_files, style_files, content_transform=None, style_transform=None):
        self.content_files = content_files
        self.style_files = style_files

        id = lambda x: x # 空操作, 不做任何处理
        self.content_transform = id if content_transform is None else content_transform
        self.style_transform = id if style_transform is None else style_transform

    def __getitem__(self, idx):
        # 获取这一索引对应的 内容图像 + 风格图像 文件路径
        content_file, style_file = self.files_at_index(idx)
        # 加载图像
        content_img = load(content_file)
        style_img = load(style_file)
        # 对这两张图像分别执行 transform
        content_img = self.content_transform(content_img)
        style_img = self.style_transform(style_img)

        return {
            'content': content_img,
            'style': style_img,
        }

    def __len__(self):
        # 所有 (content, style) 的组合的数量
        return len(self.content_files) * len(self.style_files)

    def files_at_index(self, idx):
        #  样本索引到文件路径的映射
        content_idx = idx % len(self.content_files)
        # 为了让所有 content 循环完整一次后，再换下一个 style
        style_idx = idx // len(self.content_files)

        assert 0 <= content_idx < len(self.content_files)
        assert 0 <= style_idx < len(self.style_files)
        return self.content_files[content_idx], self.style_files[style_idx]


class EndlessDataset(IterableDataset):
    """
    Wrapper for StylizationDataset which loops infinitely.
    Usefull when training based on iterations instead of epochs
    """

    def __init__(self, *args, **kwargs):
        self.dataset = StylizationDataset(*args, **kwargs)

    def __iter__(self):
        while True:
            idx = random.randrange(len(self.dataset))

            try:
                yield self.dataset[idx]
            except Exception as e:
                # 调用 self.dataset.files_at_index(idx) 获取导致异常的文件名
                files = self.dataset.files_at_index(idx)
                # 使用 warnings.warn 输出一个警告，包括异常信息和相关文件名
                warnings.warn(f'\n{str(e)}\n\tFiles: [{str(files[0])}, {str(files[1])}]')
