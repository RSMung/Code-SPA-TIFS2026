import pytorch_lightning as pl
from torch.utils.data import Dataset, DataLoader
import random


class EndlessPairLoader:
    def __init__(self, content_loader, style_loader):
        self.content_loader = content_loader
        self.style_loader = style_loader

    def __iter__(self):
        content_iter = self._infinite_iter(self.content_loader)
        style_iter = self._infinite_iter(self.style_loader)

        while True:
            cnt_data = next(content_iter)
            style_data = next(style_iter)
            yield {
                'content': cnt_data[0],
                'content_label': cnt_data[1],
                'style': style_data[0],
                'style_label': style_data[1]
            }

    def _infinite_iter(self, loader):
        while True:
            for batch in loader:
                yield batch


# 封装成一个 Dataset
class ListDataset(Dataset):
    def __init__(self, items):
        self.items = items

    def __getitem__(self, idx):
        return self.items[idx]

    def __len__(self):
        return len(self.items)


class PalmEndlessDataModule(pl.LightningDataModule):
    def __init__(self, content_loader, style_loader, batch_size):
        super().__init__()
        self.content_loader = content_loader
        self.style_loader = style_loader

        self.batch_size = batch_size

        # 用于训练过程中的可视化
        val_num = 4
        # val_num = 3
        # val_num = 2
        self.val_loader = self.generate_test_loader(
            cnt_num=val_num, sty_num=val_num
        )

        # 这个设置从 style_id 论文中5.2节得来
        self.test_loader = self.generate_test_loader(
            cnt_num=20, sty_num=40
        )


    def generate_test_loader(self, cnt_num, sty_num):
        # 获取原始 Dataset
        content_dataset = self.content_loader.dataset
        style_dataset = self.style_loader.dataset

        # 随机取 test_num 个样本
        content_samples = random.sample(range(len(content_dataset)), cnt_num)
        style_samples = random.sample(range(len(style_dataset)), sty_num)

        # 两两组合
        test_pairs = []
        for ci in content_samples:
            for si in style_samples:
                pair = {
                    'content': content_dataset[ci][0],
                    'content_label': content_dataset[ci][1],
                    'style': style_dataset[si][0],
                    'style_label': style_dataset[si][1]
                }
                test_pairs.append(pair)

        test_dataset = ListDataset(test_pairs)
        return DataLoader(
            test_dataset, batch_size=self.batch_size,
            shuffle=False,
            num_workers=11
        )

    def train_dataloader(self):
        return EndlessPairLoader(self.content_loader, self.style_loader)

    def val_dataloader(self):
        return self.val_loader

    def test_dataloader(self):
        return self.test_loader





