"""
 Copyright (c) 2022, salesforce.com, inc.
 All rights reserved.
 SPDX-License-Identifier: BSD-3-Clause
"""

import time
import random
import torch
from minigpt4.datasets.data_utils import move_to_cuda
from torch.utils.data import DataLoader  # ⚠️ 确保导入


class MultiIterLoader:
    """多数据加载器迭代器"""

    def __init__(self, loaders, ratios=None):
        for loader in loaders:
            assert hasattr(loader, "__next__"), "Loader {} has no __next__ method.".format(loader)

        if ratios is None:
            ratios = [1.0] * len(loaders)
        else:
            assert len(ratios) == len(loaders)
            ratios = [float(ratio) / sum(ratios) for ratio in ratios]

        self.loaders = loaders
        self.ratios = ratios
        self._iterators = None

    def __iter__(self):  # ⚠️ 新增
        """每次迭代重新创建内部迭代器"""
        self._iterators = [iter(loader) for loader in self.loaders]
        return self

    def __next__(self):
        loader_idx = random.choices(range(len(self.loaders)), self.ratios, k=1)[0]
        return next(self.loaders[loader_idx])
   
    def __len__(self):
        total_len = 0
        for loader in self.loaders:
            try:
                total_len += len(loader)
            except (TypeError, AttributeError):
                continue
        return max(total_len, 1)


class PrefetchLoader(object):
    """CUDA 流预取加载器"""

    def __init__(self, loader):
        self.loader = loader
        self.stream = torch.cuda.Stream()
        self._iterator = None

    def __iter__(self):  # ⚠️ 修复：保留预取功能
        self._iterator = iter(self.loader)
        self.preload(self._iterator)
        return self

    def __next__(self):  # ⚠️ 修复：配合预取逻辑
        if self._iterator is None:
            self._iterator = iter(self.loader)
            self.preload(self._iterator)
        
        batch = self.next(self._iterator)
        if batch is None:
            raise StopIteration
        return batch

    def __len__(self):
        return len(self.loader)

    def preload(self, it):
        try:
            self.batch = next(it)
        except StopIteration:
            self.batch = None
            return
        with torch.cuda.stream(self.stream):
            self.batch = move_to_cuda(self.batch)

    def next(self, it):
        torch.cuda.current_stream().wait_stream(self.stream)
        batch = self.batch
        if batch is not None:
            record_cuda_stream(batch)
        self.preload(it)
        return batch

    def __getattr__(self, name):
        method = self.loader.__getattribute__(name)
        return method


def record_cuda_stream(batch):
    if isinstance(batch, torch.Tensor):
        batch.record_stream(torch.cuda.current_stream())
    elif isinstance(batch, list) or isinstance(batch, tuple):
        for t in batch:
            record_cuda_stream(t)
    elif isinstance(batch, dict):
        for t in batch.values():
            record_cuda_stream(t)
    else:
        pass


class IterLoader:
    """无限迭代器（仅用于训练集）"""

    def __init__(self, dataloader: DataLoader, use_distributed: bool = False):
        self._dataloader = dataloader
        self.iter_loader = iter(self._dataloader)
        self._use_distributed = use_distributed
        self._epoch = 0

    @property
    def epoch(self) -> int:
        return self._epoch

    def __next__(self):
        try:
            data = next(self.iter_loader)
        except StopIteration:
            self._epoch += 1
            if hasattr(self._dataloader.sampler, "set_epoch") and self._use_distributed:
                self._dataloader.sampler.set_epoch(self._epoch)
            time.sleep(2)
            self.iter_loader = iter(self._dataloader)
            data = next(self.iter_loader)
        return data

    def __iter__(self):
        return self

    def __len__(self):
        return len(self._dataloader)