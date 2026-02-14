from __future__ import print_function, division

import csv
import functools
import json

# import  you
import random
import warnings
import math
import numpy as np
import torch
import os
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.dataloader import default_collate
from torch.utils.data.sampler import SubsetRandomSampler


class CORE_Dataset(Dataset):
    "Characterizes a dataset for PyTorch"

    def __init__(self, data, tokenizer, use_ratio=1, which_label="void_fraction"):
        label_dict = {"void_fraction": 2, "pld": 3, "lcd": 4}
        self.data = data[: int(len(data) * use_ratio)]
        self.mofid = self.data[:, 1].astype(str)
        self.tokens = np.array(
            [
                tokenizer.encode(
                    i, max_length=512, truncation=True, padding="max_length"
                )
                for i in self.mofid
            ]
        )
        self.label = self.data[:, label_dict[which_label]].astype(float)
        # self.label = self.label/np.max(self.label)
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.label)

    @functools.lru_cache(maxsize=None)
    def __getitem__(self, index):
        # Load data and get label
        X = torch.from_numpy(np.asarray(self.tokens[index]))
        y = torch.from_numpy(np.asarray(self.label[index])).view(-1, 1)

        return X, y.float()


class MOF_ID_Dataset(Dataset):
    "Characterizes a dataset for PyTorch"

    def __init__(self, data, tokenizer, num_labels=1):
        self.data = data
        self.mofid = self.data[:, 0].astype(str)
        self.tokens = np.array(
            [
                tokenizer.encode(
                    i, max_length=512, truncation=True, padding="max_length"
                )
                for i in self.mofid
            ]
        )

        if num_labels == 1:
            self.label = self.data[:, 1].astype(float)
        elif num_labels == 2:
            data_list = self.data[:, 1]
            self.label = []
            for i in range(len(data_list)):
                self.label.append(eval(data_list[i]))
        densities = None
        if self.data.shape[1] >= 3:
            densities = self.data[:, 2].astype(float)
        self.densities = torch.tensor(densities, dtype=torch.float32) if densities is not None else None
        self.gas_mol_mass = None
        if self.data.shape[1] >= 4:
            gas_mass_raw = self.data[:, 3]
            try:
                gas_list = eval(gas_mass_raw[0])
            except Exception:
                gas_list = None
            if gas_list is not None:
                self.gas_mol_mass = torch.tensor(gas_list, dtype=torch.float32)
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.label)

    @functools.lru_cache(maxsize=None)
    def __getitem__(self, index):
        # Load data and get label
        X = torch.tensor(np.asarray(self.tokens[index]))
        if isinstance(self.label[index], list):
            y = torch.tensor(np.asarray(self.label[index])).view(-1, 2)
        else:
            y = torch.tensor(np.asarray(self.label[index])).view(-1, 1)

        density = None
        if self.densities is not None:
            density = self.densities[index]
        return X, y.float(), density


class MOF_pretrain_Dataset(Dataset):
    "Characterizes a dataset for PyTorch"

    def __init__(self, data, tokenizer, use_ratio=1):

        self.data = data[: int(len(data) * use_ratio)]
        self.mofid = self.data.astype(str)
        self.tokens = np.array(
            [
                tokenizer.encode(
                    i, max_length=512, truncation=True, padding="max_length"
                )
                for i in self.mofid
            ]
        )
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.mofid)

    @functools.lru_cache(maxsize=None)
    def __getitem__(self, index):
        # Load data and get label
        X = torch.from_numpy(np.asarray(self.tokens[index]))

        return X.type(torch.LongTensor)


class MOF_tsne_Dataset(Dataset):
    "Characterizes a dataset for PyTorch"

    def __init__(self, data, tokenizer):
        self.data = data
        self.mofid = self.data[:, 0].astype(str)
        self.tokens = np.array(
            [
                tokenizer.encode(
                    i, max_length=512, truncation=True, padding="max_length"
                )
                for i in self.mofid
            ]
        )
        self.label = self.data[:, 1].astype(float)

        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.label)

    @functools.lru_cache(maxsize=None)
    def __getitem__(self, index):
        # Load data and get label
        X = torch.from_numpy(np.asarray(self.tokens[index]))
        y = self.label[index]
        topo = self.mofid[index].split("&&")[-1].split(".")[0]
        return X, y, topo
