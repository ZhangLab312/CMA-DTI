
import torch
import pandas as pd
import numpy as np
from torch.utils.data import Dataset,DataLoader,Subset
import random

class Mydataset(Dataset):
    def __init__(self,samples,compounds,proteins):


        self.samples=samples
        self.len=len(samples)
        self.compounds = compounds
        self.proteins = proteins
    def __getitem__(self, idx):
        #return self.compound[idx],self.adj[idx],self.protein[idx],self.correct_interaction[idx]
        one_sample = self.samples[idx]
        return self.compounds[int(one_sample[1])],self.proteins[int(one_sample[2])],torch.tensor([self.samples[idx,3]]),one_sample
    def __len__(self):
        return self.len
class MultiDataLoader(object):
    def __init__(self, dataloaders, n_batches):
        if n_batches <= 0:
            raise ValueError("n_batches should be > 0")
        self._dataloaders = dataloaders
        self._n_batches = np.maximum(1, n_batches)
        self._init_iterators()

    def _init_iterators(self):
        self._iterators = [iter(dl) for dl in self._dataloaders]

    def _get_nexts(self):
        def _get_next_dl_batch(di, dl):
            try:
                batch = next(dl)
            except StopIteration:
                new_dl = iter(self._dataloaders[di])
                self._iterators[di] = new_dl
                batch = next(new_dl)
            return batch

        return [_get_next_dl_batch(di, dl) for di, dl in enumerate(self._iterators)]

    def __iter__(self):
        for _ in range(self._n_batches):
            yield self._get_nexts()
        self._init_iterators()

    def __len__(self):
        return self._n_batches
    
def load_tensor(file_name, dtype):
    return [dtype(d.tolist()) for d in np.load(file_name + '.npy',allow_pickle=True)]


def split_dataset(dataset, ratio):
    n = int(ratio * len(dataset))
    dataset_1, dataset_2 = dataset[:n], dataset[n:]
    return dataset_1, dataset_2



def preparedata(type,dataset):
    dir_input = ('data/'+dataset+'/')
    compounds = load_tensor(dir_input + 'smilesembeddings', torch.FloatTensor)
    proteins = load_tensor(dir_input + 'proteinsembeddings', torch.FloatTensor) 
    trainfiles = pd.read_csv(dir_input + type + '/train/' + 'samples.csv')
    validfiles = pd.read_csv(dir_input + type + '/valid/' + 'samples.csv')
    testfiles = pd.read_csv(dir_input + type + '/test/' + 'samples.csv')
    return trainfiles.values,validfiles.values,testfiles.values,compounds,proteins


def collatef(batch):
    batchlist=[]
    for item in batch:
        compound,protein,interaction,sample=item
        list=[compound,protein,interaction,sample]
        batchlist.append(list)
    return batchlist

def preparedataset(batch_size,type,dataset):
    trainsamples,validsamples,testsamples,compounds,proteins=preparedata(type,dataset)
    trainloader = DataLoader(Mydataset(trainsamples,compounds,proteins),shuffle=True,batch_size=batch_size,collate_fn=collatef, drop_last=False)
    validloader = DataLoader(Mydataset(validsamples, compounds, proteins), shuffle=False, batch_size=batch_size,
                            collate_fn=collatef, drop_last=False)
    testloader = DataLoader(Mydataset(testsamples, compounds, proteins), shuffle=False, batch_size=batch_size,
                             collate_fn=collatef, drop_last=False)
    return trainloader,validloader,testloader



def set_seed(seed):
    """设置随机种子以确保结果可复现"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

#数据集采样测试
def preparedataset1(batch_size, type, dataset, subset_ratio=1.0, seed=42):
    """
    准备数据集，可选择只使用一部分数据

    参数:
    - batch_size: 批次大小
    - type: 数据集类型
    - dataset: 数据集名称
    - subset_ratio: 要使用的数据比例，默认为1.0（全部使用）
    - seed: 随机种子，默认为42
    """
    # 设置随机种子
    set_seed(seed)

    # 获取完整数据集
    trainsamples, validsamples, testsamples, compounds, proteins = preparedata(type, dataset)

    # 创建完整数据集对象
    full_train_dataset = Mydataset(trainsamples, compounds, proteins)
    full_valid_dataset = Mydataset(validsamples, compounds, proteins)
    full_test_dataset = Mydataset(testsamples, compounds, proteins)

    # 如果不需要使用全部数据，则创建子集
    if subset_ratio < 1.0:
        train_size = int(len(full_train_dataset) * subset_ratio)
        train_indices = torch.randperm(len(full_train_dataset))[:train_size].tolist()
        train_dataset = Subset(full_train_dataset, train_indices)

    else:
        train_dataset = full_train_dataset

    valid_dataset = full_valid_dataset
    test_dataset = full_test_dataset

    # 创建数据加载器
    trainloader = DataLoader(
        train_dataset,
        shuffle=True,
        batch_size=batch_size,
        collate_fn=collatef,
        drop_last=False
    )

    validloader = DataLoader(
        valid_dataset,
        shuffle=False,
        batch_size=batch_size,
        collate_fn=collatef,
        drop_last=False
    )

    testloader = DataLoader(
        test_dataset,
        shuffle=False,
        batch_size=batch_size,
        collate_fn=collatef,
        drop_last=False
    )

    return trainloader, validloader, testloader