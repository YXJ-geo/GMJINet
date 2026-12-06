from torch.utils.data import Dataset


class MakeDataset(Dataset):
    def __init__(self, tra_d, tra_m):
        self.tra_d = tra_d
        self.tra_m = tra_m

    def __len__(self):
        return len(self.tra_d)

    def __getitem__(self, idx):
        tra_d = self.tra_d[idx]
        tra_m = self.tra_m[idx]
        return tra_d, tra_m
