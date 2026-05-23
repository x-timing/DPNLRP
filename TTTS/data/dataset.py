"""
数据集类定义
"""
import torch
import json
from torch.utils.data import Dataset


class LabeledDataset(Dataset):
    """支持token标签的数据集"""

    def __init__(self, jsonl_file: str):
        self.data = []
        with open(jsonl_file, 'r') as f:
            for line in f:
                self.data.append(json.loads(line))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        return {
            'input_ids': torch.tensor(item['input_ids'], dtype=torch.long),
            'attention_mask': torch.tensor(item['attention_mask'], dtype=torch.long),
            'token_labels': torch.tensor(item['token_labels'], dtype=torch.long),
        }
