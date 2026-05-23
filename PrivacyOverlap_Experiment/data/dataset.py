"""
鏁版嵁闆嗙被瀹氫箟
"""
import torch
import json
from torch.utils.data import Dataset


class LabeledDataset(Dataset):
    """鏀寔token鏍囩鐨勬暟鎹泦"""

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

