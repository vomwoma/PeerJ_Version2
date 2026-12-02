import torch
from torch.utils.data import Dataset


class TranslationDataset(Dataset):
    def __init__(
        self,
        src_path,
        tgt_path,
        src_tokenizer,
        tgt_tokenizer,
        max_len=80,
    ):
        self.src = open(src_path, encoding="utf-8").read().strip().splitlines()
        self.tgt = open(tgt_path, encoding="utf-8").read().strip().splitlines()

        assert len(self.src) == len(self.tgt)

        self.src_tok = src_tokenizer
        self.tgt_tok = tgt_tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.src)

    def __getitem__(self, idx):
        src_ids = self.src_tok.encode(self.src[idx])[: self.max_len]
        tgt_ids = self.tgt_tok.encode(self.tgt[idx])[: self.max_len]

        return (
            torch.tensor(src_ids, dtype=torch.long),
            torch.tensor(tgt_ids, dtype=torch.long),
        )


def collate_fn(batch):
    src, tgt = zip(*batch)

    src = torch.nn.utils.rnn.pad_sequence(
        src, batch_first=True, padding_value=0
    )
    tgt = torch.nn.utils.rnn.pad_sequence(
        tgt, batch_first=True, padding_value=0
    )

    return src, tgt
