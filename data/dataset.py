import random

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

from .vocab import PAD, tokenize_en, tokenize_zh


class TranslationDataset(Dataset):
    """
    汉译英 Dataset：将 (中文, 英文) 句对编码为整数 id 序列。

    单条样本 __getitem__ 输出:
        src (LongTensor): (max_src_len,)
        tgt (LongTensor): (max_tgt_len,)
    """

    def __init__(self, pairs, src_vocab, tgt_vocab, max_src_len, max_tgt_len):
        """
        输入:
            pairs (list[tuple[str, str]]) — [(中文, 英文), ...]
            src_vocab (Vocab) — 中文词表
            tgt_vocab (Vocab) — 英文词表
            max_src_len (int) — 源句最大长度（含 BOS/EOS/PAD）
            max_tgt_len (int) — 目标句最大长度（含 BOS/EOS/PAD）
        """
        self.pairs = pairs
        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab
        self.max_src_len = max_src_len
        self.max_tgt_len = max_tgt_len

    def __len__(self):
        """
        输入: 无
        输出: n (int) — 数据集样本数
        """
        return len(self.pairs)

    def __getitem__(self, index):
        """
        输入: index (int) — 样本下标
        输出:
            src (LongTensor): (max_src_len,) — 中文 id 序列
            tgt (LongTensor): (max_tgt_len,) — 英文 id 序列
        """
        src_text, tgt_text = self.pairs[index]
        src_ids = self.src_vocab.encode(tokenize_zh(src_text), self.max_src_len)
        tgt_ids = self.tgt_vocab.encode(tokenize_en(tgt_text), self.max_tgt_len)
        return (
            torch.tensor(src_ids, dtype=torch.long),
            torch.tensor(tgt_ids, dtype=torch.long),
        )


def collate_batch(batch, pad_idx=PAD):
    """
    DataLoader 的 collate_fn：将不等长样本对齐为同一 batch。
    若 Dataset 已 pad 到固定长度，则等价于 stack。

    输入:
        batch (list[tuple[LongTensor, LongTensor]])
            每个元素: src (L_src,), tgt (L_tgt,)
        pad_idx (int) — padding token id，默认 0
    输出:
        src (LongTensor): (batch_size, max_src_len_in_batch)
        tgt (LongTensor): (batch_size, max_tgt_len_in_batch)
    """
    src_list, tgt_list = zip(*batch)
    src = pad_sequence(src_list, batch_first=True, padding_value=pad_idx)
    tgt = pad_sequence(tgt_list, batch_first=True, padding_value=pad_idx)
    return src, tgt


def build_dataloaders(
    pairs,
    src_vocab,
    tgt_vocab,
    max_src_len,
    max_tgt_len,
    batch_size,
    val_ratio=0.1,
    seed=42,
):
    """
    划分训练/验证集并构建 DataLoader。

    输入:
        pairs (list[tuple[str, str]]) — [(中文, 英文), ...]
        src_vocab (Vocab) — 中文词表
        tgt_vocab (Vocab) — 英文词表
        max_src_len (int) — 源句最大长度
        max_tgt_len (int) — 目标句最大长度
        batch_size (int) — 批大小
        val_ratio (float) — 验证集比例，默认 0.1
        seed (int) — 随机划分种子
    输出:
        train_loader (DataLoader) — batch: src (B, S), tgt (B, T)
        val_loader (DataLoader)   — batch: src (B, S), tgt (B, T)
        n_train (int) — 训练集样本数
        n_val (int) — 验证集样本数
    """
    shuffled = list(pairs)
    rng = random.Random(seed)
    rng.shuffle(shuffled)

    val_size = max(1, int(len(shuffled) * val_ratio))
    val_pairs = shuffled[:val_size]
    train_pairs = shuffled[val_size:]
    if not train_pairs:
        train_pairs, val_pairs = shuffled, shuffled[:1]

    train_ds = TranslationDataset(
        train_pairs, src_vocab, tgt_vocab, max_src_len, max_tgt_len
    )
    val_ds = TranslationDataset(
        val_pairs, src_vocab, tgt_vocab, max_src_len, max_tgt_len
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_batch,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_batch,
    )
    return train_loader, val_loader, len(train_pairs), len(val_pairs)
