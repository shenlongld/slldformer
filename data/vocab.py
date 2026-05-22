PAD, BOS, EOS, UNK = 0, 1, 2, 3
SPECIAL_TOKENS = ("<pad>", "<bos>", "<eos>", "<unk>")


class Vocab:
    """
    词表：token <-> id 双向映射。
    内置特殊 token: <pad>=0, <bos>=1, <eos>=2, <unk>=3
    """

    def __init__(self):
        """
        输入: 无
        输出: 初始化 stoi / itos，含 4 个特殊 token
        """
        self.stoi = {name: idx for idx, name in enumerate(SPECIAL_TOKENS)}
        self.itos = {idx: name for name, idx in self.stoi.items()}

    def add_texts(self, texts, tokenize_fn):
        """
        批量将文本加入词表（先分词再注册 token）。

        输入:
            texts (list[str]) — 原始文本列表
            tokenize_fn (callable) — 分词函数，str -> list[str]
        输出: 无（原地扩展 stoi / itos）
        """
        for text in texts:
            self.add_tokens(tokenize_fn(text))

    def add_tokens(self, tokens):
        """
        将 token 列表注册到词表（已存在的跳过）。

        输入: tokens (list[str]) — 分词结果
        输出: 无（原地扩展 stoi / itos）
        """
        for token in tokens:
            if token not in self.stoi:
                idx = len(self.stoi)
                self.stoi[token] = idx
                self.itos[idx] = token

    def encode(self, tokens, max_len):
        """
        将 token 序列编码为固定长度的 id 序列。
        格式: [BOS, token_ids..., EOS, PAD...]

        输入:
            tokens (list[str]) — 分词结果
            max_len (int) — 目标序列长度
        输出:
            ids (list[int]): (max_len,) — 整数 id 序列
        """
        unk = self.stoi["<unk>"]
        ids = [self.stoi["<bos>"]]
        ids += [self.stoi.get(token, unk) for token in tokens]
        ids.append(self.stoi["<eos>"])

        if len(ids) > max_len:
            ids = ids[: max_len - 1] + [self.stoi["<eos>"]]
        else:
            ids += [self.stoi["<pad>"]] * (max_len - len(ids))
        return ids

    def decode(self, ids, stop_at_eos=True):
        """
        将 id 序列解码回 token 列表（跳过 PAD/BOS，遇 EOS 停止）。

        输入:
            ids (list[int] | iterable[int]) — 整数 id 序列
            stop_at_eos (bool) — 是否在 EOS 处截断
        输出:
            pieces (list[str]) — token 列表
        """
        pieces = []
        for idx in ids:
            if idx == self.stoi["<pad>"]:
                continue
            if stop_at_eos and idx == self.stoi["<eos>"]:
                break
            if idx in (self.stoi["<bos>"], self.stoi["<pad>"]):
                continue
            pieces.append(self.itos.get(idx, "<unk>"))
        return pieces

    def __len__(self):
        """
        输入: 无
        输出: vocab_size (int) — 词表大小
        """
        return len(self.stoi)


def tokenize_zh(text):
    """
    中文分词：按字符切分，去除空白。

    输入: text (str) — 中文句子
    输出: tokens (list[str]) — 字符列表，如 ["你", "好"]
    """
    return [ch for ch in text.strip() if not ch.isspace()]


def tokenize_en(text):
    """
    英文分词：转小写后按空格切分。

    输入: text (str) — 英文句子
    输出: tokens (list[str]) — 单词列表，如 ["hello", "world"]
    """
    return text.lower().strip().split()
