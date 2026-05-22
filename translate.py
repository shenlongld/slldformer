import argparse
from pathlib import Path

import torch

from data.vocab import Vocab, tokenize_en, tokenize_zh
from model.Mask import create_padding_mask
from model.Transformer import Transformer


def load_vocab(stoi):
    vocab = Vocab()
    for token, idx in stoi.items():
        vocab.stoi[token] = idx
        vocab.itos[idx] = token
    return vocab


def load_model(checkpoint_path, device):
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = ckpt["config"]
    src_vocab = load_vocab(ckpt["src_vocab"])
    tgt_vocab = load_vocab(ckpt["tgt_vocab"])

    model = Transformer(
        src_vsize=len(src_vocab),
        tgt_vsize=len(tgt_vocab),
        d_model=config["d_model"],
        n_heads=config["n_heads"],
        d_ff=config["d_ff"],
        num_layers=config["num_layers"],
        dropout=config["dropout"],
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, src_vocab, tgt_vocab, config


@torch.no_grad()
def translate(model, text, src_vocab, tgt_vocab, max_src_len, max_tgt_len, device):
    src_ids = src_vocab.encode(tokenize_zh(text), max_src_len)
    src = torch.tensor([src_ids], dtype=torch.long, device=device)

    bos = tgt_vocab.stoi["<bos>"]
    eos = tgt_vocab.stoi["<eos>"]
    generated = [bos]

    for _ in range(max_tgt_len - 1):
        tgt_in = torch.tensor([generated], dtype=torch.long, device=device)
        src_mask, tgt_mask = create_padding_mask(src, tgt_in)
        logits = model(src, tgt_in, src_mask, tgt_mask)
        next_id = logits[0, -1, :].argmax().item()
        if next_id == eos:
            break
        generated.append(next_id)

    words = tgt_vocab.decode(generated)
    return " ".join(words)


def parse_args():
    parser = argparse.ArgumentParser(description="Translate Chinese to English")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints/zh_en.pt",
    )
    parser.add_argument("--text", type=str, default=None, help="single sentence to translate")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, src_vocab, tgt_vocab, config = load_model(args.checkpoint, device)

    samples = (
        [args.text]
        if args.text
        else [
            "我讨厌你",
            "谢谢",
            "我爱你",
            "今天天气很好",
            "你会说英语吗",
            "请帮我一下",
        ]
    )

    print(f"checkpoint: {args.checkpoint}  device: {device}\n")
    for text in samples:
        result = translate(
            model,
            text,
            src_vocab,
            tgt_vocab,
            config["max_src_len"],
            config["max_tgt_len"],
            device,
        )
        print(f"中文: {text}")
        print(f"英文: {result}\n")


if __name__ == "__main__":
    main()
