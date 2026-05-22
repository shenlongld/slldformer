import argparse
from pathlib import Path

import torch
import torch.nn as nn

from data.corpus import load_cmn_eng_pairs
from data.dataset import build_dataloaders
from data.vocab import Vocab, tokenize_en, tokenize_zh
from model.Mask import create_padding_mask
from model.Transformer import Transformer


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    for src, tgt in loader:
        src = src.to(device)
        tgt = tgt.to(device)

        tgt_in = tgt[:, :-1]
        tgt_out = tgt[:, 1:]
        src_mask, tgt_mask = create_padding_mask(src, tgt_in)

        logits = model(src, tgt_in, src_mask, tgt_mask)
        loss = criterion(
            logits.reshape(-1, logits.size(-1)),
            tgt_out.reshape(-1),
        )

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()
    return total_loss / max(len(loader), 1)


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    for src, tgt in loader:
        src = src.to(device)
        tgt = tgt.to(device)

        tgt_in = tgt[:, :-1]
        tgt_out = tgt[:, 1:]
        src_mask, tgt_mask = create_padding_mask(src, tgt_in)

        logits = model(src, tgt_in, src_mask, tgt_mask)
        loss = criterion(
            logits.reshape(-1, logits.size(-1)),
            tgt_out.reshape(-1),
        )
        total_loss += loss.item()
    return total_loss / max(len(loader), 1)


def build_vocabs(pairs):
    src_vocab = Vocab()
    tgt_vocab = Vocab()
    src_vocab.add_texts([zh for zh, _ in pairs], tokenize_zh)
    tgt_vocab.add_texts([en for _, en in pairs], tokenize_en)
    return src_vocab, tgt_vocab


def parse_args():
    parser = argparse.ArgumentParser(description="Train zh->en Transformer")
    parser.add_argument("--max-samples", type=int, default=30000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--max-src-len", type=int, default=48)
    parser.add_argument("--max-tgt-len", type=int, default=48)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--d-ff", type=int, default=1024)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--no-download", action="store_true")
    parser.add_argument("--save-path", type=str, default="checkpoints/zh_en.pt")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    pairs = load_cmn_eng_pairs(
        max_samples=args.max_samples,
        use_download=not args.no_download,
    )
    print(f"loaded {len(pairs)} zh-en pairs")

    src_vocab, tgt_vocab = build_vocabs(pairs)
    train_loader, val_loader, n_train, n_val = build_dataloaders(
        pairs,
        src_vocab,
        tgt_vocab,
        args.max_src_len,
        args.max_tgt_len,
        args.batch_size,
    )
    print(
        f"vocab: src={len(src_vocab)}, tgt={len(tgt_vocab)} | "
        f"train={n_train}, val={n_val}, batch={args.batch_size}"
    )

    model = Transformer(
        src_vsize=len(src_vocab),
        tgt_vsize=len(tgt_vocab),
        d_model=args.d_model,
        n_heads=args.n_heads,
        d_ff=args.d_ff,
        num_layers=args.num_layers,
        dropout=args.dropout,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss(ignore_index=0)

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss = evaluate(model, val_loader, criterion, device)
        print(
            f"epoch {epoch:02d}/{args.epochs}  "
            f"train_loss={train_loss:.4f}  val_loss={val_loss:.4f}"
        )

    save_path = Path(args.save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "src_vocab": src_vocab.stoi,
            "tgt_vocab": tgt_vocab.stoi,
            "config": vars(args),
        },
        save_path,
    )
    print(f"saved checkpoint to {save_path}")


if __name__ == "__main__":
    main()
