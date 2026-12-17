import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tokenizers import Tokenizer

from data.dataset import train_data, validation_data
from data.translation_dataset import TranslationDataset, TranslationCollator
from models.transformer import Transformer

import os
import math


def evaluate_loss(model, data_loader, criterion, device, src_pad_id, tgt_pad_id):
    model.eval()
    total_loss = 0.0
    total_tokens = 0

    with torch.no_grad():
        for src_batch, tgt_batch in data_loader:
            src_batch = src_batch.to(device)
            tgt_batch = tgt_batch.to(device)

            tgt_input = tgt_batch[:, :-1]
            tgt_labels = tgt_batch[:, 1:]

            src_mask = (src_batch != src_pad_id)[:, None, None, :]
            tgt_padding_mask = (tgt_input != tgt_pad_id)[:, None, None, :]
            target_length = tgt_input.size(1)

            causal_mask = torch.tril(
                torch.ones(
                    target_length,
                    target_length,
                    dtype=torch.bool,
                    device=device,
                )
            )[None, None, :, :]

            tgt_mask = tgt_padding_mask & causal_mask
            logits = model(src_batch, tgt_input, src_mask, tgt_mask)

            loss = criterion(
                logits.reshape(-1, logits.size(-1)),
                tgt_labels.reshape(-1),
            )
            total_loss += loss.item() * tgt_labels.numel()
            total_tokens += tgt_labels.numel()

    return total_loss / total_tokens


def main():
    os.makedirs("checkpoints", exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    en_tokenizer = Tokenizer.from_file("data/en_tokenizer.json")
    de_tokenizer = Tokenizer.from_file("data/de_tokenizer.json")

    src_pad_id = en_tokenizer.token_to_id("[PAD]")
    tgt_pad_id = de_tokenizer.token_to_id("[PAD]")

    train_dataset = TranslationDataset(
        train_data,
        en_tokenizer,
        de_tokenizer,
        max_length=128,
    )

    collator = TranslationCollator(
        src_pad_id=src_pad_id,
        tgt_pad_id=tgt_pad_id,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=32,
        shuffle=True,
        collate_fn=collator,
        num_workers=2,
        pin_memory=True,
    )

    validation_dataset = TranslationDataset(
        validation_data,
        en_tokenizer,
        de_tokenizer,
        max_length=128,
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=32,
        shuffle=False,
        collate_fn=collator,
        num_workers=2,
        pin_memory=True,
    )

    model = Transformer(
        src_vocab_size=en_tokenizer.get_vocab_size(),
        tgt_vocab_size=de_tokenizer.get_vocab_size(),
        d_model=256,
        num_heads=8,
        num_layers=4,
        d_ff=1024,
        dropout=0.1,
    ).to(device)

    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    criterion = nn.CrossEntropyLoss(ignore_index=tgt_pad_id, label_smoothing=0.1)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0003, betas=(0.9, 0.98), eps=1e-9)

    # Learning rate scheduler: warmup + inverse sqrt decay (per paper)
    warmup_steps = 4000
    def lr_lambda(step):
        step = max(step, 1)
        return min(step ** -0.5, step * warmup_steps ** -1.5)

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    total_epochs = 50
    global_step = 0

    for epoch in range(total_epochs):
        model.train()
        total_loss = 0.0
        total_tokens = 0

        for src_batch, tgt_batch in train_loader:
            src_batch = src_batch.to(device, non_blocking=True)
            tgt_batch = tgt_batch.to(device, non_blocking=True)

            tgt_input = tgt_batch[:, :-1]
            tgt_labels = tgt_batch[:, 1:]

            src_mask = (src_batch != src_pad_id)[:, None, None, :]

            tgt_padding_mask = (tgt_input != tgt_pad_id)[:, None, None, :]
            target_length = tgt_input.size(1)

            causal_mask = torch.tril(
                torch.ones(
                    target_length,
                    target_length,
                    dtype=torch.bool,
                    device=device,
                )
            )[None, None, :, :]

            tgt_mask = tgt_padding_mask & causal_mask

            logits = model(src_batch, tgt_input, src_mask, tgt_mask)

            loss = criterion(
                logits.reshape(-1, logits.size(-1)),
                tgt_labels.reshape(-1),
            )

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            total_loss += loss.item() * tgt_labels.numel()
            total_tokens += tgt_labels.numel()
            global_step += 1

        average_loss = total_loss / total_tokens
        validation_loss = evaluate_loss(
            model,
            validation_loader,
            criterion,
            device,
            src_pad_id,
            tgt_pad_id,
        )

        current_lr = scheduler.get_last_lr()[0]
        print(
            f"Epoch {epoch + 1}/{total_epochs} - "
            f"train loss: {average_loss:.4f} - "
            f"validation loss: {validation_loss:.4f} - "
            f"lr: {current_lr:.6f}"
        )

        # Save checkpoint every epoch
        torch.save(
            {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "global_step": global_step,
            },
            f"checkpoints/transformer_en_de_epoch{epoch+1}.pt",
        )

    # Save final model
    torch.save(
        {
            "epoch": total_epochs,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "global_step": global_step,
        },
        "checkpoints/transformer_en_de_final.pt",
    )


if __name__ == "__main__":
    main()