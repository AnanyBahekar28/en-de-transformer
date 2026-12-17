import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from models.transformer import Transformer
from data.dataset import validation_data

example = validation_data[56]["translation"]
english_text = example["en"]
print("Reference German:", example["de"])


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    en_tokenizer = Tokenizer.from_file("data/en_tokenizer.json")
    de_tokenizer = Tokenizer.from_file("data/de_tokenizer.json")

    model = Transformer(
        src_vocab_size=en_tokenizer.get_vocab_size(),
        tgt_vocab_size=de_tokenizer.get_vocab_size(),
        d_model=256,
        num_heads=8,
        num_layers=4,
        d_ff=1024,
        dropout=0.1,
    ).to(device)

    checkpoint = torch.load(
        "checkpoints/transformer_en_de_final.pt",
        map_location=device,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    src_ids = [
        en_tokenizer.token_to_id("[BOS]"),
        *en_tokenizer.encode(english_text).ids,
        en_tokenizer.token_to_id("[EOS]"),
    ]
    src = torch.tensor([src_ids], dtype=torch.long, device=device)

    src_pad_id = en_tokenizer.token_to_id("[PAD]")
    tgt_pad_id = de_tokenizer.token_to_id("[PAD]")
    tgt_bos_id = de_tokenizer.token_to_id("[BOS]")
    tgt_eos_id = de_tokenizer.token_to_id("[EOS]")

    src_mask = (src != src_pad_id)[:, None, None, :]

    generated = [tgt_bos_id]

    with torch.no_grad():
        for _ in range(64):
            tgt = torch.tensor([generated], dtype=torch.long, device=device)
            target_length = tgt.size(1)

            tgt_padding_mask = (tgt != tgt_pad_id)[:, None, None, :]
            causal_mask = torch.tril(
                torch.ones(
                    target_length,
                    target_length,
                    dtype=torch.bool,
                    device=device,
                )
            )[None, None, :, :]
            tgt_mask = tgt_padding_mask & causal_mask

            logits = model(src, tgt, src_mask, tgt_mask)
            next_id = logits[0, -1].argmax().item()

            if next_id == tgt_eos_id:
                break

            generated.append(next_id)

    german_text = de_tokenizer.decode(generated[1:])
    print("English:", english_text)
    print("German:", german_text)

    reference_ids = [
        tgt_bos_id,
        *de_tokenizer.encode(example["de"]).ids,
        tgt_eos_id,
    ]
    tgt_all = torch.tensor([reference_ids], dtype=torch.long, device=device)
    tgt_input = tgt_all[:, :-1]
    tgt_labels = tgt_all[:, 1:]

    target_length = tgt_input.size(1)
    tgt_mask = torch.tril(
        torch.ones(
            target_length, target_length,
            dtype=torch.bool,
            device=device,
        )
    )[None, None, :, :]

    with torch.no_grad():
        teacher_logits = model(src, tgt_input, src_mask, tgt_mask)
        teacher_loss = F.cross_entropy(
            teacher_logits.reshape(-1, teacher_logits.size(-1)),
            tgt_labels.reshape(-1),
        )
        token_accuracy = (
            teacher_logits.argmax(dim=-1) == tgt_labels
        ).float().mean()

    print(f"Teacher-forced loss: {teacher_loss.item():.4f}")
    print(f"Teacher-forced token accuracy: {token_accuracy.item():.1%}")


if __name__ == "__main__":
    main()