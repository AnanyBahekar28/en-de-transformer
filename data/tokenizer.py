from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from dataset import train_data

SPECIAL_TOKENS = ["[PAD]", "[UNK]", "[BOS]", "[EOS]"]

def train_bpe_tokenizer(texts, vocab_size=16000):
    tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel()
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )

    tokenizer.train_from_iterator(texts, trainer=trainer, length=len(texts))
    return tokenizer

english_texts = [row["translation"]["en"] for row in train_data]
german_texts = [row["translation"]["de"] for row in train_data]

en_tokenizer = train_bpe_tokenizer(english_texts)
de_tokenizer = train_bpe_tokenizer(german_texts)

if __name__ == "__main__":
    en_tokenizer.save("data/en_tokenizer.json")
    de_tokenizer.save("data/de_tokenizer.json")