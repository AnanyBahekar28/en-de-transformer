import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence
from tokenizers import Tokenizer
#from dataset import train_data


class TranslationDataset(Dataset):
    def __init__(self, examples, en_tokenizer, de_tokenizer, max_length=128):
        self.max_length = max_length

        self.en_bos_id = en_tokenizer.token_to_id("[BOS]")
        self.en_eos_id = en_tokenizer.token_to_id("[EOS]")
        self.de_bos_id = de_tokenizer.token_to_id("[BOS]")
        self.de_eos_id = de_tokenizer.token_to_id("[EOS]")

        if None in (self.en_bos_id, self.en_eos_id,
                    self.de_bos_id, self.de_eos_id):
            raise ValueError("A tokenizer is missing [BOS] or [EOS].")

        if max_length < 2:
            raise ValueError("max_length must be at least 2.")

        # Pre-tokenize all pairs once here instead of on every __getitem__
        # call, so each epoch does not redo the tokenization.
        self.data = []
        for row in examples:
            pair = row["translation"]

            en_ids = en_tokenizer.encode(pair["en"]).ids
            de_ids = de_tokenizer.encode(pair["de"]).ids

            # Reserve two positions for BOS and EOS.
            en_ids = [self.en_bos_id] + en_ids[:self.max_length - 2] + [self.en_eos_id]
            de_ids = [self.de_bos_id] + de_ids[:self.max_length - 2] + [self.de_eos_id]

            self.data.append((
                torch.tensor(en_ids, dtype=torch.long),
                torch.tensor(de_ids, dtype=torch.long),
            ))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        return self.data[index]



class TranslationCollator:
    def __init__(self, src_pad_id, tgt_pad_id):
        self.src_pad_id = src_pad_id
        self.tgt_pad_id = tgt_pad_id

    def __call__(self, batch):
        src_sequences, tgt_sequences = zip(*batch)

        src_batch = pad_sequence(
            src_sequences,
            batch_first=True,
            padding_value=self.src_pad_id,
        )
        tgt_batch = pad_sequence(
            tgt_sequences,
            batch_first=True,
            padding_value=self.tgt_pad_id,
        )

        return src_batch, tgt_batch

'''

en_tokenizer = Tokenizer.from_file("data/en_tokenizer.json")
de_tokenizer = Tokenizer.from_file("data/de_tokenizer.json")

train_dataset = TranslationDataset(
    train_data,
    en_tokenizer,
    de_tokenizer,
    max_length=128,
)

english_ids, german_ids = train_dataset[0]
print(english_ids.shape, german_ids.shape)
print(english_ids[0].item(), en_tokenizer.token_to_id("[BOS]"))
print(english_ids[-1].item(), en_tokenizer.token_to_id("[EOS]"))

'''