from datasets import load_dataset

dataset = load_dataset("Helsinki-NLP/opus_books", "de-en")


all_data = dataset["train"]

train_and_holdout = all_data.train_test_split(
    test_size=0.2,
    seed=42,
)

validation_and_test = train_and_holdout["test"].train_test_split(
    test_size=0.5,
    seed=42,
)

train_data = train_and_holdout["train"]
validation_data = validation_and_test["train"]
test_data = validation_and_test["test"]

if __name__ == "__main__":
    print(dataset)
    print(dataset["train"][0]["translation"])

    print("Train:", len(train_data))
    print("Validation:", len(validation_data))
    print("Test:", len(test_data))
    print("Example:", train_data[0]["translation"])