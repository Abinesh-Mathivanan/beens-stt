from datasets import load_dataset

def count_split(split):
    ds = load_dataset(
        "ai4bharat/indicvoices",
        "tamil",            # required config
        split=split,
        streaming=True
    )

    count = 0
    for _ in ds:
        count += 1

        if count % 10000 == 0:
            print(f"{split} → {count}")

    return count


if __name__ == "__main__":
    train_count = count_split("train")
    print(f"\nTotal train samples: {train_count}")

    val_count = count_split("valid")
    print(f"Total validation samples: {val_count}")