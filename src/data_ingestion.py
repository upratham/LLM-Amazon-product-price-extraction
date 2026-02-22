# imports

import os
from dotenv import load_dotenv
from huggingface_hub import login
from datasets import load_dataset
import matplotlib.pyplot as plt
from tqdm.notebook import tqdm
import numpy as np
import random
from pricer.items import Item
from pricer.parser import parse
from pricer.loaders import ItemLoader
load_dotenv(override=True)

# Log in to HuggingFace - if you get a "Note" about Environment variable being set, ignore it

hf_token = os.environ['HF_TOKEN']
login(hf_token, add_to_git_credential=True)


dataset_names = [
    "Automotive",
    "Electronics",
    "Office_Products",
    "Tools_and_Home_Improvement",
    "Cell_Phones_and_Accessories",
    "Toys_and_Games",
    "Appliances",
    "Musical_Instruments",
]

def main():
    items = []
    for dataset_name in dataset_names:
        loader = ItemLoader(dataset_name)
        items.extend(loader.load())


    ######## Remove duplicates ########
    random.seed(42)
    random.shuffle(items)

    seen = set()
    items = [x for x in tqdm(items) if not (x.title in seen or seen.add(x.title))]

    seen = set()
    items = [x for x in tqdm(items) if not (x.full in seen or seen.add(x.full))]

    del seen
    print(f"After deduplication, we have {len(items):,} items")

    ##### CAtegeory distribution #####
    from collections import Counter
    category_counts = Counter([item.category for item in items])

    categories = category_counts.keys()
    counts = [category_counts[category] for category in categories]

    plt.figure(figsize=(15, 6))
    plt.bar(categories, counts, color="goldenrod")
    plt.title('How many in each category')
    plt.xlabel('Categories')
    plt.ylabel('Count')
    plt.xticks(rotation=30, ha='right')

    for i, v in enumerate(counts):
        plt.text(i, v, f"{v:,}", ha='center', va='bottom')

    plt.show()

    ############## balance the dataset ##############
    np.random.seed(42)

    SIZE = 820_000

    prices = np.array([it.price for it in items], dtype=float)
    categories = np.array([it.category for it in items])
    p = (prices - prices.min()) / (prices.max() - prices.min() + 1e-9)

    w = p**2
    w[categories == "Tools_and_Home_Improvement"] *= 0.5
    w[categories == "Automotive"] *= 0.05

    w = w / w.sum()
    idx = np.random.choice(len(items), size=SIZE, replace=False, p=w)
    sample = [items[i] for i in idx]

    ## Now push this dataset to the HuggingFace Hub
    username = os.environ["HF_USERNAME"]
    lite = f"{username}/items_raw_lite"
    train_lite = sample[:20_000]
    val_lite = sample[20_000:21_000]
    test_lite = sample[21_000:22_000]

    Item.push_to_hub(lite, train_lite, val_lite, test_lite)





if __name__ == "__main__":
    import sys
    from pathlib import Path
    PROJECT_ROOT =Path(Path.cwd()).parent 
    sys.path.insert(0, str(PROJECT_ROOT))

    main()