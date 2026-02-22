# LLM-Amazon-product-price-extraction
Complete data ingestion , data preprocessing with LLM, hyperparameter tunning.  

## Step 1: Data Ingestion from Hugging Face

For this project, we use the **Amazon Reviews 2023** dataset from Hugging Face:

- Main dataset: https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023
- Product metadata categories folder: https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/tree/main/raw/meta_categories

### Dataset used

We work with the raw product metadata splits (for example, `raw_meta_Appliances`) from `McAuley-Lab/Amazon-Reviews-2023`.  
These records include product information such as title, description/features, category, weight, and price fields that are useful for price extraction and modeling.

### What did with the dataset (`notebooks/data_ingestion.ipynb`)

1. Loaded category-wise metadata from Hugging Face using `datasets.load_dataset`.
2. Explored records and checked price statistics (including max-price inspection).
3. Parsed records into internal `Item` objects using `src.pricer.parser.parse`.
4. Filtered to usable items (valid detail text and price range roughly `$1-$1000`).
5. Combined multiple categories:
	- Automotive
	- Electronics
	- Office_Products
	- Tools_and_Home_Improvement
	- Cell_Phones_and_Accessories
	- Toys_and_Games
	- Appliances
	- Musical_Instruments
6. Deduplicated data by title and by full text.
7. Analyzed distributions (text length, price, category balance) with plots.
8. Built a weighted sample (`SIZE = 820,000`) to improve price/category mix.
9. Shuffled and created a lightweight split for sharing:
	- Train: 20,000
	- Validation: 1,000
	- Test: 1,000
10. Pushed the prepared lite dataset to Hugging Face Hub.

## Author
PRATHAMESH SUHAS URAVANE - upratham2002@gmail.com
