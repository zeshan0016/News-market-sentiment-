# News-market-sentiment-
# News and Market Sentiment: Distilling an LLM into small models

Exam project in DS821, SDU. An LLM (Qwen2.5-1.5B-Instruct) labels the sentiment of 5,000 financial headlines from the FNSPID dataset (2014–2020). Three small models (Naive Bayes, TF-IDF + logistic regression and DistilBERT) are trained on these labels and compared with the LLM and FinBERT on accuracy against 300 hand labels, speed, and next-day stock returns.

## Notebooks
Run them in order:

| Notebook | Content |
|---|---|
| 01_laes_overskrifter | Load the FNSPID headlines |
| 02_sorteringogrensning | Filter to 2014–2020, clean and remove duplicates |
| 03_LLM-labeling-handlabeling | Draw the 300 hand-label and 5,000 LLM samples (stratified by year) |
| 04_llm_labeling_v | Label the samples with Qwen2.5-1.5B-Instruct (prompt v2) |
| 05_tfidf_og_naive_bayes | Train TF-IDF + logistic regression and Naive Bayes on the LLM labels |
| 06_distilbert_og_finbert | Fine-tune DistilBERT and run FinBERT as benchmark |
| 07_Afkast | Speed comparison and next-day returns on the test headlines |
| 08_fuldt_datasaetafkast | Label the full dataset with the best student and test returns |

## Data
The FNSPID dataset is not included because of its size. Download it from https://huggingface.co/datasets/Zihan1004/FNSPID and place the files in a `data/` folder next to the notebooks.

## Requirements
Python 3.11 with pandas, numpy, scikit-learn, torch, transformers, datasets, scipy and matplotlib.

## Main results
| Model | Accuracy (300 hand labels) |
|---|---|
| Qwen2.5-1.5B (teacher) | 66.0% |
| DistilBERT | 69.7% |
| TF-IDF + LogReg | 62.3% |
| Naive Bayes | 61.7% |
| FinBERT | 61.7% |
