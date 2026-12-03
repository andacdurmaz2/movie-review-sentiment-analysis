# Movie review sentiment analysis (BERT + BiLSTM)

Binary sentiment classification of IMDb movie reviews with a fine-tuned BERT encoder followed by a bidirectional LSTM.
Course project for *Numerical Analysis for Machine Learning*, Politecnico di Milano (2025–26).

## Model

- `bert-base-uncased` produces contextual token embeddings (fine-tuned, not frozen)
- a 1-layer bidirectional LSTM (hidden size 128) reads the token sequence
- dropout (0.3) and a linear layer give the positive / negative prediction

## Training setup

| Setting | Value |
|---|---|
| Data | IMDb (Hugging Face `datasets`): 90/10 train/validation split of the training set, official test set for evaluation |
| Max sequence length | 256 tokens |
| Optimiser | AdamW, learning rate 3e-5, linear schedule with warmup |
| Batch size / epochs | 16 / 5 |

At the end of training, `main.py` reports the test accuracy, a classification report and the confusion matrix on the IMDb test set.

## Run

```sh
pip install torch transformers datasets scikit-learn numpy tqdm
python main.py
```

A GPU is strongly recommended; the script falls back to CPU. The trained weights are saved to `bert_bilstm_imdb.pth`.
