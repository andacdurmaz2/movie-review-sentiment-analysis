import torch
import torch.nn as nn
print(torch.__version__)
from torch.utils.data import DataLoader
from torch.optim import AdamW
from transformers import BertTokenizer, BertModel, get_linear_schedule_with_warmup
from datasets import load_dataset
import numpy as np
from tqdm import tqdm
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import re


# 1. Configuration
class Config:
    MODEL_NAME = 'bert-base-uncased'
    MAX_LEN = 256
    BATCH_SIZE = 16
    EPOCHS = 5
    LEARNING_RATE = 3e-5
    LSTM_HIDDEN_SIZE = 128
    LSTM_LAYERS = 1
    DROPOUT = 0.3
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    VAL_SPLIT = 0.1
    FREEZE_BERT = False


print(f"Using device: {Config.DEVICE}")



# 2. Dataset Preparation
def clean_text(example):
    text = re.sub(r'<br\s*/?>', ' ', example['text'])
    example['text'] = re.sub(r'\s+', ' ', text).strip()
    return example


def load_and_preprocess_data():
    print("Loading IMDB dataset...")
    dataset = load_dataset("imdb")

    print("Cleaning text...")
    dataset = dataset.map(clean_text)

    split_dataset = dataset['train'].train_test_split(test_size=Config.VAL_SPLIT, seed=42)

    tokenizer = BertTokenizer.from_pretrained(Config.MODEL_NAME)

    def tokenize_function(examples):
        return tokenizer(
            examples["text"],
            padding="max_length",
            truncation=True,
            max_length=Config.MAX_LEN
        )

    print("Tokenizing data...")
    tokenized_train = split_dataset['train'].map(tokenize_function, batched=True)
    tokenized_val = split_dataset['test'].map(tokenize_function, batched=True)
    tokenized_test = dataset['test'].map(tokenize_function, batched=True)

    tokenized_train.set_format(type='torch', columns=['input_ids', 'attention_mask', 'label'])
    tokenized_val.set_format(type='torch', columns=['input_ids', 'attention_mask', 'label'])
    tokenized_test.set_format(type='torch', columns=['input_ids', 'attention_mask', 'label'])

    train_dataloader = DataLoader(tokenized_train, batch_size=Config.BATCH_SIZE, shuffle=True)
    val_dataloader = DataLoader(tokenized_val, batch_size=Config.BATCH_SIZE)
    test_dataloader = DataLoader(tokenized_test, batch_size=Config.BATCH_SIZE)

    # [NEW] Return the validation dataloader as well
    return train_dataloader, val_dataloader, test_dataloader


# 3. Model Definition (BERT + BiLSTM)
class BertBiLSTM(nn.Module):
    def __init__(self, bert_model_name, hidden_dim, output_dim, n_layers, bidirectional, dropout):
        super(BertBiLSTM, self).__init__()

        self.bert = BertModel.from_pretrained(bert_model_name)

        if Config.FREEZE_BERT:
            for param in self.bert.parameters():
                param.requires_grad = False

        embedding_dim = self.bert.config.hidden_size

        self.lstm = nn.LSTM(embedding_dim,
                            hidden_dim,
                            num_layers=n_layers,
                            bidirectional=bidirectional,
                            batch_first=True,
                            dropout=dropout if n_layers > 1 else 0)

        self.fc = nn.Linear(hidden_dim * 2 if bidirectional else hidden_dim, output_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, input_ids, attention_mask):
        bert_output = self.bert(input_ids=input_ids, attention_mask=attention_mask)[0]
        lstm_out, _ = self.lstm(bert_output)

        pooled_out, _ = torch.max(lstm_out, dim=1)

        out = self.dropout(pooled_out)
        out = self.fc(out)

        return out


# 4. Training Engine
def train_model(model, train_dataloader, val_dataloader, epochs):
    # [NEW] Filter parameters so the optimizer only updates unfreezed layers
    optimizer = AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=Config.LEARNING_RATE)

    total_steps = len(train_dataloader) * epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=0, num_training_steps=total_steps)
    loss_fn = nn.CrossEntropyLoss()

    model = model.to(Config.DEVICE)

    for epoch in range(epochs):
        print(f"\nEpoch {epoch + 1}/{epochs}")
        print("-" * 10)

        model.train()
        total_train_loss = 0

        for batch in tqdm(train_dataloader, desc="Training"):
            b_input_ids = batch['input_ids'].to(Config.DEVICE)
            b_input_mask = batch['attention_mask'].to(Config.DEVICE)
            b_labels = batch['label'].to(Config.DEVICE)

            model.zero_grad()

            logits = model(b_input_ids, b_input_mask)
            loss = loss_fn(logits, b_labels)

            total_train_loss += loss.item()

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

        avg_train_loss = total_train_loss / len(train_dataloader)
        print(f"Average Training Loss: {avg_train_loss:.4f}")

        evaluate_model(model, val_dataloader, phase="Validation")


def evaluate_model(model, dataloader, phase="Test"):
    model.eval()
    predictions, true_labels = [], []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc=f"Evaluating ({phase})"):
            b_input_ids = batch['input_ids'].to(Config.DEVICE)
            b_input_mask = batch['attention_mask'].to(Config.DEVICE)
            b_labels = batch['label'].to(Config.DEVICE)

            logits = model(b_input_ids, b_input_mask)
            preds = torch.argmax(logits, dim=1).flatten()

            predictions.extend(preds.cpu().numpy())
            true_labels.extend(b_labels.cpu().numpy())

    acc = accuracy_score(true_labels, predictions)
    print(f"\n{phase} Accuracy: {acc:.4f}")

    print(f"\n--- {phase} Classification Report ---")
    print(classification_report(true_labels, predictions, target_names=['Negative', 'Positive']))

    print(f"--- {phase} Confusion Matrix ---")
    cm = confusion_matrix(true_labels, predictions)
    print(cm)
    print("(Format: [[True Neg, False Pos], [False Neg, True Pos]])\n")


# 5. Main Execution
if __name__ == "__main__":
    train_loader, val_loader, test_loader = load_and_preprocess_data()

    model = BertBiLSTM(
        bert_model_name=Config.MODEL_NAME,
        hidden_dim=Config.LSTM_HIDDEN_SIZE,
        output_dim=2,
        n_layers=Config.LSTM_LAYERS,
        bidirectional=True,
        dropout=Config.DROPOUT
    )

    # Train the model (using train and val loaders)
    train_model(model, train_loader, val_loader, Config.EPOCHS)

    # Evaluate on the unseen Test set
    print("\n================ Final Test Set Evaluation ================")
    evaluate_model(model, test_loader, phase="Test")

    # Save
    torch.save(model.state_dict(), 'bert_bilstm_imdb.pth')
    print("Model saved to bert_bilstm_imdb.pth")