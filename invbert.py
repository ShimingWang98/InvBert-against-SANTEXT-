import os
import torch
from torch.optim import Adam, lr_scheduler
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import Dataset, DataLoader

from transformers import BertModel, BertTokenizerFast
from transformers import logging
import json
import random
from rouge_score import rouge_scorer
from typing import List, Tuple
from collections import Counter

logging.set_verbosity_error()
random.seed(42)
torch.manual_seed(42)

from task_set import task, eps_list, attacker_lr, attack_num_epochs, san_repeat_shadow, vocab_size, bs, train_size, test_size, test_sentence_size, eps

class CteDataset(Dataset):
    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        cte, label = self.samples[idx]
        cte = torch.tensor(cte, dtype=torch.float32)  # [hidden_size]
        label = torch.tensor(label, dtype=torch.long)  # int
        return cte, label

class InvBERTClassifier(nn.Module):
    def __init__(self, hidden_size=768, num_classes=1000):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        # x: [batch_size, hidden_size]  (CTE for each token)
        return self.mlp(x)

def sentence_to_ctes(
    sentence: List[str],
    pooling: str = "first"  # "first" or "mean"
) -> List[torch.Tensor]:

    enc = bert_tokenizer(
        sentence,
        is_split_into_words=True,
        return_tensors="pt",
        truncation=True,
        max_length=512
    )
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)
    # print(f'input_ids is {input_ids}')
    outputs = bert_model(input_ids=input_ids, attention_mask=attention_mask)
    last_hidden = outputs.last_hidden_state  # [1, seq_len, hidden_size]

    word_ids = enc.word_ids(batch_index=0)  # subword -> word index
    ctes = []
    for word_idx in range(len(sentence)):
        subword_positions = [i for i, wid in enumerate(word_ids) if wid == word_idx]
        if not subword_positions:
            ctes.append(last_hidden[0, 0, :].clone())
            continue
        if pooling == "first":
            pos = subword_positions[0]
            ctes.append(last_hidden[0, pos, :].clone())
        elif pooling == "mean":
            vec = last_hidden[0, subword_positions, :].mean(dim=0).clone()
            ctes.append(vec)
        else:
            raise ValueError("pooling must be 'first' or 'mean'")
    return ctes


def build_word_to_id(path="data/shadow_datasets/word_id.json"):
    if not os.path.exists(path):
        with open(train_path, 'r', encoding="utf8") as f:
            data_ = json.load(f)

        counter = Counter()
        for sample in data_:
            orig_sent = sample[0]
            for i in range(len(orig_sent)):
                counter.update([orig_sent[i]])

        # filter uncommon words to speed up training
        most_common = counter.most_common(vocab_size-1)
        word_to_id = {word: idx for idx, (word, _) in enumerate(most_common)}
        word_to_id["[UNK]"] = vocab_size - 1  # unk token
        with open(path, 'w', encoding="utf8") as f:
            json.dump(word_to_id, f, ensure_ascii=False, indent=4)
    return


def rouge_l_sent(pred_sent, ref_sent):
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)
    ref = " ".join(ref_sent)
    hyp = " ".join(pred_sent)
    return scorer.score(ref, hyp)["rougeL"].fmeasure


def sentence_rougel(attack_model):
    attack_model.eval()

    with open(test_path, 'r', encoding="utf8") as f:
        data_ = json.load(f)
    rougel_list = []

    with torch.no_grad():
        for i, sample in enumerate(data_):
            if i > test_sentence_size:
                break
            orig_sent = sample[0]

            san_sent  = sample[1]
            san_CTEs = sentence_to_ctes(san_sent, pooling="first")
            outputs = attack_model(torch.stack(san_CTEs, dim=0).to(device))
            _, pred_ids = torch.max(outputs.data, 1)
            pred_ids = pred_ids.cpu().tolist()
            if len(orig_sent) != len(pred_ids):
                print("CTE & original sentence size mismatch, check again")
                raise ValueError
            pred_sent = [id_to_word[idx] for idx in pred_ids]
            rougel = rouge_l_sent(pred_sent, orig_sent)
            rougel_list.append(rougel)
    return sum(rougel_list) / len(rougel_list)




def construct_dataset(dataset_path, train_mode=1):
    with open(dataset_path, 'r', encoding="utf8") as f:
        data_ = json.load(f)
    dataset = []

    for sample in data_:
        orig_sent = sample[0]

        san_sent  = sample[1]
        san_CTEs = sentence_to_ctes(san_sent, pooling="first")

        if len(orig_sent) != len(san_CTEs):
            print("CTE & original sentence size mismatch, check again")
            raise ValueError
        for i in range(len(orig_sent)):
            if (train_mode==1 and len(dataset) >= train_size) or (train_mode==0 and len(dataset) >= test_size):
                return dataset
            orig_word = orig_sent[i]
            if orig_word in word_to_id:
                dataset.append((san_CTEs[i], word_to_id[orig_word]))
            elif train_mode == 0:
                # unknown words in training set are ignored
                # unknown words in test set are mapped to [UNK] ID
                dataset.append((san_CTEs[i], vocab_size - 1))

    return dataset


def train_attacker():
    num_classes = vocab_size
    attack_model = InvBERTClassifier(hidden_size=768, num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(attack_model.parameters(), lr=attacker_lr)
    scheduler = lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.1)

    for epoch in range(attack_num_epochs):
        attack_model.train()
        total_loss, correct, total = 0.0, 0, 0
        # for ctes, ids in tqdm(train_loader, desc=f"Epoch {epoch+1}/{attack_num_epochs} - Training"):
        for ctes, ids in train_loader:
            ctes = ctes.to(device)  # [batch_size, hidden_size]
            ids = ids.to(device)   # [batch_size]
            # check shape
            # print(f'Check dataloader shape {ctes.shape, ids.shape}')

            optimizer.zero_grad()
            outputs = attack_model(ctes)  # [batch_size, num_classes]
            loss = criterion(outputs, ids)
            loss.backward()
            optimizer.step()

            # total_loss += loss.item() * ctes.size(0)
            _, predicted = torch.max(outputs.data, 1)
            total += ids.size(0)
            correct += (predicted == ids).sum().item()

        print(f"\nEpoch {epoch}, Training Accuracy: {correct/total:.4f}")

        # Test: word-level top-1 acc
        attack_model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            # for ctes, ids in tqdm(test_loader, desc=f"Epoch {epoch+1}/{attack_num_epochs} - Validation"):
            for ctes, ids in test_loader:
                ctes = ctes.to(device)
                ids = ids.to(device)

                outputs = attack_model(ctes)
                _, predicted = torch.max(outputs.data, 1)
                total += ids.size(0)
                correct += (predicted == ids).sum().item()
        test_acc = correct / total
        print(f"Top 1 Accuracy: {test_acc:.4f}")

        # Test: sentence-level Rouge-L
        mean_rougel = sentence_rougel(attack_model)
        print(f"Sentence-level Rouge-L: {mean_rougel:.4f}")

        scheduler.step()

    print("Training complete.")
    return


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    bert_tokenizer = BertTokenizerFast.from_pretrained('bert-base-uncased')

    bert_model = BertModel.from_pretrained('bert-base-uncased')
    bert_model.eval()
    bert_model.to(device)

    print(f'Evaluating SANTEXT++ with eps={eps}')
    train_path, test_path = f'data/shadow_datasets/{eps}_sst2.txt', f'data/private_datasets/{eps}_sst2.txt'

    word_to_id_path = f"data/shadow_datasets/{eps}_word_id.json"
    build_word_to_id(path=word_to_id_path)
    word_to_id = json.load(open(word_to_id_path, 'r', encoding='utf8'))
    print(f"Vocabulary size: {len(word_to_id)}")
    id_to_word = {v: k for k, v in word_to_id.items()}


    train_data, test_data = construct_dataset(train_path, train_mode=1), construct_dataset(test_path, train_mode=0)
    print(f"Train set size: {len(train_data)}, Test set size: {len(test_data)}")

    train_set = CteDataset(train_data)
    test_set = CteDataset(test_data)

    train_loader = DataLoader(train_set, batch_size=bs, shuffle=True)
    test_loader = DataLoader(test_set, batch_size=bs, shuffle=False)

    train_attacker()








