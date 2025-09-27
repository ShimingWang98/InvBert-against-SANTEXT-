from tqdm import tqdm
import os
import unicodedata
from collections import Counter
from nltk.tokenize import word_tokenize

def word_normalize(text):
    return unicodedata.normalize('NFD', text)


def get_vocab_SST2(data_dir):
    vocab=Counter()
    for split in ['train','dev']:
        data_file_path=os.path.join(data_dir,split+".tsv")
        num_lines = sum(1 for _ in open(data_file_path))
        with open(data_file_path, 'r') as csvfile:
                next(csvfile)
                for line in tqdm(csvfile,total=num_lines-1):
                    line=line.strip().split("\t")
                    text = line[0]
                    tokenized_text = word_tokenize(text)
                    for token in tokenized_text:
                        vocab[token]+=1
    return vocab
