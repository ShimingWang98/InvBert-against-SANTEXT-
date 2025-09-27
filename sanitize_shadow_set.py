import os
import json
from SanText import SanText_plus
from nltk.tokenize import word_tokenize
import tqdm
import random

random.seed(42)
from task_set import task, task_num, eps_list, init_santext, init_eps, san_repeat_shadow, prob_invertible, shadow_percentage



def Data_loader_sst2(filename):
    with open(filename, 'r', encoding='utf-8') as file:
        next(file)
        all_data = []
        for row in file:
            sentence, label = row.strip().split('\t')
            all_data.append(sentence)
        random.shuffle(all_data)
        return all_data[task_num:int(task_num * (shadow_percentage + 1))]




if __name__ == "__main__":
    Data_path = "./Dataset/SST-2/train.tsv"
    raw_data = Data_loader_sst2(Data_path)
    init_santext(task)
    for eps in eps_list:
        init_eps(eps, prob_invertible)
        with open(f'./data/shadow_datasets/{eps}_sst2.txt', 'w') as P_file:
            json_file = []
            for i in tqdm.trange(int(task_num * shadow_percentage)):
                json_temp = []
                data = raw_data[i]
                words = word_tokenize(data)
                json_temp.append(words)
                for k in range(san_repeat_shadow):
                    new_words = SanText_plus(words)
                    json_temp.append(new_words)
                json_file.append(json_temp)
            json.dump(json_file, P_file, indent=4)

    print(f"\n=====Sanitized sentences of the shadow dataset on {task} are already in folders.=====\n")



