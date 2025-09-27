import os
import json
from SanText import SanText_plus
from nltk.tokenize import word_tokenize
import tqdm
import random

random.seed(42)
from task_set import task, task_num, san_repeat, eps_list, init_santext, init_santext_first, init_eps, prob_invertible


def Data_loader_sst2(filename):
    with open(filename, 'r', encoding='utf-8') as file:
        next(file)
        all_data = []
        for row in file:
            sentence, label = row.strip().split('\t')
            all_data.append(sentence)
        random.shuffle(all_data)
        return all_data[:task_num]


if __name__ == "__main__":
    Data_path = "./Dataset/SST-2/train.tsv"
    raw_data = Data_loader_sst2(Data_path)
    init_santext_first(task)
    os.makedirs('./data/private_datasets/', exist_ok=True)
    for eps in eps_list:
        init_eps(eps, prob_invertible)
        with open(f'./data/private_datasets/{eps}_sst2.txt', 'w') as P_file:
            json_file = []
            for i in tqdm.trange(int(task_num)):
                print(f'\n=================sample #{i}=================')
                json_temp = []
                data = raw_data[i]
                # print(f'data: {data}')
                words = word_tokenize(data)
                json_temp.append(words)
                for k in range(san_repeat):
                    new_words = SanText_plus(words)
                    json_temp.append(new_words)
                    # print(f'words: {words},\n new_words: {new_words}')
                json_file.append(json_temp)

            json.dump(json_file, P_file, indent=4)

    print(f"\n=====Sanitized sentences of the private dataset on {task} are already in folders.=====\n")



