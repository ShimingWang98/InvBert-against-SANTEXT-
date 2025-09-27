# Evaluating SanText+ Defense against InvBert Attack

This repo is a python implementation of [InvBert attack](https://arxiv.org/abs/2109.10104) against [SanText+ defense](https://arxiv.org/pdf/2106.01221). It partially reuses code from [SanText](https://github.com/xiangyue9607/SanText) and [On the Vulnerability of Text Sanitization](https://github.com/mengtong0110/On-the-Vulnerability-of-Text-Sanitization).

## Step 1: Install required packages & prepare the dataset. 

We use the SST2 dataset from the [GLUE benchmark](https://gluebenchmark.com/tasks/).

```shell
pip install -r requirements.txt
./download.sh
```

## Step 2: Run SanText+ defense

We sanitize the SST2 dataset with GloVe embeddings. 

```shell
mkdir logs
nohup bash santext.sh > logs/santext.out 2>&1 &
```

This will save the sanitized version of the private and shadow datasets to `data/private_datasets` and `data/shadow_datasets` respectively. To specify the parameters of SanText+,  refer to `task_set.py`.  In particular:

| Code Variables                                    | Defense Parameters                                           |
| ------------------------------------------------- | ------------------------------------------------------------ |
| `task_num`                                        | Size of the private set                                      |
| `shadow_percentage`                               | Size of the shadow set / Size of the private set             |
| `san_repeat` (` san_repeat_shadow`)               | Sanitization repetitions per sample in the private (shadow) set. |
| `eps_list`                                        | Evaluated $\epsilon$                                         |
| `sensitive_word_percentage` and `prob_invertible` | $\omega$ and $p$ in the SanText paper                        |

## Step 3: Run InvBert attack

We implement the InvBertClassify attack. We use the shadow and private dataset in step 2 as the training and test set of the attacker respectively. 
Note 1: the original InvBERT operates at the *subword* level: each subword’s CTE is mapped to a subword vocabulary ID. SanText, however, performs token-level sanitization using GloVe embeddings, with each sanitized token corresponding to an original token. Splitting tokens into BERT subwords would break this one-to-one mapping. Hence we slightly modify InvBERT to predict *token-level* IDs from token CTEs, aligning the attacker’s granularity with SanText’s sanitization.

Note 2: we build parts of the pipeline on [On the Vulnerability of Text Sanitization](https://github.com/mengtong0110/On-the-Vulnerability-of-Text-Sanitization), but rewrites the attack module because it appears to confuse the InvBertClassify attack with the MaskTokenInference attack and trains a separate attacker for each token, which contradicts the InvBert paper that trains one global attacker model for all tokens.

To specify the parameters of SanText+,  refer to `task_set.py`.  In particular:

| Code Variables                      | Attack Parameters                                            |
| ----------------------------------- | ------------------------------------------------------------ |
| `eps`                               | Evaluated $\epsilon$                                         |
| `attack_num_epochs` & `attacker_lr` | Attacker training rounds & learning rate                     |
| `vocab_size`                        | We select the top `vocab_size` most frequent token to speed up the attacker training. |
| `train_size`  (`test_size`)         | Size of the token-level training set (test set) of the attacker |
| ` test_sentence_size`               | Size of the sentence-level test set of the attacker          |

## Results 

| $\epsilon$ | Mean Top-1 Accuracy | Mean Rouge-L |
| ---------- | ------------------- | ------------ |
| 1.8        | 0.306               | 0.247        |
| 2.6        | 0.370               | 0.284        |
| 3.2        | 0.447               | 0.360        |
| 6.0        | 0.528               | 0.435        |
| 9.0        | 0.534               | 0.434        |

Other hyperparameters are as specified in `task_set.py`.

Note that the top-1 accuracy is token-level, and the Rouge-L is sentence-level.