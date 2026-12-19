import os
import pandas as pd
from src.data import utils as data_utils

from dotenv import load_dotenv
load_dotenv()

SEED = int(os.getenv('SEED'))

def unif_sample(
        source:str,
        split:str,
        n:int,
        seed:int,
        input_dir_path:str,
):
    df = data_utils.open_df(input_dir_path, f'{source}_{split}')
    return df.sample(n, random_state=seed)

def build_samples(
        input_dir_path:str='data/clean', 
        eval_dir_path:str='data/eval',
        train_dir_path:str='data/train'
):
    os.makedirs(eval_dir_path, exist_ok=True)
    os.makedirs(train_dir_path, exist_ok=True)

    # *** EVAL SAMPLES ***

    # simple uniform sampling
    for source in [
        'openbookqa',
        'arc_easy',
        'arc_challenge',
        'sciq',
    ]:
        val_df = unif_sample(source, 'validation', 100, SEED, input_dir_path)
        test_df = unif_sample(source, 'test', 200, SEED, input_dir_path)
        val_df.to_csv(f'{eval_dir_path}/{source}_validation.csv', index=False)
        test_df.to_csv(f'{eval_dir_path}/{source}_test.csv', index=False)


    # COMMONSENSEQA: has no test split

    df = data_utils.open_df(input_dir_path, f'commonsenseqa_validation')
    deduped_df = df.loc[
        ~df['question'].map(data_utils.norm_text).duplicated()
    ] # remove dupe q-stems

    sampled_df = deduped_df.sample(300, random_state=SEED)
    val_df = sampled_df.sample(100, random_state=SEED)
    test_df = sampled_df.drop(val_df.index)

    val_df.to_csv(f'{eval_dir_path}/commonsenseqa_validation.csv', index=False)
    test_df.to_csv(f'{eval_dir_path}/commonsenseqa_test.csv', index=False)


    # MMLU: exactly 15 subjects; stratify 10 and 20 samples respectively

    for (n, split) in [(10, 'validation'), (20, 'test')]:
        df = data_utils.open_df(input_dir_path, f'mmlu_{split}')
        sampled_df = df.groupby('subject', group_keys=False).sample(n=n, random_state=SEED)
        sampled_df.to_csv(f'{eval_dir_path}/mmlu_{split}.csv', index=False)


    # OPENTRIVIAQA: only has train split; split into train-val-test

    df = data_utils.open_df(input_dir_path, 'opentriviaqa_train')
    deduped_df = df.loc[
        ~df['question'].map(data_utils.norm_text).duplicated()
    ] # remove dupe q-stems

    sampled_df = deduped_df.groupby('category').sample(n=30, random_state=SEED)
    val_df = sampled_df.groupby('category').sample(n=10, random_state=SEED)
    test_df = sampled_df.drop(val_df.index)

    val_df.to_csv(f'{eval_dir_path}/opentriviaqa_validation.csv', index=False)
    test_df.to_csv(f'{eval_dir_path}/opentriviaqa_test.csv', index=False)



    # *** TRAINING MIXTURE (80/20 SPLIT) ***

    eval_q = set()
    for filename in os.listdir(eval_dir_path):
        if filename.endswith('.csv'):
            df = pd.read_csv(os.path.join(eval_dir_path, filename), keep_default_na=False)
            eval_q.update(df['question'].map(data_utils.norm_text))

    quotas = {
        'openbookqa': 400,
        'arc_easy': 400,
        'arc_challenge': 400,
        'sciq': 400,
        'commonsenseqa': 200,
        'opentriviaqa': 200
    }
    train_dfs = []

    for source, n in quotas.items():
        df = data_utils.open_df(input_dir_path, f'{source}_train')
        df = df.loc[
            ~df['question'].map(data_utils.norm_text).isin(eval_q)
        ]

        sampled_df = df.sample(n=n, random_state=SEED)
        train_dfs.append(sampled_df)

        print(f'{source.upper()} train: sampled {n}/{len(df)}')

    train_df = pd.concat(train_dfs, ignore_index=True)
    train_df = train_df.sample(frac=1, random_state=SEED).reset_index(drop=True)

    train_df.to_csv(
        f'{train_dir_path}/train_2000_80_20.csv', # train_TOTAL_SCIENCE_GENERAL.csv
        index=False
    )

    print(f'Total training samples: {len(train_df)}')

def main():
    build_samples()

if __name__=='__main__':main()