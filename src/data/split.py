import os
import pandas as pd
from dotenv import load_dotenv

load_dotenv()
SEED = int(os.getenv('SEED', '189'))

INPUT_PATH = 'data/train/support/train_2000_80_20.csv'
OUTPUT_DIR = 'data/train/hybrid'
SFT_RATIO = 0.7

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    df = pd.read_csv(INPUT_PATH, keep_default_na=False)
    df = df.loc[df['support_statement'].str.strip().ne('')]

    sft_df = df.groupby(['source', 'augmentation']).sample(
        frac=SFT_RATIO, random_state=SEED
    )
    rl_df = df.drop(sft_df.index)

    assert not set(sft_df['id']) & set(rl_df['id']) # check leakage

    for name, split in [('sft', sft_df), ('rl', rl_df)]:
        split = split.sample(frac=1, random_state=SEED)
        split.to_csv(f'{OUTPUT_DIR}/{name}.csv', index=False)

        print(f'\n{name.upper()}: {len(split)} examples')
        print(pd.crosstab(split['source'], split['augmentation']))

if __name__=='__main__':main()