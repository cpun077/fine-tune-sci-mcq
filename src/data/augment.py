import os
import re
import pandas as pd
import random
from openai import OpenAI
import json
from src.data import utils as data_utils
from concurrent.futures import ThreadPoolExecutor, as_completed

from dotenv import load_dotenv
load_dotenv()

SEED = int(os.getenv('SEED'))
rng = random.Random(SEED)
client = OpenAI()

def shuffle_choices(df: pd.DataFrame, rng: random.Random):
    shuffle_df = df.copy()

    for i, row in df.iterrows():
        letters = list('ABCDE')
        rng.shuffle(letters)

        for new_letter, old_letter in zip('ABCDE', letters):
            shuffle_df.at[i, new_letter] = row[old_letter]

        shuffle_df.at[i, 'answer'] = 'ABCDE'[letters.index(row['answer'])]

    return shuffle_df

# *** FURTHER IMPLEMENTATION NEEDED: VERIFIER ***
def generate_distractor(row:pd.Series):
    prompt = f"""
Generate one additional incorrect answer choice for
the following multiple-choice question.

Requirements:
- Plausible but unambiguously incorrect.
- Match the style and length of existing choices.
- Do not duplicate or paraphrase existing choices.
- Do not reference other answer choices.
- Do not use all/none of the above.
- If no plausible, distinct, incorrect answer can be generated, return exactly "SKIP".

Question: {row['question']}

Existing choices:
A. {row['A']}
B. {row['B']}
C. {row['C']}
D. {row['D']}

Correct answer: {row[row['answer']]}

Return only the new distractor.""".strip()

    res = client.responses.create(
        model='gpt-6-luna',
        input=prompt,
        max_output_tokens=512
    )
    if res.status != "completed":
        print(res.status, res.incomplete_details)
        return None

    distractor = res.output_text.strip()
    distractor = re.sub(r'^[A-E][.)]\s*', '', distractor) # remove "E." prefix
    return distractor

def batch_generate(
    df: pd.DataFrame,
    cache_path='data/distractors.jsonl',
    max_workers=5
):
    cache = {}

    if os.path.isfile(cache_path):
        with open(cache_path, 'r') as f:
            for line in f:
                record = json.loads(line)
                cache[record['id']] = record['distractor']

    pending = df.loc[
        df['augmentation'].isin(['impute', 'replace'])
        & ~df['id'].isin(cache)
    ].drop_duplicates(subset='id')

    print(f'Generating {len(pending)} distractors')

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(generate_distractor, row): row['id']
            for _, row in pending.iterrows()
        }

        with open(cache_path, 'a') as f:
            for i, future in enumerate(as_completed(futures), 1):
                qid = futures[future]

                try:
                    distractor = future.result()
                except Exception as e:
                    print(f'{qid}: {e}')
                    continue

                if distractor is None:
                    continue

                cache[qid] = distractor

                f.write(json.dumps({
                    'id': qid,
                    'distractor': distractor
                }) + '\n')
                f.flush()

                if i % 25 == 0:
                    print(f'Processed {i}/{len(pending)}')

    return cache

def assign_aug(df: pd.DataFrame):
    df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)
    # 50%: only shuffle order
    df['augmentation'] = 'shuffle'

    if df['source'].eq('commonsenseqa').all(): # already has 5 choices
        return df

    n, col = len(df), df.columns.get_loc('augmentation')
    # 47%: replace imputed option E with distractor; shuffle order
    df.iloc[n//2:(50+47)*n//100, col] = 'impute'
    # 3%: replace correct answer with distractor; shuffle order
    df.iloc[(50+47)*n//100:, col] = 'replace'

    return df

def apply_aug(df: pd.DataFrame, distractors: dict):
    df = df.copy().reset_index(drop=True)

    for i, row in df.iterrows():
        if row['augmentation'] == 'shuffle':
            continue

        distractor = distractors.get(row['id'])
        if (
            not distractor
            or distractor.strip().upper() == 'SKIP'
            or not data_utils.valid_choices([row[letter] for letter in 'ABCD'] + [distractor], 5)
        ): # bad distractor
            df.at[i, 'augmentation'] = 'shuffle'
            continue
        if row['augmentation'] == 'impute':
            df.at[i, 'E'] = distractor
        elif row['augmentation'] == 'replace':
            df.at[i, row['answer']] = distractor
            df.at[i, 'answer'] = 'E'

    return shuffle_choices(df, rng)

def main():
    assigned_dfs = []

    # assign augmentations
    for dir_path in ['data/eval', 'data/train']:
    # for dir_path in ['data/train']:
        output_dir_path = os.path.join(dir_path, 'aug')
        os.makedirs(output_dir_path, exist_ok=True)

        for filename in sorted(os.listdir(dir_path)):
            if not filename.endswith('.csv'):
                continue
            df = pd.read_csv(os.path.join(dir_path, filename), keep_default_na=False)

            labeled_sfs = [assign_aug(group) for _, group in df.groupby('source')]
            df = pd.concat(labeled_sfs, ignore_index=True)

            assigned_dfs.append((output_dir_path, filename, df))

    # generate distractors concurrently
    all_df = pd.concat([df for _, _, df in assigned_dfs], ignore_index=True)
    distractors = batch_generate(all_df)

    # apply augmentations
    for output_dir_path, filename, df in assigned_dfs:
        aug_df = apply_aug(df, distractors)
        aug_df = aug_df.sample(frac=1, random_state=SEED).reset_index(drop=True)

        aug_df.to_csv(os.path.join(output_dir_path, filename), index=False)
        print(f'\n{filename}')
        print(aug_df['augmentation'].value_counts())


if __name__=='__main__':main()