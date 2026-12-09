import os
import random
import pandas as pd
import data_utils

from dotenv import load_dotenv
load_dotenv()
from datasets import load_dataset

load_dotenv()
rng = random.Random(int(os.getenv('SEED')))

sciq = load_dataset('allenai/sciq')

for split in ['train', 'validation', 'test']:
    rows = []
    for i, row in enumerate(sciq[split]):
        choices = [
            row['correct_answer'],
            row['distractor1'],
            row['distractor2'],
            row['distractor3'],
        ]
        if data_utils.valid_choices(choices + ['none of the above'], 5):
            rng.shuffle(choices)
            answer_idx = choices.index(row['correct_answer'])
            letters = 'ABCD'

            rows.append({
                'id':f'sciq_{split}_{i:05d}',
                'question':row['question'],
                **dict(zip(letters, choices)),
                'E':'none of the above',
                'answer':letters[answer_idx],
                'support':row['support'], # might be useful
                'source_id':f'sciq_{split}_{i:05d}' # no default id in dataset
            })

    df = pd.DataFrame(rows)
    df['source'] = 'sciq'
    df['subset'] = 'science'
    df.to_csv(f'data/raw/sciq_{split}.csv', index=False)

    print(f'{split}: retained {len(rows)}/{len(sciq[split])}')