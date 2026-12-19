import pandas as pd
from src import hw5_utils
from src.data import utils as data_utils

from dotenv import load_dotenv
load_dotenv()
from datasets import load_dataset

for set in ['ARC-Challenge', 'ARC-Easy']:
    arc = load_dataset('allenai/ai2_arc', set)
    prefix = set.lower().replace("-", "_")

    for split in ['train', 'validation', 'test']:
        rows = []
        for i, row in enumerate(arc[split]):
            choices = row['choices']['text']
            if data_utils.valid_choices(choices):
                new_row = hw5_utils.openbookqa_to_mcq(
                    {**row, 'question_stem': row['question']}, 
                    i, 
                    prefix=f'{prefix}_{split}'
                )
                new_row['source_id'] = row['id']
                rows.append(new_row)

        df = pd.DataFrame(rows)
        df['source'] = prefix
        df['subset'] = 'science'
        df.to_csv(f'data/raw/{prefix}_{split}.csv', index=False)

        print(f'{split}: retained {len(rows)}/{len(arc[split])}')