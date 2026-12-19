import pandas as pd
from src.data import utils as data_utils

from dotenv import load_dotenv
load_dotenv()
from datasets import load_dataset

cqa = load_dataset('tau/commonsense_qa')

for split in ['train', 'validation']: # test doesn't have public answerKey
    rows = []
    for i, row in enumerate(cqa[split]):
        choices = row['choices']
        if data_utils.valid_choices(choices['text'], 5):
            new_row = {
                'id':f'cqa_{split}_{i:05d}',
                'question':row['question'],
                **dict(zip(choices['label'], choices['text'])),
                'answer':row['answerKey'],
                'concept':row['question_concept'], # might be useful
                'source_id':row['id']
            }
            rows.append(new_row)

    df = pd.DataFrame(rows)
    df['source'] = 'commonsenseqa'
    df['subset'] = 'general'
    df.to_csv(f'data/raw/commonsenseqa_{split}.csv', index=False)

    print(f'{split}: retained {len(rows)}/{len(cqa[split])}')