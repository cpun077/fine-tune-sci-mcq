import pandas as pd

from dotenv import load_dotenv
load_dotenv()
from datasets import load_dataset

cqa = load_dataset('tau/commonsense_qa')

for split in ['train', 'validation']: # test doesn't have public answerKey
    rows = []
    for i, row in enumerate(cqa[split]):
        choices = row['choices']
        rows.append({
            'id':f'cqa{split}_{i:05d}',
            'question':row['question'],
            **dict(zip(choices['label'], choices['text'])),
            'answer':row['answerKey'],
            'concept':row['question_concept'] # might be useful
        })

    df = pd.DataFrame(rows)
    df['source'] = 'commonsenseqa'
    df['subset'] = 'general'
    df['source_id'] = cqa[split]['id']

    df.to_csv(f'data/raw/commonsenseqa_{split}.csv', index=False)