import pandas as pd
import data_utils

from dotenv import load_dotenv
load_dotenv()
from datasets import load_dataset

otqa = load_dataset('kth8/OpenTriviaQA')
categories = [
    'general',
    'world',
    'history',
    'geography',
    'literature',
    'humanities',
    'religion-faith',
    'people',
    'for-kids',
    'animals',
    'hobbies',
    'music',
    'movies',
    'television',
    'sports'
]

for split in ['train']: # only train
    rows = []
    for i, row in enumerate(otqa[split]):
        choices, category = row['choices'], row['category']
        if category in categories and data_utils.valid_choices(choices + ['none of the above'], 5):
            if row['answer'] not in choices:
                continue

            answer_idx = choices.index(row['answer'])
            letters = 'ABCD'

            rows.append({
                'id':f'otqa_{split}_{i:05d}',
                'question':row['question'],
                **dict(zip(letters, choices)),
                'E': 'none of the above',
                'answer':letters[answer_idx],
                'category':category, # might be useful
                'source_id':f'otqa_{split}_{i:05d}' # no default id in dataset
            })

    df = pd.DataFrame(rows)
    df['source'] = 'opentriviaqa'
    df['subset'] = 'general'
    df.to_csv(f'data/raw/opentriviaqa_{split}.csv', index=False)
    # some answer choices are "None"; Pandas interprets as NaN by default

    print(f'{split}: retained {len(rows)}/{len(otqa[split])}')