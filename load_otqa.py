import pandas as pd

from dotenv import load_dotenv
load_dotenv()
from datasets import load_dataset

otqa = load_dataset('kth8/OpenTriviaQA')

for split in ['train']: # only train
    rows = []
    for i, row in enumerate(otqa[split]):
        choices, category = row['choices'], row['category']
        if len(choices) == 4 and len(set(choices)) == 4 and category != 'science-technology':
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
                'concept':category # might be useful
            })

    df = pd.DataFrame(rows)
    df['source'] = 'opentriviaqa'
    df['subset'] = 'general'
    df['source_id'] = df['id'] # no default id in dataset

    df.to_csv(f'data/raw/opentriviaqa_{split}.csv', index=False)

    # determine if choices need shuffling
    # print(df.shape)
    # print(df['concept'].value_counts())
    # print(df['answer'].value_counts(normalize=True))