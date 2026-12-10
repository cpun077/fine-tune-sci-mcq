import pandas as pd
import data_utils

from dotenv import load_dotenv
load_dotenv()
from datasets import load_dataset

mmlu = load_dataset('cais/mmlu', 'all')
subjects = [
    # History and geography
    'high_school_european_history',
    'high_school_us_history',
    'high_school_world_history',
    'high_school_geography',
    'prehistory',
    # Humanities
    'philosophy',
    'world_religions',
    'moral_scenarios',
    'logical_fallacies',
    # Social sciences
    'high_school_government_and_politics',
    'high_school_macroeconomics',
    'high_school_microeconomics',
    'high_school_psychology',
    'sociology',
    # Miscellaneous
    'miscellaneous'
]

for split in ['validation', 'test']: # eval source for now
    rows = []
    for i, row in enumerate(mmlu[split]):
        choices, subject = row['choices'], row['subject']
        if subject in subjects and data_utils.valid_choices(choices + ['none of the above'], 5):
            letters = 'ABCD'

            rows.append({
                'id':f'mmlu_{split}_{i:05d}',
                'question':row['question'],
                **dict(zip(letters, choices)),
                'E': 'none of the above',
                'answer':letters[int(row['answer'])],
                'subject':subject, # might be useful
                'source_id':f'mmlu_{split}_{i:05d}' # no default id in dataset
            })

    df = pd.DataFrame(rows)
    df['source'] = 'mmlu'
    df['subset'] = 'general'
    df.to_csv(f'data/raw/mmlu_{split}.csv', index=False)

    print(f'{split}: retained {len(rows)}/{len(mmlu[split])}')
    print(df['subject'].value_counts().sort_index())