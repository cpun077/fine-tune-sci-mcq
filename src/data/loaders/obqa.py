import pandas as pd
from src import hw5_utils
from src.data import utils as data_utils

from dotenv import load_dotenv
load_dotenv()
from datasets import load_dataset

obqa = load_dataset('allenai/openbookqa', 'main')

for split in ['train', 'validation', 'test']:
    rows = []
    for i, row in enumerate(obqa[split]):
        choices = row['choices']['text']
        if data_utils.valid_choices(choices):
            new_row = hw5_utils.openbookqa_to_mcq(
                row, i, prefix=f'obqa_{split}'
            )
            new_row['source_id'] = row['id']
            rows.append(new_row)

    df = pd.DataFrame(rows)
    df['source'] = 'openbookqa'
    df['subset'] = 'science'
    df.to_csv(f'data/raw/openbookqa_{split}.csv', index=False)

    print(f'{split}: retained {len(rows)}/{len(obqa[split])}')