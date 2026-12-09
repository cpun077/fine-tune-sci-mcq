import pandas as pd
import hw5_utils

from dotenv import load_dotenv
load_dotenv()
from datasets import load_dataset

obqa = load_dataset('allenai/openbookqa', 'main')

for split in ['train', 'validation', 'test']:
    rows = [
        hw5_utils.openbookqa_to_mcq(
            row, i, prefix=f'obqa_{split}'
        )
        for i, row in enumerate(obqa[split])
    ]

    df = pd.DataFrame(rows)
    df['source'] = 'openbookqa'
    df['subset'] = 'science'
    df['source_id'] = obqa[split]['id']

    df.to_csv(f'data/raw/openbookqa_{split}.csv', index=False)