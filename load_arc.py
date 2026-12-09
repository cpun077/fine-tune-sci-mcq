import pandas as pd
import hw5_utils

from dotenv import load_dotenv
load_dotenv()
from datasets import load_dataset

for set in ['ARC-Challenge', 'ARC-Easy']:
    arc = load_dataset('allenai/ai2_arc', set)
    prefix = set.lower().replace("-", "_")

    for split in ['train', 'validation', 'test']:
        rows = [
            hw5_utils.openbookqa_to_mcq(
                {**row, 'question_stem': row['question']}, 
                i, 
                prefix=f'{prefix}_{split}'
            )
            for i, row in enumerate(arc[split])
        ]

        df = pd.DataFrame(rows)
        df['source'] = prefix
        df['subset'] = 'science'
        df['source_id'] = arc[split]['id']

        df.to_csv(f'data/raw/{prefix}_{split}.csv', index=False)