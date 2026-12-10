import os
import pandas as pd
import re

DEPENDENT_CHOICE = re.compile(
    r'\b(?:all|none|both|neither|either|any)\s+'
    r'(?:of\s+)?(?:the\s+)?'
    r'(?:above|below|these|those|following|previous|'
    r'listed|other|options|choices|answers)\b'
    r'|\b[a-e]\s+(?:and|or|nor|&)\s+[a-e]\b',
    re.IGNORECASE
)

def valid_choices(choices, n=4):
    return (
        len(choices) == n # n choices
        and all(isinstance(c, str) and c.strip() for c in choices) # format/empty
        and len(set(c.strip().casefold() for c in choices)) == n # dedupe
        and not any(DEPENDENT_CHOICE.search(c) for c in choices) # dependent choices
    )

def norm_text(text):
    return ' '.join(text.casefold().split())

def open_df(
    input_dir_path:str,
    name:str,
    throw:bool=True
):
    file_path = os.path.join(input_dir_path, f'{name}.csv')
    if not os.path.isfile(file_path):
        if throw:
            raise FileNotFoundError(f"Required file not found: {file_path}")
        else:
            return pd.DataFrame()
    return pd.read_csv(file_path, keep_default_na=False)