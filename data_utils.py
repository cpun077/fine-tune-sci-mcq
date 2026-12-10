import os
import pandas as pd

def valid_choices(choices, n=4):
    if len(choices) != n: # n choices
        return False

    if not all(isinstance(c, str) and c.strip() for c in choices): # format/empty
        return False

    normalized = [c.strip().casefold() for c in choices]

    return len(set(normalized)) == n # dedupe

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