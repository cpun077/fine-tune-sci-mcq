import pandas as pd
import os

def norm_text(text):
    return ' '.join(text.casefold().split())

def mcq_row(row):
    return (
        norm_text(row['question']),
        tuple(sorted(norm_text(row[c]) for c in 'ABCDE')),
        norm_text(row[row['answer']])
    ) # q text, choices text, answer text

def source_dedupe(df:pd.DataFrame, seen:set):
    idxs = []
    for i, row in df.iterrows():
        norm_row = mcq_row(row)

        if norm_row in seen:
            continue

        seen.add(norm_row)
        idxs.append(i)

    return df.loc[idxs].reset_index(drop=True)

def data_dedupe(
        sources:list[str], 
        input_dir_path:str='data/raw', 
        frozen_file_path:str='data/clean/hw5_sample_eval.csv'
):
    seen, seen_q = set(), set()
    deduped = {}

    if os.path.isfile(frozen_file_path):
        staff_df = pd.read_csv(frozen_file_path, keep_default_na=False)
        for _, row in staff_df.iterrows():
            seen.add(mcq_row(row))
            seen_q.add(norm_text(row['question']))

    for split in ['test', 'validation', 'train']:
        split_q = set() # unique q-stems for a split

        for name in sources:
            file_path = os.path.join(input_dir_path, f'{name}_{split}.csv')
            if not os.path.isfile(file_path):
                continue

            df = pd.read_csv(file_path, keep_default_na=False)
            original_len = len(df) # for logging
            # filter out q-stems from prev splits
            df = df[~df['question'].map(norm_text).isin(seen_q)]

            deduped_df = source_dedupe(df, seen)
            deduped[(name, split)] = deduped_df

            # add q-stems from source to split set
            split_q.update(deduped_df['question'].map(norm_text))

            print(
                f'{name.upper()} {split}: retained {len(deduped_df)}/{original_len} '
                f'({original_len-len(deduped_df)} removed)\n'
            )

        seen_q.update(split_q) # add split set to total

    return deduped, seen

def main():
    sources = [
        'openbookqa',
        'arc_easy',
        'arc_challenge',
        'sciq',
        'commonsenseqa',
        'opentriviaqa'
    ]
    deduped_dfs, _ = data_dedupe(sources)

    for (name, split), df in deduped_dfs.items():
        df.to_csv(f'data/clean/{name}_{split}.csv', index=False)

if __name__=='__main__':main()