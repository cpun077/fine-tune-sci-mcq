import os
import json
import torch
import pandas as pd
from transformers import AutoModelForCausalLM
from src import hw5_utils

def load_model(model_path=hw5_utils.BASE_MODEL):
    device = hw5_utils.pick_device()
    kwargs = {}

    if model_path == hw5_utils.BASE_MODEL:
        kwargs['revision'] = hw5_utils.BASE_REVISION

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=torch.float32,
        use_safetensors=True,
        **kwargs
    )
    print(f'Loaded {model_path} on {device}')

    return model.to(device).eval()

def load_eval_data(split:str='validation', dir_path:str='data/eval/aug'):
    dfs = []

    for filename in sorted(os.listdir(dir_path)):
        if filename.endswith(f'_{split}.csv'):
            df = pd.read_csv(
                os.path.join(dir_path, filename),
                keep_default_na=False
            )
            dfs.append(df)

    return pd.concat(dfs, ignore_index=True)

def evaluate(model, df:pd.DataFrame, batch_size:int=32):
    questions = df.to_dict('records')

    print(f'Evaluating {len(questions)} questions')

    result = hw5_utils.evaluate_model(
        model,
        questions,
        batch_size=batch_size
    )

    predictions = pd.DataFrame(result['predictions'])

    results_df = df.merge(
        predictions,
        on='id',
        validate='one_to_one'
    )

    # logging invalid responses
    # invalid_df = results_df[results_df['prediction'].isna()]
    # for _, row in invalid_df.iterrows():
    #     print('Question:', row['question'])
    #     print('Correct answer:', row['answer'])
    #     print('Generation:', row['generation'])
    #     print('-' * 50)

    return results_df

def compute_metrics(df):
    return {
        'num_questions': len(df),
        'num_correct': int(df['correct'].sum()),
        'acc': float(df['correct'].mean()),
        'subset_acc':
            df.groupby('subset')['correct'].mean().to_dict(),
        'source_acc':
            df.groupby('source')['correct'].mean().to_dict(),
        'augmentation_acc':
            df.groupby('augmentation')['correct'].mean().to_dict(),
        'letter_acc':
            df.groupby('answer')['correct'].mean().to_dict(),
        'pred_distribution':
            df['prediction'].fillna('invalid')
            .value_counts(normalize=True).to_dict(),
        'invalid_rate':
            float(df['prediction'].isna().mean()),
        'valid_acc': float(
            df.loc[df['prediction'].notna(), 'correct'].mean()
        ),
    }

def main():
    model_path = hw5_utils.BASE_MODEL
    experiment = 'baseline'

    split = 'validation'
    batch_size = 32

    model = load_model(model_path)
    df = load_eval_data(split)

    results_df = evaluate(model, df, batch_size)
    metrics = compute_metrics(results_df)

    output_dir = f'results/{experiment}/{split}'
    os.makedirs(output_dir, exist_ok=True)

    results_df.to_csv(
        f'{output_dir}/predictions.csv',
        index=False
    )

    with open(f'{output_dir}/metrics.json', 'w') as f:
        json.dump(metrics, f, indent=4)

    config = {
        'model_path': model_path,
        'base_revision': hw5_utils.BASE_REVISION,
        'split': split,
        'batch_size': batch_size,
        'dtype': hw5_utils.EVAL_DTYPE,
        'max_new_tokens': hw5_utils.EVAL_MAX_NEW_TOKENS,
        'decoding': 'greedy'
    }

    with open(f'{output_dir}/config.json', 'w') as f:
        json.dump(config, f, indent=4)

    print(json.dumps(metrics, indent=4))

if __name__=='__main__': main()
