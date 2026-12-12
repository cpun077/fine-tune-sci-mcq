import os
import pandas as pd
from openai import OpenAI
import json
from concurrent.futures import ThreadPoolExecutor, as_completed

from dotenv import load_dotenv
load_dotenv()

client = OpenAI()

def generate_support(row):
    choices = '\n'.join(f'{c}. {row[c]}' for c in 'ABCDE')
    prompt = f"""
Generate a concise explanation for the correct answer
to the following multiple-choice question.

Requirements:
- State the key factual or logical principle that justifies the correct answer.
- Connect the principle directly to the question rather than merely restating the answer.
- Use exactly one concise, self-contained sentence of at most 35 words.
- Use supporting information when relevant and factually consistent.
- Do not introduce speculative or unsupported claims.
- Do not reference answer letters or analyze each option individually.
- If the correct answer is "none of the above", state the correct underlying fact and explain why none of the substantive choices satisfies it.
- Return exactly SKIP if the question is ambiguous, the provided answer is incorrect, or multiple choices are correct.
- Return only the explanation, without labels, headings, markdown, or boxed answers.

Question:
{row['question']}
Choices:
{choices}
Correct answer:
{row[row['answer']]}
Supporting information:
{row.get('support', '')}
""".strip()

    res = client.responses.create(
        model='gpt-6-luna',
        input=prompt,
        max_output_tokens=2048,
        reasoning={'effort': 'low'}
    )

    if res.status != 'completed':
        print(row['id'], res.status, res.incomplete_details)
        return None

    support = res.output_text.strip()
    qid = row['id']

    if not support:
        print(f'{qid}: EMPTY')
        return None
    if support.upper() == 'SKIP':
        print(f'{qid}: SKIP')
        return None
    if '\\boxed' in support:
        print(f'{qid}: BOXED_ANSWER')
        return None
    if '\n' in support:
        print(f'{qid}: MULTILINE')
        return None
    if len(support.split()) > 35:
        print(f'{qid}: WORD_LIMIT ({len(support.split())})')
        return None

    return support

def batch_generate(
    df: pd.DataFrame,
    cache_path='data/support.jsonl',
    max_workers=5
):
    cache = {}

    if os.path.isfile(cache_path):
        with open(cache_path, 'r') as f:
            for line in f:
                record = json.loads(line)
                cache[record['id']] = record['support']

    pending = df.loc[
        ~df['id'].isin(cache)
    ].drop_duplicates(subset='id')

    print(f'Generating {len(pending)} support')

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(generate_support, row): row['id']
            for _, row in pending.iterrows()
        }

        with open(cache_path, 'a') as f:
            for i, future in enumerate(as_completed(futures), 1):
                qid = futures[future]

                try:
                    support = future.result()
                except Exception as e:
                    print(f'{qid}: {e}')
                    continue

                if support is None:
                    continue

                cache[qid] = support

                f.write(json.dumps({
                    'id': qid,
                    'support': support
                }) + '\n')
                f.flush()

                if i % 25 == 0:
                    print(f'Processed {i}/{len(pending)}')

    return cache

def main():
    input_dir_path = 'data/train/aug'
    output_dir_path = 'data/train/support'
    os.makedirs(output_dir_path, exist_ok=True)

    for filename in sorted(os.listdir(input_dir_path)):
        if not filename.endswith('.csv'):
            continue

        df = pd.read_csv(os.path.join(input_dir_path, filename), keep_default_na=False)
        supports = batch_generate(df)
        df['support_statement'] = df['id'].map(supports).fillna('')

        df.to_csv(os.path.join(output_dir_path, filename), index=False)

        print(f"Generated: {df['support_statement'].ne('').sum()}/{len(df)}")
        print(f"Missing: {df['support_statement'].eq('').sum()}")


if __name__=='__main__':main()
