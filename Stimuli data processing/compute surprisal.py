import os
from huggingface_hub import login
from wordsprobability import get_surprisal_per_word
import pandas as pd
from huggingface_hub import login
import torch

login(token= 'add your token')

# # Authenticate with Hugging Face using the environment variable token
# hf_token = os.getenv('HF_TOKEN')
# if not hf_token:
#     raise ValueError("Hugging Face token not found. Please set the HF_TOKEN environment variable.")
# login(token=hf_token)

# Directory containing the files
directory = 'word_features'

# List to store individual dataframes
dataframes = []

def move_to_cpu(df):
    for column in df.columns:
        df[column] = df[column].apply(lambda x: x.cpu().numpy() if torch.is_tensor(x) else x)
    return df

# Loop through each file in the directory
for filename in os.listdir(directory):
    if filename.endswith('.csv'):

        print(f"Processing file: {filename}")

        # Construct full file path
        file_path = os.path.join(directory, filename)

        # Read the CSV file
        text_df = pd.read_csv(file_path)

        # Extract the sentence from the dataframe
        sentence = ' '.join(text_df['word_with_punct'])
        print(f"Sentence: {sentence}")

        # Compute surprisal
        df = get_surprisal_per_word(sentence, model_name='gpt2-large')
        print (df)

        # Ensure tensors are on CPU before converting to numpy if necessary
        df = move_to_cpu(df)

        # Add item_id column
        item_id = text_df['item_id'].iloc[0]
        df['item_id'] = item_id

        # Combine with the original dataframe
        df = df.reset_index().rename(columns={'word': 'word_with_punct', 'surprisal': 'sent_surprisal_gpt2-large'})
        df['word_index_in_sent'] = text_df['word_index_in_sent']

        # Reorder columns
        df = df[['item_id', 'word_with_punct', 'word_index_in_sent', 'sent_surprisal_gpt2-large']]

        # Append to the list of dataframes
        dataframes.append(df)
        print(f"Successfully processed file: {filename}")



# Concatenate all dataframes into one
if dataframes:
    try:
        result_df = pd.concat(dataframes)
        result_df.reset_index(drop=True, inplace=True)

        # Save the final dataframe to a CSV file
        result_df.to_csv('final_surprisal_data.csv', index=False)  # TODO: change
        print("Final DataFrame saved to final_surprisal_data.csv")
        print(result_df.head())
    except Exception as e:
        print(f"Error concatenating dataframes: {e}")
