import pandas as pd
import spacy
import numpy as np

# Load the CSV file with sentences
file_path = 'sentence_lengths_mean_word_lengths.csv'
sentences_data = pd.read_csv(file_path)

# Load the BNC lemma frequency data
lemma_file_path = 'lemma.al'

lemma_frequencies = {}
with open(lemma_file_path, 'r') as file:
    for line in file:
        parts = line.split()
        if len(parts) == 4:
            sort_order, frequency, word, word_class = parts
            lemma_frequencies[(word, word_class)] = int(frequency)
# print(lemma_frequencies )
# print(len(lemma_frequencies))

# Load spaCy model
nlp = spacy.load('en_core_web_sm')

# Mapping spaCy POS tags to BNC POS tags
pos_mapping = {
    'ADJ': 'a',       # adjective
    'ADP': 'prep',    # preposition
    'ADV': 'adv',     # adverb
    'AUX': 'modal',       # auxiliary verb
    'CONJ': 'conj',   # conjunction
    'CCONJ': 'conj',  # coordinating conjunction
    'DET': 'det',     # determiner
    'INTJ': 'interjection', # interjection
    'NOUN': 'n',      # noun
    'NUM': 'num',     # numeral (if applicable)
    'PART': 'infinitive-marker',   # particle (if applicable)
    'PRON': 'pron',   # pronoun
    'PROPN': 'n',     # proper noun (map to noun)
    'PUNCT': 'punct', # punctuation (if applicable)
    'SCONJ': 'conj',  # subordinating conjunction
    'SYM': 'sym',     # symbol (if applicable)
    'VERB': 'v',      # verb
    'X': 'x'          # other (if applicable)
}

# Function to calculate mean word frequency for a sentence
def mean_word_frequency(sentence):
    doc = nlp(sentence)
    lemma_freqs = []
    for token in doc:
        lemma = token.lemma_.lower()
        pos = pos_mapping.get(token.pos_, None)
        if pos and (lemma, pos) in lemma_frequencies:
            lemma_freqs.append(np.log(lemma_frequencies[(lemma, pos)]))
        else:
            lemma_freqs.append(0)
         # Assign a frequency of 0 if the lemma is not found in the list
    print (lemma_freqs)
    if lemma_freqs:
        lemma_freqs = [freq for freq in lemma_freqs if freq != 0]

        mean_freq = sum(lemma_freqs) / len(lemma_freqs)
        # print (mean_freq)
        return mean_freq  # Adding 1 to avoid log(0)
    else:
        pass


# Apply the function to each sentence in the DataFrame
sentences_data['mean_word_frequency'] = sentences_data['sentence'].apply(mean_word_frequency)

# print(sentences_data)
# # sentences_data.to_csv('sentences_data_lengths_frequency.csv')
