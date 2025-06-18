from __future__ import annotations
import ast
import re
from glob import glob
import os
import spacy.attrs
import numpy as np
import pandas as pd
from math import sqrt, atan, acos, asin, tan, cos, sin, pi, atan2, fabs
import ast

nlp = spacy.load('en_core_web_sm')




entity_list = [
    '', 'DATE', 'QUANTITY', 'ORG', 'GPE',
    'NORP', 'PERSON', 'TIME', 'CARDINAL', 'ORDINAL', 'NaN',
]
pos_list = [
    'PUNCT', 'PROPN', 'NOUN', 'PRON', 'VERB', 'SCONJ', 'NUM',
    'DET', 'CCONJ', 'ADP', 'AUX', 'ADV', 'ADJ', 'INTJ', 'X', 'PART',
]

content_word_dict = {
    'PUNCT': 'NO_CONTENT',
    'PROPN': 'CONTENT',
    'NOUN': 'CONTENT',
    'PRON': 'NO_CONTENT',
    'VERB': 'CONTENT',
    'SCONJ': 'NO_CONTENT',
    'NUM': 'NO_CONTENT',
    'DET': 'NO_CONTENT',
    'CCONJ': 'NO_CONTENT',
    'ADP': 'NO_CONTENT',
    'AUX': 'NO_CONTENT',
    'ADV': 'CONTENT',
    'ADJ': 'CONTENT',
    'INTJ': 'NO_CONTENT',
    'X': 'NO_CONTENT',
    'PART': 'NO_CONTENT',
    'NaN': 'UNKNOWN',
}

reduced_pos_dict = {
    'PUNCT': 'FUNC',
    'PROPN': 'NOUN',
    'NOUN': 'NOUN',
    'PRON': 'FUNC',
    'VERB': 'VERB',
    'SCONJ': 'FUNC',
    'NUM': 'FUNC',
    'DET': 'FUNC',
    'CCONJ': 'FUNC',
    'ADP': 'FUNC',
    'AUX': 'FUNC',
    'ADV': 'ADJ',
    'ADJ': 'ADJ', 'INTJ': 'FUNC',
    'X': 'FUNC',
    'PART': 'FUNC',
    'NaN': 'UNKNOWN',
}


# create counts for entities
# params:
#       input: text as string
# returns:
#       deps: name for dependency
#       n_rights: number of dependencies to the right
#       rights: dependencies to the right
#       n_lefts: number of dependencies to the left
#       lefts: dependencies to the left
def parse_dependency(text) -> tuple[
    list[list[str]], list[list[int]], list[list[str]],
    list[list[int]], list[list[str]], list[list[int]],
]:
    nlp = spacy.load('en_core_web_sm')
    nlp.tokenizer = spacy.tokenizer.Tokenizer(
        nlp.vocab, token_match=re.compile(r'\S+').match,
    )
    doc = nlp(text)
    n_rights: list[list[int]] = [[] for _ in range(len(text.split()))]
    n_lefts: list[list[int]] = [[] for _ in range(len(text.split()))]
    rights: list[list[str]] = [[] for _ in range(len(text.split()))]
    lefts: list[list[str]] = [[] for _ in range(len(text.split()))]
    deps: list[list[str]] = [[] for _ in range(len(text.split()))]
    dep_distance: list[list[int]] = [[] for _ in range(len(text.split()))]

    for idx, token in enumerate(doc):
        deps[idx] = token.dep_
        rights[idx] = list(token.rights)
        lefts[idx] = list(token.lefts)
        n_rights[idx] = token.n_rights
        n_lefts[idx] = token.n_lefts
        dep_distance[idx] = token.i - token.head.i

    return deps, n_rights, rights, n_lefts, lefts, dep_distance



# create features from Berzak papers
# params:
#       fixation_list: list of list of fixations durations on words
#       fixations_numbers: list of list of fixation indices on words
#       regression_values: list of list of regression values for fixations on words
#       word_list: list of words
#       sentence_id_list: list of sentence indices for the words
#       suprisal_list: list of word suprisals
#       pos_tagger: used POS tagger
#       word_cluster_thresholds: threshold for clusters to use [(min_length,max_length), ... ]
#
# returns:
#       features
#       feature_names
def get_linguistic_features_for_lists(
        fixation_list,
        fixations_numbers,
        regression_values,
        word_list,
        sentence_id_list,
        suprisal_list,
        pos_tagger,
        word_cluster_thresholds,
):

    def get_word_cluster(word, word_cluster_thresholds=[(1, 1), (2, 2), (3, 3)]):
        for i in range(len(word_cluster_thresholds)):
            if len(word) >= word_cluster_thresholds[i][0] and len(word) <= word_cluster_thresholds[i][1]:  # noqa: E501
                return i
        return -1

    def get_previous_id():
        return -1

    if pos_tagger == 'spacy':
        cur_pos_list = get_list_of_pos_tags(word_list)
        cur_ent_list = get_list_of_entities(word_list)
    else:
        return -1

    deps, n_rights, rights, n_lefts, lefts, dep_distance = parse_dependency(
        ' '.join(word_list),
    )

    complete_sentence_tf_fixations = dict()
    complete_sentence_ff_fixations = dict()
    pos_tf_fixations = dict()
    pos_ff_fixations = dict()
    word_cluster_threshold_tf_fixations = dict()
    word_cluster_threshold_ff_fixations = dict()
    fixation_sentence_dict = dict()

    for w_i in range(len(word_list)):
        cur_word = word_list[w_i]
        cur_pos = cur_pos_list[w_i]
        cur_fixations = fixation_list[w_i]
        # print (cur_fixations)
        cur_fix_numbers = fixations_numbers[w_i]
        cur_sentence = sentence_id_list[w_i]
        if len(cur_fixations) == 0:
            continue
        FF = cur_fixations[0]
        TF = np.sum(cur_fixations)
        # add fixations to sentece dict
        if cur_sentence not in complete_sentence_tf_fixations:
            complete_sentence_tf_fixations[cur_sentence] = []
            complete_sentence_ff_fixations[cur_sentence] = []
        complete_sentence_tf_fixations[cur_sentence].append(TF)
        complete_sentence_ff_fixations[cur_sentence].append(FF)

        # add fixtaions to pos fixations:
        if cur_pos not in pos_tf_fixations:
            pos_tf_fixations[cur_pos] = []
            pos_ff_fixations[cur_pos] = []
        pos_tf_fixations[cur_pos].append(TF)
        pos_ff_fixations[cur_pos].append(FF)

        # add fixations to word_cluter fixations:
        cluster_id = get_word_cluster(
            cur_word, word_cluster_thresholds=word_cluster_thresholds,
        )
        if cluster_id != -1:
            if cluster_id not in word_cluster_threshold_tf_fixations:
                word_cluster_threshold_tf_fixations[cluster_id] = []
                word_cluster_threshold_ff_fixations[cluster_id] = []
            word_cluster_threshold_tf_fixations[cluster_id].append(TF)
            word_cluster_threshold_ff_fixations[cluster_id].append(FF)

        for fix in cur_fix_numbers:
            fixation_sentence_dict[fix] = cur_sentence

    num_entity_feature = len(entity_list)
    num_pos_feature = len(pos_list)
    feature_names = [
        'ff',
        'tf',
        'wfc_ff_nomarlized',
        'wfc_tf_normalized',
        'sc_ff_normalized',
        'sc_tf_normalized',
        'ic_ff_normalized',
        'ic_tf_normalized',
        'regression',
        'num_regressions',
        'num_progressions',
        'surprisal',
        'word_len',
        'dependencies_right',
        'dependencies_left',
        'dependency_distance',
    ]

    num_numeric_features = len(feature_names)

    entity_id_dict = dict()
    counter = 0
    for entity in entity_list:
        feature_names.append('is_entity_' + entity)
        entity_id_dict[entity] = num_numeric_features + counter
        counter += 1

    pos_id_dict = dict()
    counter = 0
    for pos in pos_list:
        feature_names.append('is_pos_' + pos)
        pos_id_dict[pos] = num_numeric_features + num_entity_feature + counter
        counter += 1

    content_word_id_dict = dict()
    counter = 0
    unique_content_word_list = list(
        np.unique(list(content_word_dict.values())),
    )
    num_content_word_feature = len(unique_content_word_list)
    for content_word in unique_content_word_list:
        feature_names.append('is_content_word_' + content_word)
        content_word_id_dict[content_word] = num_numeric_features + \
            num_entity_feature + num_pos_feature + counter
        counter += 1

    reduced_pos_id_dict = dict()
    counter = 0
    unique_reduced_pos_list = list(np.unique(list(reduced_pos_dict.values())))
    num_reduced_pos_feature = len(unique_reduced_pos_list)
    for r_pos in unique_reduced_pos_list:
        feature_names.append('is_reduced_pos_' + r_pos)
        reduced_pos_id_dict[r_pos] = num_numeric_features + num_entity_feature + \
            num_pos_feature + num_content_word_feature + counter
        counter += 1

    feature_matrix = np.zeros([
        num_numeric_features + num_entity_feature +
        num_pos_feature + num_content_word_feature +
        num_reduced_pos_feature, len(word_list),
    ])

    for w_i in range(len(word_list)):
        cur_word = word_list[w_i]
        # print (cur_word)
        cur_pos = cur_pos_list[w_i]
        # print (cur_pos)
        # print (cur_pos_list)
        cur_entity = cur_ent_list[w_i]
        cur_content_word = content_word_dict[cur_pos]

        cur_reduced_pos = reduced_pos_dict[cur_pos]

        cur_fixations = fixation_list[w_i]
        cur_sentence = sentence_id_list[w_i]
        cur_regression_values = np.array(
            regression_values[w_i], dtype=np.float32,
        )
        cur_surprisal = suprisal_list[w_i]
        dependencies_r = n_rights[w_i]
        dependencies_l = n_lefts[w_i]
        dependency_distance = dep_distance[w_i]

        if len(cur_fixations) > 0:
            cluster_id = get_word_cluster(
                cur_word, word_cluster_thresholds=word_cluster_thresholds,
            )
            # FF
            ff = fixation_list[w_i][0]
            # print (ff)
            feature_matrix[0, w_i] = ff
            # TF
            tf = np.sum(fixation_list[w_i])
            feature_matrix[1, w_i] = tf
            # print (cur_word)


            #WORD IN A FIXED CONTEXT
            # WFC_FF_nomarlized
            wfc_ff_norm = ff / \
                np.mean(complete_sentence_ff_fixations[cur_sentence])
            # print (wfc_ff_norm)
            feature_matrix[2, w_i] = wfc_ff_norm

            # WFC_TF_nomarlized
            wfc_tf_norm = tf / \
                np.mean(complete_sentence_tf_fixations[cur_sentence])
            feature_matrix[3, w_i] = wfc_tf_norm



            # SYNTACTIC CONTEXT
            # SC_FF_normalized

            # number of the words with the same POS tag in the sentence
            count_num_pos = cur_pos_list.count(cur_pos)
            pos_ff_fixations_list = pos_ff_fixations[cur_pos]

            #some words with the same pos might have 0 first fixations duration , add 0s ro the list, to ensure that the mean is computed correctly
            if len(pos_ff_fixations[cur_pos]) < count_num_pos:
                pos_ff_fixations_list =pos_ff_fixations[cur_pos]
                num_zeros_to_add = count_num_pos - len(pos_ff_fixations[cur_pos])

                # Add the required number of 0s to pos_ff_fixations_list
                pos_ff_fixations_list.extend([0] * num_zeros_to_add)

            # print (pos_ff_fixations_list)
            sc_ff_normalized = ff / np.mean(pos_ff_fixations_list)
            # print (sc_ff_normalized)
            # print (pos_ff_fixations[cur_pos])
            feature_matrix[4, w_i] = sc_ff_normalized

            #SC_TF_normalized
            pos_tf_fixations_list = pos_tf_fixations[cur_pos]
            #some words with the same pos might have 0 first fixations duration , add 0s to the list, to ensure that the mean is computed correctly
            if len(pos_ff_fixations[cur_pos]) < count_num_pos:
                pos_tf_fixations_list =pos_tf_fixations[cur_pos]
                num_zeros_to_add = count_num_pos - len(pos_tf_fixations[cur_pos])

                # Add the required number of 0s to pos_tf_fixations_list
                pos_tf_fixations_list.extend([0] * num_zeros_to_add)

            sc_tf_normalized = tf / np.mean(pos_tf_fixations_list)
            # print (pos_tf_fixations[cur_pos])
            feature_matrix[5, w_i] = sc_tf_normalized
            # print (sc_tf_normalized)




            if cluster_id != -1:
                # IC_FF__normalized
                ic_ff_normalized = ff / \
                    np.mean(word_cluster_threshold_ff_fixations[cluster_id])
                feature_matrix[6, w_i] = ic_ff_normalized
                # IC_TF__normalized
                ic_tf_normalized = tf / \
                    np.mean(word_cluster_threshold_tf_fixations[cluster_id])
                feature_matrix[7, w_i] = ic_tf_normalized

            # regression
            regression = np.mean(cur_regression_values)
            feature_matrix[8, w_i] = regression
            # num_regresssion
            num_regression = np.sum(cur_regression_values > 0)
            feature_matrix[9, w_i] = num_regression
            # num_progresssion
            num_progresssion = np.sum(cur_regression_values < 0)
            feature_matrix[10, w_i] = num_progresssion


            # surprisal
            surprisal = cur_surprisal
            feature_matrix[11, w_i] = surprisal
            # word_len
            word_len = len(cur_word)
            feature_matrix[12, w_i] = word_len
            # dependencies right
            feature_matrix[13, w_i] = dependencies_r
            # dependencies left
            feature_matrix[14, w_i] = dependencies_l
            feature_matrix[15, w_i] = dependency_distance

        elif len(cur_fixations) == 0:

            feature_matrix[0, w_i] = 0
            feature_matrix[1, w_i] = 0
            feature_matrix[2, w_i] = 0
            feature_matrix[3, w_i] = 0
            feature_matrix[4, w_i] = 0
            feature_matrix[5, w_i] = 0
            feature_matrix[6, w_i] = 0
            feature_matrix[7, w_i] = 0
            feature_matrix[8, w_i] = 0
            feature_matrix[9, w_i] = 0
            feature_matrix[10, w_i] = 0
            feature_matrix[11, w_i] = 0
            feature_matrix[12, w_i] = 0
            feature_matrix[13, w_i] = 0
            feature_matrix[14, w_i] = 0
            feature_matrix[15, w_i] = 0




        # cur_entity
        try:
            cur_ent_id = entity_id_dict[cur_entity]
            feature_matrix[cur_ent_id, w_i] = 1
        except KeyError:
            pass
        # cur_pos
        try:
            cur_pos_id = pos_id_dict[cur_pos]
            feature_matrix[cur_pos_id, w_i] = 1
        except KeyError:
            pass
        # cur_content_word
        try:
            cur_id = content_word_id_dict[cur_content_word]
            feature_matrix[cur_id, w_i] = 1
        except KeyError:
            pass
        # cur_reduced_pos
        try:
            cur_id = reduced_pos_id_dict[cur_reduced_pos]
            feature_matrix[cur_id, w_i] = 1
        except KeyError:
            pass

    return feature_matrix, feature_names


# create list of POS tags
# params:
#       input_word_list: list of words
# returns:
#       list of pos tags
def get_list_of_pos_tags(input_word_list):
    out_list = []
    for word in input_word_list:
        doc = nlp(word)
        counts_dict_pos = doc.count_by(spacy.attrs.IDS['POS'])
        human_readable_dict = dict()
        for pos, count in counts_dict_pos.items():
            human_readable_tag = doc.vocab[pos].text
            human_readable_dict[human_readable_tag] = count
        if len(human_readable_dict) == 0:
            out_list.append('UNKNOWN')
        elif word == 'nan':
            out_list.append('NaN')
        else:
            out_list.append(list(human_readable_dict.keys())[0])
    return out_list


# create list of entities
# params:
#       input_word_list: list of words
# returns:
#       list of entities
def get_list_of_entities(input_word_list):
    out_list = []
    for word in input_word_list:
        doc = nlp(word)
        counts_dict_entities = doc.count_by(spacy.attrs.IDS['ENT_TYPE'])
        human_readable_dict = dict()
        for entity, count in counts_dict_entities.items():
            human_readable_tag = doc.vocab[entity].text
            human_readable_dict[human_readable_tag] = count
        if len(human_readable_dict) == 0:
            out_list.append('UNKNOWN')
        elif word == 'nan':
            out_list.append('NaN')
        else:
            out_list.append(list(human_readable_dict.keys())[0])
    return out_list


# Function to extract the third value from the fixation tuples
def extract_third_value(fixation):
    if pd.notna(fixation):
        return ast.literal_eval(fixation)[2]
    return None

def compute_wfc_sc_ic(file, surprisal_df):
    # Session level data:
    fixations_saccades_df = pd.read_csv(file)

    # item_id -> a key/ wfc_sc_ic_(means/SDs)_data -> a list of values
    session_level_wfc_sc_ic_data_dict = {}

    # Dictionary where the scanpath for each item is represented
    dictionary_of_scanpaths = {}

    # Process each unique item_id
    for item_id in fixations_saccades_df['item_id'].unique():
        df_item = fixations_saccades_df[fixations_saccades_df['item_id'] == item_id]

        # Function to parse fixation data
        def parse_fixations(df):
            fixations = []
            for i in range(1, 30):  # up to 30 fixations per word
                fixation_col = f'fixation{i}'
                if fixation_col in df.columns:
                    valid_fixations = df[fixation_col].dropna().apply(eval).tolist()
                    for fixation in valid_fixations:
                        onset = fixation[0]
                        fixation_duration = fixation[2]
                        x_mean = fixation[3]
                        y_mean = fixation[4]
                        fixations.append((onset, x_mean, y_mean, fixation_duration))
            return fixations

        # Extract surprisal
        surprisal_list = surprisal_df[surprisal_df['item_id'] == item_id]['sent_surprisal_gpt2-large'].tolist()

        # Extract and sort fixations
        fixations = parse_fixations(df_item)
        fixations.sort(key=lambda x: x[0])  # Sort by onset time

        # Extract x_mean, y_mean, and fix_dur for the scanpaths, excluding onset time
        scanpaths_for_current_item_id = [(x_mean, y_mean, fix_dur) for _, x_mean, y_mean, fix_dur in fixations]

        # Add scanpaths to the dictionary
        dictionary_of_scanpaths[item_id] = scanpaths_for_current_item_id

        # Initialize lists
        fixation_list = []
        fixations_numbers = []
        regression_values = []
        word_list = []
        sentence_id_list = []

        for index, row in df_item.iterrows():
            # Regressions/progressions list
            out_word_num = row['word_number']
            out_saccades = [ast.literal_eval(row[col]) for col in df_item.columns if col.startswith('outcoming saccade') and pd.notna(row[col])]

            current_word_saccades = []
            for out_saccade in out_saccades:
                for in_idx, in_row in df_item.iterrows():
                    if index != in_idx:
                        in_saccades = [ast.literal_eval(in_row[col]) for col in df_item.columns if col.startswith('incoming saccade') and pd.notna(in_row[col])]
                        for in_saccade in in_saccades:
                            if out_saccade[3] == in_saccade[3] and out_saccade[4] == in_saccade[4]:  # Check if coordinates match (if yes -> the same fix)
                                current_word_saccades.append(in_row['word_number'] - out_word_num)
            regression_values.append(current_word_saccades)

            # item_id (sentence_id_list):
            sentence_id = row['item_id']
            sentence_id_list.append(sentence_id)

            # Extract words
            word = row['word']
            word_list.append(word)

            # Extract fixations numbers
            word_number = row['word_number']
            fixations_order = ast.literal_eval(row['fixation_order_list'])
            fixations_order = list(map(int, fixations_order))  # Convert elements to int
            list_with_current_word_fixations = [i for i, x in enumerate(fixations_order) if x == word_number]
            fixations_numbers.append(list_with_current_word_fixations)

            # Extract fixation list (fixations durations)
            fixations_list_current_word = []
            if row['number_of_fixations'] != 0:
                fixation_columns = [col for col in df_item.columns if col.startswith('fixation') and 'order_list' not in col]
                for col in fixation_columns:
                    fixation_value = row[col]  # Access the fixation data for the current word
                    fixation_duration = extract_third_value(fixation_value)
                    if fixation_duration is not None:
                        fixations_list_current_word.append(fixation_duration)
            fixation_list.append(fixations_list_current_word)

        # Compute the measures for each word in item_id
        feature_matrix, feature_names = get_linguistic_features_for_lists(
            fixation_list,
            fixations_numbers,
            regression_values,
            word_list,
            sentence_id_list,
            surprisal_list,
            pos_tagger='spacy',
            word_cluster_thresholds=word_cluster_thresholds,
        )

        # Convert feature matrix to DataFrame
        word_features_df_item_level = pd.DataFrame(feature_matrix.T, columns=feature_names)

        # Compute the mean and standard deviation of each column
        mean_features = word_features_df_item_level.mean()
        std_features = word_features_df_item_level.std()

        # Combine the mean and standard deviation into a dictionary, starting with item_id
        item_level_aggregated_features = {'item_id': item_id}
        for feature, mean, std in zip(word_features_df_item_level.columns, mean_features, std_features):
            item_level_aggregated_features[f'{feature}_mean'] = mean
            item_level_aggregated_features[f'{feature}_sd'] = std

        # Add to session level data dictionary
        session_level_wfc_sc_ic_data_dict[item_id] = item_level_aggregated_features

    # Transform this dictionary into a DataFrame
    session_level_wfc_sc_ic_dataset = pd.DataFrame.from_dict(session_level_wfc_sc_ic_data_dict, orient='index').reset_index().rename(columns={'index': 'item_id'})

    # Convert the dictionary_of_scanpaths to a DataFrame
    scanpaths_df = pd.DataFrame(list(dictionary_of_scanpaths.items()), columns=['item_id', 'scanpaths'])

    session_level_wfc_sc_ic_dataset = session_level_wfc_sc_ic_dataset.loc[:, ~session_level_wfc_sc_ic_dataset.columns.duplicated()]

    print (session_level_wfc_sc_ic_dataset.columns)
    print (scanpaths_df)

    # Merge the scanpaths DataFrame with the session_level_wfc_sc_ic_dataset
    final_dataset = session_level_wfc_sc_ic_dataset.merge(scanpaths_df, on='item_id', how='left')

    return final_dataset


# At the end -> one big file with each of the sessions (extract the name of the session from the csv file name)
# and append as a first column -> append the dataframes to the preceding data frames (each row is a separate item id) -> write the file to csv

### DATASET LEVEL AGGREGATION:
dataset_level_dataframe = pd.DataFrame()


#(1-3 characters) are often function words ( "a", "to", "is")
# longer words are usually content words with more semantic weight.
#1-4 very short (usually functional)
#4-8 short
#8-12 medium
#12-20 long
#20-inf very long

# word cluster thresholds:
word_cluster_thresholds = [(1, 4), (4, 8), (8, 12), (12,20), (20, float('inf'))]

# Directory containing the files
directory = r'COLA fixations saccades'
surprisal_file = r'final_surprisal_data.csv'
surprisal_df = pd.read_csv(surprisal_file)

# Columns to keep
columns_to_keep = [
    'session_label', 'item_id',
    'wfc_ff_nomarlized_mean', 'wfc_ff_nomarlized_sd',
    'wfc_tf_normalized_mean', 'wfc_tf_normalized_sd',
    'sc_ff_normalized_mean', 'sc_ff_normalized_sd',
    'sc_tf_normalized_mean', 'sc_tf_normalized_sd',
    'ic_ff_normalized_mean', 'ic_ff_normalized_sd',
    'ic_tf_normalized_mean', 'ic_tf_normalized_sd',
    'surprisal_mean', 'surprisal_sd',
    'word_len_mean', 'word_len_sd',
    'scanpaths'
]

# Function to extract the number from the filename
def extract_number_from_filename(filename):
    match = re.search(r'\d+', filename)
    return match.group() if match else None

# Process each file in the directory
for file in glob(os.path.join(directory, '*.csv')):
    session_label = extract_number_from_filename(os.path.basename(file))
    session_level_dataframe = compute_wfc_sc_ic(file, surprisal_df)
    session_level_dataframe.insert(0, 'session_label', session_label)
    dataset_level_dataframe = pd.concat([dataset_level_dataframe, session_level_dataframe[columns_to_keep]], ignore_index=True)

# Save the combined DataFrame to a CSV file
dataset_level_dataframe.to_csv('fixations_saccades_combined_features.csv', index=False) 

print("Combined DataFrame saved to fixations_saccades_combined_features.csv")














import numpy as np
import pandas as pd
from math import sqrt, atan, acos, asin, tan, cos, sin, pi, atan2, fabs
import ast

def inverse_gnomonic(sc, center_x, center_y, distance, unit_size=1):
    res = []

    for x, y, d in sc:
        x = (x - center_x) * unit_size / distance
        y = (y - center_y) * unit_size / distance

        rho = sqrt(x**2 + y**2)
        c = atan(rho)

        if rho == 0:
            lat = 0
            lon = 0
        else:
            lat = asin(y * sin(c) / rho) * 180/pi
            lon = atan2(x * sin(c), rho * cos(c)) * 180/pi

        res.append((lon, lat, d))

    return res

def which_min(*l):
    mi = 0
    for i, e in enumerate(l):
        if e < l[mi]:
            mi = i
    return mi

def scasim(s, t, center_x, center_y, distance, unit_size, modulator=0.83):

    def duration(fixations):
        return sum([fix[2] for fix in fixations])

    if len(s) == 0:
        return float(duration(t))
    if len(t) == 0:
        return float(duration(s))

    s = inverse_gnomonic(s, center_x, center_y, distance, unit_size)
    t = inverse_gnomonic(t, center_x, center_y, distance, unit_size)

    # Prepare matrix:
    m, n = len(s), len(t)
    d = [[0] * (n + 1) for _ in range(m + 1)]
    acc = 0
    for i in range(1, m + 1):
        acc += s[i - 1][2]
        d[i][0] = acc
    acc = 0
    for j in range(1, n + 1):
        acc += t[j - 1][2]
        d[0][j] = acc

    # Compute similarity:
    for i in range(n):
        for j in range(m):
            slon = s[j][0] * (pi / 180)
            tlon = t[i][0] * (pi / 180)
            slat = s[j][1] * (pi / 180)
            tlat = t[i][1] * (pi / 180)

            # Compute the angle between the two points
            cos_angle = sin(slat) * sin(tlat) + cos(slat) * cos(tlat) * cos(slon - tlon)

            # Clamp cos_angle to the range [-1, 1]
            cos_angle = max(min(cos_angle, 1.0), -1.0)

            angle = acos(cos_angle) * (180 / pi)

            mixer = modulator ** angle

            cost = (abs(t[i][2] - s[j][2]) * mixer +
                    (t[i][2] + s[j][2]) * (1.0 - mixer))

            ops = (d[j][i + 1] + s[j][2],
                   d[j + 1][i] + t[i][2],
                   d[j][i] + cost)

            mi = which_min(*ops)

            d[j + 1][i + 1] = ops[mi]

    return d[-1][-1]



# Load the combined features dataset
file_path = 'fixations_saccades_combined_features.csv'
df = pd.read_csv(file_path)

# Extract scanpaths
df['scanpaths'] = df['scanpaths'].apply(ast.literal_eval)

# Remove rows with empty scanpaths
df = df[df['scanpaths'].apply(lambda x: len(x) > 0)]

# Compute the central scanpath and scanpath regularity
scanpath_regularity = []

for item_id in df['item_id'].unique():
    item_scanpaths = df[df['item_id'] == item_id]['scanpaths'].tolist()

    # Calculate the sum of distances for each scanpath to all other scanpaths
    distances = np.zeros(len(item_scanpaths))
    for i, scanpath1 in enumerate(item_scanpaths):
        for scanpath2 in item_scanpaths:
            distances[i] += scasim(scanpath1, scanpath2, 1920 / 2.0, 1080 / 2.0, 60.0, 0.0283)

    # Find the central scanpath with the minimal sum of distances
    central_index = np.argmin(distances)
    central_scanpath = item_scanpaths[central_index]

    # Compute regularity scores for each scanpath
    regularity_scores = [scasim(scanpath, central_scanpath, 1920 / 2.0, 1080 / 2.0, 60.0, 0.0283) for scanpath in item_scanpaths]
    scanpath_regularity.extend(regularity_scores)

# Add scanpath regularity to the dataframe
df['scanpath_regularity'] = scanpath_regularity

# Save the updated dataframe to a CSV file
output_path = 'fixations_saccades_combined_features_with_regularity_gpt_large.csv'
df.to_csv(output_path, index=False)

print("Updated DataFrame with scanpath regularity saved to", output_path)


