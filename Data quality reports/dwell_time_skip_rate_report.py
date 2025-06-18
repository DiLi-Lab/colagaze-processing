import pandas as pd
import spacy
import os

#model for Eng
nlp = spacy.load("en_core_web_sm")

def dwell_time_report(reading_time_file,  events_file):

    events_df = pd.read_csv(events_file)

    # group the events by item_id and calculate the sum of durations for fixation and saccade events
    fixation_and_saccade = events_df[events_df['name'].str.contains('fixation.ivt|saccade')]

    time_in_stimulus_area = fixation_and_saccade.groupby('item_id')['duration'].sum().reset_index()

    # add the info to the 'time_in_stimulus_area' column
    time_in_stimulus_area.columns = ['item_id', 'time_in_stimulus_area']

    #iterate over the df with total reading time for each item, compute the background dwell time for each of the items (reading_time - time_in_stimulus_area)
    total_reading_time_df = pd.read_csv(reading_time_file, sep = '\t')

    Session_id = total_reading_time_df['Session_Name_'][1]

    #merge the total reading time df with the time in stimulus area df
    merged_df = total_reading_time_df.merge(time_in_stimulus_area, on='item_id', how='left')

    # background dwell time
    merged_df['background_dwell_time'] = merged_df['Sentence_reading_time'] - merged_df['time_in_stimulus_area']

    # filter out negative background dwell times if some reading time was not correctly recorded
    positive_reading_times_df = merged_df[merged_df['background_dwell_time'] >= 0]

    #  average background dwell time
    average_background_dwell_time = positive_reading_times_df['background_dwell_time'].mean()

    return Session_id, average_background_dwell_time

def skipping_rate_report(file_with_measures):

    """This function compupes skipping rate for the content and the function words for each session """

    dataframe_with_measures = pd.read_csv(file_with_measures)

    dataframe_with_measures = dataframe_with_measures[['item_id', 'word', 'word_number', 'number_of_fixations']]

    def words_annotation(dataframe_with_measures):
        """This function annotates the words from the dataframe as function words and content words"""

        # function_words = {'PRON', 'AUX', 'ADP', 'CCONJ', 'DET', 'NUM', 'PART', 'SCONJ'}
        content_words = {'NOUN', 'VERB', 'ADJ', 'ADV', 'PROPN', 'INTJ'}

        # sentence for each item_id
        sentences = dataframe_with_measures.groupby('item_id')['word'].apply(lambda x: ' '.join(x))

        # content/function word annotation for each word will be stored here
        word_types = {}

        for item_id, sentence in sentences.items():
            doc = nlp(sentence)
            word_types[item_id] = [("content" if token.pos_ in content_words else "function") for token in doc]

        # the column with the word types in the dataframe
        dataframe_with_measures['word type'] = dataframe_with_measures.apply(
            lambda row: word_types[row['item_id']][row['word_number'] - 1], axis=1)

        return dataframe_with_measures

    dataframe_with_measures = words_annotation(dataframe_with_measures)

    # group the sentences in the dataframe by the item
    grouped = dataframe_with_measures.groupby('item_id')

    skipping_rates = []

    for item_id, group in grouped:
        content_words = group[group['word type'] == 'content']
        function_words = group[group['word type'] == 'function']

        #ratio of skipped content and function words in each of the sentences
        content_skipped = content_words['number_of_fixations'].eq(0).mean()
        function_skipped = function_words['number_of_fixations'].eq(0).mean()

        skipping_rates.append({
            'item_id': item_id,
            'content_skipped': content_skipped,
            'function_skipped': function_skipped
        })

    #dataframe with skipping rates
    skipping_rates_df = pd.DataFrame(skipping_rates)

    mean_content_skipped_ratio = skipping_rates_df['content_skipped'].mean()
    mean_function_skipped_ratio = skipping_rates_df['function_skipped'].mean()


    return mean_content_skipped_ratio, mean_function_skipped_ratio


# for background dwell time
events_file = 'event_dataframe_with_locations_files.csv'
reading_time_file =r'COLA ET all\RESULTS_FILE_id.txt'
Session_id, average_background_dwell_time= dwell_time_report(reading_time_file, events_file)
print (average_background_dwell_time)




# for skipping rate

# Define the directory containing the measure files
measures_directory = r'COLA fixations saccades'

# Initialize lists to store skipping ratios
content_skipped_ratios = []
function_skipped_ratios = []

# Iterate over all files in the directory
for file in os.listdir(measures_directory):
    if file.startswith("raw") and file.endswith(".csv"):  # Identify relevant measure files
        data_file_with_measures = os.path.join(measures_directory, file)

        # Compute skipping rates for the current file
        mean_content_skipped_ratio, mean_function_skipped_ratio = skipping_rate_report(data_file_with_measures)

        # Append the results to the lists
        content_skipped_ratios.append(mean_content_skipped_ratio)
        function_skipped_ratios.append(mean_function_skipped_ratio)

# Calculate the mean and standard deviation for content and function skipping ratios
overall_mean_content_skipped = pd.Series(content_skipped_ratios).mean()
overall_sd_content_skipped = pd.Series(content_skipped_ratios).std()

overall_mean_function_skipped = pd.Series(function_skipped_ratios).mean()
overall_sd_function_skipped = pd.Series(function_skipped_ratios).std()

# Print the results
print("Content Skipping - Mean:", overall_mean_content_skipped, "SD:", overall_sd_content_skipped)
print("Function Skipping - Mean:", overall_mean_function_skipped, "SD:", overall_sd_function_skipped)
