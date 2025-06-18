
import numpy as np
from tqdm import tqdm
import pandas as pd
import re
from statistics import mean, stdev
from ast import literal_eval
import os




###This script takes the events file from preprocessed script and the file from word idx mapping script and maps all the
###events to specific sentences and words

###then computes the measures for all of the item ids first on a word level, then on a sent level (fixation and saccades based)



def fixations_to_words_mapping(events_datafile, word_coordinates_datafile):

    """This function maps fixations to the words"""

    # print (events_datafile)

    df_events = pd.read_csv(events_datafile)
    df_words = pd.read_csv(word_coordinates_datafile)

    # convert 'mean_x' and 'mean_y' to floats to be able to compare them later
    df_events['mean_x'] = pd.to_numeric(df_events['mean_x'], errors='coerce')
    df_events['mean_y'] = pd.to_numeric(df_events['mean_y'], errors='coerce')

    # columns for number of fixations
    df_words['number_of_fixations'] = 0
    for i in range(1, 30):  # more than 29 fixations per word are not expected
        df_words[f'fixation{i}'] = None

    # Create a dictionary to hold fixations for each word
    word_fixations = {index: [] for index in df_words.index}

    # iterate over each word in df_words
    for index, word_row in df_words.iterrows():
        item_id = word_row['item_id']
        # convert tuples with string values into tuples with float values
        x_range = tuple(map(float, re.findall(r'[\d.]+', word_row['x_coordinates_range'])))
        y_range = tuple(map(float, re.findall(r'[\d.]+', word_row['y_coordinates_range'])))

        # filter events by item_id and coordinates range
        relevant_events = df_events[
            (df_events['item_id'] == item_id) &
            (df_events['name'] == 'fixation.ivt') &
            (df_events['mean_x'] >= x_range[0]) & (df_events['mean_x'] <= x_range[1]) &
            (df_events['mean_y'] >= y_range[0]) & (df_events['mean_y'] <= y_range[1])
        ]


        # add fixation details to the dictionary
        for _, event in relevant_events.iterrows():
            word_fixations[index].append((event['onset'], event['offset'], event['duration'], event['mean_x'], event['mean_y']))

        # update the number of fixations found for the word
        df_words.at[index, 'number_of_fixations'] = len(relevant_events)

    # assign fixations to the df
    for index, fixations in word_fixations.items():
        for i, fixation_detail in enumerate(fixations, start=1):
            if i <= 30:
                df_words.at[index, f'fixation{i}'] = fixation_detail
            else:
                print('The number of fixations exceeded the maximum limit')

    # df for each item_id
    for item_id in df_events['item_id'].unique():
        fixations = []
        for index, word_row in df_words[df_words['item_id'] == item_id].iterrows():
            for i in range(1, 30):
                try:
                    fixation_detail = word_row[f'fixation{i}']
                    if fixation_detail is not None:
                        fixations.append((fixation_detail, index, i))
                except KeyError:
                    print (f'Item_id {item_id} has a word with more than 29 fixations')
                    continue

        # sort fixations based on the onset time
        fixations.sort(key=lambda x: x[0][0])

        # assign order number to each fixation
        for order, (fixation_detail, index, i) in enumerate(fixations, start=1):
            df_words.at[index, f'fixation{i}'] = (*fixation_detail, order)

    return df_words, df_events


def correct_vertical_drift(df_words, file_fix_reports):
    """
    Adjusts fixations based on vertical drift correction files.

    Parameters:
    - df_words (pd.DataFrame): DataFrame containing words and their associated fixations.
    - file_fix_reports (str): Path to the vertical drift correction file (tab-separated).

    Returns:
    - pd.DataFrame: Updated DataFrame with corrected fixations.
    """

    # fixations reports with corrected fixations and events data
    df_fix_reports = pd.read_csv(file_fix_reports, sep='\t', skipinitialspace=True)

    # # Ensure correct data types for key columns
    # key_fix_report_cols = ['itemid', 'roi', 'onset', 'offset', 'CURRENT_FIX_DURATION']
    # for col in key_fix_report_cols:
    #     if col in df_fix_reports.columns:
    #         df_fix_reports[col] = pd.to_numeric(df_fix_reports[col], errors='coerce').astype('Int64')
    #
    #     else:
    #         raise ValueError(f"Column '{col}' not found in fix reports.")

    # key_events_cols = ['item_id', 'onset', 'mean_x', 'mean_y']
    # for col in key_events_cols:
    #     if col in events_dataframe.columns:
    #         if col in ['mean_x', 'mean_y']:
    #             events_dataframe[col] = pd.to_numeric(events_dataframe[col], errors='coerce')
    #         else:
    #             events_dataframe[col] = pd.to_numeric(events_dataframe[col], errors='coerce').astype('Int64')
    #     else:
    #         raise ValueError(f"Column '{col}' not found in events data.")


    # a mapping from fixation onset times to word indices across all words
    fixation_to_word = {}
    for index, word_row in df_words.iterrows():
        for i in range(1, 30):  #  up to 29 fixations per word
            fixation_col = f'fixation{i}'
            if fixation_col in word_row and pd.notnull(word_row[fixation_col]):
                fixation_detail = word_row[fixation_col]
                if isinstance(fixation_detail, (list, tuple)) and len(fixation_detail) >= 1:
                    onset_time = fixation_detail[0]
                    fixation_to_word[onset_time] = index

    # iterate through each fixation in the fix reports
    for _, fix_row in df_fix_reports.iterrows():
        # extract fixation information
        item_id = fix_row['itemid']
        roi_index = fix_row['roi']
        # print (roi_index)
        onset_time = fix_row['onset']
        offset_time = fix_row['offset']
        duration = fix_row['CURRENT_FIX_DURATION']
        mean_x = fix_row['CURRENT_FIX_X']
        mean_y = fix_row['CURRENT_FIX_Y']
        fixation_order =fix_row['CURRENT_FIX_INDEX']


        # # current fixation being processed
        # print(f"Processing fixation with onset {onset_time}, item_id {item_id}, roi {roi_index}")

        # # Extract mean_x and mean_y from events_dataframe
        # matching_event = events_dataframe[
        #     (events_dataframe['item_id'] == item_id) &
        #     (events_dataframe['onset'] == onset_time)
        # ]
        #
        # if matching_event.empty:
        #     print(f"Matching event not found for onset {onset_time}")
        #     continue  # Skip to the next fixation
        #
        # mean_x = matching_event['mean_x'].iloc[0]
        # mean_y = matching_event['mean_y'].iloc[0]



        #Find the target word row in df_words based on item_id and roi_index
        target_words = df_words[
            (df_words['item_id'] == item_id) &
            (df_words['word_number'] == roi_index)
        ]

        if target_words.empty:
            # print(f"No matching word found for roi {roi_index} and item_id {item_id}")
            continue

        target_row_index = target_words.index[0]

        # Check if the fixation is already assigned to any word
        if onset_time in fixation_to_word:
            previous_word_index = fixation_to_word[onset_time]
            if previous_word_index != target_row_index:
                # if this is the case remove the fixation from the previous word
                for i in range(1, 30):
                    fixation_col_prev = f'fixation{i}'
                    if fixation_col_prev in df_words.columns:
                        fixation_detail_prev = df_words.at[previous_word_index, fixation_col_prev]
                        if pd.notnull(fixation_detail_prev):
                            if isinstance(fixation_detail_prev, (list, tuple)) and fixation_detail_prev[0] == onset_time:
                                # shift fixations up from position i+1 to fill the gap
                                for j in range(i, 29):
                                    next_fix_col = f'fixation{j + 1}'
                                    current_fix_col = f'fixation{j}'
                                    if next_fix_col in df_words.columns:
                                        df_words.at[previous_word_index, current_fix_col] = df_words.at[previous_word_index, next_fix_col]
                                    else:
                                        df_words.at[previous_word_index, current_fix_col] = None
                                # clear the last fixation slot
                                last_fix_col = 'fixation29'
                                df_words.at[previous_word_index, last_fix_col] = None
                                #number of fixations-1
                                df_words.at[previous_word_index, 'number_of_fixations'] -= 1
                                #remove the fixation from fixation_to_word mapping
                                del fixation_to_word[onset_time]
                                # print(f"Removed fixation {onset_time} from word index {previous_word_index}")
                                break

        # Assign the fixation to the correct word
        #check if it's already assigned to the target word
        fixation_exists = False
        for i in range(1, 30):
            fixation_col_target = f'fixation{i}'
            if fixation_col_target in df_words.columns:
                fixation_detail_target = df_words.at[target_row_index, fixation_col_target]
                if pd.notnull(fixation_detail_target):
                    if isinstance(fixation_detail_target, (list, tuple)) and fixation_detail_target[0] == onset_time:
                        fixation_exists = True
                        break

        if fixation_exists:
            # print(f"Fixation {onset_time} already exists in target word index {target_row_index}")
            continue

        # increase the fixation count
        df_words.at[target_row_index, 'number_of_fixations'] += 1
        fixation_count = df_words.at[target_row_index, 'number_of_fixations']

        #find the correct insertion position based on onset_time
        insert_position = fixation_count  # as a default append at the end of the row (as the last fix for a certain word)
        for i in range(1, fixation_count):
            fixation_col = f'fixation{i}'
            try:
                fixation_detail = df_words.at[target_row_index, fixation_col]
                if pd.notnull(fixation_detail):
                    if isinstance(fixation_detail, (list, tuple)) and fixation_detail[0] > onset_time:
                        insert_position = i
                        break
            except KeyError:
                continue

        try:
            # Shift fixations down to make space for the new fixation if necessary
            if insert_position != fixation_count:
                for i in range(fixation_count - 1, insert_position - 1, -1):
                    current_fix_col = f'fixation{i}'
                    next_fix_col = f'fixation{i + 1}'
                    if next_fix_col in df_words.columns and current_fix_col in df_words.columns:
                        df_words.at[target_row_index, next_fix_col] = df_words.at[target_row_index, current_fix_col]

            # increment the new fixation
            new_fixation = (onset_time, offset_time, duration, mean_x, mean_y, fixation_order)
            target_fix_col = f'fixation{insert_position}'
            if target_fix_col in df_words.columns:
                df_words.at[target_row_index, target_fix_col] = new_fixation
                #update the fixation_to_word mapping
                fixation_to_word[onset_time] = target_row_index
                # print(f"Assigned fixation {onset_time} to word index {target_row_index} at position {insert_position}")
            else:
                # print(f"Fixation column {target_fix_col} does not exist in df_words")
                continue
        except KeyError:
            continue

    # print(df_words[df_words['item_id'] == item_id])
    return df_words





def fixations_measures_computation (df_words):

    """this function computes word_level eye-tracking measures for the sentences """

    ##FIRST DURATION
    df_words['first_duration'] = 0.0

    for index, row in df_words.iterrows():
        if row['fixation1'] != None:

            # first fixation duration for a word (duration of the first fixation on a word (wheather it was fixated in the first pass or not))
            first_fixation = row['fixation1']
            first_duration = first_fixation[2]
            df_words.at[index, 'first_duration'] = first_duration
        else:
            continue

    #NUMBER OF REFIXATIONS
    # Add a new column for the number of refixations
    df_words['number_of_refixations'] = 0

    # Iterate over each row in the dataframe
    for index, row in df_words.iterrows():
        refixation_count = 0

        first_fixation_order = row['fixation1'][5] if row['fixation1'] else None

        if first_fixation_order is not None:
            # Iterate over the fixations for the word, starting from the second fixation
            for i in range(2, row['number_of_fixations'] + 1):
                try:
                    current_fixation = row[f'fixation{i}']
                except KeyError:
                    continue
                if current_fixation:
                    # Check if the order of the current fixation is sequential and starts from the first fixation
                    if current_fixation[5] == first_fixation_order + i - 1:  #TODO:changed the index
                        refixation_count += 1

        # update the number of refixations for the word

        #sanity check if the number of refixations is not larger than the number of all fixations on a word:
        if row['number_of_fixations']< refixation_count:
            print ('Error, the number of fixations is smaller than the number of refixations')

        df_words.at[index, 'number_of_refixations'] = refixation_count

    ##FIRST PASS MEASURES/ OREDER IN WHICH THE WORDS WERE FIXATED

    ##FIRST PASS SKIPPING (binary)

    # Initialize the fixation_order_list and skipped_in_first_pass columns
    df_words['fixation_order_list'] = None
    df_words['skipped_in_first_pass'] = False

    # Process each item_id separately
    for item_id in df_words['item_id'].unique():
        # Filter the dataframe for the current item_id
        df_item = df_words[df_words['item_id'] == item_id].copy()

        #  Create a list of word indices in the order they were fixated
        fixation_sequence = []
        for index, row in df_item.iterrows():
            if row['number_of_fixations'] == 0:
                df_words.at[index, 'skipped_in_first_pass'] = True
            else:
                for i in range(1, row['number_of_fixations'] + 1):
                    try:
                        fixation = row[f'fixation{i}']
                    except KeyError:
                        continue
                    if fixation is not None:
                        order = fixation[5]  # changed the index
                        fixation_sequence.append((order, row['word_number']))

        # Sort fixation_sequence by the fixation order
        fixation_sequence.sort(key=lambda x: x[0])

        # Create a list of word indices in the order they were fixated
        fixation_order_list = [x[1] for x in fixation_sequence]

        # Assign the fixation_order_list to all rows with the current item_id
        for index in df_item.index:
            df_words.at[index, 'fixation_order_list'] = fixation_order_list

        #Check for each word if it was skipped in the first pass
        for index, row in df_item.iterrows():
            word_number = row['word_number']
            if word_number in fixation_order_list:
                word_first_fixation_index = fixation_order_list.index(word_number)

                #  check if any preceding words have a higher index than the first fixation index
                skipped = False
                for subsequent_word in fixation_order_list[:word_first_fixation_index]:
                    if subsequent_word > word_number:
                        skipped = True
                        break
                if skipped:
                    df_words.at[index, 'skipped_in_first_pass'] = True

            ### First Fixation Duration:
            # Calculate first fixation duration if the word was not skipped
            if not df_words.at[index, 'skipped_in_first_pass'] and row['number_of_fixations'] > 0:
                first_fixation = row['fixation1']
                if first_fixation is not None:
                    first_fixation_duration = first_fixation[2]
                    df_words.at[index, 'first_fixation_duration'] = first_fixation_duration  # Duration is the third element in the tuple

                    ### Gaze Duration (First Pass Reading Time):
                    # Initialize the gaze duration
                    gaze_duration = first_fixation_duration
                    fixation_count = 1
                    for subsequent_word in fixation_order_list[word_first_fixation_index + 1:]:
                        if subsequent_word == word_number:
                            fixation_count += 1
                            fixation = row[f'fixation{fixation_count}']
                            if fixation is not None:
                                gaze_duration += fixation[2]  # Add the duration of the fixation
                                # print(gaze_duration)
                        else:
                            break  # Stop adding durations if a different word is fixated

                    df_words.at[index, 'gaze_duration'] = gaze_duration
                else:
                    df_words.at[index, 'gaze_duration'] = 0
            else:
                df_words.at[index, 'gaze_duration'] = 0



    ###TOTAL FIXATION DURATION AND RE-READING TIME
    for index, row in df_words.iterrows():
        total_duration = 0.0
        # Iterate through each fixation column and sum the durations
        for i in range(1, row['number_of_fixations'] + 1):
            try:
                fixation = row[f'fixation{i}']
            except KeyError:
                continue
            if fixation is not None:
                total_duration += fixation[2]  # Add the duration of the fixation (third element in the tuple)
                # print (total_duration)
            # else:
                # print(total_duration)

        #re-reading time
        re_reading_time = total_duration - row['gaze_duration']
        # print (row['gaze_duration'])

        df_words.at[index, 'total_fixation_duration'] = total_duration
        df_words.at[index, 're_reading_time'] = re_reading_time

    return df_words


def calculate_second_pass_duration(df_words):
    # Add a new column for the second pass duration
    df_words['second_pass_duration'] = 0.0

    # Process each item_id separately
    for item_id in df_words['item_id'].unique():
        # Filter the dataframe for the current item_id
        df_item = df_words[df_words['item_id'] == item_id].copy()

        # Get the fixation order list for the current item_id
        fixation_order_list = df_item.iloc[0]['fixation_order_list']

        # Iterate over each word for the current item_id
        for index, row in df_item.iterrows():
            word_number = row['word_number']

            if row['number_of_fixations'] != 0:
                second_pass_duration = 0.0

                if row['skipped_in_first_pass']:
                    # If the word was skipped in the first pass
                    second_pass_duration = row['fixation1'][2] if row['fixation1'] else 0.0
                    if row['number_of_refixations'] != 0:
                        for i in range(2, row['number_of_fixations'] + 1):
                            try:
                                current_fixation = row[f'fixation{i}']
                            except KeyError:
                                continue
                            if current_fixation and current_fixation[5] == row[f'fixation{i-1}'][5] + 1:
                                second_pass_duration += current_fixation[2]

                else:
                    # If the word was not skipped in the first pass
                    first_occurrence_index = fixation_order_list.index(word_number)
                    # Find the end of the first pass
                    for subsequent_word in fixation_order_list[first_occurrence_index:]:
                        if subsequent_word != word_number:
                            break
                        first_occurrence_index += 1

                    # Find the second pass
                    for idx in range(first_occurrence_index, len(fixation_order_list)):
                        if fixation_order_list[idx] == word_number:
                            fixation_number = fixation_order_list[:idx + 1].count(word_number)
                            fixation = row[f'fixation{fixation_number}']
                            if fixation:
                                second_pass_duration += fixation[2]
                            if idx + 1 < len(fixation_order_list) and fixation_order_list[idx + 1] != word_number:
                                break

                # Update the second pass duration for the word
                df_words.at[index, 'second_pass_duration'] = second_pass_duration

    return df_words

def calculate_go_past_time (df_words):
    # Add a new column for the go-past time
    df_words['go_past_time'] = 0.0

    # Process each item_id separately
    for item_id in df_words['item_id'].unique():
        # Filter the dataframe for the current item_id
        df_item = df_words[df_words['item_id'] == item_id].copy()

        # Get the fixation order list for the current item_id
        fixation_order_list = df_item.iloc[0]['fixation_order_list']

        # Iterate over each word for the current item_id
        for index, row in df_item.iterrows():
            word_number = row['word_number']

            if row['number_of_fixations'] != 0:
                go_past_time = 0.0
                first_fixation_found = False
                for idx, fixation_word in enumerate(fixation_order_list):
                    if fixation_word == word_number:
                        first_fixation_found = True
                        fixation_number = fixation_order_list[:idx + 1].count(word_number)
                        fixation = row[f'fixation{fixation_number}']
                        if fixation:
                            go_past_time += fixation[2]

                    if first_fixation_found and fixation_word > word_number:
                        break

                # Update the go-past time for the word
                df_words.at[index, 'go_past_time'] = go_past_time

    return df_words

#  compute global features on the sentence level


def extract_duration(fixation):
    try:
        if pd.notna(fixation):
            # fixation_duration = ast.literal_eval(fixation)[2]
            fixation_duration = fixation[2]
            return fixation_duration
    except (ValueError, IndexError, SyntaxError):
        print  (IndexError)

def sentence_level_fixation_measures(df_words, file_with_raw_data):

    # dictionaries with sentence level measures

    # normalized_fix_count={}/normalised_refixation_count ={} - created later

    # fixations_count_mean_dict = {}
    fixations_count_sd_dict = {}
    fixations_count_median_dict = {}
    fixations_count_dict_IQR = {}

    fixation_rate_dict = {}
    rereading_time_dict = {}

    fixations_durations_mean = {}
    fixations_durations_sd = {}
    fixations_durations_median = {}
    fixations_durations_IQR = {}



    # reading duration for each of the items
    item_duration_df = reading_duration(file_with_raw_data)

    # Calculate the number of words for each item_id (length of the sentence)
    words_per_item = df_words.groupby('item_id').size()

    fixations_per_item_sum = df_words.groupby('item_id')['number_of_fixations'].sum()
    # print (fixations_per_item_sum)

    refixations_per_item_sum = df_words.groupby('item_id')['number_of_refixations'].sum()

    rereading_time_per_item_sum = df_words.groupby('item_id')['re_reading_time'].sum()
    # print (rereading_time_per_item_sum)

    # Convert into a dictionary:
    fixations_per_item_sum_dict = fixations_per_item_sum.to_dict()
    rereading_time_per_item_sum_dict = rereading_time_per_item_sum.to_dict()

    # print (len(rereading_time_per_item_sum_dict.keys()))
    # print (len(item_duration_df))


    for item_id, rereading_time in rereading_time_per_item_sum_dict.items():
        print (item_id)
        item_reading_duration = item_duration_df[item_duration_df['item_id'] == item_id]['reading_duration'].values[0]


        rereading_time = rereading_time/item_reading_duration
        # print (rereading_time)
        rereading_time_dict[item_id] = rereading_time
    # print (rereading_time_dict)

    # Calculate normalized word count (fixations per word)
    normalized_fix_count_dict = (fixations_per_item_sum / words_per_item).to_dict()
    normalised_refixation_count_dict = (refixations_per_item_sum / words_per_item).to_dict()


    # Group by item_id and aggregate the number_of_fixations into lists
    fixations_per_word_list = df_words.groupby('item_id')['number_of_fixations'].apply(list)


    for item_id, fixations_list in fixations_per_word_list.items():
        if len(fixations_list) > 0:
            # fixations_count_mean_dict[item_id] = mean(fixations_list)
            fixations_count_median_dict[item_id] = np.median(fixations_list)
        else:
            # fixations_count_mean_dict[item_id] = 0
            fixations_count_median_dict[item_id] = 0


        if len(fixations_list) > 1:
            fixations_count_sd_dict[item_id] = stdev(fixations_list)
            fixations_count_dict_IQR[item_id] = np.percentile(fixations_list, 75) - np.percentile(fixations_list,25)
        else:
            fixations_count_sd_dict[item_id] = 0
            fixations_count_dict_IQR[item_id] = 0

        item_reading_duration = item_duration_df[item_duration_df['item_id'] == item_id]['reading_duration'].values[0]
        fixations_rate = fixations_per_item_sum_dict[item_id]/item_reading_duration
        fixation_rate_dict[item_id] = fixations_rate

    # Define the column names
    columns_of_interest = [
        'first_fixation_duration',
        'total_fixation_duration',
        'second_pass_duration',
        'go_past_time',
        'gaze_duration',
        'first_duration'
    ]

    # Initialize dictionaries to store the results
    mean_dicts = {col: {} for col in columns_of_interest}
    sd_dicts = {col: {} for col in columns_of_interest}
    median_dicts = {col: {} for col in columns_of_interest}
    IQR_dicts = {col: {} for col in columns_of_interest}

    # Group by item_id and aggregate the values into lists for each column
    aggregated_data = {col: df_words.groupby('item_id')[col].apply(list) for col in columns_of_interest}

    # Compute mean and standard deviation for each list and store in dictionaries
    for col in columns_of_interest:
        for item_id, values_list in aggregated_data[col].items():
            # Replace NaN values with 0
            numeric_values_list = [0 if pd.isna(v) else v for v in values_list]

            # Debugging output to check the values
            # print(f"Item ID: {item_id}, Column: {col}, Values: {numeric_values_list}")

            if len(numeric_values_list) > 0:
                mean_dicts[col][item_id] = mean(numeric_values_list)
                median_dicts[col][item_id] = np.median(numeric_values_list)
            else:
                mean_dicts[col][item_id] = 0
                median_dicts[col][item_id] = 0

            if len(numeric_values_list) > 1:
                try:
                    sd_dicts[col][item_id] = stdev(numeric_values_list)
                    IQR_dicts [col][item_id] = np.percentile(numeric_values_list, 75) - np.percentile(numeric_values_list, 25)
                except Exception as e:
                    print(
                        f"Error calculating stdev for Item ID: {item_id}, Column: {col}, Values: {numeric_values_list}, Error: {e}")
                    sd_dicts[col][item_id] = 0
            else:
                sd_dicts[col][item_id] = 0
                IQR_dicts [col][item_id]=0

    # Extract individual dictionaries for each measure

    first_fixation_duration_mean = mean_dicts['first_fixation_duration']
    first_fixation_duration_sd = sd_dicts['first_fixation_duration']

    first_fixation_duration_median = median_dicts['first_fixation_duration']
    first_fixation_duration_IQR = IQR_dicts['first_fixation_duration']


    total_fixation_duration_mean = mean_dicts['total_fixation_duration']
    total_fixation_duration_sd = sd_dicts['total_fixation_duration']

    total_fixation_duration_median = median_dicts['total_fixation_duration']
    total_fixation_duration_IQR = IQR_dicts['total_fixation_duration']


    second_pass_duration_mean = mean_dicts['second_pass_duration']
    second_pass_duration_sd = sd_dicts['second_pass_duration']

    second_pass_duration_median = median_dicts['second_pass_duration']
    second_pass_duration_IQR = IQR_dicts['second_pass_duration']

    go_past_time_mean = mean_dicts['go_past_time']
    go_past_time_sd = sd_dicts['go_past_time']

    go_past_time_median = median_dicts['go_past_time']
    go_past_time_IQR = IQR_dicts['go_past_time']


    gaze_duration_mean = mean_dicts['gaze_duration']
    gaze_duration_sd = sd_dicts['gaze_duration']

    gaze_duration_median = median_dicts['gaze_duration']
    gaze_duration_IQR = IQR_dicts['gaze_duration']

    first_duration_mean = mean_dicts['first_duration']
    first_duration_sd = sd_dicts['first_duration']

    first_duration_median = median_dicts['first_duration']
    first_duration_IQR = IQR_dicts['first_duration']


    ##FIXATION DURATIONS #TODO: fixed

    # Create a copy of the DataFrame to ensure the original is not altered
    df_copy = df_words.copy()

    # Extract the fixation durations for each fixation column, excluding unwanted columns
    fixation_columns = [col for col in df_copy.columns if col.startswith('fixation') and 'order' not in col]

    # Apply the extraction function to each relevant column in a vectorized manner
    df_copy[fixation_columns] = df_copy[fixation_columns].applymap(extract_duration)

    # Now the original df_words remains unaltered
    # You can check if df_copy has the correct durations extracted
    # print(df_copy['fixation1'])

    # Group by item_id and collect all fixation durations into separate lists
    fixation_durations_dict = df_copy.groupby('item_id')[fixation_columns].apply(
        lambda x: [d for d in x.values.flatten() if pd.notna(d)])


    for item_id, durations_list in fixation_durations_dict.items():

        durations_list = [0 if pd.isna(v) else v for v in durations_list]

        if len(durations_list)>0:
            fixations_durations_mean[item_id] = mean(durations_list)
            fixations_durations_median[item_id] = np.median(durations_list)
        else:
            fixations_durations_mean[item_id] = 0
            fixations_durations_median[item_id]=0

        if len(durations_list)>1:
            fixations_durations_sd[item_id] = stdev(durations_list)
            fixations_durations_IQR[item_id] = np.percentile(durations_list, 75) - np.percentile(durations_list,25)
        else:
            fixations_durations_sd[item_id] = 0
            fixations_durations_IQR[item_id] =0



    # Create a DataFrame for each dictionary
    dataframes = {
        'first_fixation_duration_mean': pd.DataFrame.from_dict(first_fixation_duration_mean, orient='index',
                                                               columns=['first_fixation_duration_mean']),
        'first_fixation_duration_sd': pd.DataFrame.from_dict(first_fixation_duration_sd, orient='index',
                                                             columns=['first_fixation_duration_sd']),
        'first_fixation_duration_median': pd.DataFrame.from_dict(first_fixation_duration_median, orient='index',
                                                             columns=['first_fixation_duration_median']),
        'first_fixation_duration_IQR': pd.DataFrame.from_dict(first_fixation_duration_IQR, orient='index',
                                                             columns=['first_fixation_duration_IQR']),

        'total_fixation_duration_mean': pd.DataFrame.from_dict(total_fixation_duration_mean, orient='index',
                                                               columns=['total_fixation_duration_mean']),
        'total_fixation_duration_sd': pd.DataFrame.from_dict(total_fixation_duration_sd, orient='index',
                                                             columns=['total_fixation_duration_sd']),
        'total_fixation_duration_median': pd.DataFrame.from_dict(total_fixation_duration_median, orient='index',
                                                               columns=['total_fixation_duration_median']),
        'total_fixation_duration_IQR': pd.DataFrame.from_dict(total_fixation_duration_IQR, orient='index',
                                                               columns=['total_fixation_duration_IQR']),


        'second_pass_duration_mean': pd.DataFrame.from_dict(second_pass_duration_mean, orient='index',
                                                            columns=['second_pass_duration_mean']),
        'second_pass_duration_sd': pd.DataFrame.from_dict(second_pass_duration_sd, orient='index',
                                                          columns=['second_pass_duration_sd']),
        'second_pass_duration_median': pd.DataFrame.from_dict(second_pass_duration_median, orient='index',
                                                            columns=['second_pass_duration_median']),
        'second_pass_duration_IQR': pd.DataFrame.from_dict(second_pass_duration_IQR, orient='index',
                                                          columns=['second_pass_duration_IQR']),

        'go_past_time_mean': pd.DataFrame.from_dict(go_past_time_mean, orient='index', columns=['go_past_time_mean']),
        'go_past_time_sd': pd.DataFrame.from_dict(go_past_time_sd, orient='index', columns=['go_past_time_sd']),
        'go_past_time_median': pd.DataFrame.from_dict(go_past_time_median, orient='index', columns=['go_past_time_median']),
        'go_past_time_IQR': pd.DataFrame.from_dict(go_past_time_IQR, orient='index', columns=['go_past_time_IQR']),




        'gaze_duration_mean': pd.DataFrame.from_dict(gaze_duration_mean, orient='index',
                                                     columns=['gaze_duration_mean']),
        'gaze_duration_sd': pd.DataFrame.from_dict(gaze_duration_sd, orient='index', columns=['gaze_duration_sd']),

        'gaze_duration_median': pd.DataFrame.from_dict(gaze_duration_median, orient='index', columns=['gaze_duration_median']),
        'gaze_duration_IQR': pd.DataFrame.from_dict(gaze_duration_IQR, orient='index', columns=['gaze_duration_IQR']),



        'first_duration_mean': pd.DataFrame.from_dict(first_duration_mean, orient='index',
                                                      columns=['first_duration_mean']),
        'first_duration_sd': pd.DataFrame.from_dict(first_duration_sd, orient='index', columns=['first_duration_sd']),
        'first_duration_median': pd.DataFrame.from_dict(first_duration_median, orient='index', columns=['first_duration_median']),
        'first_duration_IQR': pd.DataFrame.from_dict(first_duration_IQR, orient='index', columns=['first_duration_IQR']),


        'normalised_refixation_count': pd.DataFrame.from_dict(normalised_refixation_count_dict, orient='index',
                                                              columns=['normalised_refixation_count']),
        'normalized_fix_count': pd.DataFrame.from_dict(normalized_fix_count_dict, orient='index',
                                                       columns=['normalized_fix_count']),

        'fixations_count_sd': pd.DataFrame.from_dict(fixations_count_sd_dict, orient='index',
                                                     columns=['fixations_count_sd']),
        'fixations_count_median': pd.DataFrame.from_dict(fixations_count_median_dict, orient='index',
                                                     columns=['fixations_count_median']),
        'fixations_count_IQR': pd.DataFrame.from_dict(fixations_count_dict_IQR, orient='index',
                                                     columns=['fixations_count_IQR']),


        'fixations_durations_mean': pd.DataFrame.from_dict(fixations_durations_mean, orient='index',
                                                           columns=['fixations_durations_mean']),

        'fixations_durations_sd': pd.DataFrame.from_dict(fixations_durations_sd, orient='index',
                                                         columns=['fixations_durations_sd']),

        'fixations_durations_median': pd.DataFrame.from_dict(fixations_durations_median, orient='index',
                                                         columns=['fixations_durations_median']),

        'fixations_durations_IQR': pd.DataFrame.from_dict(fixations_durations_IQR, orient='index',
                                                             columns=['fixations_durations_IQR']),



        'fixation_rate': pd.DataFrame.from_dict(fixation_rate_dict, orient='index', columns=['fixation_rate']),
        'rereading_time': pd.DataFrame.from_dict(rereading_time_dict, orient='index', columns=['rereading_time'])
    }

    # Concatenate DataFrames
    df_with_sentence_level_fixations_measures = pd.concat(dataframes.values(), axis=1)

    # Reset index to turn the index into a column
    df_with_sentence_level_fixations_measures.reset_index(inplace=True)

    # Rename the index column to 'item_id'
    df_with_sentence_level_fixations_measures.rename(columns={'index': 'item_id'}, inplace=True)

    return df_with_sentence_level_fixations_measures


def saccades_mapping_measures_computation(df_words, df_events):
    """This function detects the onset and offset word for the saccade/ computes number of the saccades to the word,
    from the word, within the word"""

    # Convert 'onset coord' and 'offset coord' values in the tuples to floats
    df_events['onset_coord'] = df_events['onset_coord'].apply(literal_eval)
    df_events['offset_coord'] = df_events['offset_coord'].apply(literal_eval)

    # Initialize columns in df_words for inword, outcoming, and incoming saccades
    df_words['number_of_inword_saccades'] = 0
    df_words['number_of_outcoming_saccades'] = 0
    df_words['number_of_incoming_saccades'] = 0


    for i in range(1, 6):  # More than 5 saccades per type are not expected
        df_words[f'inword saccade{i}'] = None
        df_words[f'outcoming saccade{i}'] = None
        df_words[f'incoming saccade{i}'] = None


    # Iterate over each word in df_words
    for index, word_row in df_words.iterrows():
        item_id = word_row['item_id']
        x_range = tuple(map(float, re.findall(r'[-\d.]+', word_row['x_coordinates_range'])))
        y_range = tuple(map(float, re.findall(r'[-\d.]+', word_row['y_coordinates_range'])))

        inword_saccades = 0
        outcoming_saccades = 0
        incoming_saccades = 0


        # Check each event to find the saccades for each word
        for _, event in df_events.iterrows():
            if event['item_id'] != item_id or event['name'] != 'saccade':
                continue

            onset_x, onset_y = event['onset_coord']
            offset_x, offset_y = event['offset_coord']

            onset_in_word = x_range[0] <= onset_x <= x_range[1] and y_range[0] <= onset_y <= y_range[1]
            offset_in_word = x_range[0] <= offset_x <= x_range[1] and y_range[0] <= offset_y <= y_range[1]


            if onset_in_word and offset_in_word:
                inword_saccades += 1
                if inword_saccades <= 15:
                    inword_saccade_detail = (event['onset'], event['offset'], event['duration'], [onset_x, onset_y],[offset_x, offset_y], offset_x - onset_x)
                    df_words.at[index, f'inword saccade{inword_saccades}'] = str(inword_saccade_detail)
                else:
                    print(f'The number of inword saccades exceeded the maximum limit for item_id {item_id}')

            elif onset_in_word and not offset_in_word:
                outcoming_saccades += 1
                if outcoming_saccades <= 17:
                    outcoming_saccade_details = (event['onset'], event['offset'], event['duration'], [onset_x, onset_y],[offset_x, offset_y], offset_x - onset_x)
                    df_words.at[index, f'outcoming saccade{outcoming_saccades}'] = str(outcoming_saccade_details)

                else:
                    print(f'The number of outcoming saccades exceeded the maximum limit for item_id {item_id}')

            elif not onset_in_word and offset_in_word:
                incoming_saccades += 1
                if incoming_saccades <= 17:
                    incoming_saccade_details = (event['onset'], event['offset'], event['duration'], [onset_x, onset_y],[offset_x, offset_y], offset_x - onset_x)
                    df_words.at[index, f'incoming saccade{incoming_saccades}'] = str(incoming_saccade_details)

                else:
                    print(f'The number of incoming saccades exceeded the maximum limit for item_id {item_id}')

        df_words.at[index, 'number_of_inword_saccades'] = inword_saccades
        df_words.at[index, 'number_of_outcoming_saccades'] = outcoming_saccades
        df_words.at[index, 'number_of_incoming_saccades'] = incoming_saccades


    return df_words

import ast

def convert_inner_lists_to_tuples(saccade):
    # Recursively convert lists within the tuple to tuples
    return tuple(convert_inner_lists_to_tuples(item) if isinstance(item, list) else item for item in saccade)

def reading_duration(file_with_raw_data):

    df = pd.read_csv(file_with_raw_data)

    num_unique_item_ids = df['item_id'].nunique()
    print (num_unique_item_ids)

    # get the first and last timestamps for each item_id
    item_duration_df = df.groupby('item_id')['TIMESTAMP'].agg(['first', 'last']).reset_index()
    item_duration_df['reading_duration'] = item_duration_df['last'] - item_duration_df['first']



    return item_duration_df

def saccades_measures_computation(df_words, file_with_raw_data):

    # NUMBER OF REGRESSIONS:
    # find all the unique saccades in incoming, outcoming saccades list, if saccade[5]- negative-> regression

    # Extract relevant columns for incoming and outgoing saccades
    saccade_columns = [col for col in df_words.columns if 'incoming saccade' in col or 'outcoming saccade' in col]
    # Filter out columns like 'number of incoming saccades'
    saccade_columns = [col for col in saccade_columns if 'number' not in col]

    #Extract relevant columns for all of the saccades (inword saccades included):
    all_saccade_columns = [col for col in df_words.columns if 'incoming saccade' in col or 'outcoming saccade' in col or 'inword saccade' in col]

    # Filter out columns like 'number of incoming saccades'
    saccade_columns = [col for col in saccade_columns if 'number' not in col]

    # Filter out columns like 'number of incoming saccades'
    all_saccade_columns = [col for col in all_saccade_columns if 'number' not in col]

    numbers_of_regressions_dict = {}
    numbers_of_forward_saccades_dict = {}
    numbers_of_backtracks_dict = {}
    saccadic_rate_dict = {}

    #TODO: add median, IQR
    normalized_saccade_durations_means={}
    normalized_saccade_durations_SD = {}
    normalized_saccade_durations_median = {}
    normalized_saccade_durations_IQR = {}


    saccade_duration_SD ={}
    saccade_duration_mean= {}
    saccade_duration_median = {}
    saccade_duration_IQR = {}

    regressions_rate_dict={}

    normalised_incom_regr_count_mean={}
    normalised_incom_regr_count_SD= {}
    normalised_incom_regr_count_median = {}
    normalised_incom_regr_count_IQR = {}

    normalised_outcom_regr_count_mean = {}
    normalised_outcom_regr_count_SD = {}
    normalised_outcom_regr_count_median = {}
    normalised_outcom_regr_count_IQR = {}

    incom_regr_count_mean ={}
    incom_regr_count_median={}
    incom_regr_count_IQR ={}
    incom_regr_count_SD = {}

    outcom_regr_count_mean = {}
    outcom_regr_count_median = {}
    outcom_regr_count_IQR = {}
    outcom_regr_count_SD = {}


    #measured in number of characters:
    saccades_length_mean ={}
    saccades_length_SD = {}
    saccades_length_median ={}
    saccades_length_IQR = {}


    reading_durations_dict = {}

    # number of pixels taken by each character:
    char_pix = 22

    #extract the reading duration for each item id:
    item_duration_df =reading_duration(file_with_raw_data)

    for item_id in df_words['item_id'].unique():
        # Filter the dataframe for the current item_id
        item_df = df_words[df_words['item_id'] == item_id]

        # print (item_duration_df)
        item_reading_duration = item_duration_df[item_duration_df['item_id'] == item_id]['reading_duration'].values[0]

        reading_durations_dict[item_id]= item_reading_duration/len(item_df)

        # Compute the length of the sentence for further normalisation
        sentence_length = len(item_df)

        #Extract saccades (all):
        all_saccades = item_df[all_saccade_columns].values.flatten()
        all_saccades_list = [saccade for saccade in all_saccades if pd.notna(saccade)]
        # Convert string representations of tuples to actual tuples
        all_saccades_list_for_set = [ast.literal_eval(saccade) for saccade in all_saccades_list]
        # Convert any lists within the tuples to tuples
        all_saccades_list_for_set = [convert_inner_lists_to_tuples(saccade) for saccade in all_saccades_list_for_set]
        filtered_saccades_all = set(all_saccades_list_for_set)


        ###SACCADE LENGTHS AND DURATION:

        #extract all saccades lengths
        saccades_lengths_list = [abs((saccade[4][0]-saccade[3][0])/char_pix) for saccade in filtered_saccades_all]

        if len(saccades_lengths_list)>0:
            saccades_lengths_list_mean = mean (saccades_lengths_list)
            saccades_lengths_list_median = np.median(saccades_lengths_list)

        else:
            saccades_lengths_list_mean =0
            saccades_lengths_list_median=0

        if len(saccades_lengths_list)>1:
            saccades_lengths_list_SD = stdev (saccades_lengths_list)
            saccades_lengths_list_IQR = np.percentile(saccades_lengths_list, 75) - np.percentile(saccades_lengths_list, 25)
        else:
            saccades_lengths_list_SD=0
            saccades_lengths_list_IQR=0


        saccades_length_mean[item_id] = saccades_lengths_list_mean
        saccades_length_SD[item_id] = saccades_lengths_list_SD
        saccades_length_median[item_id] = saccades_lengths_list_median
        saccades_length_IQR[item_id] = saccades_lengths_list_IQR

        # saccades_durations # TODO: add mean, etd (done)
        list_with_saccades_durations = [saccade[2] for saccade in filtered_saccades_all]

        if len(list_with_saccades_durations) > 0:
            list_with_saccades_durations_mean = mean(list_with_saccades_durations)
            list_with_saccades_durations_median = np.median(list_with_saccades_durations)

        else:
            list_with_saccades_durations_mean = 0
            list_with_saccades_durations_median = 0


        if len (list_with_saccades_durations)>1:
            list_with_saccades_durations_SD = stdev(list_with_saccades_durations)
            list_with_saccades_durations_IQR = np.percentile(list_with_saccades_durations, 75) - np.percentile(list_with_saccades_durations, 25)

        else:
            list_with_saccades_durations_SD = 0
            list_with_saccades_durations_IQR = 0

        saccade_duration_SD[item_id] = list_with_saccades_durations_SD
        saccade_duration_mean[item_id] = list_with_saccades_durations_mean
        saccade_duration_median[item_id] = list_with_saccades_durations_median
        saccade_duration_IQR[item_id] = list_with_saccades_durations_IQR

        #saccade durations normalised by the whole reading time
        list_with_normalized_saccades = [saccade[2] / item_reading_duration for saccade in filtered_saccades_all ]


        if len (list_with_normalized_saccades)>0:
            list_with_normalized_saccades_mean =mean(list_with_normalized_saccades)
            list_with_normalized_saccades_median = np.median(list_with_normalized_saccades)
        else:
            list_with_normalized_saccades_mean = 0
            list_with_normalized_saccades_median =0

        if len (list_with_normalized_saccades)>1:
            list_with_normalized_saccades_SD = stdev(list_with_normalized_saccades)
            list_with_normalized_saccades_IQR = np.percentile(list_with_normalized_saccades, 75) - np.percentile(
            list_with_normalized_saccades, 25)
        else:
            list_with_normalized_saccades_SD = 0
            list_with_normalized_saccades_IQR = 0

        normalized_saccade_durations_means[item_id]= list_with_normalized_saccades_mean
        normalized_saccade_durations_SD[item_id] = list_with_normalized_saccades_SD
        normalized_saccade_durations_median[item_id] = list_with_normalized_saccades_median
        normalized_saccade_durations_IQR[item_id] = list_with_normalized_saccades_IQR

        #TOTAL NUMBER OF SACCADES: ##TODO: fixed
        total_number_of_saccades = len(filtered_saccades_all)
        # print (total_number_of_saccades)

        #  SACCADIC RATE:
        saccadic_rate_dict[item_id] = total_number_of_saccades/item_reading_duration
        # print (total_number_of_saccades/item_reading_duration)

        # Extract saccades (outcoming and incoming)
        saccades = item_df[saccade_columns].values.flatten()
        saccades_list = [saccade for saccade in saccades if pd.notna(saccade)]

        # Convert string representations of tuples to actual tuples
        saccades_list_for_set = [ast.literal_eval(saccade) for saccade in saccades_list]

        # Convert any lists within the tuples to tuples
        saccades_list_for_set = [convert_inner_lists_to_tuples(saccade) for saccade in saccades_list_for_set]

        #  convert  to a set
        filtered_saccades = set(saccades_list_for_set)

        #back to list
        saccades_list_unique= list(filtered_saccades)

        #sort the list (by the onset time)
        saccades_list_sorted = sorted(saccades_list_unique, key=lambda x: x[0])


        # Count the number of backtracks
        number_of_backtracks = 0
        for i in range(1, len(saccades_list_sorted)):
            if (saccades_list_sorted[i - 1][-1] > 0 and saccades_list_sorted[i][-1] < 0) or (
                    saccades_list_sorted[i - 1][-1] < 0 and saccades_list_sorted[i][-1] > 0):
                number_of_backtracks += 1

        # Remove NaN values and convert to a set of unique saccades where the 5th element is negative
        unique_saccade_list_regressions = set(saccade for saccade in saccades if
                                  pd.notna(saccade) and isinstance(eval(saccade), tuple) and len(eval(saccade)) >= 5 and
                                  eval(saccade)[5] < 0)
        unique_saccade_list_forward = set(saccade for saccade in saccades if
                                              pd.notna(saccade) and isinstance(eval(saccade), tuple) and len(
                                                  eval(saccade)) >= 5 and
                                              eval(saccade)[5] > 0)


        # Print the unique saccade list (for debugging purposes)
        # print(unique_saccade_list)

        #Normalize the number of backtracks by the length of the sentence
        numbers_of_backtracks_dict[item_id] = number_of_backtracks / sentence_length

        # Count the number of regressions and divide by the number of words for normalisation
        number_of_regressions = len(unique_saccade_list_regressions)/sentence_length
        numbers_of_regressions_dict[item_id] = number_of_regressions


        #Count number of forward saccades and divide by the number of words for normalisation
        numbers_of_forward_saccades= len(unique_saccade_list_forward)/sentence_length
        numbers_of_forward_saccades_dict[item_id] = numbers_of_forward_saccades

        total_number_incoming_outcoming_saccades= numbers_of_forward_saccades+number_of_regressions

        if total_number_incoming_outcoming_saccades>0:
            regressions_rate= number_of_regressions/total_number_incoming_outcoming_saccades
        else:
            regressions_rate =0

        ##REGRESSIONS RATE
        regressions_rate_dict[item_id]= regressions_rate

        #Normalized Incoming/Outcoming Regression Count Mean/SD

        # incom/outcom regressions for each word
        incoming_regressions_count_norm_list = []
        outcoming_regressions_count_norm_list = []
        incoming_regressions_count_list = []
        outcoming_regressions_count_list =[]

        # Define the saccade columns
        incoming_saccade_columns = [col for col in item_df.columns if col.startswith('incoming saccade')]
        outcoming_saccade_columns = [col for col in item_df.columns if col.startswith('outcoming saccade')]

        # Iterate over each row in the DataFrame
        for idx, row in item_df.iterrows():
            number_of_incom_regressions = 0
            number_of_outcom_regressions = 0

            # Check incoming saccades
            if row['number_of_incoming_saccades'] != 0:
                for col in incoming_saccade_columns:
                    if pd.notna(row[col]) and row[col] != '':
                        saccade = ast.literal_eval(row[col])
                        if saccade[5] < 0:
                            number_of_incom_regressions += 1

            # Check outgoing saccades
            if row['number_of_outcoming_saccades'] != 0:
                for col in outcoming_saccade_columns:
                    if pd.notna(row[col]) and row[col] != '':
                        saccade = ast.literal_eval(row[col])
                        if saccade[5] < 0:
                            number_of_outcom_regressions += 1


            #normalize by the number of regressions

            if len(unique_saccade_list_regressions)>0:
                number_of_incom_regressions_norm = number_of_incom_regressions/len(unique_saccade_list_regressions) #number of regressions in the sentence

                number_of_incom_regressions = number_of_incom_regressions
            else:
                number_of_incom_regressions_norm = 0
                number_of_incom_regressions = 0

            if len(unique_saccade_list_forward) > 0:
                number_of_outcom_regressions_norm = number_of_outcom_regressions/len(unique_saccade_list_forward) # number of progressive saccades in the sentence
                number_of_outcom_regressions = number_of_outcom_regressions
            else:
                number_of_outcom_regressions_norm = 0
                number_of_outcom_regressions = 0

            incoming_regressions_count_norm_list.append (number_of_incom_regressions_norm)
            outcoming_regressions_count_norm_list.append(number_of_outcom_regressions_norm)
            incoming_regressions_count_list.append(number_of_incom_regressions)
            outcoming_regressions_count_list.append(number_of_outcom_regressions)




        # Normalized by total number of incom regres. Incoming Regression Count Mean/SD
        normalised_incom_regr_count_mean[item_id] = mean(incoming_regressions_count_norm_list)
        normalised_incom_regr_count_SD[item_id] = stdev(incoming_regressions_count_norm_list)
        # normalised_incom_regr_count_median[item_id] = np.median(incoming_regressions_count_norm_list)
        normalised_incom_regr_count_IQR[item_id] = np.percentile(incoming_regressions_count_norm_list,75)- np.percentile(incoming_regressions_count_norm_list,25)

        # print (outcoming_regressions_count_norm_list)

        # Normalized by total numb of outcom regressions Outcoming Regression Count Mean/SD
        normalised_outcom_regr_count_mean[item_id] = mean(outcoming_regressions_count_norm_list)
        normalised_outcom_regr_count_SD[item_id] = stdev(outcoming_regressions_count_norm_list)
        # normalised_outcom_regr_count_median[item_id] = np.median(outcoming_regressions_count_norm_list)
        normalised_outcom_regr_count_IQR[item_id] = np.percentile(outcoming_regressions_count_norm_list,75) - np.percentile(outcoming_regressions_count_norm_list, 25)

        # mean, SD, IQR, median number of incom/outcome regressions
        if len(incoming_regressions_count_list) > 0:
            # print (incoming_regressions_count_list)

            incom_regr_count_mean[item_id] = mean(incoming_regressions_count_list)
            incom_regr_count_median[item_id] = np.median(incoming_regressions_count_list)
            incom_regr_count_SD[item_id] = stdev(incoming_regressions_count_list) if len(
                incoming_regressions_count_list) > 1 else 0
            incom_regr_count_IQR[item_id] = np.percentile(incoming_regressions_count_list, 75) - np.percentile(
                incoming_regressions_count_list, 25)
        else:
            incom_regr_count_mean[item_id] = 0
            incom_regr_count_median[item_id] = 0
            incom_regr_count_SD[item_id] = 0
            incom_regr_count_IQR[item_id] = 0

        if len(outcoming_regressions_count_list) > 0:
            outcom_regr_count_mean[item_id] = mean(outcoming_regressions_count_list)
            outcom_regr_count_median[item_id] = np.median(outcoming_regressions_count_list)
            outcom_regr_count_SD[item_id] = stdev(outcoming_regressions_count_list) if len(
                outcoming_regressions_count_list) > 1 else 0
            outcom_regr_count_IQR[item_id] = np.percentile(outcoming_regressions_count_list, 75) - np.percentile(outcoming_regressions_count_list, 25)
        else:
            outcom_regr_count_mean[item_id] = 0
            outcom_regr_count_median[item_id] = 0
            outcom_regr_count_SD[item_id] = 0
            outcom_regr_count_IQR[item_id] = 0


    # print (numbers_of_forward_saccades_dict)

    #data with all the saccade-related measures computed
    """the index method will correctly handle the different orders of the keys in the dictionaries. 
    Each dictionary is converted to a DataFrame with the item IDs as the index,
     and then these DataFrames are concatenated along the columns, ensuring that the item IDs are aligned correctly."""

    # Create a DataFrame for each dictionary
    dataframes = {
        'numbers_of_regressions': pd.DataFrame.from_dict(numbers_of_regressions_dict, orient='index',
                                                         columns=['numbers_of_regressions']),

        'numbers_of_forward_saccades': pd.DataFrame.from_dict(numbers_of_forward_saccades_dict, orient='index',
                                                              columns=['numbers_of_forward_saccades']),
        'numbers_of_backtracks': pd.DataFrame.from_dict(numbers_of_backtracks_dict, orient='index',
                                                        columns=['numbers_of_backtracks']),
        'saccadic_rate': pd.DataFrame.from_dict(saccadic_rate_dict, orient='index', columns=['saccadic_rate']),



        ##Normalized by the number of saccades
        'normalized_saccade_durations_means': pd.DataFrame.from_dict(normalized_saccade_durations_means, orient='index',
                                                                     columns=['normalized_saccade_durations_means']),
        'normalized_saccade_durations_SD': pd.DataFrame.from_dict(normalized_saccade_durations_SD, orient='index',
                                                                  columns=['normalized_saccade_durations_SD']),
        'normalized_saccade_durations_median': pd.DataFrame.from_dict(normalized_saccade_durations_median, orient='index',
                                                                  columns=['normalized_saccade_durations_median']),
        'normalized_saccade_durations_IQR': pd.DataFrame.from_dict(normalized_saccade_durations_IQR, orient='index',
                                                                  columns=['normalized_saccade_durations_IQR']),


        'saccade_duration_SD': pd.DataFrame.from_dict(saccade_duration_SD, orient='index',
                                                      columns=['saccade_duration_SD']),
        'saccade_duration_mean': pd.DataFrame.from_dict(saccade_duration_mean, orient='index',
                                                      columns=['saccade_duration_mean']),
        'saccade_duration_median': pd.DataFrame.from_dict(saccade_duration_median, orient='index',
                                                      columns=['saccade_duration_median']),
        'saccade_duration_IQR': pd.DataFrame.from_dict(saccade_duration_IQR, orient='index',
                                                      columns=['saccade_duration_IQR']),

        'regressions_rate': pd.DataFrame.from_dict(regressions_rate_dict, orient='index', columns=['regressions_rate']),

        # TODO: add median, IQR
        #Normalized by the number of incom/outcoming regressions
        'normalised_incom_regr_count_mean': pd.DataFrame.from_dict(normalised_incom_regr_count_mean, orient='index',
                                                                   columns=['normalised_incom_regr_count_mean']),
        'normalised_incom_regr_count_SD': pd.DataFrame.from_dict(normalised_incom_regr_count_SD, orient='index',
                                                                 columns=['normalised_incom_regr_count_SD']),
        'normalised_incom_regr_count_IQR': pd.DataFrame.from_dict(normalised_incom_regr_count_IQR, orient='index',

                                                                 columns=['normalised_incom_regr_count_IQR']),
        # Normalized by the number of incom/outcoming regressions
        # TODO: add median, IQR
        'normalised_outcom_regr_count_mean': pd.DataFrame.from_dict(normalised_outcom_regr_count_mean, orient='index',
                                                                    columns=['normalised_outcom_regr_count_mean']),
        'normalised_outcom_regr_count_SD': pd.DataFrame.from_dict(normalised_outcom_regr_count_SD, orient='index',
                                                                  columns=['normalised_outcom_regr_count_SD']),
        'normalised_outcom_regr_count_IQR': pd.DataFrame.from_dict(normalised_outcom_regr_count_IQR, orient='index',
                                                                  columns=['normalised_outcom_regr_count_IQR']),

        'incom_regr_count_mean': pd.DataFrame.from_dict(incom_regr_count_mean, orient='index',
                                                                   columns=['incom_regr_count_mean']),
        'incom_regr_count_median': pd.DataFrame.from_dict(incom_regr_count_median, orient='index',
                                                        columns=['incom_regr_count_median']),
        'incom_regr_count_SD': pd.DataFrame.from_dict(incom_regr_count_SD, orient='index',
                                                        columns=['incom_regr_count_SD']),
        'incom_regr_count_IQR': pd.DataFrame.from_dict(incom_regr_count_IQR, orient='index',
                                                      columns=['incom_regr_count_IQR']),

        #DataFrames for outcoming regression counts
        'outcom_regr_count_mean': pd.DataFrame.from_dict(outcom_regr_count_mean, orient='index',
                                                         columns=['outcom_regr_count_mean']),
        'outcom_regr_count_median': pd.DataFrame.from_dict(outcom_regr_count_median, orient='index',
                                                           columns=['outcom_regr_count_median']),
        'outcom_regr_count_SD': pd.DataFrame.from_dict(outcom_regr_count_SD, orient='index',
                                                       columns=['outcom_regr_count_SD']),
        'outcom_regr_count_IQR': pd.DataFrame.from_dict(outcom_regr_count_IQR, orient='index',
                                                        columns=['outcom_regr_count_IQR']),


        'saccades_length_mean': pd.DataFrame.from_dict(saccades_length_mean, orient='index',
                                                       columns=['saccades_length_mean']),
        'saccades_length_SD': pd.DataFrame.from_dict(saccades_length_SD, orient='index',
                                                     columns=['saccades_length_SD']),
        'saccades_length_median': pd.DataFrame.from_dict(saccades_length_median, orient='index',
                                                       columns=['saccades_length_median']),
        'saccades_length_IQR': pd.DataFrame.from_dict(saccades_length_IQR, orient='index',
                                                     columns=['saccades_length_IQR']),


        'reading_durations': pd.DataFrame.from_dict(reading_durations_dict, orient='index',
                                                    columns=['reading_durations'])
    }

    # Concatenate DataFrames
    df_saccade_measures = pd.concat(dataframes.values(), axis=1)

    # Reset index to turn the index into a column
    df_saccade_measures.reset_index(inplace=True)

    # Rename the index column to 'item_id'
    df_saccade_measures.rename(columns={'index': 'item_id'}, inplace=True)

    return df_saccade_measures

def merge_dataframes (df1, df2):

    # merge fixations/saccades measures on 'item_id'
    merged_df = pd.merge(df1, df2, on='item_id', how='outer')

    return merged_df

# if events datafile ends with even - 2 counterbalance
# if events datafile ends with odd - 1 counterbalance

# repository_with_datafiles =

length_of_the_dataset = 41


#files with word level coordinates
word_coordinates_datafile_1='df_with_word_coordinates_ranges_counterbalance_1.csv'
word_coordinates_datafile_2='df_with_word_coordinates_ranges_counterbalance_2.csv'
raw_data_directory = r'Filtered COLA all'
events_files_directory = r'COLA events data'


# Function to extract the first numeric sequence from a filename
def extract_number(filename):
    match = re.search(r'(\d+)', filename)
    return int(match.group(1)) if match else None


# Collect all dataset numbers from both directories
dataset_numbers = set()

# Process raw data files
raw_data_files = {}

for raw_filename in os.listdir(raw_data_directory):
    if raw_filename.endswith('.csv') and 'NaN_deleted_ET_020' in raw_filename:  # Only consider CSV files #TODO: change
    # if raw_filename.endswith('.csv'):
        dataset_number = extract_number(raw_filename)
        # if dataset_number is not None:
        if dataset_number is not None and dataset_number == 20: #TODO: change
            raw_data_files[dataset_number] = os.path.join(raw_data_directory, raw_filename)
            dataset_numbers.add(dataset_number)
        else:
            print(f'The raw file {raw_filename} was not found')
    # else:
        # print(f'The file {raw_filename} does not match the criteria')

# print (raw_data_files)

# Process events files
events_files = {}
for events_filename in os.listdir(events_files_directory):
    if (events_filename.endswith('.csv') and events_filename == 'event_dataframe_with_locations_20.csv') :

     # if events_filename.endswith('.csv'):
        dataset_number = extract_number(events_filename)
        if dataset_number is not None:
        # if dataset_number is not None and dataset_number ==40:
            events_files[dataset_number] = os.path.join(events_files_directory, events_filename)
            dataset_numbers.add(dataset_number)
        else:
            print ('The events file was not found')

print (dataset_numbers)

#directory with all the corrected fixations files
file_fix_reports_directory = r'correction vertical drift'
existing_files = set(os.listdir(file_fix_reports_directory))


# Iterate over dataset numbers and match files
for dataset_number in tqdm(sorted(dataset_numbers), desc= 'Processing datasets'):

    file_with_raw_data = raw_data_files.get(dataset_number)

    if file_with_raw_data != None:
        print ('the file was found')
    else:
        print (f'the file with dataset number {dataset_number} was not found')

    events_data_file = events_files.get(dataset_number)

    #set the file with the coords ranges for the words
    word_coordinates_datafile = word_coordinates_datafile_2 if dataset_number % 2 == 0 else word_coordinates_datafile_1

    if dataset_number== 30:
        word_coordinates_datafile= word_coordinates_datafile_1
    elif dataset_number== 47:
        word_coordinates_datafile = word_coordinates_datafile_2

    try:
        # map events to the words
        df_words, df_events= fixations_to_words_mapping(events_data_file,word_coordinates_datafile)

        # Set options to display the full DataFrame
        pd.set_option('display.max_rows', None)  # Display all rows
        pd.set_option('display.max_columns', None)  # Display all columns
        pd.set_option('display.width', None)  # Adjust display width to avoid line breaks


        ###CORRECT VERTICAL DRIFT (add/delete fixations)
        ##TODO: add fixation index to the tuple (done)
        ##TODO: change the fixation order of the fixations that were already in the file(done)

        for item_id in range(1, 307):
            filename = f'reader{dataset_number}_{item_id}.justfix'
            file_fix_report = os.path.join(file_fix_reports_directory, filename)

            # verify if the file exists in the set of existing files
            if filename in existing_files:
                df_words = correct_vertical_drift(df_words, file_fix_report)

                # print (item_id)
            else:
                continue
        # df_words.to_csv('test_vertical_drift_correction.csv')

    ##COMPUTE THE MEASURES

        #basic fixations measures #TODO: uncoment
        df_with_fixations_measures = fixations_measures_computation(df_words)

        #additional measures: #TODO: uncoment
        df_with_fixations_measures = calculate_second_pass_duration(df_with_fixations_measures)
        df_with_word_level_fixations_measures = calculate_go_past_time(df_with_fixations_measures)

        #TODO: exclude when computing fixations/saccades files
        # TODO: uncoment
        #word level fixations measures
        df_with_sentence_level_fixations_measures =sentence_level_fixation_measures(df_with_word_level_fixations_measures,file_with_raw_data) ##TODO #TODO: UNCOMMENT

        #word level saccades measures
        df_with_measures = saccades_mapping_measures_computation(df_words, df_events) ##TODO #TODO: UNCOMMENT

        # save df_words with the updated fixation data


        ##SAVE THE WORD LEVEL MEASURES
        # Define the file name and path
        file_name = f'raw_measures_for_features{dataset_number}.csv'
        directory_path = r'COLA fixations saccades'

        # Combine them to create the full file path
        full_path = f'{directory_path}\\{file_name}'

        df_with_word_level_fixations_saccades= df_with_measures ##TODO #TODO: UNCOMMENT

        # Save the DataFrame to the specified path
        df_with_word_level_fixations_saccades.to_csv(full_path, index=False)

        # TODO: uncoment
        df_saccade_measures=saccades_measures_computation(df_with_measures, file_with_raw_data)##TODO #TODO: UNCOMMENT

        #TODO: uncoment
        ##SAVE THE SENTENCE LEVEL MEASURES
        #sentence level fixations and saccades measures
        measures_dataframe_saccades_fixations = merge_dataframes(df_saccade_measures, df_with_sentence_level_fixations_measures)   ##TODO #TODO: UNCOMMENT

        # Define the file name and path
        file_name = f'final_measures_{dataset_number}.csv'
        directory_path = r'COLA final measures'

        # Combine them to create the full file path
        full_path = f'{directory_path}\\{file_name}'

        # Save the DataFrame to the specified path #TODO: uncoment
        measures_dataframe_saccades_fixations.to_csv(full_path, index=False)    ##TODO #TODO: UNCOMMENT


    # except KeyError:
    #     print (f'KeyError, the file {dataset_number} was not processed')
    # except ValueError:
    #     print (f'ValueError, the file {dataset_number} was not processed')

    except IndexError:
        print (f'IndexError, the file {dataset_number} was not processed')





# df_with_measures = pd.read_csv('final_measures_test_faster.csv')
# df_with_measures.to_csv('final_measures_test_faster.csv', index=False)
# df_with_measures.to_csv('final_measures_1.csv', index=False)
# df_with_word_level_fixations_measures.to_csv('final_measures_test_faster.csv', index=False)