

#TODO: run 2 times (for each counterbalance list)

###THIS SCRIPT CREATES THE COORDINATES MAPPING FOR EACH OF THE WORDS IN THE ITEMS

#based on AOI coordinates datafile extracted from the dataviewer -> which contains the coordinates for each region of interest (character)
# and on the RESULTS_FILEs for each of the counterbalances -> used to extract the text for each item


import csv
import pandas as pd



def word_indexes_mapping(filename_text_itemids):

    """This function determines the starting and ending index of each word to further determine the coordinates for the beginning and end of each word"""

    #load the data
    df = pd.read_csv(filename_text_itemids, sep = '\t')  # adjust the file path and separator as necessary


    number_of_practice_trials = 3  # adjust the number fo practice trials that will not be considered in the analysis
    experimental_rows = df.iloc[number_of_practice_trials::]


    #create a new DataFrame with the 'text' column and the item_id column from these rows
    df_with_sentence_itemid = experimental_rows[['text', 'item_id']].reset_index(drop=True)

    # print (df_with_sentence_itemid)

    #create a dictionary with the words from the sentences
    words_list = []

    #make the general mapping list where the dictinary for each of the sentences will be inserted
    general_mapping_list = []


    for sentence, item_id in zip(df_with_sentence_itemid['text'], df_with_sentence_itemid['item_id']):

        sentence_mapping_dictionary = {}  #the coordinates will be mapped for each separate sentence in this dictionary

        words = sentence.split(' ') #the sentence is being split into separate words

        start_end_indexes = []

        for indx, word in enumerate(words):
            word_index = indx+1             #the index of the character which starts the word (enumeration starts from 0)
            word_length = len(word)

            if word_index == 1:             #if this is the first word in the sentence the starting index is the index of the first character of the sentence (1)
                starting_index = 1
                ending_index = starting_index+word_length-1    #ending index of the word
                start_end_indexes.append([starting_index,ending_index])        #append these 2 indexes to the list
                sentence_mapping_dictionary[(word,word_index)] = [starting_index,ending_index]   #each word from the sentence is appended to the dictionary, the word and it's index are the key, starting and ending index are the value

            elif word_index != 1:          #if it is not the first word in the sentence its staring index equals the ending index of the previous word+1
                starting_index = start_end_indexes[word_index-2][1]+1
                ending_index = starting_index + word_length-1
                start_end_indexes.append([starting_index, ending_index])
                sentence_mapping_dictionary[(word,word_index)] = [starting_index, ending_index]

        general_mapping_list.append((item_id, sentence_mapping_dictionary))  #append the tuple with the item_id and the dictionary with the sentence to the general list where all the sentences and the indexes of each word are stored

    return(general_mapping_list)

def words_coordinates_mapping(filename_AOI_file, general_mapping_list):

    """This function maps each word to its starting and ending coordinates"""

    #loading the dataframe with the indexes for each word
    df_with_indexes = pd.read_csv(filename_AOI_file)
    dictionary_with_word_coordinates = {}

    for item_id, dictionary in (general_mapping_list):


        relevant_df = df_with_indexes[df_with_indexes['item_id'] == item_id]

        sentence_word_coordinates_level_list =[]

        dictionary_with_word_coordinates[item_id] = sentence_word_coordinates_level_list

        for indexed_word in dictionary:

            coordinates_list = []

            coordinates_list.append(indexed_word[0])

            starting_index = dictionary[indexed_word][0]
            ending_index = dictionary[indexed_word][1]

            if not relevant_df[relevant_df['IA_ID'] == starting_index].empty:
                relevant_row_starting_index = relevant_df[relevant_df['IA_ID'] == starting_index].iloc[0]

            if not relevant_df[relevant_df['IA_ID'] == ending_index].empty:
                relevant_row_ending_index = relevant_df[relevant_df['IA_ID'] == ending_index].iloc[0]

            x_left_coordinate_start = relevant_row_starting_index['IA_LEFT']
            x_right_coordinate_start = relevant_row_starting_index['IA_RIGHT']
            y_bottom_coordinate_start = relevant_row_starting_index['IA_BOTTOM']
            y_top_coordinate_start = relevant_row_starting_index['IA_TOP']

            x_left_coordinate_end = relevant_row_ending_index['IA_LEFT']
            x_right_coordinate_end = relevant_row_ending_index['IA_RIGHT']
            y_bottom_coordinate_end = relevant_row_ending_index['IA_BOTTOM']
            y_top_coordinate_end = relevant_row_ending_index['IA_TOP']

            start_coordinates = (x_left_coordinate_start,x_right_coordinate_start,y_bottom_coordinate_start, y_top_coordinate_start)
            end_coordinates = (x_left_coordinate_end, x_right_coordinate_end, y_bottom_coordinate_end, y_top_coordinate_end)

            coordinates_list.append(start_coordinates)
            coordinates_list.append(end_coordinates)

            # print (coordinates_list)
            sentence_word_coordinates_level_list.append(coordinates_list)

    return (dictionary_with_word_coordinates)


# print(dictionary_with_word_coordinates)

def word_coordinates_final (dictionary_with_word_coordinates):
    """this function builds a dataframe with each word in the stimulus and its coordinates"""

    # transform this dictionary into dataframe:
    columns = ['item_id', 'word_number', 'word', 'x_coordinates_range', 'y_coordinates_range']
    df_with_word_coordinates_ranges = pd.DataFrame(columns=columns)

    # Process dictionary and build a list of new rows
    rows = []
    for item_id, words in dictionary_with_word_coordinates.items():
        for idx, word_info in enumerate(words):
            word = word_info[0]
            x_start, x_end, y_bottom_start, y_top_start = word_info[1]
            x_end_end, x_right_end, y_bottom_end, y_top_end = word_info[2]
            x_coordinates = (x_start, x_right_end)
            y_coordinates = (y_top_end, y_bottom_start)
            rows.append({
                'item_id': item_id,
                'word_number': idx + 1,
                'word': word,
                'x_coordinates_range': x_coordinates,
                'y_coordinates_range': y_coordinates
            })

    # Convert the list of dictionaries to a DataFrame and concatenate it with the existing DataFrame
    new_df = pd.DataFrame(rows, columns=columns)
    df_with_word_coordinates_ranges = pd.concat([df_with_word_coordinates_ranges, new_df], ignore_index=True)

    return (df_with_word_coordinates_ranges)
    # print(df_with_word_coordinates_ranges)

filename_text_itemids = 'RESULTS_FILE_counterbalance_2.txt' #a results file with the sentences and the item ids
filename_AOI_file = 'AOI_coordinates_counterbalance_2.csv'   #coordinates of each area of interest(character) in the stimulus


general_mapping_list = (word_indexes_mapping(filename_text_itemids))
dictionary_with_word_coordinates = words_coordinates_mapping(filename_AOI_file, general_mapping_list)
df_with_word_coordinates_ranges = word_coordinates_final (dictionary_with_word_coordinates)
df_with_word_coordinates_ranges.to_csv('df_with_word_coordinates_ranges_counterbalance_2.csv', index=False)






