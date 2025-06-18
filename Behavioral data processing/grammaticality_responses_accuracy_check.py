import pandas as pd
import os


def grammaticality_accuracy_check (file_path):

    """this function iterates over the results file and computes the ratio of correctly
    answered grammatical acceptability questions, gives the item_ids/trials where the incorrect answers were given"""

    file = open (file_path, 'r')

    content_dataframe = pd.read_csv(file_path, sep='\t', skiprows=[1,2,3])


    #check if all responses are correct
    if (content_dataframe['Response_accuracy_gram'].isin(['Correct']).all()):
        print ('all the responses are correct')
        incorrect_gram_condition = []

        #the score based on which the data is included/excluded
        score = 100
    else:
        incorrect_gram_condition = ~(content_dataframe['Response_accuracy_gram'].isin(['Correct']))

        # the part of the dataframe where the comprehension question answers are incorrect
        incorrect_gram_df = content_dataframe[incorrect_gram_condition]

        #trial and item id of the sentences for which the incorrect CQ answers are given
        incorrect_gram_item_trial = content_dataframe.loc[incorrect_gram_condition, ['Trial_Index_', 'item_id']]
        score = 100-((len(incorrect_gram_item_trial)*100)/len(content_dataframe['Response_accuracy_gram']))

    if score< 69:
        message = 'The grammaticality acceptability score is low, please exclude the participant`s data'
    else:
        message = 'The grammaticality acceptability score is high, please keep the participant`s data'

    Session_Name_ = content_dataframe['Session_Name_'].unique()[0]


    return Session_Name_, score,incorrect_gram_item_trial, message


def process_folder(folder_path):

    """this function iterates over the directory with the result files
    and creates a dataframe with the scores for all the sessions"""

    results = []

    #iterates over the folders
    for session_folder in os.listdir(folder_path):
        session_folder_path = os.path.join(folder_path, session_folder)

        # if this directory exists -> get the result file
        if os.path.isdir(session_folder_path):
            results_file_path = os.path.join(session_folder_path, 'RESULTS_FILE.txt')

            # if the results file is there-> apply the comprehension score check
            if os.path.exists(results_file_path):
                session_name, score, incorrect_items, message = grammaticality_accuracy_check(results_file_path)

                # store the results in a dictionary
                results.append({
                    'Session_Name': session_name,
                    'Score': score,
                    'Incorrect_Items': incorrect_items.to_dict('records'),
                    'Message': message
                })

    # create a dataframe with the results
    results_df = pd.DataFrame(results)

    mean= results_df['Score'].mean()

    print (mean)

    return results_df

#the folder with all the session folders
main_folder_path = r"COLA ET all"

results_df = process_folder(main_folder_path)

# print (results_df)

results_df.to_csv('grammaticality_score_checks.csv')