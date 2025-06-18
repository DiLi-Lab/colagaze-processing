### this script takes the raw ET data and returns the events, with their locations, onset and offset times, processing is done for each session/participants individually
#the result is saved into events dataframe for each session


import pymovements as pm
import polars as pl
import pandas as pd
import os
import re
from tqdm import tqdm



def dataset_definition(root_directory):

    #Experiment parameters:
    experiment = pm.gaze.Experiment(
        screen_width_px=1280, #corrected
        screen_height_px=1024,
        screen_width_cm=54.37, #corrected
        screen_height_cm=30.26, #corrected
        distance_cm=60, #corrected (screen to eye distance)
        origin='upper left',
        sampling_rate=2000,
    )


    #names of the columns in the dataset
    item_id = ['item_id']
    trial_columns = ['TRIAL_INDEX']
    time_column = 'TIMESTAMP'
    pixel_columns = ['LEFT_GAZE_X', 'LEFT_GAZE_Y'] #TODO: change
    # pixel_columns = ['RIGHT_GAZE_X', 'RIGHT_GAZE_Y']
    # velocity_columns = ['RIGHT_VELOCITY_X', 'RIGHT_VELOCITY_Y']
    # position_columns = ['deg_position_X', 'deg_position_Y']
    time_unit = 'ms'
    # filename_format = r'NaN_deleted_ET_\d+.csv' #TODO: change
    filename_format = r'NaN_deleted_ET_026.csv'
    custom_read_kwargs = {
        'separator': ',',
        # 'dtypes': {'RIGHT_GAZE_X': pl.Float64, 'RIGHT_GAZE_Y': pl.Float64, 'RIGHT_PUPIL_SIZE':pl.Float64,
        #            'RIGHT_VELOCITY_X': pl.Float32, 'RIGHT_VELOCITY_Y': pl.Float32, 'deg_position_X': pl.Float32,
        #            'deg_position_Y': pl.Float32},
        'dtypes': {'LEFT_GAZE_X': pl.Float64, 'LEFT_GAZE_Y': pl.Float64, 'LEFT_PUPIL_SIZE': pl.Float64,
                   'LEFT_VELOCITY_X': pl.Float32, 'LEFT_VELOCITY_Y': pl.Float32, 'deg_position_X': pl.Float32,
                   'deg_position_Y': pl.Float32},
    }


    dataset_definition = pm.DatasetDefinition(

        name='Filtered COLA all',   #the name of the dataset    
        experiment=experiment, #experiment definition data type = Experiment
        filename_format=filename_format, # regex which will be matched before trying to load the file  #data type = string
        custom_read_kwargs=custom_read_kwargs,  # arguments passed to the file reading function, for example sets a separator for a csv reading function
        trial_columns = trial_columns,  #The name of the trial columns in the input data frame
        time_column=time_column, #The name of the timestamp column in the input data frame
        time_unit=time_unit, #The unit of the timestamps in the timestamp column in the input data frame.
        pixel_columns=pixel_columns,

        # position_columns=position_columns,  # position in degrees of visual angle
        # velocity_columns= velocity_columns #velocity for x and y
        # position_columns: list[str] The name of the dva(degrees of visual angle) position columns in the input data frame. These columns will be nested into the column ``position``.
    )

    #path to the dataset
    dataset_paths = pm.DatasetPaths(
        root= root_directory,
        raw='',
    )

    dataset = pm.Dataset(
        definition=dataset_definition,
        path=dataset_paths, )

    #load the dataset
    dataset.load()

    return dataset


def convert_to_degr_vel(dataset):

    #converting the coordinates in pixels into degrees of visual angle
    dataset.pix2deg()

    #converting positions to velocities (the filter smooths the data, the degree of polynomial is 2/3 not to fit the noise, yet to preserve important signal)
    #window length is chosen as 5-10% of the datapoint (for each item)

    dataset.pos2vel(method='savitzky_golay', degree=2, window_length=17)

    return dataset


def events_detection (dataset):

    #EVENTS DETECTION:

    #fixations (saved into events dataframes) #dur: 60-100 , max_vel_thr = 10-50 ( thresh. range is from Oxford ET book )
    dataset.detect_events('ivt', minimum_duration=60, velocity_threshold=45, name='fixation.ivt')

    # saccades: #dur: 20-50 ms (default: 6)
    dataset.detect_events('microsaccades', minimum_duration=20,threshold='engbert2015', name= 'saccade')

    return dataset


def fixation_saccades_coordinates_detection (events_dataframe_polars, coordinates_dataframe_pandas):

    """The function collects all coordinates within the time interval of each event """

    # find the positions of the events, for fixations those will be mean position of the eye between onset and offset of the event
    event_dataframe_pandas = events_dataframe_polars.to_pandas()

    # print (event_dataframe_pandas)
    # print (coordinates_dataframe_pandas)


    # Extract the value of RECORDING_SESSION_LABEL
    recording_session_label = coordinates_dataframe_pandas.iloc[0, 0]

    # coordinates_dataframe_pandas = coordinates_dataframe_pandas #dataframe with coordinates for the word-level interest areas

    #if the columns are not in the dataframe yet -> initialize them
    if 'position' not in event_dataframe_pandas.columns:
        event_dataframe_pandas['position'] = [[] for _ in range(len(event_dataframe_pandas))]
    if 'item_id' not in event_dataframe_pandas.columns:
        event_dataframe_pandas['item_id'] = [[] for _ in range(len(event_dataframe_pandas))]

    # iterate over each row in event_dataframe and extract onset and offset
    for index2, row2 in event_dataframe_pandas.iterrows():
        onset, offset = row2['onset'], row2['offset']
        # print (onset, offset)


        # filter coordinates_dataframe for rows where TIMESTAMP falls within the interval [onset, offset]
        mask = (coordinates_dataframe_pandas['TIMESTAMP'] >= onset) & (coordinates_dataframe_pandas['TIMESTAMP'] <= offset)
        filtered_coordinates_dataframe = coordinates_dataframe_pandas.loc[mask]

        # print(f"Processing event index {index2} with onset {onset} and offset {offset}")
        # print(f"Filtered {len(filtered_coordinates_dataframe)} coordinates within the time interval.")

        # iterate over the filtered rows of coordinates_dataframe and append the coordinates to event_dataframe_pandas's 'position'
        for index1, row1 in filtered_coordinates_dataframe.iterrows():
            # coord = (row1['RIGHT_GAZE_X'], row1['RIGHT_GAZE_Y']) #TODO: change
            coord = (row1['LEFT_GAZE_X'], row1['LEFT_GAZE_Y'])
            # print (coord)
            event_dataframe_pandas.at[index2, 'position'].append(coord)

            # append the item_id to the 'item_id' list
            item_id = row1['item_id']
            event_dataframe_pandas.at[index2, 'item_id'].append(item_id)

        # add the item_id to the dataframe
        if event_dataframe_pandas.at[index2, 'item_id']:
            event_dataframe_pandas.at[index2, 'item_id'] = event_dataframe_pandas.at[index2, 'item_id'][0]

    return event_dataframe_pandas, recording_session_label


def add_events_location(events_df, position_column):
    """
    This function finds the location of the fixations (mean of all the coordinates) and
    onset/offset coordinates of fixations and saccades.

    Compute the mean location from a list of (x, y) tuples in each row of the dataframe
    and add these means as new columns 'mean_x' and 'mean_y' to the original dataframe.

    Parameters:
    - df: pandas DataFrame containing the events data
    - position_column: column name where each row consists of list of (x, y) tuples

    Returns:
    - df: pandas DataFrame with new columns 'mean_x' and 'mean_y', 'onset', 'offset' added
    """
    # calculate mean x and y by unpacking each tuple and averaging over the length of the list
    events_df['mean_x'] = events_df[position_column].apply(lambda coords: sum(x for x, y in coords) / len(coords))
    events_df['mean_y'] = events_df[position_column].apply(lambda coords: sum(y for x, y in coords) / len(coords))

    #calculate onset/offset x and y by taking the coordinates from the first and the last tuples
    events_df['onset_coord'] = events_df[position_column].apply(lambda coords: coords[0])
    events_df['offset_coord'] = events_df[position_column].apply(lambda coords: coords[-1])

    return events_df

def extract_list_with_coordinates_dataframes(dataset_directory):

    list_with_coordinates_dataframes = []

    # extract csv file from each session directory:
    for file in os.listdir(dataset_directory):
        pattern = re.compile(r'NaN_deleted_ET_026.csv')  #TODO: to change
        # pattern = re.compile(r'NaN_deleted_ET_\d+.csv')
        if pattern.match(file):
            file_with_coordinates = os.path.join(dataset_directory, file)
            dataframe_with_coordinates = pd.read_csv(file_with_coordinates)
            list_with_coordinates_dataframes.append(dataframe_with_coordinates)

    return list_with_coordinates_dataframes


#ET data directory
root_directory = r'COLA scripts' #for loading dataset to pymovements #TODO: change
dataset_directory = r'Filtered COLA all'  #for loading dataset as dataframes #TODO: change


raw_dataset = dataset_definition(root_directory)
# print (raw_dataset.gaze[0].frame)
dataset_with_pos_vel = convert_to_degr_vel(raw_dataset)
# print (dataset_with_pos_vel.gaze[0].frame)
dataset_events = events_detection(dataset_with_pos_vel)
# print (dataset_events.events[0].frame)

list_with_coordinates_dataframes = extract_list_with_coordinates_dataframes (dataset_directory)


for idx in tqdm(range(len(dataset_events.events)), desc="Processing events and coordinates dataframes"):
# for idx in tqdm(range(1), desc="Processing events and coordinates dataframes"):
    events_dataframe_polars = dataset_events.events[idx].frame
    coordinates_dataframe_pandas = list_with_coordinates_dataframes[idx]
    try:
        event_dataframe_with_coordinates, recording_session_label = fixation_saccades_coordinates_detection(events_dataframe_polars,
                                                                                   coordinates_dataframe_pandas)
        event_dataframe_with_locations = add_events_location(event_dataframe_with_coordinates, 'position')

        # the output directory and the file name
        output_directory = r'COLA events data' #TODO: change
        output_filename = f'event_dataframe_with_locations_{recording_session_label}.csv' #TODO: change

        # output path
        output_path = os.path.join(output_directory, output_filename)

        #cleanup the dataframe:
        # if in some files some rows that are corrupt after preprocessing-> delete those rows
        event_dataframe_with_locations = event_dataframe_with_locations[(event_dataframe_with_locations['TRIAL_INDEX'].apply(lambda x: isinstance(x, int))) &
                         (event_dataframe_with_locations['TRIAL_INDEX'] >= 1) &
                         (event_dataframe_with_locations['TRIAL_INDEX'] <= 158)]

        #df to the CSV file
        event_dataframe_with_locations.to_csv(output_path, index=False)
    except KeyError:
        print (f'KeyError encountered for {idx}, check if all the columns are in the dataset')









# #LOCATION DETECTION:
# #polars dataframe with the events:
# events_dataframe_polars = dataset.events[0].frame
# # print (events_dataframe_polars)


# to load the subset of the dataset into the memory:
# subset={'TRIAL_INDEX': [1,2]}


# print (dataset.gaze[0].frame)
# (dataset.gaze[0].frame) - first session
# (dataset.gaze[1].frame) - second session

# #to convert the dataset into the dataframe:
# # dataset_preprocessed = dataset.gaze[0].frame

#save the events detected (will be saved in the directory called events in feather format):
# dataset.save_events()


# #to see detected saccades and to see detected fixations:
#
# # print (dataset.events[0].frame.filter(pl.col('name') == 'fixation.ivt').tail(50))
# # print (dataset.events[0].frame.filter(pl.col('name') == 'saccade').head())


# #to save in an alternative directory (the datafile will have the same name as the initial file):
# # dataset.save_events(events_dirname='events_csv', extension='csv')