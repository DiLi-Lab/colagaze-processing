import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import savgol_filter
import ast



###VISUALISE FIXATIONS
def create_et_plots_fixations(text_coords_file, events_file, output_folder, saccades=False, raw_sample_plot =False, raw_sample_file=None ):
    # Function to create eye-tracking plots for each participant and item
    # input: text file with the text and coords for the text and the events file, where all the fixations (not only those mapped to the words appear)
    #optionaly plots saccades and raw data


    #the text coordinates and fixation data files
    text_data = pd.read_csv(text_coords_file)
    fixation_data = pd.read_csv(events_file)

    if raw_sample_plot:
        raw_sample_df = pd.read_csv(raw_sample_file)
        print (raw_sample_df)


    # get participant ID from the fixation file name
    participant_id = events_file.split('_')[-1].split('.')[0]


    fixation_data = fixation_data[fixation_data['name'] == 'fixation.ivt']
    grouped_text = text_data.groupby('item_id')

    grouped_fixations = fixation_data.groupby('item_id')

    # each part gets a separate file
    participant_folder = os.path.join(output_folder, f'participant_{participant_id}')
    os.makedirs(participant_folder, exist_ok=True)

    count=0
    for item_id, text_group in grouped_text:
        count+=1

        if item_id not in grouped_fixations.groups:
            continue
        else:
            print ('item_id in grouped_fixations.groups')


        # if item_id ==51:
        #     print ('The plot doesn\'t get generated for the 51th item')
        # else:
        #     continue
        try:

            #fixations for the current item_id
            fixations = grouped_fixations.get_group(item_id)


            #plot for this item
            fig, ax = plt.subplots(figsize=(12, 8))

            #plot the text with word boundaries
            for _, row in text_group.iterrows():
                word = row['word']
                x_start, x_end = map(float, row['x_coordinates_range'][1:-1].split(','))
                y_start, y_end = map(float, row['y_coordinates_range'][1:-1].split(','))
                ax.text((x_start + x_end) / 2, (y_start + y_end) / 2, word, fontsize=10, ha='center', va='center')
                ax.plot([x_start, x_end], [y_start, y_start], 'k-', linewidth=0.5)
                ax.plot([x_start, x_end], [y_end, y_end], 'k-', linewidth=0.5)
                ax.plot([x_start, x_start], [y_start, y_end], 'k-', linewidth=0.5)
                ax.plot([x_end, x_end], [y_start, y_end], 'k-', linewidth=0.5)

            #plot the fixations and connect them (optional)
            previous_fixation = None
            for _, fixation_row in fixations.iterrows():
                fix_x = fixation_row['mean_x']
                fix_y = fixation_row['mean_y']
                duration = fixation_row['duration']
                circle_radius = duration * 0.07

                # the fixation circle
                circle = plt.Circle((fix_x, fix_y), circle_radius, color='darkblue', alpha=0.5, fill=True, linewidth=1.5)
                ax.add_patch(circle)

                # saccade from the previous fixation (optional)
                if saccades:
                    if previous_fixation is not None:
                        prev_x, prev_y = previous_fixation
                        ax.plot([prev_x, fix_x], [prev_y, fix_y], color='blue', linewidth=1.5, linestyle='-')


                    previous_fixation = (fix_x, fix_y)
                else:
                    continue

            #plot raw samples (optional)
            if raw_sample_plot:
                relevant_df = raw_sample_df[raw_sample_df["item_id"] == item_id]

                #radius of each point
                point_radius = 0.007

                #columns with the coords from the raw data
                # points_x = relevant_df['RIGHT_GAZE_X']
                # points_y = relevant_df['RIGHT_GAZE_Y']

                points_x = relevant_df['LEFT_GAZE_X']
                points_y = relevant_df['LEFT_GAZE_Y']

                # size of the circles for each data point
                marker_size = (point_radius * plt.rcParams['figure.dpi']) ** 2

                #scatter to plot all the points at once
                ax.scatter(points_x, points_y, s=marker_size, color='darkgreen', alpha=0.5,
                           edgecolors='green', linewidths=0.3)

            #plot properties
            ax.set_title(f'Participant {participant_id}, Item {item_id} \n Events plot')
            ax.set_xlabel('X coordinate')
            ax.set_ylabel('Y coordinate')
            ax.set_aspect('equal')

            # explicitly set the axis limits
            ax.margins(0)
            ax.set_xlim(-30, 1320) ##TODO: adjust
            ax.set_ylim(0, 1000)

            # upper-left corner ->the origin
            ax.invert_yaxis()

            # save the plot to the participant's folder
            output_path = os.path.join(participant_folder, f'participant_{participant_id}_item_{item_id}.png')
            plt.savefig(output_path, bbox_inches='tight', dpi=300)
            plt.close(fig)

            print(f"Plot saved: {output_path}")
        except PermissionError:
            print (f'The plot for the {item_id} was not generated')
    print(count)


###function to convert coords in pixels into coords in degrees of visual angle
def pixels_to_degrees(pixels, screen_distance, screen_resolution, screen_physical_size):
    pixel_size_cm = screen_physical_size / screen_resolution
    return np.degrees(2 * np.arctan((pixels * pixel_size_cm) / (2 * screen_distance)))


###function_to_extract onset/offset coord for amplitude

def parse_coordinates(coord):
    try:
        #string representation of tuple -> actual tuple
        parsed_coord = ast.literal_eval(coord)
        if isinstance(parsed_coord, tuple) and len(parsed_coord) == 2:
            return parsed_coord
    except (ValueError, SyntaxError):
        print ('An error occured trying to parse the onset/offset tuple')
    return np.nan, np.nan


###function to compute saccades amplitudes

def compute_amplitudes(events_file):
    event_data_df = pd.read_csv(events_file)
    event_data_df = event_data_df[event_data_df['name'] == 'saccade']

    #parse the tuple with the onset and iffset coordinates
    event_data_df[['onset_x', 'onset_y']] = event_data_df['onset_coord'].apply(lambda coord: pd.Series(parse_coordinates(coord)))
    event_data_df[['offset_x', 'offset_y']] = event_data_df['offset_coord'].apply(lambda coord: pd.Series(parse_coordinates(coord)))

    #coords in pixels-> coords in visual angle
    event_data_df['onset_x_deg'] = event_data_df['onset_x'].apply(lambda x: pixels_to_degrees(x, 60, 1920, 54.37))
    event_data_df['onset_y_deg'] = event_data_df['onset_y'].apply(lambda y: pixels_to_degrees(y, 60, 1080, 30.26))
    event_data_df['offset_x_deg'] = event_data_df['offset_x'].apply(lambda x: pixels_to_degrees(x, 60, 1920, 54.37))
    event_data_df['offset_y_deg'] = event_data_df['offset_y'].apply(lambda y: pixels_to_degrees(y, 60, 1080, 30.26))

    #displacement of each coordinate
    event_data_df['delta_x'] = event_data_df['offset_x_deg'] - event_data_df['onset_x_deg']
    event_data_df['delta_y'] = event_data_df['offset_y_deg'] - event_data_df['onset_y_deg']

    # amplitude
    event_data_df['amplitude_deg'] = np.sqrt(event_data_df['delta_x'] ** 2 + event_data_df['delta_y'] ** 2)

    return event_data_df

###function to compute saccades peak velocities

def compute_peak_velocity(event_data_df, raw_data_df, timestamp_col='TIMESTAMP',
                          x_col='RIGHT_GAZE_X', y_col='RIGHT_GAZE_Y', onset_col='onset',
                          offset_col='offset', window_length=17, polyorder=2,
                          screen_distance=60, screen_resolution_x=1920, screen_resolution_y=1080,
                          screen_width_cm=54.37, screen_height_cm=30.26):

    # list to store peak velocities
    peak_velocities = []

    #iterate over the saccades in the events data
    for _, saccade in event_data_df.iterrows():
        onset = saccade[onset_col]
        offset = saccade[offset_col]

        # the raw data with the points within the saccade interval
        saccade_data = raw_data_df[(raw_data_df[timestamp_col] >= onset) &
                                   (raw_data_df[timestamp_col] <= offset)]

        # x and y coords-> degrees of visual angle
        x_coords_deg = pixels_to_degrees(saccade_data[x_col].values, screen_distance, screen_resolution_x,
                                         screen_width_cm)
        y_coords_deg = pixels_to_degrees(saccade_data[y_col].values, screen_distance, screen_resolution_y,
                                         screen_height_cm)

        #sav.-golay filter to smooth the data
        x_coords_deg_smooth = savgol_filter(x_coords_deg, window_length, polyorder)
        y_coords_deg_smooth = savgol_filter(y_coords_deg, window_length, polyorder)

        # velocities for the adjacent points
        velocities = []
        for i in range(1, len(x_coords_deg_smooth)):
            x1, y1 = x_coords_deg_smooth[i - 1], y_coords_deg_smooth[i - 1]
            x2, y2 = x_coords_deg_smooth[i], y_coords_deg_smooth[i]
            t1 = saccade_data.iloc[i - 1][timestamp_col]
            t2 = saccade_data.iloc[i][timestamp_col]

            # velocity between consecutive points
            distance = np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)
            time_diff = t2 - t1
            velocity = (distance / time_diff)*1000 if time_diff > 0 else 0
            velocities.append(velocity)

        #the peak velocity (max velocity) for this saccade
        peak_velocity = max(velocities) if velocities else 0
        peak_velocities.append(peak_velocity)

    event_data_df['peak_velocity'] = peak_velocities

    return event_data_df

###MAIN SEQUENCE PLOT
def create_et_plots_main_sequence(events_file, raw_sample_file, participant_id, output_folder):
    raw_sample_df = pd.read_csv(raw_sample_file)
    event_data_df = compute_amplitudes(events_file)

    if participant_id in lower_freq:
        event_data_df = compute_peak_velocity(event_data_df, raw_sample_df,window_length=5)
    elif participant_id in left_eye_tracked:
        event_data_df = compute_peak_velocity(event_data_df, raw_sample_df, x_col='LEFT_GAZE_X', y_col='LEFT_GAZE_Y' )
    else:
        event_data_df = compute_peak_velocity(event_data_df, raw_sample_df)


    grouped_saccades = event_data_df.groupby('item_id')

    #folder
    # each part gets a separate file
    participant_folder = os.path.join(output_folder, f'participant_{participant_id}')
    os.makedirs(participant_folder, exist_ok=True)

    for item_id, item_group in grouped_saccades:

        # amplitudes and peak velocities for the current item_id
        amplitude = item_group['amplitude_deg']
        peak_velocity = item_group['peak_velocity']

        # Create plot
        plt.figure(figsize=(8, 6))
        plt.scatter(amplitude, peak_velocity, color='darkblue', s=1, label='Saccade')

        # linear axes
        plt.xlabel('Amplitude (deg)')
        plt.ylabel('Peak Velocity (deg/s)')
        plt.title(f'participant_{participant_id } Item ID: {item_id}')
        plt.legend()

        # save plot for each item_id
        output_path = os.path.join(participant_folder, f'participant_{participant_id}_item_{item_id}.png')
        plt.savefig(output_path, bbox_inches='tight', dpi=300)
        plt.gcf()


###TRACE PLOT
def create_et_plots_trace (raw_sample_file, events_file, output_folder, plot_fixations = False, plot_saccades = False, eye_tracked = 'right'):

    raw_data_df = pd.read_csv(raw_sample_file)
    event_data_df = pd.read_csv(events_file)

    # transform pixels to degrees of visual angle ##TODO: make possible to plot for left eye
    if eye_tracked == 'right':
        raw_data_df['x_deg'] = pixels_to_degrees(raw_data_df['RIGHT_GAZE_X'], 60, 1920, 54.37)
        raw_data_df['y_deg'] = pixels_to_degrees(raw_data_df['RIGHT_GAZE_Y'], 60, 1080, 30.26)

    if eye_tracked == 'left':
        raw_data_df['x_deg'] = pixels_to_degrees(raw_data_df['LEFT_GAZE_X'], 60, 1920, 54.37)
        raw_data_df['y_deg'] = pixels_to_degrees(raw_data_df['LEFT_GAZE_Y'], 60, 1080, 30.26)

    # get participant ID from the fixation file name
    participant_id = events_file.split('_')[-1].split('.')[0]

    # separate dataframe for fixations and saccades
    fixation_data = event_data_df[event_data_df['name'] == 'fixation.ivt']
    saccades_data = event_data_df[event_data_df['name'] == 'saccade']

    # separate group for each item id
    grouped_raw_data = raw_data_df.groupby('item_id')
    grouped_fixations = fixation_data.groupby('item_id')
    grouped_saccades = saccades_data.groupby('item_id')

    # each part gets a separate file
    participant_folder = os.path.join(output_folder, f'participant_{participant_id}')
    os.makedirs(participant_folder, exist_ok=True)


    for item_id, item_group in grouped_raw_data:

        fig, ax1 = plt.subplots(figsize=(10, 6))

        # plot x-coordinate data
        ax1.plot(item_group['TIMESTAMP'], item_group['x_deg'], color='blue', label='Horizontal Movement')
        ax1.set_xlabel('Time [ms]')
        ax1.set_ylabel('X position [deg]', color='blue')
        ax1.tick_params(axis='y', labelcolor='blue')

        #plot y-coordinates data
        ax2 = ax1.twinx()
        ax2.plot(item_group['TIMESTAMP'], item_group['y_deg'], color='orange', label='Vertical Movement')
        ax2.set_ylabel('Y position [deg]', color='orange')
        ax2.tick_params(axis='y', labelcolor='orange')

        #set the title of the plot
        ax1.set_title(f'Participant {participant_id}, Item {item_id} \n Trace plot')

        #if fixations to be plotted
        if plot_fixations:
            relevant_fixations = grouped_fixations.get_group(item_id)
            for _, row in relevant_fixations.iterrows():
                ax1.axvspan(row['onset'], row['offset'], color='lightblue', alpha=0.3)
            ax1.plot([], [], color='lightblue', alpha=0.3, label='fixation')


        #if saccades to be plotted
        if plot_saccades:
            relevant_saccades = grouped_saccades.get_group(item_id)
            for _, row in relevant_saccades.iterrows():
                ax1.axvspan(row['onset'], row['offset'], color='lightgreen', alpha=0.3)
            ax1.plot([], [], color='lightgreen', alpha=0.3, label='saccade')

        # save the plot to the participant's folder
        output_path = os.path.join(participant_folder, f'participant_{participant_id}_item_{item_id}_trace_plot.png')
        plt.savefig(output_path, bbox_inches='tight', dpi=300)
        plt.close(fig)


# apply
text_coords_file_1 = r'df_with_word_coordinates_ranges_counterbalance_1.csv'
text_coords_file_2 = r'df_with_word_coordinates_ranges_counterbalance_2.csv'

fixation_file_template = r'event_dataframe_with_locations_{}.csv'
raw_samples_file_template_1 = r'NaN_deleted_ET_0{}.csv'
raw_samples_file_template_2 = r'NaN_deleted_ET_00{}.csv'

# output_folder = 'plots'

# counterbalance_1_participants = [1,5,9,11,13,15,17,19,21,23,25,27,30,31,33,35,37,39,41,43,45]
# counterbalance_2_participants = [2,4,6,8,10,12,14,16,22,24,28,32,34,36,38,40,46,47]
# lower_freq = [31,33,35,37,32,34,36,38]
# left_eye_tracked = [16,28]

counterbalance_1_participants = []
counterbalance_2_participants = [20, 26]
lower_freq = []
left_eye_tracked = [20, 26]


for participant_id in range(1, 50):
    fixation_file = fixation_file_template.format(participant_id)
    if participant_id>=10:
        raw_samples_file = raw_samples_file_template_1.format(participant_id)
    elif participant_id<10:
        raw_samples_file = raw_samples_file_template_2.format(participant_id)
    if os.path.exists(fixation_file):
        if participant_id in counterbalance_1_participants:
            create_et_plots_fixations(text_coords_file_1, fixation_file, "plots",saccades = False,raw_sample_plot=True, raw_sample_file = raw_samples_file )
        elif participant_id in counterbalance_2_participants:
            create_et_plots_fixations(text_coords_file_2, fixation_file, "plots",saccades = False,raw_sample_plot=True, raw_sample_file =raw_samples_file )
        if participant_id>=32:
            create_et_plots_main_sequence(fixation_file, raw_samples_file, participant_id, "main_sequence_plots")
        # if participant_id in left_eye_tracked and participant_id>21:
        #     create_et_plots_trace(raw_samples_file, fixation_file, "trace_plots", plot_fixations = True, plot_saccades = True, eye_tracked="left")
        # elif participant_id not in left_eye_tracked and participant_id>=21:
        #     create_et_plots_trace(raw_samples_file, fixation_file, "trace_plots", plot_fixations=True, plot_saccades=True)

    else:
        print(f"File not found: {fixation_file}")


