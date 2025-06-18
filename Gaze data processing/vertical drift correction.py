import tkinter as tk  # For GUI
import pandas as pd  # For data manipulation
import numpy as np
import os
import re  # For regular expressions


# Navigate Fixations:
# Press Left or Right arrow keys to move between fixations.
# Move Fixations:
# Press Up or Down to move the fixation vertically.
# Hold Shift and press Left or Right to move the fixation horizontally.
# Delete Fixation:
# Press Delete to remove the fixation from the image and mark it as deleted.


scale = 1.4  # Window scaling (everything divided by scale)
fixfile = r'fixations_report_26.csv'  # Update with your actual path

readerIds = [26]
textIds = [304]  # Adjusted to match the available 'itemid'

# Read the AOI data into a DataFrame
aoi_df = pd.read_csv(
    r'df_with_word_coordinates_ranges_counterbalance_2.csv',  # Update with your actual path (depending on the item_id)
    sep=','
)

# Filter AOI data to match 'itemid' 11 (if necessary)
aoi_df = aoi_df[aoi_df['item_id'] == 304]

def makebg(aoi_df):
    for index, row in aoi_df.iterrows():
        # Extract coordinates
        x_range = tuple(map(float, re.findall(r'[\d.-]+', row['x_coordinates_range'])))
        y_range = tuple(map(float, re.findall(r'[\d.-]+', row['y_coordinates_range'])))

        x1, x2 = x_range
        y1, y2 = y_range

        # Draw the rectangle
        bg.create_rectangle(
            (int(x1) // scale, int(y1) // scale, int(x2) // scale, int(y2) // scale),
            tags=('roi', 'rectangle'), outline='slate gray', state='disabled')

        # Draw the text label (word)
        bg.create_text(
            (((int(x1) + int(x2)) / 2) // scale, ((int(y1) + int(y2)) / 2) // scale),
            text=row['word'], tags=('roi', 'text'), fill='slate gray', state='disabled')

def fix2row(y, rowlimits):
    for i in range(len(rowlimits) - 1):
        if rowlimits[i] <= y < rowlimits[i + 1]:
            return i
    return -1  # Return -1 if y is not within any row limit

def fix2col(x, coll):
    if not coll:
        return -1  # No columns (AOIs) in this row
    for i in range(len(coll) - 1):
        if coll[i] <= x < coll[i + 1]:
            return i
    return -1  # Return -1 if x is not within any column limit

def getlimits(aoi_df):
    rowlimits = set()
    tmplimits = []

    for index, row in aoi_df.iterrows():
        # Extract coordinates
        x_range_matches = re.findall(r'[\d.-]+', row['x_coordinates_range'])
        y_range_matches = re.findall(r'[\d.-]+', row['y_coordinates_range'])
        if len(x_range_matches) != 2 or len(y_range_matches) != 2:
            print(f"Warning: Invalid coordinate range at index {index}")
            continue
        x_range = tuple(map(float, x_range_matches))
        y_range = tuple(map(float, y_range_matches))

        x1, x2 = x_range
        y1, y2 = y_range

        # Add y-coordinates to row limits
        rowlimits.update([y1, y2])

        # Prepare column limits data
        tmplimits.append((y1, y2, x1, x2))

    rowlimits = sorted(rowlimits)
    collimits = [set() for _ in range(len(rowlimits) - 1)]

    for y1, y2, x1, x2 in tmplimits:
        # Find the row where the AOI belongs
        for i in range(len(rowlimits) - 1):
            if y1 >= rowlimits[i] and y2 <= rowlimits[i + 1]:
                collimits[i].update([x1, x2])
                break

    collimits = [sorted(x) for x in collimits]
    return rowlimits, collimits

def readFixs(fixfile, readerIds, textIds):
    global title
    Fixations = pd.read_csv(fixfile, sep=',', header='infer')
    Fixations['RECORDING_SESSION_LABEL'] = Fixations['RECORDING_SESSION_LABEL'].astype(int)
    Fixations['itemid'] = Fixations['itemid'].astype(int)

    for reader in readerIds:
        for text in textIds:
            title = f"{reader}_{text}"
            Fixs = Fixations[
                (Fixations['RECORDING_SESSION_LABEL'] == reader) &
                (Fixations['itemid'] == text)
            ]
            if Fixs.empty:
                print(f"No data for reader {reader} and text {text}")
                continue
            Fixs.reset_index(drop=True, inplace=True)
            yield Fixs

def focus(index):
    bg.coords(focusobj, bg.coords(Fixs.at[index, 'objid']))
    bg.tag_raise(focusobj)
    for offset in range(5):
        bg.tag_raise(Fixs.at[index, 'objid'] + offset)

def roiindex(col, row):
    # Check if row and col are valid within collimits
    if row < 0 or row >= len(collimits) or col < 0 or col >= len(collimits[row]):
        return -1  # Return -1 if the fixation is outside any AOI


    # If we're in the first row, just add the column index directly
    if row == 0 and col !=0 and len(rowlimits)==1:
        roi_idx = col

        # print (f'column of the fix is {col}')
        # print(f'roi of the fixation is {roi_idx}')

    # if there are multiple lines in the text
    elif row == 0 and col !=0 and len(rowlimits)>1:
        roi_idx = col+1

    elif row ==0 and col ==0:
        roi_idx =1

    elif row != 0:
        roi_idx = 1
        for i in range(row):
            roi_idx += len(collimits[i]) - 1  # Count AOIs in each previous row

        # Then add the column index within the current row
        roi_idx += col


    # else:
    #     # For rows beyond the first, accumulate the AOI count from previous rows
    #     for i in range(row):
    #         roi_idx += len(collimits[i]) - 1  # Count AOIs in each previous row
    #
    #     # Then add the column index within the current row
    #     roi_idx += col -1

    return roi_idx



def keybindings(event):
    global fix_index
    step_size = 5  # Define step size for moving fixations

    if event.keysym == 'Right':
        if event.state & 0x0001:  # Shift key is held down
            Fixs.at[fix_index, 'CURRENT_FIX_X'] += step_size
            move_fixation(fix_index)
        else:
            if fix_index < len(Fixs) - 1:
                fix_index += 1
                focus(fix_index)
    elif event.keysym == 'Left':
        if event.state & 0x0001:
            Fixs.at[fix_index, 'CURRENT_FIX_X'] -= step_size
            move_fixation(fix_index)
        else:
            if fix_index > 0:
                fix_index -= 1
                focus(fix_index)
    elif event.keysym == 'Up':
        Fixs.at[fix_index, 'CURRENT_FIX_Y'] -= step_size
        move_fixation(fix_index)
    elif event.keysym == 'Down':
        Fixs.at[fix_index, 'CURRENT_FIX_Y'] += step_size
        move_fixation(fix_index)
    elif event.keysym == 'Delete':
        # Delete fixation
        Fixs.at[fix_index, 'roi'] = -1
        Fixs.at[fix_index, 'line'] = -1
        Fixs.at[fix_index, 'index_inline'] = -1
        bg.delete(Fixs.at[fix_index, 'objid'])
        Fixs.at[fix_index, 'deleted'] = True


def move_fixation(index):
    x = Fixs.at[index, 'CURRENT_FIX_X']
    y = Fixs.at[index, 'CURRENT_FIX_Y']
    r = (Fixs.at[index, 'CURRENT_FIX_DURATION'] / 20)
    bg.coords(
        Fixs.at[index, 'objid'],
        ((x - r) // scale, (y - r) // scale, (x + r) // scale, (y + r) // scale)
    )
    # Update AOI information
    row = fix2row(y, rowlimits)
    if row == -1:
        Fixs.at[index, 'roi'] = -1
        Fixs.at[index, 'line'] = -1
        Fixs.at[index, 'index_inline'] = -1
    else:
        col = fix2col(x, collimits[row])
        if col == -1:
            Fixs.at[index, 'roi'] = -1
            Fixs.at[index, 'line'] = row
            Fixs.at[index, 'index_inline'] = -1
        else:
            roi_idx = roiindex(col, row)
            Fixs.at[index, 'roi'] = roi_idx
            # print (f'The roi index for the given fixation is {roi_idx}')
            Fixs.at[index, 'line'] = row
            Fixs.at[index, 'index_inline'] = col

# Main processing loop
for Fixs in readFixs(fixfile, readerIds, textIds):
    filename = f'reader{readerIds[0]}_{textIds[0]}.justfix'
    if os.path.isfile(filename):
        continue

    # Create GUI window
    window = tk.Tk()
    window.title(title)
    bg = tk.Canvas(window, width=1680 // scale, height=1050 // scale, background='black')
    bg.bind('<KeyPress>', keybindings)
    bg.pack()
    bg.focus_set()

    # Read and draw AOIs
    rowlimits, collimits = getlimits(aoi_df)
    makebg(aoi_df)

    # Draw row lines for visualization
    for rowindex, row in enumerate(rowlimits):
        if rowindex == 0:
            continue
        if not collimits[rowindex - 1]:
            print(f"No column limits for row {rowindex - 1}")
            continue  # Skip if collimits is empty
        bg.create_line(
            (collimits[rowindex - 1][0] // scale, row // scale, collimits[rowindex - 1][-1] // scale, row // scale),
            fill='red')

    # Initialize variables
    old_x = 0
    old_y = 0
    fix_index = 0  # Start at 0
    focusobj = bg.create_oval(0, 0, 0, 0, tags=('focus'), fill='green', width=1.7)
    objid = []
    roi = []
    line = []
    index_inline = []
    Fixs['deleted'] = False  # Initialize deleted column

    for idx, fix in Fixs.iterrows():
        x = fix['CURRENT_FIX_X']
        y = fix['CURRENT_FIX_Y']
        r = (fix['CURRENT_FIX_DURATION'] / 20)
        row = fix2row(y, rowlimits)
        if row == -1:
            # Fixation not in any row
            roi.append(-1)
            line.append(-1)
            index_inline.append(-1)
            objid.append(bg.create_oval(
                ((x - r) // scale, (y - r) // scale, (x + r) // scale, (y + r) // scale),
                tags=('fix', 'line', 'a' + str(idx)), state='disabled', outline='gray',
                disabledoutline='gray', width=1.7))
            continue
        col = fix2col(x, collimits[row])
        if col == -1:
            # Fixation not in any column (AOI)
            roi.append(-1)
            line.append(row)
            index_inline.append(-1)
            objid.append(bg.create_oval(
                ((x - r) // scale, (y - r) // scale, (x + r) // scale, (y + r) // scale),
                tags=('fix', 'line', 'a' + str(idx)), state='disabled', outline='gray',
                disabledoutline='gray', width=1.7))
            continue
        else:
            # Fixation is within an AOI
            roi_idx = roiindex(col, row)

            roi.append(roi_idx)
            line.append(row)
            index_inline.append(col)
            # Draw fixation
            objid.append(bg.create_oval(
                ((x - r) // scale, (y - r) // scale, (x + r) // scale, (y + r) // scale),
                tags=('fix', 'line', 'a' + str(idx)), state='disabled', outline='white',
                disabledoutline='white', width=1.7))

        # print (roi)
        old_x = x
        old_y = y

    Fixs['objid'] = objid
    Fixs['line'] = line
    print (roi)
    Fixs['roi'] = roi
    # Fixs['index_inline'] = index_inline
    # Fixs['in_aoi'] = Fixs['roi'] != -1  # Boolean flag

    selected = []

    # Focus on the first fixation
    focus(fix_index)

    # Start the GUI loop
    window.mainloop()

    # After GUI window is closed, process the data
    Fixs.to_csv(
        path_or_buf='blub.tst',
        sep='\t',
        na_rep='.',
        float_format=None,
        columns=None,
        header=True,
        index=True,
        index_label=None,
        mode='w',
        encoding=None,
        compression=None,
        quoting=None,
        quotechar='"',
        lineterminator='\n',
        chunksize=None,
        date_format=None,
        doublequote=True,
        escapechar=None,
        decimal='.'
    )

    # print(Fixs['CURRENT_FIX_X'])
    # print(Fixs['CURRENT_FIX_Y'])
    Fixs['line'] = Fixs['line'] + 1  # Adjust line numbering to start from 1
    Fixs['index_inline'] = Fixs['index_inline'] + 1
    NFix = Fixs.shape[0]
    Fixs = Fixs[~Fixs['deleted']]  # Remove deleted fixations
    # Fixs['ORIGINAL_CURRENT_FIX_INDEX'] = Fixs.index
    Fixs.index = [i + 1 for i in range(Fixs.shape[0])]  # Reindex fixations
    os.system('echo "Number of deleted Fixations in ' + title + ': ' + str(NFix - Fixs.shape[0]) + '" >> trimFix.log')
    Fixs['CURRENT_FIX_INTEREST_AREA_INDEX'] = Fixs['CURRENT_FIX_INTEREST_AREA_INDEX'].fillna(-1000).astype(int)
    Fixs['Fix_adjusted'] = Fixs['roi'].astype(int) != Fixs['CURRENT_FIX_INTEREST_AREA_INDEX']
    os.system('echo "Number of adjusted Fixations in ' + title + ': ' + str(
        np.sum(Fixs['Fix_adjusted'])) + '" >> trimFix.log')
    Fixs['RECORDING_SESSION_LABEL'] = str(readerIds[0])
    Fixs['itemid'] = str(textIds[0])
    # Fixs = Fixs.drop(['CURRENT_FIX_INTEREST_AREA_INDEX', 'CURRENT_FIX_X', 'CURRENT_FIX_Y', 'objid', 'deleted'], axis=1)
    Fixs = Fixs.drop([ 'objid', 'deleted'], axis=1)
    Fixs.to_csv(
        path_or_buf=filename,
        sep='\t',
        na_rep='.',
        float_format=None,
        header=True,
        index=True,
        index_label='CURRENT_FIX_INDEX',
        mode='w',
        encoding=None,
        compression=None,
        quoting=None,
        quotechar='"',
        lineterminator='\n',
        chunksize=None,
        date_format=None,
        doublequote=True,
        escapechar=None,
        decimal='.'
    )
