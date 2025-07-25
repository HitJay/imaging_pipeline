import pandas as pd
import re
import os

#****************************************************************************
# Define hyper-parameter
input_file =  r'/NNRCC_Image/processed_data/UHYG/UHYG_20250714_3/csv/UHYG_20250714_3_DINO2_features.csv'
output_file = r'/NNRCC_Image/processed_data/UHYG/UHYG_20250714_3/csv/UHYG_20250714_3_DINO2_features_C24_ID.csv'
channel = [2,4]
#****************************************************************************

def load_data(input_file):
    """Load data from a CSV file."""
    return pd.read_csv(input_file)

def row_to_letter(row_num):
    """Convert row number to corresponding alphabet letter."""
    return chr(64 + row_num)  # ASCII 'A' is 65

def extract_row_col(filename):
    """Extract row and column from the filename."""
    match = re.search(r'r(\d+)c(\d+)', filename)
    if match:
        row_num = int(match.group(1))
        col_num = int(match.group(2))
        row_letter = row_to_letter(row_num)
        return row_letter, col_num
    return None, None

def extract_channel(filename):
    """Extract channel information from the filename."""
    match = re.search(r'ch(\d+)', filename)
    return match.group(1) if match else None

def create_img_id(row, col):
    """Create a formatted ImgID from row and column values."""
    return f"{row}{col:02}"

def reID(input_file, output_file):
    # Load the data
    DINO_data = load_data(input_file)

    # Extract Row and Column
    DINO_data['Row'], DINO_data['Column'] = zip(*DINO_data['Filename'].apply(extract_row_col))

    # Drop the 'Type' column
    DINO_data.drop(columns=['Type'], inplace=True)

    # Create ImgID
    DINO_data['ImgID'] = DINO_data.apply(lambda x: create_img_id(x['Row'], x['Column']), axis=1)

    # Move ImgID to the first column
    DINO_data.insert(0, 'ImgID', DINO_data.pop('ImgID'))

    # Extract Channel
    DINO_data['Channel'] = DINO_data['Filename'].apply(extract_channel)

    # Drop unnecessary columns
    DINO_data.drop(columns=['Row', 'Column', 'Filename'], inplace=True)

    # Save the processed data to a CSV
    DINO_data.to_csv(output_file, index=False)

    return output_file

def aggregate_data(input_file, output_file, channel):
    """Aggregate data by ImgID and save to a new CSV file."""
    origin_data = load_data(input_file)
    
    # Choose the channel
    # origin_data = origin_data[origin_data['Channel'] == 1]
    # # Filter for channels 1 and 4
    origin_data = origin_data[origin_data['Channel'].isin(channel)]
    
    # Drop unnecessary columns
    origin_data.drop(columns=['Channel'], inplace=True)
    
    # Calculate averages for each ImgID group
    averaged_data = origin_data.groupby('ImgID').mean().reset_index()

    # Save aggregated data to a CSV
    averaged_data.to_csv(output_file, index=False)

    return averaged_data

if __name__ == "__main__":
    
    # Process the data
    processed_file = reID(input_file, output_file)

    # Prepare for aggregation
    base_file_name, file_extension = os.path.splitext(processed_file)
    agg_output_file = f"{base_file_name}_aggre{file_extension}"

    # Aggregate the data
    aggregated_results = aggregate_data(processed_file, agg_output_file, channel)

    # Output results
    aggregated_results.info()
    print(agg_output_file,'\nSaved success!')