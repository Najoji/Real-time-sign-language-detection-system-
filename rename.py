import os

# Make sure this matches your actual folder name!
dataset_dir = "dataset" 

if not os.path.exists(dataset_dir):
    print(f"Error: Could not find the '{dataset_dir}' folder.")
else:
    for folder_name in os.listdir(dataset_dir):
        # Check if the folder has '-samples' in its name
        if "-samples" in folder_name:
            # Create the new name by replacing '-samples' with nothing
            new_name = folder_name.replace("-samples", "")
            
            # Get the full paths
            old_path = os.path.join(dataset_dir, folder_name)
            new_path = os.path.join(dataset_dir, new_name)
            
            # Rename the folder
            os.rename(old_path, new_path)
            print(f"Renamed: {folder_name}  ->  {new_name}")

    print("All folders renamed successfully!")