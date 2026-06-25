import os
import shutil

# Original dataset path (change if needed)
source_dir = "dataset/leapgestrecog"

# New CNN dataset path
dest_dir = "dataset_cnn"

# Gesture mapping (folder name in original dataset → new folder)
gesture_map = {
    "01_palm": "01_palm",
    "02_l": "02_l",
    "03_fist": "03_fist",
    "04_fist_moved": "04_fist_moved",
    "05_thumb": "05_thumb",
    "06_index": "06_index",
    "07_ok": "07_ok",
    "08_palm_moved": "08_palm_moved",
    "09_c": "09_c",
    "10_down": "10_down"
}

# If dataset has 00 folder (usually "nothing"), ignore or skip
skip_folders = ["00"]

for person_folder in os.listdir(source_dir):
    if person_folder in skip_folders:
        continue
    person_path = os.path.join(source_dir, person_folder)
    if not os.path.isdir(person_path):
        continue
    print(f"Processing person folder: {person_folder}")
    for gesture_folder in os.listdir(person_path):
        if gesture_folder not in gesture_map:
            print(f"  Skipping gesture: {gesture_folder} (not in map)")
            continue
        print(f"  Found gesture: {gesture_folder}")
        src_folder = os.path.join(person_path, gesture_folder)
        if not os.path.isdir(src_folder):
            continue
        dest_folder = os.path.join(dest_dir, gesture_map[gesture_folder])
        os.makedirs(dest_folder, exist_ok=True)
        for img in os.listdir(src_folder):
            src_img = os.path.join(src_folder, img)
            if os.path.isfile(src_img):
                dst_img = os.path.join(dest_folder, f"{person_folder}_{img}")
                shutil.copy(src_img, dst_img)

print("Dataset organized successfully!")
