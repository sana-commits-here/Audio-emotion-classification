import os
import numpy as np
from feature_extraction import extract_features

def load_data(data_dir):
    x, y = [], []
    
    print(f"Scanning '{data_dir}' for audio files...")
    
    # List all items in the data folder
    if not os.path.exists(data_dir):
        print(f"Error: Folder '{data_dir}' does not exist.")
        return np.array(x), np.array(y)

    found_files_count = 0
    
    for folder in os.listdir(data_dir):
        folder_path = os.path.join(data_dir, folder)
        
        # We only care about directories
        if not os.path.isdir(folder_path):
            continue
            
        # --- Logic for TESS folders (OAF_... / YAF_...) ---
        if folder.startswith("OAF_") or folder.startswith("YAF_"):
            # Folder names are like "OAF_angry" or "YAF_pleasant_surprised"
            parts = folder.split('_')
            emotion = parts[-1].lower() # Grab the last word
            
            # Fix naming inconsistencies
            if 'surprise' in emotion: emotion = 'surprise'
            
            print(f" -> Processing TESS folder: {folder} (Emotion: {emotion})")
            
            for file in os.listdir(folder_path):
                if file.endswith('.wav'):
                    file_path = os.path.join(folder_path, file)
                    feature = extract_features(file_path)
                    if feature is not None:
                        x.append(feature)
                        y.append(emotion)
                        found_files_count += 1

        # --- Logic for RAVDESS (if you have it inside a subfolder) ---
        elif folder == "RAVDESS":
            print(f" -> Found RAVDESS folder. Scanning actors...")
            emotion_map = {
                '01': 'neutral', '02': 'calm', '03': 'happy', '04': 'sad',
                '05': 'angry', '06': 'fear', '07': 'disgust', '08': 'surprise'
            }
            for actor in os.listdir(folder_path):
                actor_path = os.path.join(folder_path, actor)
                if os.path.isdir(actor_path):
                    for file in os.listdir(actor_path):
                        parts = file.split('-')
                        if len(parts) > 2 and parts[2] in emotion_map:
                            emotion = emotion_map[parts[2]]
                            file_path = os.path.join(actor_path, file)
                            feature = extract_features(file_path)
                            if feature is not None:
                                x.append(feature)
                                y.append(emotion)
                                found_files_count += 1

    return np.array(x), np.array(y)

if __name__ == "__main__":
    X, Y = load_data("data")
    
    if len(X) > 0:
        print(f"\nSuccess! Processed {len(X)} files.")
        np.save("X_data.npy", X)
        np.save("Y_data.npy", Y)
        print("Saved to X_data.npy and Y_data.npy")
        print("You can now run 'python train_models.py'")
    else:
        print("\nERROR: No audio files found!")
        print("Ensure your folders (OAF_..., YAF_...) are directly inside the 'data' folder.")