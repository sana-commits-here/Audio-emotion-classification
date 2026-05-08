import librosa
import numpy as np
import os

def extract_features(file_path):
    # 1. Load the audio file
    try:
        audio, sample_rate = librosa.load(file_path, sr=22050)
        
        # 2. Preprocessing: Silence Removal
        audio, _ = librosa.effects.trim(audio)

        # 3. Feature Extraction
        features = []

        # A. MFCC
        mfccs = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=40)
        features.append(np.mean(mfccs.T, axis=0))

        # B. Chroma
        stft = np.abs(librosa.stft(audio))
        chroma = librosa.feature.chroma_stft(S=stft, sr=sample_rate)
        features.append(np.mean(chroma.T, axis=0))

        # C. Mel Spectrogram
        mel = librosa.feature.melspectrogram(y=audio, sr=sample_rate)
        features.append(np.mean(mel.T, axis=0))
        
        return np.hstack(features)
        
    except Exception as e:
        print(f"Error reading file {file_path}: {e}")
        return None