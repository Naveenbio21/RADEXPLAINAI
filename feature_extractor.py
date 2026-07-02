import os
import gc
import numpy as np
import librosa
from scipy.signal import butter, lfilter
from concurrent.futures import ThreadPoolExecutor

# =================================================================================================
# GLOBAL PIPELINE ARCHITECTURE SPECIFICATIONS (8GB RAM & TARGET SPECIFIC OPTIMIZED)
# =================================================================================================
# Pure Explicit Data Layer Variable Overrides
DATABASE_DIR = r"C:\Users\MC USER\OneDrive\Desktop\TBdatabase\database"
PIPELINE_OUTPUT_DIR = r"C:\Users\MC USER\OneDrive\Desktop\TBmfcc"

# Ensure custom target directory structure layer exists securely onto persistent storage layout
os.makedirs(PIPELINE_OUTPUT_DIR, exist_ok=True)

FINAL_FEATURES_PATH = os.path.join(PIPELINE_OUTPUT_DIR, "coughs_x_features.npy")
FINAL_LABELS_PATH = os.path.join(PIPELINE_OUTPUT_DIR, "coughs_y_labels.npy")

SAMPLE_RATE = 16000
BATCH_SIZE = 1000  # Strict throttle safety control matrix line for i3 laptop units


# =================================================================================================

def butter_bandpass(lowcut, highcut, fs, order=4):
    """Generates standard Butterworth digital filter parameters matrix layout calculations."""
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    return b, a


def apply_digital_bandpass_filter(data, lowcut=100.0, highcut=2000.0, fs=16000, order=4):
    """Executes embedded digital pipeline bandpass routing filter matrix arrays."""
    b, a = butter_bandpass(lowcut, highcut, fs, order=order)
    y = lfilter(b, a, data)
    return y


def advanced_dsp_feature_extractor(file_path):
    """
    Complete CoughSense Embedded Hardware Mimic Preprocessing Pipeline Block Layer.
    Executes Step 2 (DSP Engineering Filtering) & Step 3 (Feature Tensor Compilations)
    """
    try:
        # 1. Load high fidelity audio array matrix matching hardware spec values
        y, sr = librosa.load(file_path, sr=SAMPLE_RATE)
        if len(y) == 0:
            return None

        # -----------------------------------------------------------------------------------------
        # STEP 2: EMBEDDED DSP PREPROCESSING PIPELINE (FILTERING, TRIMMING & SEGMENTATION)
        # -----------------------------------------------------------------------------------------
        # A. Digital Band-Pass Filter Integration (100Hz to 2kHz)
        filtered_audio = apply_digital_bandpass_filter(y, lowcut=100.0, highcut=2000.0, fs=SAMPLE_RATE, order=4)

        # B. Silence Trimming & Action Segmentation Pipeline Layout
        y_trimmed, _ = librosa.effects.trim(filtered_audio, top_db=20)
        if len(y_trimmed) == 0:
            y_trimmed = filtered_audio

        # -----------------------------------------------------------------------------------------
        # STEP 3: CORE FEATURE EXTRACTION (MULTI-DOMAIN ACOUSTIC ANALYTICS PROFILE)
        # -----------------------------------------------------------------------------------------
        # A. MFCC Array Generation (128-band Mel Filter to match image target framework logic)
        mfccs = librosa.feature.mfcc(y=y_trimmed, sr=sr, n_mfcc=128)
        mfccs_mean = np.mean(mfccs.T, axis=0)

        # B. Temporal Domain Analysis (Zero Crossing Rate - ZCR Vector Calculations)
        zcr = librosa.feature.zero_crossing_rate(y_trimmed)
        zcr_mean = np.mean(zcr.T, axis=0)

        # C. Spectral Domain Analysis (Spectral Centroid Frame Multi-frequency Configurations)
        centroid = librosa.feature.spectral_centroid(y=y_trimmed, sr=sr)
        centroid_mean = np.mean(centroid.T, axis=0)

        # Unified Feature Vector Concatenation Matrix Layout (130 Dimensions)
        unified_dense_feature_vector = np.concatenate([mfccs_mean, zcr_mean, centroid_mean])
        return unified_dense_feature_vector

    except Exception as e:
        return None


def main():
    if not os.path.exists(DATABASE_DIR):
        print(
            f"❌ Target folder source missing configuration variables verification check failed path lookup at: {DATABASE_DIR}")
        return

    print("🔍 Fetching conversion tracking data target dictionary variables index...")
    all_files = [os.path.join(DATABASE_DIR, f) for f in os.listdir(DATABASE_DIR) if f.endswith('.wav')]
    total_files = len(all_files)
    print(f"Total target feature audio matrices ready for DSP extraction mapping: {total_files}\n")

    if total_files == 0:
        print("❌ System Check Warning: Target source location database has 0 .wav files dynamic vector index!")
        return

    master_features = []
    master_labels = []
    batch_counter = 1

    print(f"🚀 Launching Low-Spec Hardware Multi-Stage DSP Engine [Batch Chunk Sequence Size: {BATCH_SIZE}]...")
    print(f"📁 All analytical matrix tensors will save directly to target path at: {PIPELINE_OUTPUT_DIR}\n")

    # Linear incremental data pipeline logic loop configuration bounds to completely secure RAM space stability
    for i in range(0, total_files, BATCH_SIZE):
        batch_files = all_files[i:i + BATCH_SIZE]
        print(
            f"📦 Processing Advanced DSP Matrix Layer Cluster Batch [{batch_counter} / {int(np.ceil(total_files / BATCH_SIZE))}]")

        # Hyper-threading allocation safely throttled to 2 concurrent execution paths to prevent local processor choke parameters
        with ThreadPoolExecutor(max_workers=2) as executor:
            results = list(executor.map(advanced_dsp_feature_extractor, batch_files))

        # Parse output data structures smoothly
        for res in results:
            if res is not None:
                master_features.append(res)
                master_labels.append(1)  # Ground Truth Map Value Index: 1 for TB Positive Context data tracking

        print(f"✔ Current active dynamic feature vectors appended length validation status: {len(master_features)}")

        # Explicit internal caching garbage collection purge commands to completely dump leak variables from laptop memory architecture
        del results
        gc.collect()

        batch_counter += 1

    print(
        "\n💾 Committing multi-dimensional numpy compressed array dense tensor objects onto local persistent drive allocations...")
    X_matrix = np.array(master_features, dtype=np.float32)
    y_matrix = np.array(master_labels, dtype=np.int32)

    np.save(FINAL_FEATURES_PATH, X_matrix)
    np.save(FINAL_LABELS_PATH, y_matrix)

    print(f"\n📊 Extracted Structural Analytics Matrix Shape Results Parameters Checked:")
    print(f" -> X Features Array Shape Dense Tensor Layout: {X_matrix.shape}")
    print(f" -> y Labels Dynamic Vector Tracking Array Info: {y_matrix.shape}")
    print(
        f"\n✨ Advanced Process Completed Successfully! Memory allocations cleaned. Verify your tensors inside folder: {PIPELINE_OUTPUT_DIR}")


if __name__ == "__main__":
    main()