from analysis.ml_model import train_model
import os


def start_fresh():
    print("🔄 Starting the re-training process...")

    # 1. Path to your old model
    # Based on your structure, this points to analysis/trained_model.pkl
    model_path = "analysis/trained_model.pkl"

    # 2. Delete the old model if it exists to prevent conflicts
    if os.path.exists(model_path):
        os.remove(model_path)
        print(f"🗑️ Deleted old model: {model_path}")
    else:
        print("ℹ️ No old model found, creating a new one.")

    # 3. Call the training function from your updated ml_model.py
    try:
        train_model()
        print("✨ Success! Your model now uses the new MAPPING system.")
    except Exception as e:
        print(f"❌ Error during training: {e}")


if __name__ == "__main__":
    start_fresh()