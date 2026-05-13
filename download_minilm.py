from sentence_transformers import SentenceTransformer
import os

MODEL_NAME = "microsoft/Multilingual-MiniLM-L12-H384"
SAVE_PATH = os.path.join("models", "miniLM_local")

# Make sure the folder exists
os.makedirs(SAVE_PATH, exist_ok=True)
print(f"Saving model to: {os.path.abspath(SAVE_PATH)}")

# Load the model (downloads from Hugging Face)
print("Downloading MiniLM model...")
model = SentenceTransformer(MODEL_NAME)

# Save locally
model.save(SAVE_PATH)
print("Model saved successfully!")
