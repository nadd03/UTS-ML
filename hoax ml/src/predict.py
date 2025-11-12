import joblib
import sys

# Load model
model = joblib.load("models/konoha_hoax_model.joblib")

# Ambil input teks dari user
text = input("Masukkan berita yang ingin diuji:\n> ")

# Prediksi
pred = model.predict([text])
print("\nKategori prediksi:", pred[0])
