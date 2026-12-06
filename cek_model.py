import joblib
from app import train_global_model, IHSG_BLUE_CHIPS

print("⏳ Melatih Global ML Model dengan fitur terstandar...")
model, feature_names = train_global_model(IHSG_BLUE_CHIPS)

if model is not None and feature_names:
    payload = {
        'model': model,
        'feature_names': feature_names
    }
    joblib.dump(payload, 'global_model.joblib', compress=3)
    print("✅ Berhasil menyimpan global_model.joblib!")
    print("📋 Fitur yang digunakan:", feature_names)
else:
    print("❌ Gagal melatih model. Periksa koneksi internet atau data ticker.")
