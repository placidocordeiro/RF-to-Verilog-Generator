import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
import os
from dotenv import load_dotenv

# Carrega variáveis do arquivo .env localizado no diretório acima
load_dotenv(os.path.join(os.path.dirname(__file__), '../.env'))

# Lê as constantes do .env, usando os valores default especificados
MODEL_PATH = os.getenv("MODEL_PATH", "../model/rf_iris.joblib")
BIT_WIDTH = int(os.getenv("BIT_WIDTH", 8))
FEATURES = list(map(int, os.getenv("FEATURES", "0,1").split(',')))
N_ESTIMATORS = int(os.getenv("N_ESTIMATORS", 5))
MAX_DEPTH = int(os.getenv("MAX_DEPTH", 5))

# === CARREGAR DATASET (exemplo: Iris) ===
X, y = load_iris(return_X_y=True)

# Seleciona apenas as FEATURES desejadas
X = X[:, FEATURES]

# Quantização para inteiro (0..255)
X_min = X.min(axis=0)
X_max = X.max(axis=0)
X_norm = (X - X_min) / (X_max - X_min)  # normaliza 0..1
X_q = (X_norm * (2**BIT_WIDTH - 1)).astype(int)

print(f"Intervalos originais:\nMin: {X_min}\nMax: {X_max}")
print(f"Exemplo após quantização:\n{X_q[:5]}")

# === TREINO ===
Xtr, Xte, ytr, yte = train_test_split(X_q, y, test_size=0.2, random_state=0)
rf = RandomForestClassifier(n_estimators=N_ESTIMATORS, max_depth=MAX_DEPTH, random_state=0)
rf.fit(Xtr, ytr)

print(f"Acurácia no teste: {rf.score(Xte, yte):.3f}")

# === SALVAR MODELO E METADADOS ===
os.makedirs("../model", exist_ok=True)
joblib.dump({
    "model": rf,
    "X_min": X_min,
    "X_max": X_max,
    "bit_width": BIT_WIDTH,
    "features": FEATURES
}, MODEL_PATH)

print("Modelo salvo em model/rf_iris.joblib")
