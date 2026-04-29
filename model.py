import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pickle
import os

print("=" * 50)
print("  AI Intrusion Detection System - Training")
print("=" * 50)

# ─── 1. LOAD DATASET ───────────────────────────────
# NSL-KDD column names
col_names = [
    "duration","protocol_type","service","flag","src_bytes","dst_bytes",
    "land","wrong_fragment","urgent","hot","num_failed_logins","logged_in",
    "num_compromised","root_shell","su_attempted","num_root","num_file_creations",
    "num_shells","num_access_files","num_outbound_cmds","is_host_login",
    "is_guest_login","count","srv_count","serror_rate","srv_serror_rate",
    "rerror_rate","srv_rerror_rate","same_srv_rate","diff_srv_rate",
    "srv_diff_host_rate","dst_host_count","dst_host_srv_count",
    "dst_host_same_srv_rate","dst_host_diff_srv_rate","dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate","dst_host_serror_rate","dst_host_srv_serror_rate",
    "dst_host_rerror_rate","dst_host_srv_rerror_rate","label","difficulty"
]

# Try to load dataset (KDDTrain+.txt or KDD_Train.csv etc.)
dataset_files = [
    "KDDTrain+.txt", "KDDTrain+_20Percent.txt",
    "kddcup.data_10_percent_corrected", "kddcup.data.corrected",
    "KDD_Train.csv", "train.csv", "dataset.csv"
]

df = None
for f in dataset_files:
    if os.path.exists(f):
        print(f"[+] Found dataset: {f}")
        try:
            df = pd.read_csv(f, header=None, names=col_names)
            print(f"[+] Loaded {len(df)} rows")
            break
        except:
            df = pd.read_csv(f)
            break

if df is None:
    print("[!] No dataset file found. Generating synthetic demo data...")
    print("    Place KDDTrain+.txt in this folder for real training.")
    np.random.seed(42)
    n = 5000
    df = pd.DataFrame({
        "duration": np.random.randint(0, 60000, n),
        "protocol_type": np.random.choice(["tcp","udp","icmp"], n),
        "service": np.random.choice(["http","ftp","ssh","smtp","dns","telnet"], n),
        "flag": np.random.choice(["SF","S0","REJ","RSTO","SH"], n),
        "src_bytes": np.random.randint(0, 100000, n),
        "dst_bytes": np.random.randint(0, 100000, n),
        "land": np.zeros(n),
        "wrong_fragment": np.zeros(n),
        "urgent": np.zeros(n),
        "hot": np.random.randint(0, 30, n),
        "num_failed_logins": np.zeros(n),
        "logged_in": np.random.randint(0, 2, n),
        "num_compromised": np.zeros(n),
        "root_shell": np.zeros(n),
        "su_attempted": np.zeros(n),
        "num_root": np.zeros(n),
        "num_file_creations": np.zeros(n),
        "num_shells": np.zeros(n),
        "num_access_files": np.zeros(n),
        "num_outbound_cmds": np.zeros(n),
        "is_host_login": np.zeros(n),
        "is_guest_login": np.zeros(n),
        "count": np.random.randint(0, 512, n),
        "srv_count": np.random.randint(0, 512, n),
        "serror_rate": np.random.random(n),
        "srv_serror_rate": np.random.random(n),
        "rerror_rate": np.random.random(n),
        "srv_rerror_rate": np.random.random(n),
        "same_srv_rate": np.random.random(n),
        "diff_srv_rate": np.random.random(n),
        "srv_diff_host_rate": np.random.random(n),
        "dst_host_count": np.random.randint(0, 256, n),
        "dst_host_srv_count": np.random.randint(0, 256, n),
        "dst_host_same_srv_rate": np.random.random(n),
        "dst_host_diff_srv_rate": np.random.random(n),
        "dst_host_same_src_port_rate": np.random.random(n),
        "dst_host_srv_diff_host_rate": np.random.random(n),
        "dst_host_serror_rate": np.random.random(n),
        "dst_host_srv_serror_rate": np.random.random(n),
        "dst_host_rerror_rate": np.random.random(n),
        "dst_host_srv_rerror_rate": np.random.random(n),
        "label": np.random.choice(["normal","neptune","smurf","portsweep","guess_passwd"], n, p=[0.6,0.2,0.1,0.05,0.05]),
        "difficulty": np.zeros(n)
    })

# ─── 2. PREPROCESSING ──────────────────────────────
print("[+] Preprocessing data...")

# Drop difficulty column if present
if "difficulty" in df.columns:
    df.drop("difficulty", axis=1, inplace=True)

# Binary label: normal vs attack
df["label"] = df["label"].apply(lambda x: "normal" if str(x).strip().lower() in ["normal","normal."] else "attack")

# Encode categorical columns
le_dict = {}
for col in ["protocol_type", "service", "flag"]:
    if col in df.columns:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        le_dict[col] = le

# Encode label
le_label = LabelEncoder()
df["label"] = le_label.fit_transform(df["label"])  # attack=0, normal=1

# Features and target
X = df.drop("label", axis=1)
y = df["label"]

print(f"[+] Features: {X.shape[1]} | Samples: {X.shape[0]}")
print(f"[+] Attack samples: {(y==0).sum()} | Normal samples: {(y==1).sum()}")

# ─── 3. TRAIN/TEST SPLIT ───────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ─── 4. TRAIN MODEL ────────────────────────────────
print("[+] Training Random Forest model...")
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=20,
    random_state=42,
    n_jobs=-1
)
model.fit(X_train, y_train)
print("[+] Training complete!")

# ─── 5. EVALUATE ───────────────────────────────────
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)

print(f"\n{'='*50}")
print(f"  Model Accuracy: {acc*100:.2f}%")
print(f"{'='*50}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=le_label.classes_))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# ─── 6. SAVE MODEL ─────────────────────────────────
print("\n[+] Saving model...")
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)
with open("label_encoder.pkl", "wb") as f:
    pickle.dump(le_label, f)
with open("feature_encoders.pkl", "wb") as f:
    pickle.dump(le_dict, f)
with open("feature_names.pkl", "wb") as f:
    pickle.dump(list(X.columns), f)

print("[+] Saved: model.pkl, label_encoder.pkl, feature_encoders.pkl, feature_names.pkl")
print("\n[✓] Done! Now run: python app.py")
