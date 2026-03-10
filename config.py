"""
Configuration settings for the Phishing Detection System.
"""
import os

# ─── Paths ──────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")
DB_PATH = os.path.join(BASE_DIR, "phishing_detector.db")
DATASET_CSV = os.path.join(BASE_DIR, "PhiUSIIL_Phishing_URL_Dataset.csv")

# Create directories if they don't exist
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# ─── Model file names ──────────────────────────────────────────────────────
URL_MODEL_PATH = os.path.join(MODEL_DIR, "url_xgboost_model.pkl")
URL_VECTORIZER_PATH = os.path.join(MODEL_DIR, "url_char_vectorizer.pkl")
CONTENT_MODEL_PATH = os.path.join(MODEL_DIR, "content_model.pkl")
CONTENT_VECTORIZER_PATH = os.path.join(MODEL_DIR, "content_vectorizer.pkl")
SSL_MODEL_PATH = os.path.join(MODEL_DIR, "ssl_model.pkl")
FUSION_MODEL_PATH = os.path.join(MODEL_DIR, "fusion_mlp_model.pth")
FUSION_SCALER_PATH = os.path.join(MODEL_DIR, "fusion_scaler.pkl")

# ─── URL Analyzer settings ─────────────────────────────────────────────────
URL_CHAR_NGRAM_RANGE = (2, 5)
URL_MAX_FEATURES = 5000

# ─── Feature groups from dataset ───────────────────────────────────────────
URL_FEATURE_COLUMNS = [
    'URLLength', 'DomainLength', 'IsDomainIP', 'URLSimilarityIndex',
    'CharContinuationRate', 'TLDLegitimateProb', 'URLCharProb', 'TLDLength',
    'NoOfSubDomain', 'HasObfuscation', 'NoOfObfuscatedChar', 'ObfuscationRatio',
    'NoOfLettersInURL', 'LetterRatioInURL', 'NoOfDegitsInURL', 'DegitRatioInURL',
    'NoOfEqualsInURL', 'NoOfQMarkInURL', 'NoOfAmpersandInURL',
    'NoOfOtherSpecialCharsInURL', 'SpacialCharRatioInURL', 'IsHTTPS'
]

CONTENT_FEATURE_COLUMNS = [
    'LineOfCode', 'LargestLineLength', 'HasTitle', 'DomainTitleMatchScore',
    'URLTitleMatchScore', 'HasFavicon', 'Robots', 'IsResponsive',
    'NoOfURLRedirect', 'NoOfSelfRedirect', 'HasDescription', 'NoOfPopup',
    'NoOfiFrame', 'HasExternalFormSubmit', 'HasSocialNet', 'HasSubmitButton',
    'HasHiddenFields', 'HasPasswordField', 'Bank', 'Pay', 'Crypto',
    'HasCopyrightInfo', 'NoOfImage', 'NoOfCSS', 'NoOfJS',
    'NoOfSelfRef', 'NoOfEmptyRef', 'NoOfExternalRef'
]

SSL_FEATURE_NAMES = [
    'ssl_has_cert', 'ssl_issuer_trusted', 'ssl_days_to_expire',
    'ssl_expired', 'ssl_self_signed', 'ssl_cert_age_days',
    'ssl_key_length', 'ssl_has_san', 'ssl_san_count',
    'ssl_version', 'ssl_issuer_org_len', 'ssl_subject_cn_match',
    'ssl_chain_length', 'ssl_sha256_sig', 'ssl_wildcard',
    'ssl_ev_cert', 'ssl_ocsp_stapling', 'ssl_ct_log',
    'ssl_serial_length'
]

# ─── Content Analyzer settings ─────────────────────────────────────────────
CONTENT_NGRAM_RANGE = (1, 3)
CONTENT_MAX_FEATURES = 3000
REQUEST_TIMEOUT = 10  # seconds
MAX_CONTENT_LENGTH = 50000  # characters

# ─── Fusion MLP settings ──────────────────────────────────────────────────
FUSION_INPUT_DIM = 3   # url_score, content_score, ssl_score
FUSION_HIDDEN_DIMS = [32, 16]
FUSION_OUTPUT_DIM = 1
FUSION_LEARNING_RATE = 0.001
FUSION_EPOCHS = 80
FUSION_BATCH_SIZE = 256

# ─── Thresholds ────────────────────────────────────────────────────────────
PHISHING_THRESHOLD = 0.5

# ─── Labels ────────────────────────────────────────────────────────────────
LABEL_MAP = {1: "phishing", 0: "legitimate"}
LABEL_MAP_REVERSE = {"phishing": 1, "legitimate": 0}
