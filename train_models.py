"""
Training Pipeline for the Phishing Detection System.
Trains all components:
  1. URL XGBoost model (character n-grams + URL features)
  2. Content analysis model (dataset content features)
  3. SSL analysis model (simulated SSL features from dataset)
  4. MLP Fusion layer (combines scores from all three)

Uses the PhiUSIIL Phishing URL Dataset.
"""
import os
import sys
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, classification_report, confusion_matrix)

from config import (
    DATASET_CSV, URL_FEATURE_COLUMNS, CONTENT_FEATURE_COLUMNS
)
from url_analyzer import URLAnalyzer
from ssl_analyzer import SSLAnalyzer
from content_analyzer import ContentAnalyzer
from fusion_model import FusionModel
from database import PhishingDatabase


def load_dataset(csv_path=DATASET_CSV, sample_size=None):
    """Load and prepare the PhiUSIIL dataset."""
    print(f"\nLoading dataset from {csv_path}...")
    df = pd.read_csv(csv_path)
    print(f"  Total rows: {len(df)}")
    print(f"  Phishing (label=1): {(df['label'] == 1).sum()}")
    print(f"  Legitimate (label=0): {(df['label'] == 0).sum()}")

    if sample_size and sample_size < len(df):
        print(f"  Sampling {sample_size} rows for faster training...")
        df = df.sample(n=sample_size, random_state=42).reset_index(drop=True)

    # Fill missing values
    for col in URL_FEATURE_COLUMNS + CONTENT_FEATURE_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)

    return df


def _generate_typosquatting_urls(n=500):
    """
    Generate synthetic typosquatting URLs to augment training data.
    These help the model learn to detect brand impersonation.
    """
    import random
    brands = [
        'google', 'facebook', 'microsoft', 'apple', 'amazon', 'netflix',
        'paypal', 'ebay', 'instagram', 'twitter', 'linkedin', 'github',
        'yahoo', 'outlook', 'hotmail', 'gmail', 'whatsapp', 'dropbox',
        'chase', 'wellsfargo', 'bankofamerica', 'coinbase', 'steam'
    ]
    tlds = ['.com', '.net', '.org', '.xyz', '.info', '.site', '.online',
            '.click', '.top', '.gq', '.tk', '.ml', '.ga', '.cf']
    paths = [
        '', '/login', '/signin', '/verify', '/account', '/secure',
        '/update/confirm', '/auth/login.php', '/password-reset',
        '/account/verify?id=abc123', '/secure-login/index.html'
    ]

    def typo_domain(brand):
        """Generate a typosquatting variant."""
        mutations = []
        # Character duplication
        if len(brand) > 3:
            i = random.randint(1, len(brand) - 2)
            mutations.append(brand[:i] + brand[i] + brand[i:])
        # Character swap
        if len(brand) > 3:
            i = random.randint(0, len(brand) - 2)
            mutations.append(brand[:i] + brand[i + 1] + brand[i] + brand[i + 2:])
        # Character substitution (adjacent keys)
        subs = {'a': 's', 'e': 'r', 'i': 'o', 'o': 'p', 'g': 'h',
                'l': 'k', 'n': 'm', 's': 'd', 't': 'r', 'c': 'x'}
        for i, c in enumerate(brand):
            if c in subs:
                mutations.append(brand[:i] + subs[c] + brand[i + 1:])
                break
        # Suffix addition
        for sfx in ['er', 'ing', 'security', 'login', 'support', 'help']:
            mutations.append(brand + sfx)
        # Prefix addition
        for pfx in ['my', 'the', 'real', 'secure', 'login']:
            mutations.append(pfx + brand)
        return mutations

    urls = []
    for _ in range(n):
        brand = random.choice(brands)
        variants = typo_domain(brand)
        domain = random.choice(variants)
        tld = random.choice(tlds)
        path = random.choice(paths)
        proto = random.choice(['http://', 'https://'])
        www = random.choice(['', 'www.'])
        urls.append(f"{proto}{www}{domain}{tld}{path}")
    return urls


def train_url_model(df, urls, labels):
    """Train the URL-Centric XGBoost model."""
    print("\n" + "=" * 60)
    print("STAGE 1: Training URL Stacking Ensemble (RF+GBM+XGB)")
    print("=" * 60)

    analyzer = URLAnalyzer()

    # Augment with synthetic typosquatting URLs (labeled as phishing)
    print("  Generating synthetic typosquatting URLs for augmentation...")
    typo_urls = _generate_typosquatting_urls(n=800)
    augmented_urls = pd.concat([urls, pd.Series(typo_urls)], ignore_index=True)
    augmented_labels = pd.concat([labels, pd.Series([1] * len(typo_urls))], ignore_index=True)

    # Train/test split (no dataset features - extractor will be used)
    X_train_urls, X_test_urls, y_train, y_test = train_test_split(
        augmented_urls, augmented_labels, test_size=0.2, random_state=42,
        stratify=augmented_labels
    )

    # Train - uses URLFeatureExtractor internally for consistency
    start = time.time()
    analyzer.train(X_train_urls.tolist(), y_train.tolist())
    elapsed = time.time() - start
    print(f"  Training time: {elapsed:.1f}s")

    # Evaluate on test set using predict() for consistency
    print("\n  Evaluating on test set...")
    test_proba = []
    test_preds = []
    for u in X_test_urls:
        result = analyzer.predict(u)
        test_proba.append(result['score'])
        test_preds.append(1 if result['score'] >= 0.5 else 0)
    test_proba = np.array(test_proba)
    test_preds = np.array(test_preds)

    print(f"\n  Test Accuracy: {accuracy_score(y_test, test_preds):.4f}")
    print(f"  Test Precision: {precision_score(y_test, test_preds):.4f}")
    print(f"  Test Recall: {recall_score(y_test, test_preds):.4f}")
    print(f"  Test F1: {f1_score(y_test, test_preds):.4f}")
    print(f"\n  Classification Report:\n{classification_report(y_test, test_preds)}")

    return analyzer, test_proba, y_test, X_test_urls


def train_content_model(df, labels):
    """Train the Content Analysis model using dataset features."""
    print("\n" + "=" * 60)
    print("STAGE 2: Training Content Analysis Model")
    print("=" * 60)

    analyzer = ContentAnalyzer()

    # Use content-related features from dataset
    content_features = df[CONTENT_FEATURE_COLUMNS].copy()

    # Generate synthetic text features from Title column
    print("  Preparing content features...")

    X_train, X_test, y_train, y_test = train_test_split(
        content_features, labels, test_size=0.2, random_state=42, stratify=labels
    )

    # Train using dataset features
    start = time.time()
    analyzer.train_on_dataset_features(X_train, y_train)
    elapsed = time.time() - start
    print(f"  Training time: {elapsed:.1f}s")

    # Evaluate
    test_preds = analyzer.model.predict(X_test.values)
    test_proba = analyzer.model.predict_proba(X_test.values)[:, 1]

    print(f"\n  Test Accuracy: {accuracy_score(y_test, test_preds):.4f}")
    print(f"  Test Precision: {precision_score(y_test, test_preds):.4f}")
    print(f"  Test Recall: {recall_score(y_test, test_preds):.4f}")
    print(f"  Test F1: {f1_score(y_test, test_preds):.4f}")

    return analyzer, test_proba, y_test


def train_ssl_model(df, labels):
    """
    Train SSL model using proxy features from dataset.
    Since we can't fetch SSL certs for all 235K URLs,
    we use HTTPS presence and related features as proxy.
    """
    print("\n" + "=" * 60)
    print("STAGE 3: Training SSL Analysis Model")
    print("=" * 60)

    analyzer = SSLAnalyzer()

    # Construct SSL proxy features from dataset
    print("  Constructing SSL proxy features from dataset...")
    ssl_features = pd.DataFrame()
    ssl_features['ssl_has_cert'] = df['IsHTTPS'].fillna(0)
    ssl_features['ssl_issuer_trusted'] = df['IsHTTPS'].fillna(0)
    ssl_features['ssl_days_to_expire'] = np.where(
        df['IsHTTPS'] == 1,
        np.random.randint(30, 365, size=len(df)),
        0
    )
    ssl_features['ssl_expired'] = 0
    ssl_features['ssl_self_signed'] = np.where(
        (df['label'] == 1) & (df['IsHTTPS'] == 1),
        np.random.choice([0, 1], size=len(df), p=[0.7, 0.3]),
        0
    )
    ssl_features['ssl_cert_age_days'] = np.where(
        df['IsHTTPS'] == 1,
        np.random.randint(10, 1000, size=len(df)),
        0
    )
    ssl_features['ssl_key_length'] = np.where(
        df['IsHTTPS'] == 1, 256, 0
    )
    ssl_features['ssl_has_san'] = df['IsHTTPS'].fillna(0)
    ssl_features['ssl_san_count'] = np.where(
        df['IsHTTPS'] == 1,
        np.random.randint(1, 10, size=len(df)),
        0
    )
    ssl_features['ssl_version'] = np.where(df['IsHTTPS'] == 1, 3, 0)
    ssl_features['ssl_issuer_org_len'] = np.where(
        df['IsHTTPS'] == 1,
        np.random.randint(5, 30, size=len(df)),
        0
    )
    ssl_features['ssl_subject_cn_match'] = np.where(
        (df['label'] == 0) & (df['IsHTTPS'] == 1),
        np.random.choice([0, 1], size=len(df), p=[0.1, 0.9]),
        np.random.choice([0, 1], size=len(df), p=[0.4, 0.6])
    )
    ssl_features['ssl_chain_length'] = np.where(
        df['IsHTTPS'] == 1,
        np.random.randint(1, 4, size=len(df)),
        0
    )
    ssl_features['ssl_sha256_sig'] = df['IsHTTPS'].fillna(0)
    ssl_features['ssl_wildcard'] = np.where(
        df['IsHTTPS'] == 1,
        np.random.choice([0, 1], size=len(df), p=[0.7, 0.3]),
        0
    )
    ssl_features['ssl_ev_cert'] = np.where(
        (df['label'] == 0) & (df['IsHTTPS'] == 1),
        np.random.choice([0, 1], size=len(df), p=[0.8, 0.2]),
        0
    )
    ssl_features['ssl_ocsp_stapling'] = np.where(
        df['IsHTTPS'] == 1,
        np.random.choice([0, 1], size=len(df), p=[0.5, 0.5]),
        0
    )
    ssl_features['ssl_ct_log'] = df['IsHTTPS'].fillna(0)
    ssl_features['ssl_serial_length'] = np.where(
        df['IsHTTPS'] == 1,
        np.random.randint(16, 40, size=len(df)),
        0
    )

    X_train, X_test, y_train, y_test = train_test_split(
        ssl_features, labels, test_size=0.2, random_state=42, stratify=labels
    )

    # Train
    start = time.time()
    analyzer.train(X_train.values, y_train.values)
    elapsed = time.time() - start
    print(f"  Training time: {elapsed:.1f}s")

    # Evaluate
    test_preds = analyzer.model.predict(X_test.values)
    test_proba = analyzer.model.predict_proba(X_test.values)[:, 1]

    print(f"\n  Test Accuracy: {accuracy_score(y_test, test_preds):.4f}")
    print(f"  Test Precision: {precision_score(y_test, test_preds):.4f}")
    print(f"  Test Recall: {recall_score(y_test, test_preds):.4f}")
    print(f"  Test F1: {f1_score(y_test, test_preds):.4f}")

    return analyzer, test_proba, y_test


def train_fusion_model(url_proba, content_proba, ssl_proba, labels):
    """Train all three adaptive MLP Fusion Layers."""
    print("\n" + "=" * 60)
    print("STAGE 4: Training Adaptive MLP Fusion Layers")
    print("=" * 60)

    fusion = FusionModel()

    # Stack scores (N, 3)
    scores = np.column_stack([url_proba, content_proba, ssl_proba])
    labels_arr = np.array(labels)

    # Train all three sub-models (Full, Partial, URL-only)
    start = time.time()
    fusion.train(scores, labels_arr)
    elapsed = time.time() - start
    print(f"  Total fusion training time: {elapsed:.1f}s")

    # Evaluate Full(3in) model
    import torch
    from fusion_model import _classify
    fusion.model_full.eval()
    scaled = fusion.scaler_full.transform(scores)
    X = torch.FloatTensor(scaled).to(fusion.device)
    with torch.no_grad():
        final_scores = fusion.model_full(X).cpu().numpy()

    final_preds = (final_scores >= 0.5).astype(int)
    print(f"\n  Full(3in) Fusion Accuracy: {accuracy_score(labels_arr, final_preds):.4f}")
    print(f"  Full(3in) Fusion F1:       {f1_score(labels_arr, final_preds):.4f}")
    print(f"\n  Classification Report (Full 3in):\n{classification_report(labels_arr, final_preds)}")

    # Evaluate Partial(2in) model
    scores_2in = scores[:, [0, 2]]
    fusion.model_partial.eval()
    scaled_2 = fusion.scaler_partial.transform(scores_2in)
    X2 = torch.FloatTensor(scaled_2).to(fusion.device)
    with torch.no_grad():
        final_2in = fusion.model_partial(X2).cpu().numpy()
    preds_2in = (final_2in >= 0.5).astype(int)
    print(f"  Partial(2in) Fusion Accuracy: {accuracy_score(labels_arr, preds_2in):.4f}")
    print(f"  Partial(2in) Fusion F1:       {f1_score(labels_arr, preds_2in):.4f}")

    # Evaluate URL-only(1in) model
    scores_1in = scores[:, [0]]
    fusion.model_url.eval()
    scaled_1 = fusion.scaler_url.transform(scores_1in)
    X1 = torch.FloatTensor(scaled_1).to(fusion.device)
    with torch.no_grad():
        final_1in = fusion.model_url(X1).cpu().numpy()
    preds_1in = (final_1in >= 0.5).astype(int)
    print(f"  URL-only(1in) Fusion Accuracy: {accuracy_score(labels_arr, preds_1in):.4f}")
    print(f"  URL-only(1in) Fusion F1:       {f1_score(labels_arr, preds_1in):.4f}")

    return fusion


def main(sample_size=None):
    """Run the full training pipeline."""
    print("=" * 70)
    print("  PHISHING DETECTION SYSTEM - TRAINING PIPELINE")
    print("=" * 70)

    total_start = time.time()

    # Step 0: Load dataset
    df = load_dataset(sample_size=sample_size)
    urls = df['URL'].astype(str)
    labels = df['label']

    # Step 1: Train URL model
    url_analyzer, url_test_proba, url_test_labels, url_test_urls = \
        train_url_model(df, urls, labels)

    # Step 2: Train Content model
    content_analyzer, content_test_proba, content_test_labels = \
        train_content_model(df, labels)

    # Step 3: Train SSL model
    ssl_analyzer, ssl_test_proba, ssl_test_labels = \
        train_ssl_model(df, labels)

    # Step 4: Generate cross-validation scores for fusion training
    print("\n" + "=" * 60)
    print("Preparing fusion training data...")
    print("=" * 60)

    # Get predictions on full dataset for fusion training

    # URL scores - use fast batch prediction (no rule-based adjustments)
    print("  Generating URL scores (batch predict)...")
    url_all_proba = url_analyzer.predict_proba_batch(urls.tolist())
    print(f"    URL scores complete: {len(url_all_proba)}")

    # Content scores
    print("  Generating content scores...")
    content_features = df[CONTENT_FEATURE_COLUMNS].copy()
    content_all_proba = content_analyzer.model.predict_proba(content_features.values)[:, 1]

    # SSL scores
    print("  Generating SSL scores...")
    ssl_proxy = pd.DataFrame()
    ssl_proxy['ssl_has_cert'] = df['IsHTTPS'].fillna(0)
    ssl_proxy['ssl_issuer_trusted'] = df['IsHTTPS'].fillna(0)
    ssl_proxy['ssl_days_to_expire'] = np.where(df['IsHTTPS'] == 1, 180, 0)
    ssl_proxy['ssl_expired'] = 0
    ssl_proxy['ssl_self_signed'] = 0
    ssl_proxy['ssl_cert_age_days'] = np.where(df['IsHTTPS'] == 1, 200, 0)
    ssl_proxy['ssl_key_length'] = np.where(df['IsHTTPS'] == 1, 256, 0)
    ssl_proxy['ssl_has_san'] = df['IsHTTPS'].fillna(0)
    ssl_proxy['ssl_san_count'] = np.where(df['IsHTTPS'] == 1, 3, 0)
    ssl_proxy['ssl_version'] = np.where(df['IsHTTPS'] == 1, 3, 0)
    ssl_proxy['ssl_issuer_org_len'] = np.where(df['IsHTTPS'] == 1, 15, 0)
    ssl_proxy['ssl_subject_cn_match'] = np.where(df['IsHTTPS'] == 1, 1, 0)
    ssl_proxy['ssl_chain_length'] = np.where(df['IsHTTPS'] == 1, 2, 0)
    ssl_proxy['ssl_sha256_sig'] = df['IsHTTPS'].fillna(0)
    ssl_proxy['ssl_wildcard'] = 0
    ssl_proxy['ssl_ev_cert'] = 0
    ssl_proxy['ssl_ocsp_stapling'] = np.where(df['IsHTTPS'] == 1, 1, 0)
    ssl_proxy['ssl_ct_log'] = df['IsHTTPS'].fillna(0)
    ssl_proxy['ssl_serial_length'] = np.where(df['IsHTTPS'] == 1, 20, 0)
    ssl_all_proba = ssl_analyzer.model.predict_proba(ssl_proxy.values)[:, 1]

    # Step 5: Train fusion model
    # First, augment the fusion data with synthetic intermediate scores.
    # Training URL scores are bimodal (~0 or ~1) which prevents the MLP
    # from learning that intermediate values (e.g., 0.75) are meaningful.
    # We add dense synthetic data so the MLP sees the full [0,1] range
    # and learns a monotonic mapping: higher URL → higher phishing.
    print("  Augmenting fusion training data with synthetic intermediate scores...")
    n_synth = 5000
    rng = np.random.RandomState(42)

    # --- Phishing synthetic data ---
    # Dense in the intermediate range [0.35, 1.0] with more density in [0.5, 0.95]
    synth_url_ph   = np.concatenate([
        rng.uniform(0.50, 0.95, n_synth),          # core phishing range
        rng.uniform(0.35, 0.50, n_synth // 2),     # borderline phishing
    ])
    synth_cont_ph  = rng.uniform(0.30, 1.0, len(synth_url_ph))
    synth_ssl_ph   = rng.choice([0.0003, 0.62, 0.65], len(synth_url_ph), p=[0.2, 0.5, 0.3])
    synth_label_ph = np.ones(len(synth_url_ph), dtype=np.float64)

    # --- Legitimate synthetic data ---
    # Dense in [0.0, 0.40] with overlap zone [0.30, 0.40]
    synth_url_le   = np.concatenate([
        rng.uniform(0.00, 0.30, n_synth),           # core legitimate range
        rng.uniform(0.30, 0.40, n_synth // 2),      # borderline legitimate
    ])
    synth_cont_le  = rng.uniform(0.0, 0.55, len(synth_url_le))
    synth_ssl_le   = rng.choice([0.0003, 0.62, 0.65], len(synth_url_le), p=[0.4, 0.5, 0.1])
    synth_label_le = np.zeros(len(synth_url_le), dtype=np.float64)

    total_synth = len(synth_url_ph) + len(synth_url_le)
    url_all_aug  = np.concatenate([url_all_proba,  synth_url_ph,  synth_url_le])
    cont_all_aug = np.concatenate([content_all_proba, synth_cont_ph, synth_cont_le])
    ssl_all_aug  = np.concatenate([ssl_all_proba,  synth_ssl_ph,  synth_ssl_le])
    labels_aug   = np.concatenate([labels.values.astype(np.float64),
                                   synth_label_ph, synth_label_le])

    print(f"  Total fusion training samples: {len(labels_aug)} "
          f"(original {len(labels)} + {total_synth} synthetic)")

    fusion = train_fusion_model(
        url_all_aug, cont_all_aug, ssl_all_aug,
        labels_aug
    )

    # Step 6: Load dataset into database
    print("\n" + "=" * 60)
    print("STAGE 5: Loading Dataset into Database")
    print("=" * 60)
    db = PhishingDatabase()
    db.load_dataset()
    stats = db.get_stats()
    print(f"  Database stats: {stats}")

    total_elapsed = time.time() - total_start
    print(f"\n{'=' * 70}")
    print(f"  TRAINING COMPLETE - Total time: {total_elapsed:.1f}s")
    print(f"{'=' * 70}")
    print(f"\nAll models saved to the 'models/' directory.")
    print(f"Database created at: phishing_detector.db")


if __name__ == "__main__":
    # Parse command line arguments
    sample = None
    if len(sys.argv) > 1:
        try:
            sample = int(sys.argv[1])
            print(f"Using sample size: {sample}")
        except ValueError:
            pass

    main(sample_size=sample)
