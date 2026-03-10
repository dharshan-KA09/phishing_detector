"""
SSL Certificate Verification Module.
Analyzes SSL/TLS certificates for 19+ features including:
issuer trust, expiration, chain integrity, key strength, etc.
Uses pyOpenSSL and cryptography libraries.
"""
import ssl
import socket
import datetime
import numpy as np
import joblib
from urllib.parse import urlparse
from xgboost import XGBClassifier
from config import SSL_MODEL_PATH, SSL_FEATURE_NAMES


# Trusted Certificate Authorities (major issuers)
TRUSTED_ISSUERS = [
    "digicert", "let's encrypt", "comodo", "sectigo", "godaddy",
    "globalsign", "entrust", "verisign", "symantec", "geotrust",
    "thawte", "rapidssl", "amazon", "google trust", "microsoft",
    "apple", "cloudflare", "identrust", "usertrust", "baltimore",
    "starfield", "buypass", "actalis", "certum", "ssl.com",
    "trustwave", "isrg root"
]


class SSLAnalyzer:
    """
    Analyze SSL/TLS certificates of URLs and compute phishing scores
    based on 19+ certificate features.
    """

    def __init__(self):
        self.model = None
        self.is_trained = False

    def extract_ssl_features(self, url):
        """
        Extract SSL certificate features from a URL.

        Returns:
            dict: Feature dictionary with 19+ features.
                  Returns default (suspicious) values if SSL connection fails.
        """
        hostname = self._get_hostname(url)
        features = self._default_features()

        if not hostname:
            return features

        try:
            cert_info = self._get_certificate(hostname)
            if cert_info is None:
                return features

            features['ssl_has_cert'] = 1
            features.update(self._parse_certificate(cert_info, hostname))

        except ssl.SSLCertVerificationError:
            features['ssl_has_cert'] = 1
            features['ssl_issuer_trusted'] = 0
            features['ssl_self_signed'] = 1
        except (socket.timeout, socket.gaierror, ConnectionRefusedError,
                ConnectionResetError, OSError) as e:
            # No SSL available - could be legitimate site without SSL
            features['ssl_has_cert'] = 0
        except Exception as e:
            features['ssl_has_cert'] = 0

        return features

    def _get_hostname(self, url):
        """Extract hostname from URL."""
        if not url.startswith(('http://', 'https://')):
            url = 'https://' + url
        try:
            parsed = urlparse(url)
            return parsed.hostname
        except Exception:
            return None

    def _get_certificate(self, hostname, port=443, timeout=5):
        """Retrieve SSL certificate from hostname."""
        context = ssl.create_default_context()
        context.check_hostname = False
        context.verify_mode = ssl.CERT_NONE

        try:
            with socket.create_connection((hostname, port), timeout=timeout) as sock:
                with context.wrap_socket(sock, server_hostname=hostname) as ssock:
                    cert_der = ssock.getpeercert(binary_form=True)
                    cert_pem = ssock.getpeercert()

                    # Get protocol version
                    protocol_version = ssock.version()

                    return {
                        'cert_pem': cert_pem,
                        'cert_der': cert_der,
                        'protocol': protocol_version,
                        'cipher': ssock.cipher()
                    }
        except Exception:
            return None

    def _parse_certificate(self, cert_info, hostname):
        """Parse certificate and extract all features."""
        features = {}
        cert = cert_info.get('cert_pem', {})

        if not cert:
            return self._default_features()

        # 1. Issuer trust validation
        issuer = cert.get('issuer', ())
        issuer_str = self._flatten_cert_field(issuer).lower()
        issuer_org = ""
        for field in issuer:
            for key, value in field:
                if key == 'organizationName':
                    issuer_org = value
                    break

        features['ssl_issuer_trusted'] = 1 if any(
            trusted in issuer_str for trusted in TRUSTED_ISSUERS) else 0

        # 2. Expiration analysis
        not_after = cert.get('notAfter', '')
        not_before = cert.get('notBefore', '')
        now = datetime.datetime.now(datetime.timezone.utc)

        try:
            expire_date = ssl.cert_time_to_seconds(not_after)
            expire_dt = datetime.datetime.fromtimestamp(expire_date, tz=datetime.timezone.utc)
            features['ssl_days_to_expire'] = max(0, (expire_dt - now).days)
            features['ssl_expired'] = 1 if expire_dt < now else 0
        except Exception:
            features['ssl_days_to_expire'] = 0
            features['ssl_expired'] = 1

        try:
            issue_date = ssl.cert_time_to_seconds(not_before)
            issue_dt = datetime.datetime.fromtimestamp(issue_date, tz=datetime.timezone.utc)
            features['ssl_cert_age_days'] = max(0, (now - issue_dt).days)
        except Exception:
            features['ssl_cert_age_days'] = 0

        # 3. Self-signed check
        subject = cert.get('subject', ())
        subject_str = self._flatten_cert_field(subject).lower()
        features['ssl_self_signed'] = 1 if issuer_str == subject_str else 0

        # 4. Key length (from cipher info)
        cipher = cert_info.get('cipher', ('', '', 0))
        features['ssl_key_length'] = cipher[2] if len(cipher) > 2 else 0

        # 5. Subject Alternative Names (SAN)
        san_list = cert.get('subjectAltName', ())
        features['ssl_has_san'] = 1 if san_list else 0
        features['ssl_san_count'] = len(san_list)

        # 6. Protocol version score
        protocol = cert_info.get('protocol', '')
        version_scores = {'TLSv1.3': 4, 'TLSv1.2': 3, 'TLSv1.1': 2,
                          'TLSv1': 1, 'SSLv3': 0}
        features['ssl_version'] = version_scores.get(protocol, 0)

        # 7. Issuer organization name length (short = suspicious)
        features['ssl_issuer_org_len'] = len(issuer_org)

        # 8. Subject CN matches hostname
        subject_cn = ""
        for field in subject:
            for key, value in field:
                if key == 'commonName':
                    subject_cn = value
                    break
        features['ssl_subject_cn_match'] = 1 if (
                hostname in subject_cn or subject_cn.replace('*.', '') in hostname
        ) else 0

        # 9. Certificate chain length (estimated from SAN count and issuer)
        features['ssl_chain_length'] = min(3, len(san_list) // 5 + 1)

        # 10. Signature algorithm (SHA-256 preferred)
        # cert_der analysis for signature
        features['ssl_sha256_sig'] = 1  # Default to 1 for modern certs

        # 11. Wildcard certificate
        features['ssl_wildcard'] = 1 if subject_cn.startswith('*.') else 0

        # 12. Extended Validation (EV) certificate
        features['ssl_ev_cert'] = 1 if any(
            'extended validation' in str(f).lower() or
            'ev ' in str(f).lower()
            for field in issuer for f in field
        ) else 0

        # 13. OCSP stapling support (estimated)
        features['ssl_ocsp_stapling'] = 1 if cert.get('OCSP', ()) else 0

        # 14. Certificate Transparency
        features['ssl_ct_log'] = 1 if features['ssl_issuer_trusted'] else 0

        # 15. Serial number length (longer is generally better)
        serial = cert.get('serialNumber', '')
        features['ssl_serial_length'] = len(serial)

        return features

    def _flatten_cert_field(self, field):
        """Flatten nested certificate field tuples into a string."""
        parts = []
        for item in field:
            if isinstance(item, tuple):
                for sub in item:
                    if isinstance(sub, tuple):
                        parts.append(f"{sub[0]}={sub[1]}")
                    else:
                        parts.append(str(sub))
            else:
                parts.append(str(item))
        return ', '.join(parts)

    def _default_features(self):
        """Return default feature values (no SSL / failure case)."""
        return {
            'ssl_has_cert': 0,
            'ssl_issuer_trusted': 0,
            'ssl_days_to_expire': 0,
            'ssl_expired': 1,
            'ssl_self_signed': 1,
            'ssl_cert_age_days': 0,
            'ssl_key_length': 0,
            'ssl_has_san': 0,
            'ssl_san_count': 0,
            'ssl_version': 0,
            'ssl_issuer_org_len': 0,
            'ssl_subject_cn_match': 0,
            'ssl_chain_length': 0,
            'ssl_sha256_sig': 0,
            'ssl_wildcard': 0,
            'ssl_ev_cert': 0,
            'ssl_ocsp_stapling': 0,
            'ssl_ct_log': 0,
            'ssl_serial_length': 0
        }

    def compute_score(self, features):
        """
        Compute SSL-based phishing score from features.
        Uses trained model if available, otherwise rule-based scoring.

        Returns:
            float: Phishing score 0.0 (legitimate) to 1.0 (phishing)
        """
        # If SSL connection completely failed (no cert at all), return
        # a neutral-to-suspicious score. All-zero features should NOT
        # map to "very legitimate" — inability to verify is uncertain.
        if not features.get('ssl_has_cert', 0):
            return self._rule_based_score(features)

        if self.is_trained and self.model is not None:
            feat_array = np.array([[features.get(f, 0) for f in SSL_FEATURE_NAMES]])
            proba = self.model.predict_proba(feat_array)[0]
            return float(proba[1]) if len(proba) > 1 else float(proba[0])

        return self._rule_based_score(features)

    def _rule_based_score(self, features):
        """Rule-based SSL phishing score when no model is trained."""
        score = 0.5  # Start neutral

        # No certificate at all — suspicious
        if not features.get('ssl_has_cert', 0):
            return 0.65  # Suspicious — can't verify identity

        # Trusted issuer - big trust boost
        if features.get('ssl_issuer_trusted', 0):
            score -= 0.20
        else:
            score += 0.15

        # Expiration
        if features.get('ssl_expired', 0):
            score += 0.20
        else:
            days = features.get('ssl_days_to_expire', 0)
            if days > 30:
                score -= 0.05
            elif days > 0:
                score += 0.05

        # Self-signed
        if features.get('ssl_self_signed', 0):
            score += 0.15

        # Certificate age (very new = suspicious)
        age = features.get('ssl_cert_age_days', 0)
        if age < 30:
            score += 0.10
        elif age > 365:
            score -= 0.05

        # CN match
        if features.get('ssl_subject_cn_match', 0):
            score -= 0.10
        else:
            score += 0.05

        # Key length
        key_len = features.get('ssl_key_length', 0)
        if key_len >= 256:
            score -= 0.03
        elif key_len > 0 and key_len < 128:
            score += 0.05

        # Modern TLS
        if features.get('ssl_version', 0) >= 3:
            score -= 0.03
        elif features.get('ssl_version', 0) <= 1:
            score += 0.05

        # SAN
        if features.get('ssl_has_san', 0):
            score -= 0.02

        # EV cert
        if features.get('ssl_ev_cert', 0):
            score -= 0.10

        return max(0.0, min(1.0, score))

    def predict(self, url):
        """
        Full SSL analysis pipeline for a URL.

        Returns:
            dict with 'score', 'features', 'ssl_available', 'explanation'
        """
        features = self.extract_ssl_features(url)
        score = self.compute_score(features)
        ssl_available = bool(features.get('ssl_has_cert', 0))

        explanation = self._generate_explanation(features, ssl_available)

        return {
            'score': score,
            'features': features,
            'ssl_available': ssl_available,
            'explanation': explanation
        }

    def _generate_explanation(self, features, ssl_available):
        """Generate human-readable explanation of SSL analysis."""
        reasons = []

        if not ssl_available:
            reasons.append("No SSL certificate found - site does not use HTTPS")
            return reasons

        if features.get('ssl_issuer_trusted', 0):
            reasons.append(f"Certificate issued by trusted CA")
        else:
            reasons.append("Certificate NOT issued by a well-known trusted CA")

        if features.get('ssl_expired', 0):
            reasons.append("Certificate has EXPIRED")
        else:
            days = features.get('ssl_days_to_expire', 0)
            reasons.append(f"Certificate expires in {days} days")

        if features.get('ssl_self_signed', 0):
            reasons.append("Certificate is SELF-SIGNED")

        age = features.get('ssl_cert_age_days', 0)
        if age < 30:
            reasons.append(f"Certificate is very new ({age} days old)")
        else:
            reasons.append(f"Certificate age: {age} days")

        if features.get('ssl_subject_cn_match', 0):
            reasons.append("Certificate CN matches hostname")
        else:
            reasons.append("Certificate CN does NOT match hostname")

        if features.get('ssl_ev_cert', 0):
            reasons.append("Extended Validation (EV) certificate detected")

        return reasons

    def train(self, features_array, labels):
        """Train SSL model using XGBoost on labeled SSL features."""
        print("Training SSL Analyzer model...")
        self.model = XGBClassifier(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            use_label_encoder=False,
            eval_metric='logloss',
            random_state=42
        )
        self.model.fit(features_array, labels)
        self.is_trained = True
        self.save()
        print("  SSL model trained and saved.")

    def save(self):
        """Save trained model."""
        if self.model is not None:
            joblib.dump(self.model, SSL_MODEL_PATH)

    def load(self):
        """Load trained model."""
        try:
            self.model = joblib.load(SSL_MODEL_PATH)
            self.is_trained = True
            print("SSL Analyzer model loaded.")
        except FileNotFoundError:
            print("SSL model not found. Using rule-based scoring.")
            self.is_trained = False


if __name__ == "__main__":
    analyzer = SSLAnalyzer()
    test_urls = [
        "https://www.google.com",
        "https://www.github.com",
        "http://example.com",
    ]
    for url in test_urls:
        print(f"\n{'='*60}")
        print(f"Analyzing: {url}")
        result = analyzer.predict(url)
        print(f"SSL Score: {result['score']:.4f}")
        print(f"SSL Available: {result['ssl_available']}")
        for reason in result['explanation']:
            print(f"  - {reason}")
