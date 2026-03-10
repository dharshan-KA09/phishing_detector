"""
URL-Centric Phishing Detection — Stacking Ensemble.

Extracts character-level n-gram features, 60+ hand-crafted domain-intelligence
features (including entropy, pronounceability, gibberish detection, TLD risk,
word detection), then classifies using a stacking ensemble:

    Base learners:  RandomForest  ·  GradientBoosting  ·  XGBoost
    Meta-learner:   LogisticRegression

This ensemble generalises significantly better than a single XGBoost for
short / gibberish / random domains that are rare in the training data.
"""
import re
import math
import string
import numpy as np
import joblib
from urllib.parse import urlparse, parse_qs
import tldextract
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    StackingClassifier,
)
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from config import (
    URL_MODEL_PATH, URL_VECTORIZER_PATH,
    URL_CHAR_NGRAM_RANGE, URL_MAX_FEATURES
)


# ═══════════════════════════════════════════════════════════════════════════
#  English language statistics for pronounceability / gibberish detection
# ═══════════════════════════════════════════════════════════════════════════

# Average letter frequency in English (a-z)
_ENGLISH_FREQ = {
    'a': 8.167, 'b': 1.492, 'c': 2.782, 'd': 4.253, 'e': 12.702,
    'f': 2.228, 'g': 2.015, 'h': 6.094, 'i': 6.966, 'j': 0.153,
    'k': 0.772, 'l': 4.025, 'm': 2.406, 'n': 6.749, 'o': 7.507,
    'p': 1.929, 'q': 0.095, 'r': 5.987, 's': 6.327, 't': 9.056,
    'u': 2.758, 'v': 0.978, 'w': 2.361, 'x': 0.150, 'y': 1.974,
    'z': 0.074,
}

# Common English bigrams — used to score how "pronounceable" a domain is
_COMMON_BIGRAMS = {
    'th', 'he', 'in', 'er', 'an', 'en', 'on', 'at', 'es', 'ed',
    'te', 'ti', 'or', 'st', 'ar', 'nd', 'to', 'nt', 'is', 'of',
    'it', 'al', 'as', 'ha', 'et', 'se', 'ou', 'le', 're', 'de',
    'ro', 'ne', 'ea', 'ra', 'ri', 'hi', 'io', 'li', 'ng', 'el',
    'la', 'co', 'ma', 'me', 'no', 'ta', 'si', 'ca', 'ge', 'lo',
    'om', 'pe', 'ec', 'be', 'pa', 'po', 'us', 'ad', 'ac', 'am',
    'ic', 'id', 'ig', 'il', 'im', 'ir', 'ol', 'op', 'oo', 'ot',
    'ov', 'ow', 'ub', 'un', 'up', 'ur', 'ut',
}

# Short common English words found inside legitimate domain names
_COMMON_WORDS = {
    'the', 'and', 'for', 'are', 'but', 'not', 'you', 'all', 'can',
    'had', 'her', 'was', 'one', 'our', 'out', 'day', 'get', 'has',
    'him', 'his', 'how', 'its', 'let', 'may', 'new', 'now', 'old',
    'see', 'way', 'who', 'did', 'got', 'big', 'web', 'net', 'app',
    'use', 'run', 'buy', 'pay', 'try', 'win', 'top', 'hot', 'box',
    'air', 'car', 'dog', 'cat', 'red', 'blue', 'best', 'book', 'call',
    'city', 'club', 'code', 'cook', 'cool', 'data', 'deal', 'fast',
    'find', 'fire', 'food', 'free', 'game', 'gift', 'gold', 'good',
    'half', 'help', 'here', 'high', 'home', 'host', 'info', 'jobs',
    'just', 'keep', 'know', 'last', 'life', 'like', 'link', 'list',
    'live', 'long', 'look', 'love', 'mail', 'make', 'many', 'more',
    'move', 'much', 'must', 'name', 'near', 'need', 'next', 'news',
    'note', 'only', 'open', 'over', 'page', 'part', 'plan', 'play',
    'plus', 'post', 'read', 'real', 'rent', 'rest', 'rich', 'safe',
    'sale', 'save', 'shop', 'show', 'side', 'sign', 'site', 'size',
    'soft', 'some', 'star', 'stop', 'sure', 'talk', 'team', 'tech',
    'test', 'text', 'time', 'tour', 'town', 'true', 'turn', 'type',
    'unit', 'very', 'want', 'well', 'what', 'when', 'with', 'word',
    'work', 'year', 'your', 'zero', 'zone',
    'cloud', 'craft', 'earth', 'email', 'group', 'house', 'image',
    'learn', 'media', 'money', 'music', 'phone', 'photo', 'point',
    'power', 'press', 'prime', 'quick', 'share', 'smart', 'space',
    'sport', 'stack', 'store', 'style', 'super', 'table', 'think',
    'trade', 'trend', 'trust', 'ultra', 'value', 'video', 'voice',
    'watch', 'water', 'world', 'write',
    'pocket', 'market', 'global', 'source', 'studio',
    'google', 'microsoft', 'amazon', 'facebook', 'twitter',
    'apple', 'netflix', 'paypal', 'github', 'tesla',
}

# Suspicious / risky TLDs
_RISKY_TLDS = {
    'tk', 'ml', 'ga', 'cf', 'gq',
    'xyz', 'top', 'club', 'buzz', 'surf',
    'pw', 'cc', 'ws', 'icu', 'cam',
    'click', 'link', 'work', 'rest',
    'monster', 'cfd', 'sbs', 'cyou',
    'zip', 'mov',
}

_VOWELS = set('aeiou')
_CONSONANTS = set('bcdfghjklmnpqrstvwxyz')


class URLFeatureExtractor:
    """Extract 60+ hand-crafted features from a URL string."""

    SUSPICIOUS_KEYWORDS = [
        'login', 'signin', 'verify', 'account', 'update', 'secure',
        'banking', 'confirm', 'password', 'credential', 'suspend',
        'unlock', 'alert', 'notification', 'paypal', 'apple', 'microsoft',
        'amazon', 'google', 'facebook', 'netflix', 'ebay', 'chase',
        'wellsfargo', 'citi', 'bank', 'wallet', 'crypto', 'bitcoin',
        'free', 'winner', 'prize', 'click', 'urgent', 'immediately',
        'expire', 'limited', 'offer', 'bonus', 'reward'
    ]

    BRAND_DOMAINS = [
        'google', 'facebook', 'microsoft', 'apple', 'amazon', 'netflix',
        'paypal', 'ebay', 'instagram', 'twitter', 'linkedin', 'github',
        'yahoo', 'outlook', 'hotmail', 'gmail', 'whatsapp', 'telegram',
        'dropbox', 'adobe', 'spotify', 'zoom', 'slack', 'salesforce',
        'chase', 'wellsfargo', 'bankofamerica', 'citibank', 'hsbc',
        'coinbase', 'binance', 'blockchain', 'steam', 'epic', 'roblox',
        'walmart', 'target', 'bestbuy', 'costco', 'fedex', 'ups', 'dhl'
    ]

    HEX_PATTERN = re.compile(r'%[0-9a-fA-F]{2}')
    IP_PATTERN = re.compile(
        r'^(?:(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}'
        r'(?:25[0-5]|2[0-4]\d|[01]?\d\d?)$'
    )

    # Leetspeak substitution map
    LEET_MAP = {
        '0': 'o', '1': 'l', '3': 'e', '4': 'a', '5': 's',
        '7': 't', '8': 'b', '9': 'g', '@': 'a', '$': 's',
        '!': 'i', '|': 'l', '+': 't',
    }

    # ── helpers ──────────────────────────────────────────────────────────

    @staticmethod
    def _normalize_leetspeak(text):
        """Convert leetspeak characters back to letters: faceb00k → facebook."""
        result = []
        for ch in text.lower():
            result.append(URLFeatureExtractor.LEET_MAP.get(ch, ch))
        return ''.join(result)

    @staticmethod
    def _levenshtein(s1, s2):
        if len(s1) < len(s2):
            return URLFeatureExtractor._levenshtein(s2, s1)
        if len(s2) == 0:
            return len(s1)
        prev_row = range(len(s2) + 1)
        for i, c1 in enumerate(s1):
            curr_row = [i + 1]
            for j, c2 in enumerate(s2):
                curr_row.append(min(
                    prev_row[j + 1] + 1,
                    curr_row[j] + 1,
                    prev_row[j] + (c1 != c2),
                ))
            prev_row = curr_row
        return prev_row[-1]

    @staticmethod
    def _typosquatting_score(domain):
        """Check domain against known brands using raw AND leetspeak-normalized forms."""
        domain_lower = domain.lower().strip()
        # Also create a leetspeak-normalized version
        domain_normalized = URLFeatureExtractor._normalize_leetspeak(domain_lower)
        # Strip hyphens for prefix matching
        domain_no_hyphen = domain_normalized.replace('-', '')

        min_dist, closest, is_exact = 999, '', False
        for brand in URLFeatureExtractor.BRAND_DOMAINS:
            # Exact match (raw or normalized)
            if domain_lower == brand or domain_normalized == brand:
                return 0, True, brand
            # Check both raw and normalized Levenshtein distances
            dist_raw = URLFeatureExtractor._levenshtein(domain_lower, brand)
            dist_norm = URLFeatureExtractor._levenshtein(domain_normalized, brand)
            dist_no_hyp = URLFeatureExtractor._levenshtein(domain_no_hyphen, brand)
            dist = min(dist_raw, dist_norm, dist_no_hyp)
            if dist < min_dist:
                min_dist, closest = dist, brand
        return min_dist, is_exact, closest

    @staticmethod
    def _brand_in_domain_leet(domain):
        """Check if any brand name appears in the leetspeak-normalized domain."""
        d_norm = URLFeatureExtractor._normalize_leetspeak(domain.lower())
        d_no_hyp = d_norm.replace('-', '')
        for brand in URLFeatureExtractor.BRAND_DOMAINS:
            # Brand found in normalized domain (but domain isn't exactly the brand)
            if brand in d_norm and d_norm != brand:
                return 1, brand
            if brand in d_no_hyp and d_no_hyp != brand:
                return 1, brand
        return 0, ''

    @staticmethod
    def _brand_prefix_match(domain):
        """Check if domain starts with a brand name (after leetspeak normalization)."""
        d_norm = URLFeatureExtractor._normalize_leetspeak(domain.lower())
        d_no_hyp = d_norm.replace('-', '')
        for brand in URLFeatureExtractor.BRAND_DOMAINS:
            if len(brand) >= 4:  # only check substantial brands
                if d_norm.startswith(brand) or d_no_hyp.startswith(brand):
                    return 1, brand
        return 0, ''

    # ── domain intelligence helpers ──────────────────────────────────────

    @staticmethod
    def _shannon_entropy(text):
        if not text:
            return 0.0
        freq = {}
        for c in text:
            freq[c] = freq.get(c, 0) + 1
        n = len(text)
        return -sum((cnt / n) * math.log2(cnt / n) for cnt in freq.values())

    @staticmethod
    def _vowel_ratio(text):
        if not text:
            return 0.0
        return sum(1 for c in text.lower() if c in _VOWELS) / len(text)

    @staticmethod
    def _consonant_ratio(text):
        if not text:
            return 0.0
        return sum(1 for c in text.lower() if c in _CONSONANTS) / len(text)

    @staticmethod
    def _max_consonant_sequence(text):
        max_run = cur = 0
        for c in text.lower():
            if c in _CONSONANTS:
                cur += 1
                max_run = max(max_run, cur)
            else:
                cur = 0
        return max_run

    @staticmethod
    def _char_diversity(text):
        if not text:
            return 0.0
        return len(set(text)) / len(text)

    @staticmethod
    def _bigram_pronounceability(text):
        t = text.lower()
        if len(t) < 2:
            return 0.0
        total = len(t) - 1
        return sum(1 for i in range(total) if t[i:i+2] in _COMMON_BIGRAMS) / total

    @staticmethod
    def _english_char_frequency_score(text):
        letters = [c for c in text.lower() if c in string.ascii_lowercase]
        n = len(letters)
        if n == 0:
            return 100.0
        observed = {}
        for c in letters:
            observed[c] = observed.get(c, 0) + 1
        chi2 = 0.0
        for c in string.ascii_lowercase:
            expected = _ENGLISH_FREQ.get(c, 0) / 100.0 * n
            obs = observed.get(c, 0)
            if expected > 0:
                chi2 += (obs - expected) ** 2 / expected
        return chi2

    @staticmethod
    def _word_coverage(domain):
        d = domain.lower()
        n = len(d)
        if n == 0:
            return 0.0
        covered = [False] * n
        for word in sorted(_COMMON_WORDS, key=len, reverse=True):
            start = 0
            while True:
                idx = d.find(word, start)
                if idx == -1:
                    break
                for i in range(idx, idx + len(word)):
                    covered[i] = True
                start = idx + 1
        return sum(covered) / n

    @staticmethod
    def _digit_letter_ratio(text):
        digits = sum(c.isdigit() for c in text)
        letters = sum(c.isalpha() for c in text)
        total = digits + letters
        return digits / total if total else 0.0

    @staticmethod
    def _has_number_letter_mix(domain):
        return 1 if re.search(r'[a-z]\d|\d[a-z]', domain.lower()) else 0

    @staticmethod
    def _repeated_char_ratio(text):
        if len(text) < 2:
            return 0.0
        return sum(1 for i in range(1, len(text))
                   if text[i] == text[i-1]) / (len(text) - 1)

    @staticmethod
    def _char_continuation_rate(url):
        if len(url) < 2:
            return 0.0
        continuations = sum(
            1 for i in range(1, len(url))
            if url[i].isalpha() == url[i - 1].isalpha()
        )
        return continuations / (len(url) - 1)

    # ── Main feature extraction ──────────────────────────────────────────

    @staticmethod
    def extract_features(url):
        """Extract 60+ numerical features from a single URL."""
        if not url.startswith(('http://', 'https://')):
            url = 'http://' + url

        try:
            parsed = urlparse(url)
        except Exception:
            parsed = None

        ext = tldextract.extract(url)
        domain = ext.domain or ''
        suffix = ext.suffix or ''
        d_lower = domain.lower()

        features = {}

        # ─── Length features ──────────────────────────────────────────
        features['url_length'] = len(url)
        features['domain_length'] = len(domain)
        features['path_length'] = len(parsed.path) if parsed else 0
        features['query_length'] = len(parsed.query) if parsed else 0

        # ─── Domain structural ────────────────────────────────────────
        features['is_ip'] = (
            1 if URLFeatureExtractor.IP_PATTERN.match(domain) else 0
        )
        features['tld_length'] = len(suffix)
        features['subdomain_count'] = (
            len(ext.subdomain.split('.')) if ext.subdomain else 0
        )
        features['is_https'] = (
            1 if (parsed and parsed.scheme == 'https') else 0
        )
        features['domain_effective_length'] = len(domain)
        features['domain_is_short'] = 1 if len(domain) <= 2 else 0
        features['domain_is_very_long'] = 1 if len(domain) >= 25 else 0

        # ─── Char distribution ────────────────────────────────────────
        features['digit_count'] = sum(c.isdigit() for c in url)
        features['letter_count'] = sum(c.isalpha() for c in url)
        features['special_char_count'] = sum(
            not c.isalnum() and c not in ':/.' for c in url)
        features['dot_count'] = url.count('.')
        features['hyphen_count'] = url.count('-')
        features['at_count'] = url.count('@')
        features['slash_count'] = url.count('/')
        features['question_count'] = url.count('?')
        features['equals_count'] = url.count('=')
        features['ampersand_count'] = url.count('&')
        features['underscore_count'] = url.count('_')
        features['tilde_count'] = url.count('~')
        features['percent_count'] = url.count('%')

        url_len = max(len(url), 1)
        features['digit_ratio'] = features['digit_count'] / url_len
        features['letter_ratio'] = features['letter_count'] / url_len
        features['special_ratio'] = features['special_char_count'] / url_len

        # ─── Obfuscation ─────────────────────────────────────────────
        hex_matches = URLFeatureExtractor.HEX_PATTERN.findall(url)
        features['hex_char_count'] = len(hex_matches)
        features['has_hex_encoding'] = 1 if hex_matches else 0

        # ─── Suspicious keywords ─────────────────────────────────────
        url_lower = url.lower()
        features['suspicious_keyword_count'] = sum(
            1 for kw in URLFeatureExtractor.SUSPICIOUS_KEYWORDS
            if kw in url_lower
        )

        # ─── Typosquatting / brand impersonation ────────────────────
        typo_dist, is_brand_exact, closest_brand = (
            URLFeatureExtractor._typosquatting_score(domain)
        )
        features['typo_distance'] = typo_dist
        features['is_brand_exact'] = 1 if is_brand_exact else 0
        features['brand_impersonation'] = (
            1 if (0 < typo_dist <= 3 and not is_brand_exact) else 0
        )

        # Raw brand-in-domain check
        brand_substr = 0
        for brand in URLFeatureExtractor.BRAND_DOMAINS:
            if brand in d_lower and d_lower != brand:
                brand_substr = 1
                break
        features['brand_in_domain'] = brand_substr

        # Leetspeak-aware brand detection
        leet_brand, leet_brand_name = (
            URLFeatureExtractor._brand_in_domain_leet(domain)
        )
        features['brand_in_domain_leet'] = leet_brand

        # Prefix-based brand detection (e.g. facebook-login → facebook)
        prefix_brand, prefix_brand_name = (
            URLFeatureExtractor._brand_prefix_match(domain)
        )
        features['brand_prefix_match'] = prefix_brand

        # ─── Path & query ────────────────────────────────────────────
        if parsed:
            path_tokens = [t for t in parsed.path.split('/') if t]
            features['path_depth'] = len(path_tokens)
            features['max_path_token_len'] = max(
                (len(t) for t in path_tokens), default=0)
            features['has_double_slash'] = 1 if '//' in parsed.path else 0
        else:
            features['path_depth'] = 0
            features['max_path_token_len'] = 0
            features['has_double_slash'] = 0

        if parsed and parsed.query:
            features['query_param_count'] = len(parse_qs(parsed.query))
        else:
            features['query_param_count'] = 0

        # ─── URL-level entropy & misc ────────────────────────────────
        features['url_entropy'] = URLFeatureExtractor._shannon_entropy(url)
        features['char_continuation_rate'] = (
            URLFeatureExtractor._char_continuation_rate(url)
        )
        features['has_port'] = 1 if (parsed and parsed.port) else 0
        features['has_fragment'] = (
            1 if (parsed and parsed.fragment) else 0
        )

        # ═════════════════════════════════════════════════════════════
        #  ★ Domain Intelligence Features ★
        # ═════════════════════════════════════════════════════════════
        features['domain_entropy'] = (
            URLFeatureExtractor._shannon_entropy(d_lower)
        )
        features['domain_vowel_ratio'] = (
            URLFeatureExtractor._vowel_ratio(d_lower)
        )
        features['domain_consonant_ratio'] = (
            URLFeatureExtractor._consonant_ratio(d_lower)
        )
        features['domain_max_consonant_seq'] = (
            URLFeatureExtractor._max_consonant_sequence(d_lower)
        )
        features['domain_char_diversity'] = (
            URLFeatureExtractor._char_diversity(d_lower)
        )
        features['domain_pronounceability'] = (
            URLFeatureExtractor._bigram_pronounceability(d_lower)
        )
        features['domain_char_freq_chi2'] = (
            URLFeatureExtractor._english_char_frequency_score(d_lower)
        )
        features['domain_word_coverage'] = (
            URLFeatureExtractor._word_coverage(d_lower)
        )
        features['domain_digit_letter_mix'] = (
            URLFeatureExtractor._has_number_letter_mix(d_lower)
        )
        features['domain_digit_ratio'] = (
            URLFeatureExtractor._digit_letter_ratio(d_lower)
        )
        features['domain_repeated_char_ratio'] = (
            URLFeatureExtractor._repeated_char_ratio(d_lower)
        )
        features['domain_hyphen_count'] = d_lower.count('-')
        features['domain_has_hyphen'] = 1 if '-' in d_lower else 0
        features['tld_is_risky'] = (
            1 if suffix.lower() in _RISKY_TLDS else 0
        )

        # Combined gibberish score
        gib_score = 0.0
        if len(d_lower) >= 3:
            gib_score = (
                max(0, features['domain_entropy'] - 2.5) * 0.3
                + max(0, 0.20 - features['domain_vowel_ratio']) * 3.0
                + max(0, 0.25 - features['domain_pronounceability']) * 2.0
                + max(0, 0.30 - features['domain_word_coverage']) * 2.0
            )
        features['domain_gibberish_score'] = min(gib_score, 1.0)

        # Path entropy
        if parsed and parsed.path and len(parsed.path) > 1:
            features['path_entropy'] = (
                URLFeatureExtractor._shannon_entropy(parsed.path)
            )
        else:
            features['path_entropy'] = 0.0

        features['subdomain_length'] = (
            len(ext.subdomain) if ext.subdomain else 0
        )

        return features

    @staticmethod
    def get_feature_names():
        sample = URLFeatureExtractor.extract_features("http://example.com")
        return list(sample.keys())


# ═══════════════════════════════════════════════════════════════════════════
#  URL Analyzer — Stacking Ensemble
# ═══════════════════════════════════════════════════════════════════════════

class URLAnalyzer:
    """
    URL-Centric phishing detector using a Stacking Ensemble with
    character-level n-gram TF-IDF + 60+ hand-crafted features.

    Ensemble:
        Base:  RandomForest(300) + GradientBoosting(200) + XGBoost(300)
        Meta:  LogisticRegression (stacking)
    """

    def __init__(self):
        self.vectorizer = None
        self.model = None
        self.feature_extractor = URLFeatureExtractor()
        self.is_trained = False
        self.hand_feature_names = None

    def _url_to_char_sequence(self, url):
        return ' '.join(list(url.lower()))

    def train(self, urls, labels):
        """
        Train the URL stacking ensemble.

        Args:
            urls:   list of URL strings
            labels: list of int labels (1=phishing, 0=legitimate)
        """
        print("Training URL Analyzer (Stacking Ensemble: RF + GBM + XGB)...")

        # Character n-gram TF-IDF
        print("  Building character n-gram TF-IDF features...")
        char_sequences = [self._url_to_char_sequence(u) for u in urls]
        self.vectorizer = TfidfVectorizer(
            analyzer='char_wb',
            ngram_range=URL_CHAR_NGRAM_RANGE,
            max_features=URL_MAX_FEATURES,
        )
        tfidf_features = self.vectorizer.fit_transform(char_sequences)

        # Hand-crafted features
        print("  Extracting hand-crafted URL features (60+ features)...")
        feat_dicts = []
        for i, u in enumerate(urls):
            feat_dicts.append(self.feature_extractor.extract_features(u))
            if (i + 1) % 5000 == 0:
                print(f"    Extracted features for {i+1}/{len(urls)} URLs...")
        hand_features = np.array([list(fd.values()) for fd in feat_dicts])
        self.hand_feature_names = list(feat_dicts[0].keys())

        # Combine
        import scipy.sparse as sp
        combined = sp.hstack([
            tfidf_features, sp.csr_matrix(hand_features),
        ]) if sp.issparse(tfidf_features) else np.hstack([
            tfidf_features, hand_features
        ])

        # Build stacking ensemble
        print("  Building stacking ensemble (RF + GBM + XGB → LR)...")
        base_estimators = [
            ('rf', RandomForestClassifier(
                n_estimators=200, max_depth=18,
                min_samples_leaf=2, max_features='sqrt',
                n_jobs=-1, random_state=42,
            )),
            ('gbm', GradientBoostingClassifier(
                n_estimators=150, max_depth=6,
                learning_rate=0.1, subsample=0.8,
                random_state=42,
            )),
            ('xgb', XGBClassifier(
                n_estimators=200, max_depth=8,
                learning_rate=0.1, subsample=0.8,
                colsample_bytree=0.8, eval_metric='logloss',
                use_label_encoder=False,
                random_state=42, n_jobs=-1,
            )),
        ]

        self.model = StackingClassifier(
            estimators=base_estimators,
            final_estimator=LogisticRegression(
                C=1.0, max_iter=1000, random_state=42,
            ),
            cv=3,
            stack_method='predict_proba',
            passthrough=False,
            n_jobs=1,   # avoid nested-parallelism deadlock on Windows
        )

        print("  Training ensemble (this may take a few minutes)...")
        labels_arr = np.array(labels)
        self.model.fit(combined, labels_arr)
        self.is_trained = True

        from sklearn.metrics import accuracy_score
        preds = self.model.predict(combined)
        acc = accuracy_score(labels_arr, preds)
        print(f"  Training accuracy: {acc:.4f}")

        self.save()
        print("  URL Analyzer training complete.")
        return acc

    def predict(self, url):
        """
        Predict phishing probability for a single URL.

        Returns dict with 'score', 'prediction', 'features',
                         'feature_importance', 'rule_adjustments'
        """
        if not self.is_trained:
            self.load()

        char_seq = self._url_to_char_sequence(url)
        tfidf_feat = self.vectorizer.transform([char_seq])

        hand_feat_dict = self.feature_extractor.extract_features(url)
        if self.hand_feature_names is not None:
            hand_feat = np.array([[
                hand_feat_dict.get(f, 0) for f in self.hand_feature_names
            ]])
        else:
            hand_feat = np.array([list(hand_feat_dict.values())])

        import scipy.sparse as sp
        combined = sp.hstack([tfidf_feat, sp.csr_matrix(hand_feat)])

        proba = self.model.predict_proba(combined)[0]
        phishing_score = float(proba[1]) if len(proba) > 1 else float(proba[0])

        # ── Rule-based adjustments ──
        adjustment = 0.0
        reasons = []
        is_exact = hand_feat_dict.get('is_brand_exact', 0)

        # --- Brand impersonation (strongest signals) ---
        if hand_feat_dict.get('brand_impersonation', 0):
            adjustment += 0.80
            reasons.append("brand_impersonation")

        # Leetspeak brand detection: faceb00k → facebook
        if (hand_feat_dict.get('brand_in_domain_leet', 0)
                and not is_exact):
            adjustment += 0.75
            reasons.append("brand_in_domain_leetspeak")
        elif (hand_feat_dict.get('brand_in_domain', 0)
                and not is_exact):
            adjustment += 0.55
            reasons.append("brand_in_domain")

        # Prefix brand match: facebook-login → facebook
        if (hand_feat_dict.get('brand_prefix_match', 0)
                and not is_exact):
            adjustment += 0.70
            reasons.append("brand_prefix_match")

        td = hand_feat_dict.get('typo_distance', 999)
        if 0 < td <= 2 and not is_exact:
            adjustment += 0.35
            reasons.append(f"typo_distance={td}")
        elif 0 < td <= 4 and not is_exact:
            adjustment += 0.20
            reasons.append(f"typo_distance={td}")

        if hand_feat_dict.get('is_ip', 0):
            adjustment += 0.45
            reasons.append("ip_address_domain")

        # --- Gibberish / random domain (strengthened) ---
        gib = hand_feat_dict.get('domain_gibberish_score', 0)
        dl = hand_feat_dict.get('domain_length', 0)
        if gib >= 0.40 and not is_exact:
            # Strong boost: gibberish=1.0 → +0.70, gibberish=0.5 → +0.35
            boost = 0.70 * gib
            adjustment += boost
            reasons.append(f"gibberish_domain(score={gib:.2f},boost={boost:.2f})")

        # Unpronounceable domain (widened threshold)
        pron = hand_feat_dict.get('domain_pronounceability', 1.0)
        if pron < 0.30 and dl >= 4 and not is_exact:
            boost = 0.30 * (1.0 - pron / 0.30)  # linear: pron=0→0.30, pron=0.29→0.01
            adjustment += boost
            reasons.append(f"unpronounceable(pron={pron:.2f},boost={boost:.2f})")

        # Zero vowels in domain (pure consonants = very suspicious)
        vr = hand_feat_dict.get('domain_vowel_ratio', 0.5)
        if vr == 0.0 and dl >= 3 and not is_exact:
            adjustment += 0.35
            reasons.append("zero_vowels_in_domain")

        # No recognisable English words + not a brand
        wc = hand_feat_dict.get('domain_word_coverage', 1.0)
        if wc < 0.10 and dl >= 4 and not is_exact:
            adjustment += 0.20
            reasons.append(f"no_word_coverage(wc={wc:.2f})")

        # Digit-letter mixing in domain (e.g. faceb00k, g00gle)
        if hand_feat_dict.get('domain_digit_letter_mix', 0) and not is_exact:
            adjustment += 0.25
            reasons.append("digit_letter_mix_in_domain")

        # Risky TLD boost
        if hand_feat_dict.get('tld_is_risky', 0):
            adjustment += 0.20
            reasons.append("risky_tld")

        # No HTTPS + suspicious keywords
        if (hand_feat_dict.get('suspicious_keyword_count', 0) >= 2
                and hand_feat_dict.get('is_https', 1) == 0):
            adjustment += 0.20
            reasons.append("suspicious_keywords_no_https")

        if adjustment > 0:
            phishing_score = phishing_score + adjustment * (1.0 - phishing_score)
            phishing_score = min(phishing_score, 0.999)

        return {
            'score': phishing_score,
            'prediction': 'phishing' if phishing_score >= 0.5 else 'legitimate',
            'features': hand_feat_dict,
            'feature_importance': self._get_top_features(hand_feat_dict, n=5),
            'rule_adjustments': reasons,
        }

    def predict_batch(self, urls):
        results = []
        for url in urls:
            try:
                results.append(self.predict(url))
            except Exception as e:
                results.append({
                    'score': 0.5, 'prediction': 'error',
                    'features': {}, 'feature_importance': [],
                    'error': str(e),
                })
        return results

    def predict_proba_batch(self, urls):
        """
        Fast batch probability prediction — returns raw phishing
        probabilities WITHOUT rule-based adjustments.
        Used for fusion training where we need scores quickly.
        """
        if not self.is_trained:
            self.load()

        import scipy.sparse as sp

        char_sequences = [self._url_to_char_sequence(u) for u in urls]
        tfidf_features = self.vectorizer.transform(char_sequences)

        feat_dicts = []
        for u in urls:
            feat_dicts.append(
                self.feature_extractor.extract_features(u))
        hand_features = np.array([list(fd.values()) for fd in feat_dicts])

        if self.hand_feature_names is not None:
            hand_features = np.array([
                [fd.get(f, 0) for f in self.hand_feature_names]
                for fd in feat_dicts
            ])

        combined = sp.hstack([
            tfidf_features, sp.csr_matrix(hand_features),
        ]) if sp.issparse(tfidf_features) else np.hstack([
            tfidf_features, hand_features,
        ])

        proba = self.model.predict_proba(combined)
        return proba[:, 1] if proba.shape[1] > 1 else proba[:, 0]

    def _get_top_features(self, features, n=5):
        suspicious = []
        if features.get('is_ip', 0):
            suspicious.append(
                ("URL uses IP address instead of domain", 0.95))
        if features.get('brand_impersonation', 0):
            suspicious.append((
                "Domain closely resembles a known brand "
                "(possible typosquatting)", 0.95))
        if features.get('brand_in_domain_leet', 0):
            suspicious.append((
                "Brand name detected via leetspeak decoding "
                "(e.g. faceb00k → facebook)", 0.96))
        elif features.get('brand_in_domain', 0):
            suspicious.append((
                "Brand name embedded in non-brand domain", 0.90))
        if features.get('brand_prefix_match', 0):
            suspicious.append((
                "Domain starts with a known brand name "
                "(e.g. facebook-login)", 0.93))
        gib = features.get('domain_gibberish_score', 0)
        if gib >= 0.30:
            suspicious.append((
                f"Domain appears to be random/gibberish "
                f"(score {gib:.2f})", 0.88))
        pron = features.get('domain_pronounceability', 1.0)
        if pron < 0.30 and features.get('domain_length', 0) >= 4:
            suspicious.append((
                f"Domain is unpronounceable "
                f"(bigram score {pron:.2f})", 0.85))
        vr = features.get('domain_vowel_ratio', 0.5)
        if vr == 0.0 and features.get('domain_length', 0) >= 3:
            suspicious.append((
                "Domain contains no vowels", 0.87))
        if features.get('tld_is_risky', 0):
            suspicious.append(
                ("Domain uses a high-risk TLD", 0.80))
        if features.get('hex_char_count', 0) > 0:
            suspicious.append((
                f"URL contains {features['hex_char_count']} "
                f"hex-encoded chars", 0.80))
        if features.get('suspicious_keyword_count', 0) > 0:
            suspicious.append((
                f"URL contains {features['suspicious_keyword_count']} "
                f"suspicious keywords", 0.70))
        if features.get('domain_digit_letter_mix', 0):
            suspicious.append((
                "Domain mixes digits into letters (e.g. faceb00k)", 0.75))
        if features.get('url_length', 0) > 100:
            suspicious.append((
                f"URL is unusually long "
                f"({features['url_length']} chars)", 0.60))
        if features.get('subdomain_count', 0) > 3:
            suspicious.append((
                f"URL has {features['subdomain_count']} subdomains", 0.60))
        if features.get('is_https', 1) == 0:
            suspicious.append(("URL does not use HTTPS", 0.50))
        if features.get('special_ratio', 0) > 0.15:
            suspicious.append(
                ("High special character ratio in URL", 0.50))
        if features.get('digit_ratio', 0) > 0.3:
            suspicious.append(("High digit ratio in URL", 0.50))
        if features.get('has_double_slash', 0):
            suspicious.append(("URL path contains double slash", 0.40))
        if features.get('has_port', 0):
            suspicious.append(
                ("URL specifies non-standard port", 0.40))
        td = features.get('typo_distance', 999)
        if 0 < td <= 5 and not features.get('is_brand_exact', 0):
            suspicious.append((
                f"Domain is {td} edit(s) away from a known brand", 0.85))
        wc = features.get('domain_word_coverage', 1.0)
        if wc < 0.2 and features.get('domain_length', 0) >= 4:
            suspicious.append((
                "Domain contains no recognisable English words", 0.70))

        suspicious.sort(key=lambda x: x[1], reverse=True)
        return suspicious[:n]

    def save(self):
        if self.model is not None:
            joblib.dump(self.model, URL_MODEL_PATH)
        if self.vectorizer is not None:
            joblib.dump(self.vectorizer, URL_VECTORIZER_PATH)
        if self.hand_feature_names is not None:
            import os
            feat_path = URL_MODEL_PATH.replace('.pkl', '_features.pkl')
            joblib.dump(self.hand_feature_names, feat_path)
        print(f"  URL model saved to {URL_MODEL_PATH}")

    def load(self):
        try:
            self.model = joblib.load(URL_MODEL_PATH)
            self.vectorizer = joblib.load(URL_VECTORIZER_PATH)
            self.is_trained = True
            feat_path = URL_MODEL_PATH.replace('.pkl', '_features.pkl')
            try:
                self.hand_feature_names = joblib.load(feat_path)
            except FileNotFoundError:
                self.hand_feature_names = None
            print("URL Analyzer model loaded successfully.")
        except FileNotFoundError:
            raise FileNotFoundError(
                "URL model not found. Train first with train_models.py"
            )


if __name__ == "__main__":
    extractor = URLFeatureExtractor()
    test_urls = [
        "https://www.google.com",
        "http://hdfth.com",
        "http://googlytce.com",
        "http://192.168.1.1/login/verify.php?id=abc123",
        "https://secure-banking-login.suspicious-domain.com/account/update",
    ]
    for url in test_urls:
        feats = extractor.extract_features(url)
        print(f"\n{url}")
        for k, v in feats.items():
            print(f"  {k}: {v}")
