"""
Webpage Content N-Gram Analysis with LLM-style embeddings.
Fetches webpage content, extracts N-gram features, and uses a trained
classifier to detect phishing patterns in page content.

Handles authentication-required pages gracefully by skipping content analysis.
"""
import re
import warnings
import numpy as np
import joblib
import requests
from bs4 import BeautifulSoup
from sklearn.feature_extraction.text import TfidfVectorizer
from xgboost import XGBClassifier

from config import (
    CONTENT_MODEL_PATH, CONTENT_VECTORIZER_PATH,
    CONTENT_NGRAM_RANGE, CONTENT_MAX_FEATURES,
    REQUEST_TIMEOUT, MAX_CONTENT_LENGTH,
    CONTENT_FEATURE_COLUMNS
)

warnings.filterwarnings('ignore')


# Phishing-related terms and phrases
PHISHING_TERMS = [
    'verify your account', 'confirm your identity', 'update your information',
    'suspend', 'unusual activity', 'unauthorized', 'click here immediately',
    'your account has been', 'limited time', 'act now', 'urgent action required',
    'password expired', 'security alert', 'verify your email',
    'confirm payment', 'billing information', 'credit card',
    'social security', 'bank account', 'wire transfer',
    'won a prize', 'congratulations', 'selected as winner',
    'login credentials', 'reset password', 'unlock account',
    'unable to process', 'payment declined', 'account locked',
    'enter your details', 'personal information', 'sensitive data'
]

LEGITIMATE_INDICATORS = [
    'privacy policy', 'terms of service', 'cookie policy',
    'about us', 'contact us', 'copyright', 'all rights reserved',
    'help center', 'support', 'careers', 'blog', 'press',
    'investor relations', 'accessibility', 'sitemap'
]


class ContentAnalyzer:
    """
    Webpage content analyzer using N-gram features for phishing detection.
    Falls back gracefully when pages require authentication.
    """

    def __init__(self):
        self.vectorizer = None
        self.model = None
        self.is_trained = False

    def fetch_webpage_content(self, url):
        """
        Fetch and extract text content from a webpage.

        Returns:
            dict with:
                - 'text': extracted text content
                - 'title': page title
                - 'success': bool
                - 'requires_auth': bool
                - 'error': error message if any
                - 'raw_features': dict of extracted HTML features
        """
        if not url.startswith(('http://', 'https://')):
            url = 'https://' + url

        result = {
            'text': '',
            'title': '',
            'success': False,
            'requires_auth': False,
            'error': None,
            'raw_features': {}
        }

        try:
            headers = {
                'User-Agent': ('Mozilla/5.0 (Windows NT 10.0; Win64; x64) '
                               'AppleWebKit/537.36 (KHTML, like Gecko) '
                               'Chrome/120.0.0.0 Safari/537.36'),
                'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
                'Accept-Language': 'en-US,en;q=0.5',
            }

            response = requests.get(
                url,
                headers=headers,
                timeout=REQUEST_TIMEOUT,
                verify=False,  # Allow self-signed certs
                allow_redirects=True
            )

            # Check for authentication required
            if response.status_code in [401, 403, 407]:
                result['requires_auth'] = True
                result['error'] = f"Authentication required (HTTP {response.status_code})"
                return result

            if response.status_code != 200:
                result['error'] = f"HTTP {response.status_code}"
                return result

            # Check if content is HTML
            content_type = response.headers.get('Content-Type', '')
            if 'text/html' not in content_type and 'application/xhtml' not in content_type:
                result['error'] = f"Non-HTML content: {content_type}"
                return result

            html = response.text[:MAX_CONTENT_LENGTH]
            soup = BeautifulSoup(html, 'html.parser')

            # Check for login/auth forms (possible auth-required page)
            if self._is_auth_page(soup, response.url):
                result['requires_auth'] = True
                result['error'] = "Page appears to require authentication"

            # Extract title
            title_tag = soup.find('title')
            result['title'] = title_tag.get_text().strip() if title_tag else ''

            # Extract text content
            # Remove script and style elements
            for tag in soup(['script', 'style', 'noscript', 'header', 'footer', 'nav']):
                tag.decompose()

            text = soup.get_text(separator=' ', strip=True)
            text = re.sub(r'\s+', ' ', text).strip()
            result['text'] = text[:MAX_CONTENT_LENGTH]

            # Extract raw HTML features
            result['raw_features'] = self._extract_html_features(
                BeautifulSoup(response.text[:MAX_CONTENT_LENGTH], 'html.parser'),
                response.url
            )
            result['success'] = True

        except requests.exceptions.Timeout:
            result['error'] = "Request timed out"
        except requests.exceptions.ConnectionError:
            result['error'] = "Connection failed"
        except requests.exceptions.TooManyRedirects:
            result['error'] = "Too many redirects"
        except Exception as e:
            result['error'] = str(e)

        return result

    def _is_auth_page(self, soup, final_url):
        """Detect if a page is an authentication/login page."""
        # Check for common auth indicators
        auth_indicators = [
            'login', 'signin', 'sign-in', 'log-in',
            'username', 'password', 'authenticate',
            'roll number', 'student id', 'enrollment'
        ]

        # Check forms for password fields
        forms = soup.find_all('form')
        for form in forms:
            password_inputs = form.find_all('input', {'type': 'password'})
            if password_inputs:
                text = form.get_text().lower()
                # If form has password field and auth-like text
                for indicator in auth_indicators:
                    if indicator in text or indicator in final_url.lower():
                        return True

        # Check URL for auth indicators
        url_lower = final_url.lower()
        for indicator in ['login', 'signin', 'auth', 'cas/', 'sso/']:
            if indicator in url_lower:
                return True

        return False

    def _extract_html_features(self, soup, url):
        """Extract structural features from HTML."""
        features = {}

        # Page structure
        features['line_of_code'] = len(str(soup).split('\n'))
        features['has_title'] = 1 if soup.find('title') else 0

        # Forms and inputs
        forms = soup.find_all('form')
        features['has_external_form'] = 0
        for form in forms:
            action = form.get('action', '')
            if action and action.startswith('http'):
                features['has_external_form'] = 1

        features['has_submit_button'] = 1 if soup.find(
            'input', {'type': 'submit'}) or soup.find('button', {'type': 'submit'}) else 0
        features['has_hidden_fields'] = 1 if soup.find(
            'input', {'type': 'hidden'}) else 0
        features['has_password_field'] = 1 if soup.find(
            'input', {'type': 'password'}) else 0

        # Links analysis
        all_links = soup.find_all('a', href=True)
        features['total_links'] = len(all_links)
        external_links = sum(1 for a in all_links if a['href'].startswith('http'))
        features['external_link_ratio'] = (
            external_links / max(len(all_links), 1))

        # Resources
        features['num_images'] = len(soup.find_all('img'))
        features['num_scripts'] = len(soup.find_all('script'))
        features['num_css'] = len(soup.find_all('link', rel='stylesheet'))
        features['num_iframes'] = len(soup.find_all('iframe'))

        # Meta features
        features['has_description'] = 1 if soup.find(
            'meta', attrs={'name': 'description'}) else 0
        features['has_favicon'] = 1 if soup.find(
            'link', rel=lambda x: x and 'icon' in str(x).lower()) else 0
        features['has_copyright'] = 1 if 'copyright' in str(soup).lower() or '©' in str(soup) else 0

        # Social media presence
        social_domains = ['facebook.com', 'twitter.com', 'linkedin.com',
                          'instagram.com', 'youtube.com', 'x.com']
        features['has_social_net'] = 1 if any(
            sd in str(soup).lower() for sd in social_domains) else 0

        # Responsive design
        features['is_responsive'] = 1 if (
            soup.find('meta', attrs={'name': 'viewport'}) or
            'media' in str(soup.find_all('style'))
        ) else 0

        return features

    def extract_content_features(self, text):
        """
        Extract N-gram and statistical features from webpage text content.

        Returns:
            dict of computed content features
        """
        features = {}

        if not text:
            features['text_length'] = 0
            features['word_count'] = 0
            features['phishing_term_count'] = 0
            features['legitimate_term_count'] = 0
            features['phishing_term_density'] = 0
            features['legitimate_term_density'] = 0
            features['avg_word_length'] = 0
            features['unique_word_ratio'] = 0
            return features

        text_lower = text.lower()
        words = text_lower.split()

        features['text_length'] = len(text)
        features['word_count'] = len(words)

        # Phishing term analysis
        features['phishing_term_count'] = sum(
            1 for term in PHISHING_TERMS if term in text_lower)
        features['legitimate_term_count'] = sum(
            1 for term in LEGITIMATE_INDICATORS if term in text_lower)

        word_count = max(len(words), 1)
        features['phishing_term_density'] = features['phishing_term_count'] / word_count
        features['legitimate_term_density'] = features['legitimate_term_count'] / word_count

        # Text statistics
        features['avg_word_length'] = np.mean([len(w) for w in words]) if words else 0
        unique_words = set(words)
        features['unique_word_ratio'] = len(unique_words) / word_count

        return features

    def train(self, texts, labels):
        """
        Train the content analyzer using TF-IDF N-grams + XGBoost.

        Args:
            texts: list of text strings (webpage content or simulated)
            labels: list of int labels
        """
        print("Training Content Analyzer...")

        # TF-IDF N-gram vectorizer
        self.vectorizer = TfidfVectorizer(
            analyzer='word',
            ngram_range=CONTENT_NGRAM_RANGE,
            max_features=CONTENT_MAX_FEATURES,
            sublinear_tf=True,
            min_df=2
        )

        # Build text features
        print("  Building N-gram TF-IDF features...")
        tfidf_features = self.vectorizer.fit_transform(texts)

        # Train XGBoost
        print("  Training XGBoost content classifier...")
        self.model = XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric='logloss',
            use_label_encoder=False,
            random_state=42,
            n_jobs=-1
        )
        self.model.fit(tfidf_features, np.array(labels))
        self.is_trained = True

        # Evaluate
        from sklearn.metrics import accuracy_score
        preds = self.model.predict(tfidf_features)
        acc = accuracy_score(labels, preds)
        print(f"  Content training accuracy: {acc:.4f}")

        self.save()
        print("  Content Analyzer training complete.")
        return acc

    def train_on_dataset_features(self, feature_df, labels):
        """
        Train using pre-extracted content features from the dataset.
        Uses dataset columns related to content analysis.
        """
        print("Training Content Analyzer on dataset features...")
        self.model = XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric='logloss',
            use_label_encoder=False,
            random_state=42,
            n_jobs=-1
        )
        self.model.fit(feature_df.values, np.array(labels))
        self.is_trained = True

        from sklearn.metrics import accuracy_score
        preds = self.model.predict(feature_df.values)
        acc = accuracy_score(labels, preds)
        print(f"  Content feature training accuracy: {acc:.4f}")

        self.save()
        return acc

    def predict(self, url):
        """
        Full content analysis pipeline for a URL.

        Returns:
            dict with 'score', 'content_available', 'requires_auth',
                      'phishing_terms', 'explanation', 'page_context'
        """
        # Fetch webpage content
        page_data = self.fetch_webpage_content(url)

        result = {
            'score': 0.5,  # Default neutral score
            'content_available': page_data['success'],
            'requires_auth': page_data['requires_auth'],
            'phishing_terms': [],
            'explanation': [],
            'page_context': {},
            'title': page_data.get('title', ''),
            'error': page_data.get('error')
        }

        # Skip analysis if authentication required
        if page_data['requires_auth']:
            result['explanation'].append(
                "Content analysis skipped - page requires authentication")
            result['score'] = None  # Will be excluded from fusion
            return result

        if not page_data['success']:
            result['explanation'].append(
                f"Content analysis limited - {page_data.get('error', 'unknown error')}")
            result['score'] = None
            return result

        text = page_data['text']
        content_features = self.extract_content_features(text)

        # Detect phishing terms
        text_lower = text.lower()
        found_terms = [term for term in PHISHING_TERMS if term in text_lower]
        result['phishing_terms'] = found_terms

        # Compute score
        if self.is_trained and self.vectorizer is not None:
            # N-gram TF-IDF model available
            try:
                tfidf_feat = self.vectorizer.transform([text])
                proba = self.model.predict_proba(tfidf_feat)[0]
                result['score'] = float(proba[1]) if len(proba) > 1 else float(proba[0])
            except Exception:
                result['score'] = self._heuristic_score(content_features, found_terms)
        elif self.is_trained and self.model is not None:
            # Dataset-feature model (no vectorizer) — use HTML features + heuristic
            try:
                raw_feats = page_data.get('raw_features', {})
                feat_vector = self._build_content_feature_vector(raw_feats)
                if feat_vector is not None:
                    proba = self.model.predict_proba(feat_vector)[0]
                    result['score'] = float(proba[1]) if len(proba) > 1 else float(proba[0])
                else:
                    result['score'] = self._heuristic_score(content_features, found_terms)
            except Exception:
                result['score'] = self._heuristic_score(content_features, found_terms)
        else:
            result['score'] = self._heuristic_score(content_features, found_terms)

        # Generate explanation
        result['explanation'] = self._generate_explanation(
            content_features, found_terms, page_data['raw_features'])
        result['page_context'] = {
            **content_features,
            **page_data['raw_features']
        }

        return result

    def _build_content_feature_vector(self, raw_features):
        """Build feature vector from raw HTML features matching CONTENT_FEATURE_COLUMNS."""
        try:
            col_map = {
                'LineOfCode': raw_features.get('line_of_code', 0),
                'LargestLineLength': 0,
                'HasTitle': raw_features.get('has_title', 0),
                'DomainTitleMatchScore': 0,
                'URLTitleMatchScore': 0,
                'HasFavicon': raw_features.get('has_favicon', 0),
                'Robots': 0,
                'IsResponsive': raw_features.get('is_responsive', 0),
                'NoOfURLRedirect': 0,
                'NoOfSelfRedirect': 0,
                'HasDescription': raw_features.get('has_description', 0),
                'NoOfPopup': 0,
                'NoOfiFrame': raw_features.get('num_iframes', 0),
                'HasExternalFormSubmit': raw_features.get('has_external_form', 0),
                'HasSocialNet': raw_features.get('has_social_net', 0),
                'HasSubmitButton': raw_features.get('has_submit_button', 0),
                'HasHiddenFields': raw_features.get('has_hidden_fields', 0),
                'HasPasswordField': raw_features.get('has_password_field', 0),
                'Bank': 0,
                'Pay': 0,
                'Crypto': 0,
                'HasCopyrightInfo': raw_features.get('has_copyright', 0),
                'NoOfImage': raw_features.get('num_images', 0),
                'NoOfCSS': raw_features.get('num_css', 0),
                'NoOfJS': raw_features.get('num_scripts', 0),
                'NoOfSelfRef': 0,
                'NoOfEmptyRef': 0,
                'NoOfExternalRef': raw_features.get('total_links', 0),
            }
            values = [col_map.get(col, 0) for col in CONTENT_FEATURE_COLUMNS]
            return np.array([values])
        except Exception:
            return None

    def _heuristic_score(self, features, found_terms):
        """Heuristic content score when model is not trained."""
        score = 0.5

        # Phishing terms
        term_count = len(found_terms)
        if term_count > 3:
            score += 0.25
        elif term_count > 1:
            score += 0.15
        elif term_count > 0:
            score += 0.05

        # Legitimate indicators
        legit_count = features.get('legitimate_term_count', 0)
        if legit_count > 3:
            score -= 0.15
        elif legit_count > 0:
            score -= 0.05

        # Very short text (might be a fake page)
        if features.get('word_count', 0) < 50:
            score += 0.10

        return max(0.0, min(1.0, score))

    def _generate_explanation(self, content_features, found_terms, html_features):
        """Generate explainable content analysis reasons."""
        reasons = []

        if found_terms:
            reasons.append(
                f"Found {len(found_terms)} suspicious phishing phrases: "
                f"{', '.join(found_terms[:3])}"
            )

        if content_features.get('legitimate_term_count', 0) > 0:
            reasons.append(
                f"Found {content_features['legitimate_term_count']} legitimate indicators"
            )

        if html_features.get('has_password_field', 0):
            reasons.append("Page contains password input field")

        if html_features.get('has_hidden_fields', 0):
            reasons.append("Page contains hidden form fields")

        if html_features.get('has_external_form', 0):
            reasons.append("Form submits to external URL")

        if html_features.get('num_iframes', 0) > 0:
            reasons.append(f"Page contains {html_features['num_iframes']} iframe(s)")

        if html_features.get('external_link_ratio', 0) > 0.7:
            reasons.append("High ratio of external links")

        if not html_features.get('has_copyright', 0):
            reasons.append("No copyright information found")

        if content_features.get('word_count', 0) < 50:
            reasons.append("Very low text content (possible fake page)")

        return reasons

    def save(self):
        """Save model and vectorizer."""
        if self.model is not None:
            joblib.dump(self.model, CONTENT_MODEL_PATH)
        if self.vectorizer is not None:
            joblib.dump(self.vectorizer, CONTENT_VECTORIZER_PATH)
        print(f"  Content model saved.")

    def load(self):
        """Load model and vectorizer."""
        try:
            self.model = joblib.load(CONTENT_MODEL_PATH)
            self.is_trained = True
            print("Content Analyzer model loaded.")
        except FileNotFoundError:
            print("Content model not found. Using heuristic scoring.")
            self.is_trained = False

        try:
            self.vectorizer = joblib.load(CONTENT_VECTORIZER_PATH)
        except FileNotFoundError:
            self.vectorizer = None  # OK - dataset-feature mode doesn't need it


if __name__ == "__main__":
    analyzer = ContentAnalyzer()
    test_urls = [
        "https://www.google.com",
        "https://www.github.com",
    ]
    for url in test_urls:
        print(f"\n{'='*60}")
        print(f"Analyzing content: {url}")
        result = analyzer.predict(url)
        print(f"Content Score: {result['score']}")
        print(f"Content Available: {result['content_available']}")
        print(f"Requires Auth: {result['requires_auth']}")
        if result['phishing_terms']:
            print(f"Phishing Terms: {result['phishing_terms']}")
        for reason in result['explanation']:
            print(f"  - {reason}")
