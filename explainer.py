"""
Explainable AI Module for Phishing Detection.
Uses SHAP (SHapley Additive exPlanations) and feature importance
to explain why a URL is classified as phishing or legitimate.
Provides Grad-CAM style explanations for the fusion layer.
"""
import numpy as np

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False


class PhishingExplainer:
    """
    Generates human-readable explanations for phishing detection results.
    Combines feature importance from URL, SSL, and Content analyzers
    with SHAP values when available.
    """

    def __init__(self, url_analyzer=None):
        self.url_analyzer = url_analyzer

    def explain(self, url, url_result, ssl_result, content_result, fusion_result):
        """
        Generate comprehensive explanation for a phishing detection result.

        Args:
            url: The URL being analyzed
            url_result: dict from URLAnalyzer.predict()
            ssl_result: dict from SSLAnalyzer.predict()
            content_result: dict from ContentAnalyzer.predict()
            fusion_result: dict from FusionModel.predict()

        Returns:
            dict with structured explanation:
                - 'summary': one-line summary
                - 'verdict': 'phishing' or 'legitimate'
                - 'confidence': float 0-1
                - 'final_score': float 0-1
                - 'component_breakdown': dict of component analysis
                - 'top_reasons': list of top reasons
                - 'detailed_features': dict of feature analysis
                - 'risk_factors': list of identified risks
                - 'trust_factors': list of trust indicators
                - 'recommendation': string
        """
        final_score = fusion_result['final_score']
        prediction = fusion_result['prediction']
        confidence = fusion_result.get('confidence', abs(final_score - 0.5) * 2)

        explanation = {
            'summary': '',
            'verdict': prediction,
            'confidence': confidence,
            'final_score': final_score,
            'component_breakdown': {},
            'top_reasons': [],
            'detailed_features': {},
            'risk_factors': [],
            'trust_factors': [],
            'recommendation': ''
        }

        # ── Component breakdown ──
        components = fusion_result.get('component_scores', {})
        url_score = components.get('url_score', url_result.get('score', 0.5))
        ssl_score = components.get('ssl_score', ssl_result.get('score', 0.5))
        content_score = components.get('content_score')

        explanation['component_breakdown'] = {
            'url_analysis': {
                'score': url_score,
                'label': self._score_label(url_score),
                'weight': '35%' if content_score is not None else '65%'
            },
            'ssl_analysis': {
                'score': ssl_score,
                'label': self._score_label(ssl_score),
                'weight': '25%' if content_score is not None else '35%'
            },
            'content_analysis': {
                'score': content_score,
                'label': self._score_label(content_score) if content_score is not None else 'Skipped',
                'weight': '40%' if content_score is not None else 'N/A',
                'skipped': content_score is None
            }
        }

        # ── Collect risk and trust factors ──
        risks = []
        trusts = []

        # From URL analysis
        url_features = url_result.get('features', {})
        url_importance = url_result.get('feature_importance', [])

        for reason, importance in url_importance:
            risks.append({
                'source': 'URL Analysis',
                'reason': reason,
                'severity': self._severity(importance)
            })

        if url_features.get('is_https', 1) == 1:
            trusts.append({'source': 'URL Analysis', 'reason': 'Uses HTTPS protocol'})
        if url_features.get('suspicious_keyword_count', 0) == 0:
            trusts.append({'source': 'URL Analysis', 'reason': 'No suspicious keywords in URL'})
        if url_features.get('url_length', 0) < 50:
            trusts.append({'source': 'URL Analysis', 'reason': 'URL has normal length'})

        # From SSL analysis
        ssl_explanation = ssl_result.get('explanation', [])
        for reason in ssl_explanation:
            reason_lower = reason.lower()
            if any(bad in reason_lower for bad in
                   ['expired', 'self-signed', 'not issued', 'not match', 'no ssl', 'very new']):
                risks.append({
                    'source': 'SSL Certificate',
                    'reason': reason,
                    'severity': 'high' if 'expired' in reason_lower or 'self-signed' in reason_lower else 'medium'
                })
            else:
                trusts.append({'source': 'SSL Certificate', 'reason': reason})

        # From content analysis
        if content_result and not content_result.get('requires_auth', False):
            content_explanation = content_result.get('explanation', [])
            for reason in content_explanation:
                reason_lower = reason.lower()
                if any(bad in reason_lower for bad in
                       ['suspicious', 'phishing', 'password', 'hidden', 'external',
                        'iframe', 'fake', 'no copyright']):
                    risks.append({
                        'source': 'Content Analysis',
                        'reason': reason,
                        'severity': 'high' if 'phishing' in reason_lower else 'medium'
                    })
                else:
                    trusts.append({'source': 'Content Analysis', 'reason': reason})

            # Phishing terms found
            phishing_terms = content_result.get('phishing_terms', [])
            if phishing_terms:
                risks.append({
                    'source': 'Content Analysis (N-Gram)',
                    'reason': f"Detected phishing phrases: {', '.join(phishing_terms[:5])}",
                    'severity': 'high'
                })

        explanation['risk_factors'] = risks
        explanation['trust_factors'] = trusts

        # ── Top reasons (sorted by severity) ──
        severity_order = {'critical': 0, 'high': 1, 'medium': 2, 'low': 3}
        sorted_risks = sorted(risks, key=lambda r: severity_order.get(r['severity'], 3))
        top_reasons = []

        if prediction == 'phishing':
            for risk in sorted_risks[:5]:
                top_reasons.append(f"[{risk['source']}] {risk['reason']}")
            if not top_reasons:
                top_reasons.append("Overall pattern analysis indicates phishing characteristics")
        else:
            for trust in trusts[:5]:
                top_reasons.append(f"[{trust['source']}] {trust['reason']}")
            if not top_reasons:
                top_reasons.append("Overall pattern analysis indicates legitimate characteristics")

        explanation['top_reasons'] = top_reasons

        # ── Summary ──
        if prediction == 'phishing':
            explanation['summary'] = (
                f"This URL is classified as PHISHING with {confidence:.0%} confidence "
                f"(score: {final_score:.4f}). "
                f"Found {len(risks)} risk factor(s)."
            )
        else:
            explanation['summary'] = (
                f"This URL is classified as LEGITIMATE with {confidence:.0%} confidence "
                f"(score: {final_score:.4f}). "
                f"Found {len(trusts)} trust indicator(s)."
            )

        # ── Recommendation ──
        if final_score >= 0.8:
            explanation['recommendation'] = (
                "DANGER: This URL is highly likely to be a phishing attempt. "
                "Do NOT enter any personal information or credentials."
            )
        elif final_score >= 0.5:
            explanation['recommendation'] = (
                "WARNING: This URL shows some phishing indicators. "
                "Exercise caution and verify the source before proceeding."
            )
        elif final_score >= 0.3:
            explanation['recommendation'] = (
                "CAUTION: This URL appears mostly safe but has minor concerns. "
                "Verify the domain is correct before entering sensitive data."
            )
        else:
            explanation['recommendation'] = (
                "This URL appears to be legitimate. Standard security practices "
                "are still recommended."
            )

        # ── SHAP-based feature analysis (if available) ──
        if SHAP_AVAILABLE and self.url_analyzer and self.url_analyzer.model is not None:
            try:
                shap_analysis = self._get_shap_explanation(url)
                explanation['detailed_features'] = shap_analysis
            except Exception:
                explanation['detailed_features'] = {}

        # Content skipped notice
        if fusion_result.get('content_skipped', False):
            explanation['top_reasons'].insert(0,
                "[Notice] Webpage content analysis was skipped "
                "(authentication required or page unavailable). "
                "Score based on URL and SSL analysis only."
            )

        return explanation

    def _get_shap_explanation(self, url):
        """Get SHAP feature importance for URL analysis."""
        try:
            from url_analyzer import URLFeatureExtractor
            import scipy.sparse as sp

            extractor = URLFeatureExtractor()
            features = extractor.extract_features(url)
            feature_names = list(features.keys())
            feature_values = list(features.values())

            char_seq = ' '.join(list(url.lower()))
            tfidf_feat = self.url_analyzer.vectorizer.transform([char_seq])
            hand_feat = np.array([feature_values])
            combined = sp.hstack([tfidf_feat, sp.csr_matrix(hand_feat)])

            # SHAP TreeExplainer for XGBoost
            explainer_obj = shap.TreeExplainer(self.url_analyzer.model)
            shap_values = explainer_obj.shap_values(combined)

            # Get SHAP values for hand-crafted features
            n_tfidf = tfidf_feat.shape[1]
            hand_shap = shap_values[0][n_tfidf:]

            # Create feature importance dict
            importance = {}
            for i, (name, val, sv) in enumerate(
                    zip(feature_names, feature_values, hand_shap)):
                importance[name] = {
                    'value': val,
                    'shap_value': float(sv),
                    'direction': 'phishing' if sv > 0 else 'legitimate'
                }

            # Sort by absolute SHAP value
            importance = dict(sorted(
                importance.items(),
                key=lambda x: abs(x[1]['shap_value']),
                reverse=True
            ))

            return importance

        except Exception as e:
            return {'error': str(e)}

    @staticmethod
    def _score_label(score):
        """Convert numerical score to human label."""
        if score is None:
            return "N/A"
        if score >= 0.8:
            return "High Risk"
        elif score >= 0.5:
            return "Suspicious"
        elif score >= 0.3:
            return "Low Risk"
        else:
            return "Safe"

    @staticmethod
    def _severity(importance):
        """Map importance value to severity."""
        if importance >= 0.8:
            return "critical"
        elif importance >= 0.6:
            return "high"
        elif importance >= 0.4:
            return "medium"
        else:
            return "low"

    @staticmethod
    def format_explanation_text(explanation):
        """Format explanation dict into human-readable text."""
        lines = []
        lines.append("=" * 70)
        lines.append(f"PHISHING DETECTION REPORT")
        lines.append("=" * 70)
        lines.append("")
        lines.append(f"Verdict: {explanation['verdict'].upper()}")
        lines.append(f"Confidence: {explanation['confidence']:.0%}")
        lines.append(f"Final Score: {explanation['final_score']:.4f}")
        lines.append("")
        lines.append(explanation['summary'])
        lines.append("")

        # Component breakdown
        lines.append("─" * 40)
        lines.append("COMPONENT SCORES:")
        lines.append("─" * 40)
        breakdown = explanation['component_breakdown']
        for comp_name, comp_data in breakdown.items():
            name = comp_name.replace('_', ' ').title()
            score = comp_data['score']
            if score is not None:
                lines.append(f"  {name}: {score:.4f} ({comp_data['label']}) "
                             f"[Weight: {comp_data['weight']}]")
            else:
                lines.append(f"  {name}: Skipped")

        # Top reasons
        lines.append("")
        lines.append("─" * 40)
        lines.append("KEY FINDINGS:")
        lines.append("─" * 40)
        for i, reason in enumerate(explanation['top_reasons'], 1):
            lines.append(f"  {i}. {reason}")

        # Risk factors
        if explanation['risk_factors']:
            lines.append("")
            lines.append("─" * 40)
            lines.append("RISK FACTORS:")
            lines.append("─" * 40)
            for risk in explanation['risk_factors']:
                severity = risk['severity'].upper()
                lines.append(f"  [{severity}] {risk['reason']}")

        # Trust factors
        if explanation['trust_factors']:
            lines.append("")
            lines.append("─" * 40)
            lines.append("TRUST INDICATORS:")
            lines.append("─" * 40)
            for trust in explanation['trust_factors']:
                lines.append(f"  [+] {trust['reason']}")

        # Recommendation
        lines.append("")
        lines.append("─" * 40)
        lines.append("RECOMMENDATION:")
        lines.append("─" * 40)
        lines.append(f"  {explanation['recommendation']}")
        lines.append("=" * 70)

        return "\n".join(lines)
