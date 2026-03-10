"""Check features for problematic URLs."""
from url_analyzer import URLFeatureExtractor, URLAnalyzer
ext = URLFeatureExtractor()
ua = URLAnalyzer(); ua.load()

for url in ['http://hdfth.com', 'http://faceb00k-login.com', 'http://hh.com', 'http://h.com']:
    f = ext.extract_features(url)
    result = ua.predict(url)
    print(url)
    print(f"  FINAL URL SCORE = {result['score']:.4f}")
    print(f"  rule_adjustments = {result['rule_adjustments']}")
    print(f"  domain_gibberish_score = {f['domain_gibberish_score']:.4f}")
    print(f"  domain_pronounceability = {f['domain_pronounceability']:.4f}")
    print(f"  domain_vowel_ratio     = {f['domain_vowel_ratio']:.4f}")
    print(f"  domain_word_coverage   = {f['domain_word_coverage']:.4f}")
    print(f"  domain_entropy         = {f['domain_entropy']:.4f}")
    print(f"  domain_digit_letter_mix= {f['domain_digit_letter_mix']}")
    print(f"  brand_impersonation    = {f['brand_impersonation']}")
    print(f"  brand_in_domain        = {f['brand_in_domain']}")
    print(f"  typo_distance          = {f['typo_distance']}")
    print(f"  is_brand_exact         = {f['is_brand_exact']}")
    print(f"  tld_is_risky           = {f['tld_is_risky']}")
    print(f"  domain_length          = {f['domain_length']}")
    print()
