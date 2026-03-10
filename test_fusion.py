"""Quick test script for the retrained fusion models."""
import numpy as np
import torch
from url_analyzer import URLAnalyzer
from ssl_analyzer import SSLAnalyzer
from fusion_model import FusionModel

ua = URLAnalyzer(); ua.load()
sa = SSLAnalyzer(); sa.load()
fm = FusionModel(); fm.load()

test_urls = [
    'http://googlytce.com',
    'http://hdfth.com',
    'http://hh.com',
    'http://h.com',
    'http://google.com',
    'http://microsoft.com',
    'http://microsofter.com',
    'http://paypal-verify.com',
    'http://amazon-login.net',
    'http://facebook.com',
    'http://faceb00k-login.com',
]

for url in test_urls:
    u_result = ua.predict(url)
    u_score = u_result['score']
    ssl_feats = sa.extract_ssl_features(url)
    s_score = sa.compute_score(ssl_feats)
    
    res_partial = fm.predict(u_score, None, s_score)
    res_urlonly = fm.predict(u_score, None, None)
    print(f"{url}")
    print(f"  URL={u_score:.4f}  SSL={s_score:.4f}")
    print(f"  Partial(2in):  final={res_partial['final_score']:.4f}  → {res_partial['prediction']}")
    print(f"  URL-only(1in): final={res_urlonly['final_score']:.4f}  → {res_urlonly['prediction']}")
    print()

# Direct MLP probe at specific URL scores
import numpy as np, torch

print("=" * 60)
print("Direct URL-only MLP probe:")
fm.model_url.eval()
for val in [0.01, 0.1, 0.3, 0.5, 0.6, 0.75, 0.85, 0.95, 0.999]:
    arr = np.array([[val]])
    scaled = fm.scaler_url.transform(arr)
    with torch.no_grad():
        out = fm.model_url(torch.FloatTensor(scaled))
    print(f"  URL={val:.3f} → MLP output={float(out):.4f}")

print("\nDirect Partial(2in) MLP probe (SSL=0.65 for all):")
fm.model_partial.eval()
for val in [0.01, 0.1, 0.3, 0.5, 0.6, 0.75, 0.85, 0.95, 0.999]:
    arr = np.array([[val, 0.65]])
    scaled = fm.scaler_partial.transform(arr)
    with torch.no_grad():
        out = fm.model_partial(torch.FloatTensor(scaled))
    print(f"  URL={val:.3f}, SSL=0.65 → MLP output={float(out):.4f}")
