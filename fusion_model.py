"""
Adaptive MLP Fusion Layer for combining phishing scores.

Three separate MLP networks trained for different scenarios:
  1. Full Fusion (3 inputs):    URL + Content + SSL  → when all 3 available
  2. Partial Fusion (2 inputs): URL + SSL            → when content is skipped
  3. URL-Only Fusion (1 input): URL                  → when only URL is available

Each MLP is trained independently so that each scenario is handled
by a dedicated model rather than ad-hoc weighting.

Classification categories:
  - phishing    (score >= upper threshold)
  - suspicious  (score between lower and upper thresholds)
  - legitimate  (score < lower threshold)
"""
import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import joblib
from sklearn.preprocessing import StandardScaler
from config import (
    FUSION_MODEL_PATH, FUSION_SCALER_PATH,
    FUSION_HIDDEN_DIMS,
    FUSION_LEARNING_RATE, FUSION_EPOCHS, FUSION_BATCH_SIZE,
    PHISHING_THRESHOLD, MODEL_DIR
)

# ─── Paths for the three fusion models ──────────────────────────────────────
FUSION_FULL_MODEL  = os.path.join(MODEL_DIR, "fusion_full_3in.pth")
FUSION_FULL_SCALER = os.path.join(MODEL_DIR, "fusion_full_3in_scaler.pkl")

FUSION_PARTIAL_MODEL  = os.path.join(MODEL_DIR, "fusion_partial_2in.pth")
FUSION_PARTIAL_SCALER = os.path.join(MODEL_DIR, "fusion_partial_2in_scaler.pkl")

FUSION_URL_MODEL  = os.path.join(MODEL_DIR, "fusion_url_1in.pth")
FUSION_URL_SCALER = os.path.join(MODEL_DIR, "fusion_url_1in_scaler.pkl")

# ─── Thresholds ─────────────────────────────────────────────────────────────
SUSPICIOUS_LOWER = 0.35   # below this → legitimate
SUSPICIOUS_UPPER = 0.65   # above this → phishing
                           # between    → suspicious


def _classify(score):
    """Map a phishing probability to a classification label."""
    if score >= SUSPICIOUS_UPPER:
        return "phishing"
    elif score >= SUSPICIOUS_LOWER:
        return "suspicious"
    else:
        return "legitimate"


# ═══════════════════════════════════════════════════════════════════════════
#  Generic MLP architecture (reused for all three variants)
# ═══════════════════════════════════════════════════════════════════════════

class FusionMLP(nn.Module):
    """
    Flexible MLP for fusing phishing scores.
    Input dimension is configurable (1, 2, or 3).
    """

    def __init__(self, input_dim=3, hidden_dims=None):
        super(FusionMLP, self).__init__()
        if hidden_dims is None:
            hidden_dims = FUSION_HIDDEN_DIMS

        layers = []
        prev_dim = input_dim

        for h_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, h_dim))
            layers.append(nn.BatchNorm1d(h_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(0.2))
            prev_dim = h_dim

        layers.append(nn.Linear(prev_dim, 1))
        layers.append(nn.Sigmoid())

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x).squeeze(-1)


# ═══════════════════════════════════════════════════════════════════════════
#  Helper: train a single MLP variant
# ═══════════════════════════════════════════════════════════════════════════

def _train_one_mlp(scores_array, labels, input_dim, model_path, scaler_path,
                   tag="", epochs=FUSION_EPOCHS, device=None):
    """
    Train one fusion MLP variant and save it.

    Args:
        scores_array: (N, input_dim) numpy array
        labels: (N,) numpy array of binary labels
        input_dim: number of input features (1, 2, or 3)
        model_path: path to save .pth
        scaler_path: path to save scaler .pkl
        tag: label for log messages
    Returns:
        (model, scaler, accuracy)
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print(f"\n  Training {tag} MLP  (input_dim={input_dim}, samples={len(labels)})...")

    scaler = StandardScaler()
    scaled = scaler.fit_transform(scores_array)

    X = torch.FloatTensor(scaled).to(device)
    y = torch.FloatTensor(labels).to(device)

    dataset = TensorDataset(X, y)
    loader = DataLoader(dataset, batch_size=FUSION_BATCH_SIZE, shuffle=True)

    model = FusionMLP(input_dim=input_dim).to(device)
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=FUSION_LEARNING_RATE)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.5)

    model.train()
    for epoch in range(epochs):
        total_loss = 0
        correct = 0
        total = 0

        for bx, by in loader:
            optimizer.zero_grad()
            out = model(bx)
            loss = criterion(out, by)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(by)
            predicted = (out >= 0.5).float()
            correct += (predicted == by).sum().item()
            total += len(by)

        scheduler.step()
        if (epoch + 1) % 10 == 0:
            print(f"    Epoch [{epoch+1}/{epochs}] "
                  f"Loss: {total_loss/total:.4f}  Acc: {correct/total:.4f}")

    # Final accuracy
    model.eval()
    with torch.no_grad():
        all_out = model(X)
        preds = (all_out >= 0.5).float()
        acc = (preds == y).sum().item() / len(y)
    print(f"  {tag} final accuracy: {acc:.4f}")

    # Save
    torch.save(model.state_dict(), model_path)
    joblib.dump(scaler, scaler_path)
    print(f"  {tag} model saved → {os.path.basename(model_path)}")

    return model, scaler, acc


# ═══════════════════════════════════════════════════════════════════════════
#  FusionModel — the public interface
# ═══════════════════════════════════════════════════════════════════════════

class FusionModel:
    """
    Adaptive MLP-based fusion that selects the appropriate sub-model
    depending on which component scores are available.

    Scenarios:
        ┌─────────────────────────┬──────────────────────┐
        │ Available scores        │ MLP used             │
        ├─────────────────────────┼──────────────────────┤
        │ URL + Content + SSL     │ Full (3-input)       │
        │ URL + SSL (no content)  │ Partial (2-input)    │
        │ URL only                │ URL-Only (1-input)   │
        └─────────────────────────┴──────────────────────┘
    """

    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # Full 3-input model
        self.model_full = None
        self.scaler_full = None

        # Partial 2-input model (URL + SSL)
        self.model_partial = None
        self.scaler_partial = None

        # URL-only 1-input model
        self.model_url = None
        self.scaler_url = None

        self.is_trained = False

    # ─── Training ───────────────────────────────────────────────────────

    def train(self, scores_3in, labels):
        """
        Train all three fusion MLPs.

        Args:
            scores_3in: (N, 3) array with [url_score, content_score, ssl_score]
            labels: (N,) binary labels
        """
        print("Training Adaptive Fusion MLPs...")
        print(f"  Device: {self.device}")
        labels_arr = np.array(labels)

        # ── 1) Full 3-input ──
        self.model_full, self.scaler_full, acc3 = _train_one_mlp(
            scores_3in, labels_arr, input_dim=3,
            model_path=FUSION_FULL_MODEL, scaler_path=FUSION_FULL_SCALER,
            tag="Full(3in)", device=self.device
        )

        # ── 2) Partial 2-input (URL + SSL) ──
        scores_2in = scores_3in[:, [0, 2]]   # columns 0=url, 2=ssl
        self.model_partial, self.scaler_partial, acc2 = _train_one_mlp(
            scores_2in, labels_arr, input_dim=2,
            model_path=FUSION_PARTIAL_MODEL, scaler_path=FUSION_PARTIAL_SCALER,
            tag="Partial(2in)", device=self.device
        )

        # ── 3) URL-only 1-input ──
        scores_1in = scores_3in[:, [0]]
        self.model_url, self.scaler_url, acc1 = _train_one_mlp(
            scores_1in, labels_arr, input_dim=1,
            model_path=FUSION_URL_MODEL, scaler_path=FUSION_URL_SCALER,
            tag="URL-only(1in)", device=self.device
        )

        self.is_trained = True

        # Also save legacy paths for backward compat
        self.save()

        print(f"\n  Adaptive Fusion training complete.")
        print(f"    Full(3in)    acc = {acc3:.4f}")
        print(f"    Partial(2in) acc = {acc2:.4f}")
        print(f"    URL-only(1in) acc = {acc1:.4f}")
        return acc3

    # ─── Prediction ─────────────────────────────────────────────────────

    def predict(self, url_score, content_score, ssl_score):
        """
        Predict final phishing score using the appropriate fusion MLP.

        Automatically selects:
            • Full(3in)     when URL + Content + SSL are all available
            • Partial(2in)  when content is skipped but SSL exists
            • URL-only(1in) when only URL score is available

        Returns dict with:
            final_score, prediction, component_scores,
            content_skipped, fusion_mode, confidence
        """
        if not self.is_trained:
            try:
                self.load()
            except Exception:
                return self._weighted_fallback(url_score, content_score, ssl_score)

        # Determine which model to use
        if content_score is not None:
            # All three scores available → Full(3in) MLP
            return self._predict_full(url_score, content_score, ssl_score)
        elif ssl_score is not None:
            # No content, but SSL available → Partial(2in) MLP
            return self._predict_partial(url_score, ssl_score)
        else:
            # Only URL → URL-only(1in) MLP
            return self._predict_url_only(url_score)

    def _predict_full(self, url_score, content_score, ssl_score):
        """3-input MLP prediction."""
        if self.model_full is not None and self.scaler_full is not None:
            try:
                scores = np.array([[url_score, content_score, ssl_score]])
                scaled = self.scaler_full.transform(scores)
                X = torch.FloatTensor(scaled).to(self.device)
                self.model_full.eval()
                with torch.no_grad():
                    final = float(self.model_full(X).item())

                return self._build_result(
                    final, url_score, content_score, ssl_score,
                    content_skipped=False, fusion_mode="Full MLP (URL+Content+SSL)"
                )
            except Exception:
                pass

        return self._weighted_fallback(url_score, content_score, ssl_score)

    def _predict_partial(self, url_score, ssl_score):
        """2-input MLP prediction (no content)."""
        if self.model_partial is not None and self.scaler_partial is not None:
            try:
                scores = np.array([[url_score, ssl_score]])
                scaled = self.scaler_partial.transform(scores)
                X = torch.FloatTensor(scaled).to(self.device)
                self.model_partial.eval()
                with torch.no_grad():
                    final = float(self.model_partial(X).item())

                return self._build_result(
                    final, url_score, None, ssl_score,
                    content_skipped=True, fusion_mode="Partial MLP (URL+SSL)"
                )
            except Exception:
                pass

        return self._weighted_fallback(url_score, None, ssl_score)

    def _predict_url_only(self, url_score):
        """1-input MLP prediction (URL only)."""
        if self.model_url is not None and self.scaler_url is not None:
            try:
                scores = np.array([[url_score]])
                scaled = self.scaler_url.transform(scores)
                X = torch.FloatTensor(scaled).to(self.device)
                self.model_url.eval()
                with torch.no_grad():
                    final = float(self.model_url(X).item())

                return self._build_result(
                    final, url_score, None, None,
                    content_skipped=True, fusion_mode="URL-only MLP"
                )
            except Exception:
                pass

        return self._weighted_fallback(url_score, None, None)

    # ─── Result builder ─────────────────────────────────────────────────

    @staticmethod
    def _build_result(final_score, url_score, content_score, ssl_score,
                      content_skipped, fusion_mode):
        """Build a standardised result dict."""
        prediction = _classify(final_score)
        return {
            'final_score': final_score,
            'prediction': prediction,
            'component_scores': {
                'url_score': url_score,
                'content_score': content_score,
                'ssl_score': ssl_score,
            },
            'content_skipped': content_skipped,
            'fusion_mode': fusion_mode,
            'confidence': abs(final_score - 0.5) * 2,
        }

    # ─── Fallback ───────────────────────────────────────────────────────

    def _weighted_fallback(self, url_score, content_score, ssl_score):
        """Weighted-average fallback when no MLP is available."""
        if content_score is not None and ssl_score is not None:
            final = 0.45 * url_score + 0.35 * content_score + 0.20 * ssl_score
            mode = "Weighted avg (URL+Content+SSL)"
        elif ssl_score is not None:
            final = 0.80 * url_score + 0.20 * ssl_score
            mode = "Weighted avg (URL+SSL)"
        else:
            final = url_score
            mode = "URL score only (fallback)"

        return self._build_result(
            final, url_score, content_score, ssl_score,
            content_skipped=(content_score is None),
            fusion_mode=mode
        )

    # ─── Persistence ────────────────────────────────────────────────────

    def save(self):
        """Save all models (also writes legacy paths for backward compat)."""
        # Legacy paths (so old code that references FUSION_MODEL_PATH still works)
        if self.model_full is not None:
            torch.save(self.model_full.state_dict(), FUSION_MODEL_PATH)
        if self.scaler_full is not None:
            joblib.dump(self.scaler_full, FUSION_SCALER_PATH)
        print("  Fusion models saved.")

    def load(self):
        """Load all three fusion sub-models (gracefully skips missing ones)."""
        loaded = []

        # Full 3-input
        try:
            self.scaler_full = joblib.load(FUSION_FULL_SCALER)
            self.model_full = FusionMLP(input_dim=3).to(self.device)
            state = torch.load(FUSION_FULL_MODEL, map_location=self.device,
                               weights_only=True)
            self.model_full.load_state_dict(state)
            self.model_full.eval()
            loaded.append("Full(3in)")
        except FileNotFoundError:
            # Try legacy single-model path
            try:
                self.scaler_full = joblib.load(FUSION_SCALER_PATH)
                self.model_full = FusionMLP(input_dim=3).to(self.device)
                state = torch.load(FUSION_MODEL_PATH, map_location=self.device,
                                   weights_only=True)
                self.model_full.load_state_dict(state)
                self.model_full.eval()
                loaded.append("Full(3in-legacy)")
            except Exception:
                pass

        # Partial 2-input
        try:
            self.scaler_partial = joblib.load(FUSION_PARTIAL_SCALER)
            self.model_partial = FusionMLP(input_dim=2).to(self.device)
            state = torch.load(FUSION_PARTIAL_MODEL, map_location=self.device,
                               weights_only=True)
            self.model_partial.load_state_dict(state)
            self.model_partial.eval()
            loaded.append("Partial(2in)")
        except FileNotFoundError:
            pass

        # URL-only 1-input
        try:
            self.scaler_url = joblib.load(FUSION_URL_SCALER)
            self.model_url = FusionMLP(input_dim=1).to(self.device)
            state = torch.load(FUSION_URL_MODEL, map_location=self.device,
                               weights_only=True)
            self.model_url.load_state_dict(state)
            self.model_url.eval()
            loaded.append("URL-only(1in)")
        except FileNotFoundError:
            pass

        self.is_trained = len(loaded) > 0
        if loaded:
            print(f"Fusion MLP model loaded. Sub-models: {', '.join(loaded)}")
        else:
            print("Fusion model not found. Using weighted average fallback.")
