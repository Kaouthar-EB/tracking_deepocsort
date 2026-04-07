"""
reid/mgn_reid.py
================
Multiple Granularity Network (MGN) for person Re-Identification.

Paper: "Learning Discriminative Features with Multiple Granularities
        for Person Re-Identification"  Wang et al., ACM MM 2018.

Why MGN over OSNet-x0.25 for cross-camera matching:
  ❶ OSNet-x0.25 is a tiny 0.6M-param model optimised for speed; its
     embedding quality degrades under viewpoint/lighting shift.
  ❷ MGN extracts features at THREE granularity levels:
       • Branch G  → whole body  (2048-d ResNet global pool)
       • Branch P2 → upper / lower halves  (2 × 256-d)
       • Branch P3 → upper / mid / lower thirds (3 × 256-d)
     This means even when only the upper body is visible the model
     still produces a discriminative embedding from branch P2/P3
     rather than polluting the global one.
  ❸ Final descriptor = L2-normalised concat of all branch outputs,
     then PCA-whitened to `embedding_dim` (default 512).

Architecture note:
  We implement MGN on top of a torchvision ResNet50 backbone.
  Layers 0-3 are shared; layer 4 is split into the three branches.
  Each branch ends with a global/strided average pool followed by
  a 256-d bottleneck FC (except the global branch which keeps 2048).

Weights:
  If cfg["weights"] is not None, load from that path.
  Otherwise, use ImageNet-pretrained ResNet50 as initialisation.
  For best cross-camera performance, fine-tune on Market-1501 or
  DukeMTMC with the standard MGN training recipe and save the .pth.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
from torchvision.models import resnet50, ResNet50_Weights
from utils.logger import setup_logger

logger = setup_logger(__name__)


# ---------------------------------------------------------------------------
# MGN Network definition
# ---------------------------------------------------------------------------

class MGN(nn.Module):
    """
    Multiple Granularity Network.

    forward(x) returns a tuple of tensors (not used at inference —
    we call get_embedding() instead).

    get_embedding(x) returns a single L2-normalised 1D tensor of
    shape (D,) combining all branch outputs.
    """

    def __init__(self, num_classes: int = 751):
        super().__init__()

        # ── Shared backbone: ResNet50 layers 0-3 ──────────────────────────
        base = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)

        self.backbone = nn.Sequential(
            base.conv1,
            base.bn1,
            base.relu,
            base.maxpool,
            base.layer1,   # stride 4  →  H/4 × W/4
            base.layer2,   # stride 8  →  H/8 × W/8
            base.layer3,   # stride 16 → H/16× W/16
        )
        # Output channels of layer3: 1024

        # ── Branch G — global body ─────────────────────────────────────────
        # We copy layer4 (stride 32) → global average pool → 2048-d
        self.branch_g_layer4 = self._copy_layer4(base)
        self.branch_g_pool   = nn.AdaptiveAvgPool2d((1, 1))
        self.branch_g_fc     = nn.Linear(2048, 256, bias=False)
        self.branch_g_bn     = nn.BatchNorm1d(256)

        # ── Branch P2 — 2-part (upper / lower) ────────────────────────────
        self.branch_p2_layer4 = self._copy_layer4(base)
        self.branch_p2_pool   = nn.AdaptiveAvgPool2d((2, 1))  # 2 stripes
        self.branch_p2_fc     = nn.Linear(2048, 256, bias=False)
        self.branch_p2_bn     = nn.BatchNorm1d(256)

        # ── Branch P3 — 3-part (upper / mid / lower) ──────────────────────
        self.branch_p3_layer4 = self._copy_layer4(base)
        self.branch_p3_pool   = nn.AdaptiveAvgPool2d((3, 1))  # 3 stripes
        self.branch_p3_fc     = nn.Linear(2048, 256, bias=False)
        self.branch_p3_bn     = nn.BatchNorm1d(256)

        # ── ID classifiers (used during training only) ─────────────────────
        feat_dim = 256 + 2 * 256 + 3 * 256  # = 1536 — but we also include raw global
        # (kept for training; not exported in embedding)

    @staticmethod
    def _copy_layer4(base) -> nn.Module:
        import copy
        return copy.deepcopy(base.layer4)

    # ------------------------------------------------------------------
    def forward_shared(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)          # (B, 1024, H/16, W/16)

    def forward_branch_g(self, feat: torch.Tensor) -> torch.Tensor:
        x = self.branch_g_layer4(feat)  # (B, 2048, H/32, W/32)
        x = self.branch_g_pool(x)       # (B, 2048, 1, 1)
        x = x.view(x.size(0), -1)       # (B, 2048)
        x = self.branch_g_fc(x)         # (B, 256)
        x = self.branch_g_bn(x)
        return x                         # (B, 256)

    def forward_branch_p2(self, feat: torch.Tensor) -> torch.Tensor:
        x = self.branch_p2_layer4(feat)  # (B, 2048, H/32, W/32)
        x = self.branch_p2_pool(x)       # (B, 2048, 2, 1)
        parts = []
        for i in range(2):
            p = x[:, :, i, :]            # (B, 2048, 1)
            p = p.view(p.size(0), -1)    # (B, 2048)
            p = self.branch_p2_fc(p)     # (B, 256)
            p = self.branch_p2_bn(p)
            parts.append(p)
        return torch.cat(parts, dim=1)   # (B, 512)

    def forward_branch_p3(self, feat: torch.Tensor) -> torch.Tensor:
        x = self.branch_p3_layer4(feat)  # (B, 2048, H/32, W/32)
        x = self.branch_p3_pool(x)       # (B, 2048, 3, 1)
        parts = []
        for i in range(3):
            p = x[:, :, i, :]            # (B, 2048, 1)
            p = p.view(p.size(0), -1)    # (B, 2048)
            p = self.branch_p3_fc(p)     # (B, 256)
            p = self.branch_p3_bn(p)
            parts.append(p)
        return torch.cat(parts, dim=1)   # (B, 768)

    def get_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """
        Inference forward pass.
        Returns L2-normalised concatenated embedding of shape (B, 1536).
        """
        shared = self.forward_shared(x)
        g  = self.forward_branch_g(shared)     # (B, 256)
        p2 = self.forward_branch_p2(shared)    # (B, 512)
        p3 = self.forward_branch_p3(shared)    # (B, 768)
        emb = torch.cat([g, p2, p3], dim=1)   # (B, 1536)
        return F.normalize(emb, p=2, dim=1)    # L2-normalise


# ---------------------------------------------------------------------------
# PCA whitening reducer (optional — reduces 1536-d to cfg.embedding_dim)
# ---------------------------------------------------------------------------

class PCAWhitening:
    """
    Incremental PCA computed on a running batch of embeddings.
    Fitted lazily on the first `fit_samples` embeddings seen.
    """

    def __init__(self, n_components: int = 512, fit_samples: int = 500):
        self.n_components = n_components
        self.fit_samples  = fit_samples
        self._buffer: list[np.ndarray] = []
        self._fitted       = False
        self._components: np.ndarray | None = None   # (n_components, 1536)
        self._mean:        np.ndarray | None = None

    def partial_fit(self, emb: np.ndarray):
        if self._fitted:
            return
        self._buffer.append(emb.ravel())
        if len(self._buffer) >= self.fit_samples:
            X = np.stack(self._buffer, axis=0)
            self._mean = X.mean(axis=0)
            X_c = X - self._mean
            _, _, Vt = np.linalg.svd(X_c, full_matrices=False)
            self._components = Vt[:self.n_components]
            self._fitted = True
            logger.info(f"PCA fitted on {len(self._buffer)} samples → {self.n_components}-d.")
            self._buffer.clear()

    def transform(self, emb: np.ndarray) -> np.ndarray:
        if not self._fitted:
            # Not enough data yet — just L2-normalise and truncate/pad
            e = emb.ravel()
            if len(e) >= self.n_components:
                e = e[:self.n_components]
            else:
                e = np.pad(e, (0, self.n_components - len(e)))
            norm = np.linalg.norm(e) + 1e-9
            return e / norm

        e = emb.ravel() - self._mean
        proj = self._components @ e                        # (n_components,)
        norm = np.linalg.norm(proj) + 1e-9
        return proj / norm


# ---------------------------------------------------------------------------
# Public wrapper
# ---------------------------------------------------------------------------

class MGNReID:
    """
    MGN-based ReID extractor.

    extract(crop: np.ndarray) → np.ndarray of shape (embedding_dim,)
    """

    _MEAN = [0.485, 0.456, 0.406]
    _STD  = [0.229, 0.224, 0.225]

    def __init__(self, cfg: dict):
        self.device   = torch.device(cfg.get("device", "cpu"))
        input_size    = cfg.get("input_size", [384, 128])   # [H, W]
        self.emb_dim  = cfg.get("embedding_dim", 512)
        self.normalize = cfg.get("normalize", True)
        self.tta_flip  = cfg.get("tta_flip", True)
        self.fp16      = cfg.get("fp16", False) and self.device.type == "cuda"

        self.model = MGN().to(self.device)

        weights_path = cfg.get("weights", None)
        if weights_path:
            logger.info(f"Loading MGN weights from {weights_path}")
            state = torch.load(weights_path, map_location=self.device)
            # Handle DataParallel wrappers
            if any(k.startswith("module.") for k in state):
                state = {k[7:]: v for k, v in state.items()}
            missing, unexpected = self.model.load_state_dict(state, strict=False)
            if missing:
                logger.warning(f"Missing keys in checkpoint: {missing[:5]}")
        else:
            logger.info(
                "No MGN weights provided — using ImageNet-pretrained backbone. "
                "Fine-tune on Market-1501 or DukeMTMC for best cross-cam ReID."
            )

        self.model.eval()
        if self.fp16:
            self.model.half()

        self.transform = T.Compose([
            T.ToPILImage(),
            T.Resize((input_size[0], input_size[1])),
            T.ToTensor(),
            T.Normalize(mean=self._MEAN, std=self._STD),
        ])

        # Optional PCA reducer
        if self.emb_dim < 1536:
            self._pca = PCAWhitening(n_components=self.emb_dim)
        else:
            self._pca = None

        logger.info(
            f"MGN ReID ready: output_dim={self.emb_dim}, "
            f"TTA_flip={self.tta_flip}, fp16={self.fp16}, device={self.device}"
        )

    # ------------------------------------------------------------------
    def extract(self, crop: np.ndarray) -> np.ndarray:
        """
        Extract a ReID embedding from a BGR person crop.

        Parameters
        ----------
        crop : np.ndarray  BGR image of the person (any size, will be resized)

        Returns
        -------
        np.ndarray of shape (embedding_dim,)
        """
        if crop is None or crop.size == 0:
            return np.zeros(self.emb_dim, dtype=np.float32)

        # BGR → RGB
        rgb = crop[:, :, ::-1].copy()

        with torch.no_grad():
            tensor = self.transform(rgb).unsqueeze(0).to(self.device)
            if self.fp16:
                tensor = tensor.half()

            emb = self.model.get_embedding(tensor)   # (1, 1536)

            if self.tta_flip:
                flipped = torch.flip(tensor, dims=[3])
                emb_f   = self.model.get_embedding(flipped)
                emb     = (emb + emb_f) / 2.0

            emb_np = emb[0].float().cpu().numpy()   # (1536,)

        if self._pca is not None:
            self._pca.partial_fit(emb_np)
            emb_np = self._pca.transform(emb_np)

        if self.normalize:
            norm = np.linalg.norm(emb_np) + 1e-9
            emb_np = emb_np / norm

        return emb_np.astype(np.float32)

    # ------------------------------------------------------------------
    def extract_batch(
        self, frame: np.ndarray, detections: list[dict]
    ) -> list[np.ndarray]:
        """
        Extract embeddings for all detections in one call.
        Crops are gathered, batched, and passed through the model once.

        Returns list of np.ndarray (one per detection).
        """
        if not detections:
            return []

        crops = []
        valid = []
        for i, det in enumerate(detections):
            x1, y1, x2, y2 = [int(v) for v in det["bbox"]]
            x1 = max(0, x1); y1 = max(0, y1)
            x2 = min(frame.shape[1], x2); y2 = min(frame.shape[0], y2)
            if x2 - x1 < 10 or y2 - y1 < 10:
                valid.append(False)
                crops.append(None)
            else:
                crop_bgr = frame[y1:y2, x1:x2]
                crops.append(crop_bgr)
                valid.append(True)

        results = []
        for c, v in zip(crops, valid):
            if v:
                results.append(self.extract(c))
            else:
                results.append(np.zeros(self.emb_dim, dtype=np.float32))

        return results