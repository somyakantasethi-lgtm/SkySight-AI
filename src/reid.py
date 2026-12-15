"""Person re-identification: appearance embedders + persistent identity gallery.

ByteTrack gives short-lived numeric track IDs that change whenever a person is
lost (occlusion, leaving and re-entering the frame, camera cuts). The gallery
below turns those ephemeral IDs into persistent UUID identities by matching
OSNet appearance embeddings against prototypes of identities that are not
currently on screen.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field

import cv2
import numpy as np

from .config import ReidConfig, resolve_path

log = logging.getLogger(__name__)


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    vec = np.asarray(vec, dtype=np.float32)
    if vec.ndim == 1:
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 1e-12 else vec
    norm = np.linalg.norm(vec, axis=1, keepdims=True)
    return vec / np.maximum(norm, 1e-12)


# --------------------------------------------------------------------------- #
# Embedders
# --------------------------------------------------------------------------- #
class OSNetEmbedder:
    """OSNet appearance embedder (TorchReID weights, 512-d L2-normalised features)."""

    kind = "osnet"

    def __init__(self, model_name: str = "osnet_x0_25_msmt17", device: str = "cpu", weights_dir: str = "models/weights"):
        import torch

        from .osnet import build_osnet, load_osnet_weights

        self.model_name = model_name
        self.device = torch.device(device)
        self.dim = 512
        self.input_size = (256, 128)  # H, W expected by OSNet
        self._mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
        self._std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)
        self._torch = torch

        model = build_osnet(model_name)
        self.matched_layers = load_osnet_weights(model, model_name, resolve_path(weights_dir))
        self.model = model.to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    def _preprocess(self, crop_bgr: np.ndarray) -> np.ndarray:
        h, w = self.input_size
        img = cv2.resize(crop_bgr, (w, h), interpolation=cv2.INTER_LINEAR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        img = (img - self._mean) / self._std
        return np.transpose(img, (2, 0, 1))

    def embed(self, crops_bgr: list[np.ndarray], batch_size: int = 32) -> np.ndarray:
        if not crops_bgr:
            return np.zeros((0, self.dim), dtype=np.float32)
        batch = np.stack([self._preprocess(c) for c in crops_bgr], axis=0)
        feats = []
        with self._torch.inference_mode():
            for i in range(0, len(batch), batch_size):
                tensor = self._torch.from_numpy(batch[i : i + batch_size]).to(self.device)
                feats.append(self.model(tensor).float().cpu().numpy())
        return l2_normalize(np.concatenate(feats, axis=0))

    def describe(self) -> str:
        return f"OSNet ({self.model_name}, {self.matched_layers} layers)"


class ColorHistogramEmbedder:
    """Offline fallback: hue/saturation histograms of the body and its halves.

    Hue dominates and brightness (V) is ignored, which gives a basic
    illumination-tolerant clothing descriptor. Much weaker than OSNet, but it
    needs no weights or downloads, so the pipeline still works offline.
    """

    kind = "color-histogram"

    def __init__(self, hue_bins: int = 24, sat_bins: int = 16):
        self.hue_bins = hue_bins
        self.sat_bins = sat_bins
        self._sat_weight = 0.15
        self.dim = 3 * (hue_bins + sat_bins)  # 3 regions x (H + S)

    def _region_vector(self, roi: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        h = cv2.calcHist([hsv], [0], None, [self.hue_bins], [0, 180]).flatten()
        s = cv2.calcHist([hsv], [1], None, [self.sat_bins], [0, 256]).flatten()
        vec = np.concatenate([h, self._sat_weight * s])
        # sqrt + later L2 normalisation = Hellinger kernel, standard for histograms
        return np.sqrt(np.maximum(vec, 0.0))

    def embed(self, crops_bgr: list[np.ndarray], batch_size: int = 32) -> np.ndarray:
        if not crops_bgr:
            return np.zeros((0, self.dim), dtype=np.float32)
        out = np.zeros((len(crops_bgr), self.dim), dtype=np.float32)
        for i, crop in enumerate(crops_bgr):
            if crop.size == 0:
                continue
            h = crop.shape[0]
            bottom = crop[h // 2 :]
            if bottom.size == 0:
                bottom = crop
            regions = (crop, crop[: max(1, h // 2)], bottom)
            out[i] = np.concatenate([self._region_vector(r) for r in regions])
        return l2_normalize(out)

    def describe(self) -> str:
        return "colour-histogram fallback (OSNet unavailable)"


def build_embedder(reid_cfg: ReidConfig, device: str = "cpu"):
    """Create the best available embedder, or None if ReID is disabled."""
    if not reid_cfg.enabled:
        return None
    try:
        return OSNetEmbedder(reid_cfg.model, device=device, weights_dir=reid_cfg.weights_dir)
    except Exception as exc:  # network / disk / checkpoint problems
        if not reid_cfg.color_fallback:
            raise
        log.warning("OSNet embedder unavailable (%s); using colour-histogram fallback.", exc)
        return ColorHistogramEmbedder()


# --------------------------------------------------------------------------- #
# Identity gallery
# --------------------------------------------------------------------------- #
@dataclass
class Identity:
    id: str
    short_id: str
    class_name: str
    first_seen: float
    last_seen: float
    first_frame: int = 0
    last_frame: int = 0
    frames: int = 0
    segments: int = 1  # number of ByteTrack tracks merged into this identity
    reid_hits: int = 0  # times re-associated with a new track via appearance match
    active_track_id: int | None = None
    prototype: np.ndarray | None = None
    last_bbox: tuple[float, float, float, float] | None = None
    last_confidence: float = 0.0
    last_score: float | None = None  # similarity score of the latest re-association

    @property
    def is_active(self) -> bool:
        return self.active_track_id is not None


class IdentityGallery:
    """Maps ByteTrack track IDs to persistent UUID identities.

    A new track ID is either matched to the most similar inactive identity of
    the same class (cosine similarity >= ``threshold`` and seen within
    ``ttl_s``), or spawns a brand new identity. Only classes listed in
    ``reid_classes`` carry appearance prototypes; other objects simply get a
    fresh UUID per track.
    """

    def __init__(
        self,
        reid_classes: tuple[str, ...] | list[str] = ("person",),
        threshold: float = 0.55,
        ttl_s: float = 30.0,
        ema: float = 0.85,
        max_identities: int = 5000,
    ):
        self.reid_classes = set(reid_classes)
        self.threshold = float(threshold)
        self.ttl_s = float(ttl_s)
        self.ema = float(ema)
        self.max_identities = int(max_identities)
        self.identities: dict[str, Identity] = {}
        self._by_track: dict[int, str] = {}
        self.total_reid_hits = 0

    # ------------------------------------------------------------------ #
    def resolve(
        self,
        track_id: int,
        class_name: str,
        embedding: np.ndarray | None,
        t: float,
        frame_idx: int = 0,
        bbox: tuple[float, float, float, float] | None = None,
        confidence: float = 0.0,
    ) -> tuple[Identity, float | None]:
        """Return the persistent identity for a detection.

        Returns ``(identity, similarity)``. ``similarity`` is not None only when
        the track was matched to an existing, previously lost identity.
        """
        emb = None
        if embedding is not None and class_name in self.reid_classes:
            emb = l2_normalize(np.asarray(embedding, dtype=np.float32))

        existing_id = self._by_track.get(track_id)
        if existing_id is not None:
            ident = self.identities[existing_id]
            self._update(ident, t, frame_idx, bbox, confidence, emb)
            return ident, None

        best: Identity | None = None
        best_sim = -1.0
        if emb is not None:
            for ident in self.identities.values():
                if ident.class_name != class_name or ident.prototype is None or ident.active_track_id is not None:
                    continue
                if t - ident.last_seen > self.ttl_s:
                    continue
                sim = float(np.dot(emb, ident.prototype))
                if sim > best_sim:
                    best, best_sim = ident, sim

        if best is not None and best_sim >= self.threshold:
            best.reid_hits += 1
            best.segments += 1
            best.last_score = best_sim
            self.total_reid_hits += 1
            self._by_track[track_id] = best.id
            best.active_track_id = track_id
            self._update(best, t, frame_idx, bbox, confidence, emb)
            return best, best_sim

        ident = self._create(class_name, t, frame_idx, bbox, confidence, emb)
        ident.active_track_id = track_id
        self._by_track[track_id] = ident.id
        return ident, None

    # ------------------------------------------------------------------ #
    def _create(self, class_name, t, frame_idx, bbox, confidence, emb) -> Identity:
        if len(self.identities) >= self.max_identities:
            self._evict_oldest()
        uid = str(uuid.uuid4())
        ident = Identity(
            id=uid,
            short_id=uid.split("-")[0].upper()[:4],
            class_name=class_name,
            first_seen=t,
            last_seen=t,
            first_frame=frame_idx,
            last_frame=frame_idx,
            frames=1,
            active_track_id=None,
            prototype=emb.copy() if emb is not None else None,
            last_bbox=bbox,
            last_confidence=confidence,
        )
        self.identities[uid] = ident
        return ident

    def _update(self, ident: Identity, t, frame_idx, bbox, confidence, emb) -> None:
        ident.last_seen = max(ident.last_seen, t)
        ident.last_frame = max(ident.last_frame, frame_idx)
        ident.frames += 1
        if bbox is not None:
            ident.last_bbox = tuple(float(v) for v in bbox)
        ident.last_confidence = confidence
        if emb is not None:
            if ident.prototype is None:
                ident.prototype = emb.copy()
            else:
                alpha = self.ema
                ident.prototype = l2_normalize(alpha * ident.prototype + (1.0 - alpha) * emb)

    def release_missing(self, active_track_ids: set[int], t: float | None = None) -> None:
        """Free identities whose ByteTrack track vanished so they can be re-matched."""
        for track_id in list(self._by_track):
            if track_id in active_track_ids:
                continue
            uid = self._by_track.pop(track_id)
            ident = self.identities.get(uid)
            if ident is not None and ident.active_track_id == track_id:
                ident.active_track_id = None

    def _evict_oldest(self) -> None:
        candidates = [i for i in self.identities.values() if i.active_track_id is None]
        if not candidates:
            return
        oldest = min(candidates, key=lambda i: i.last_seen)
        self.identities.pop(oldest.id, None)

    # ------------------------------------------------------------------ #
    def active(self) -> list[Identity]:
        return [i for i in self.identities.values() if i.active_track_id is not None]

    def __len__(self) -> int:
        return len(self.identities)
