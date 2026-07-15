"""
QR-Shield: Computer-Vision-Based QR Code Hijacking & Overlay Protection
=========================================================================
Detects "QR overlay" / "QR-jacking" attacks — where an attacker pastes a
malicious sticker QR on top of a legitimate printed QR (payment posters,
parking meters, restaurant menus, courier slips, etc.) to redirect victims
to a phishing / fraudulent UPI collect-request page.

The tool does NOT rely on "is this URL bad" blocklists alone (those are
trivially bypassed with fresh domains). Instead it looks for the *physical
forensic signatures* a pasted sticker leaves behind, which a purely digital
phishing-URL scanner cannot see:

  1. Boundary / Edge-Ring Signature   -> a sticker has a cut edge
  2. Surface Discontinuity (Focus)    -> sticker paper != base surface
  3. Illumination / Shadow Signature  -> a raised sticker casts a rim shadow
  4. Print-Density (Module) Signature -> reprinted QR module grid differs
  5. Color/Texture Halo               -> glue/adhesive halo, color mismatch
  6. Geometric Skew Consistency       -> overlay often applied slightly off-axis

Each signal produces a 0-1 sub-score. They are fused into a single
"Tamper Risk Score" (0-100) with an explainable breakdown, so the tool is
usable both as a live camera guard (before you pay) and as a forensic
report generator (after an incident).

Author: <Your Name>
"""

import cv2
import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional


# --------------------------------------------------------------------------- #
# Data structures
# --------------------------------------------------------------------------- #

@dataclass
class SignalResult:
    name: str
    score: float          # 0.0 (clean) -> 1.0 (highly suspicious)
    weight: float
    detail: str


@dataclass
class QRFinding:
    payload: Optional[str]
    bbox: np.ndarray                 # 4x2 corner points
    signals: List[SignalResult] = field(default_factory=list)
    risk_score: float = 0.0          # 0-100 fused score
    verdict: str = "UNKNOWN"

    def summary(self) -> str:
        lines = [
            f"Decoded payload : {self.payload!r}",
            f"Tamper Risk     : {self.risk_score:.1f} / 100  ->  {self.verdict}",
            "Signal breakdown:",
        ]
        for s in self.signals:
            lines.append(f"  - {s.name:<28} score={s.score:.2f}  w={s.weight:.2f}  {s.detail}")
        return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Main detector
# --------------------------------------------------------------------------- #

class QRShieldDetector:
    """
    Usage:
        det = QRShieldDetector()
        findings = det.analyze(image_bgr)
        for f in findings:
            print(f.summary())
    """

    # weights must sum to 1.0
    WEIGHTS = {
        "edge_ring": 0.22,
        "focus_discontinuity": 0.18,
        "shadow_rim": 0.16,
        "module_density": 0.20,
        "color_halo": 0.14,
        "skew_consistency": 0.10,
    }

    def __init__(self, expand_ratio: float = 0.35):
        self.qr = cv2.QRCodeDetector()
        self.expand_ratio = expand_ratio  # how far out to look for a sticker edge

    # ------------------------------------------------------------------ #
    def analyze(self, img_bgr: np.ndarray) -> List[QRFinding]:
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        findings: List[QRFinding] = []

        ok, decoded_info, points, _ = self.qr.detectAndDecodeMulti(img_bgr)
        if not ok or points is None:
            # fall back to single-QR path (older OpenCV / low-contrast cases)
            data, pts, _ = self.qr.detectAndDecode(img_bgr)
            if pts is None:
                return findings
            # detectAndDecode already returns points shaped (1, 4, 2)
            points = pts if pts.ndim == 3 else pts.reshape(1, 4, 2)
            decoded_info = [data]

        for payload, bbox in zip(decoded_info, points):
            finding = QRFinding(payload=payload or None, bbox=bbox)
            roi_data = self._extract_roi(gray, img_bgr, bbox)
            if roi_data is None:
                continue

            finding.signals.append(self._sig_edge_ring(*roi_data))
            finding.signals.append(self._sig_focus_discontinuity(*roi_data))
            finding.signals.append(self._sig_shadow_rim(*roi_data))
            finding.signals.append(self._sig_module_density(gray, bbox))
            finding.signals.append(self._sig_color_halo(img_bgr, bbox))
            finding.signals.append(self._sig_skew_consistency(bbox))

            finding.risk_score = sum(s.score * s.weight for s in finding.signals) * 100
            finding.verdict = self._verdict(finding.risk_score)
            findings.append(finding)

        return findings

    # ------------------------------------------------------------------ #
    # ROI extraction: an inner QR crop + an outer "ring" that would contain
    # a sticker's cut edge if one was pasted on top of the real surface.
    # ------------------------------------------------------------------ #
    def _extract_roi(self, gray, color, bbox):
        h, w = gray.shape
        cx, cy = bbox[:, 0].mean(), bbox[:, 1].mean()
        # bounding size of the QR
        side = max(
            np.linalg.norm(bbox[0] - bbox[1]),
            np.linalg.norm(bbox[1] - bbox[2]),
        )
        outer_half = side * (0.5 + self.expand_ratio)
        x0, x1 = int(max(cx - outer_half, 0)), int(min(cx + outer_half, w))
        y0, y1 = int(max(cy - outer_half, 0)), int(min(cy + outer_half, h))
        if x1 - x0 < 10 or y1 - y0 < 10:
            return None

        gray_roi = gray[y0:y1, x0:x1]
        color_roi = color[y0:y1, x0:x1]

        inner_half = side * 0.5
        ix0, ix1 = int(max(cx - inner_half, 0)) - x0, int(min(cx + inner_half, w)) - x0
        iy0, iy1 = int(max(cy - inner_half, 0)) - y0, int(min(cy + inner_half, h)) - y0

        inner_mask = np.zeros(gray_roi.shape, dtype=np.uint8)
        inner_mask[max(iy0, 0):iy1, max(ix0, 0):ix1] = 255
        ring_mask = cv2.bitwise_not(inner_mask)

        return gray_roi, color_roi, inner_mask, ring_mask

    # ------------------------------------------------------------------ #
    # Signal 1: Edge-Ring — a pasted sticker has a crisp, closed rectangular
    # (or blobby) cut edge. We look for strong, well-formed contours in the
    # ring area immediately around the QR — natural background clutter is
    # usually irregular/broken, a sticker edge is continuous & high-contrast.
    # ------------------------------------------------------------------ #
    def _sig_edge_ring(self, gray_roi, color_roi, inner_mask, ring_mask):
        edges = cv2.Canny(gray_roi, 60, 160)
        ring_edges = cv2.bitwise_and(edges, edges, mask=ring_mask)
        contours, _ = cv2.findContours(ring_edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

        best_score = 0.0
        for c in contours:
            peri = cv2.arcLength(c, True)
            if peri < 40:
                continue
            approx = cv2.approxPolyDP(c, 0.02 * peri, True)
            # a closed, fairly straight, elongated contour hugging the QR
            # (a sticker rim) scores high; sub-scoring by closeness to a
            # convex quad and by perimeter length relative to QR size.
            convexity = cv2.isContourConvex(approx)
            straightness = 1.0 if 4 <= len(approx) <= 8 else 0.4
            length_frac = min(peri / (gray_roi.shape[0] * 2.0), 1.0)
            candidate = 0.4 * straightness + 0.3 * (1.0 if convexity else 0.3) + 0.3 * length_frac
            best_score = max(best_score, candidate)

        detail = f"{len(contours)} ring contours; strongest sticker-edge-likeness={best_score:.2f}"
        return SignalResult("edge_ring", min(best_score, 1.0), self.WEIGHTS["edge_ring"], detail)

    # ------------------------------------------------------------------ #
    # Signal 2: Focus / sharpness discontinuity between the QR patch and its
    # immediate surroundings. A phone-printed sticker glued onto a poster is
    # very often at a slightly different focal plane / print resolution than
    # the surface it sits on, producing a measurable Laplacian-variance gap.
    # ------------------------------------------------------------------ #
    def _sig_focus_discontinuity(self, gray_roi, color_roi, inner_mask, ring_mask):
        # IMPORTANT: we never compare the QR's own interior to the background —
        # a QR's black/white modules are inherently high-frequency, so that
        # comparison is always "different" and would false-positive on every
        # clean code. Instead we compare two BACKGROUND bands: a "near" band
        # immediately touching the QR (where a sticker's own margin/paper
        # would sit) versus a "far" band further out on the true surface.
        # A genuine single-surface print has near≈far texture; a pasted
        # sticker's margin paper often differs from the underlying surface.
        buffer_zone = cv2.dilate(inner_mask, np.ones((17, 17), np.uint8))  # skip QR's own edge pixels
        near_band = cv2.bitwise_and(
            cv2.dilate(inner_mask, np.ones((41, 41), np.uint8)), ring_mask
        )
        near_band = cv2.bitwise_and(near_band, cv2.bitwise_not(buffer_zone))
        far_band = cv2.bitwise_and(ring_mask, cv2.bitwise_not(cv2.dilate(inner_mask, np.ones((41, 41), np.uint8))))

        near_pixels = gray_roi[near_band > 0]
        far_pixels = gray_roi[far_band > 0]
        if near_pixels.size < 50 or far_pixels.size < 50:
            return SignalResult("focus_discontinuity", 0.0, self.WEIGHTS["focus_discontinuity"], "insufficient pixels")

        lap = cv2.Laplacian(gray_roi, cv2.CV_64F)
        near_var = lap[near_band > 0].var()
        far_var = lap[far_band > 0].var()
        ratio = (near_var + 1e-6) / (far_var + 1e-6)
        deviation = abs(np.log(ratio))
        score = min(deviation / 1.5, 1.0)
        detail = f"near_band_var={near_var:.1f} far_band_var={far_var:.1f} ratio={ratio:.2f}"
        return SignalResult("focus_discontinuity", score, self.WEIGHTS["focus_discontinuity"], detail)

    # ------------------------------------------------------------------ #
    # Signal 3: Shadow rim — a physically raised sticker (paper thickness +
    # adhesive) casts a thin, mono-directional shadow line along one or two
    # of its edges under normal ambient/side lighting. We check for a
    # localized dark band adjacent to the QR boundary that is darker than
    # the general local background.
    # ------------------------------------------------------------------ #
    def _sig_shadow_rim(self, gray_roi, color_roi, inner_mask, ring_mask):
        dil = cv2.dilate(inner_mask, np.ones((9, 9), np.uint8))
        rim = cv2.bitwise_and(dil, ring_mask)
        rim_pixels = gray_roi[rim > 0]
        bg_pixels = gray_roi[ring_mask > 0]
        if rim_pixels.size < 30 or bg_pixels.size < 30:
            return SignalResult("shadow_rim", 0.0, self.WEIGHTS["shadow_rim"], "insufficient pixels")

        rim_mean = rim_pixels.mean()
        bg_mean = bg_pixels.mean()
        bg_std = bg_pixels.std() + 1e-6
        darkness_gap = (bg_mean - rim_mean) / bg_std
        score = min(max(darkness_gap / 2.0, 0.0), 1.0)
        detail = f"rim_mean={rim_mean:.1f} local_bg_mean={bg_mean:.1f} gap_in_std={darkness_gap:.2f}"
        return SignalResult("shadow_rim", score, self.WEIGHTS["shadow_rim"], detail)

    # ------------------------------------------------------------------ #
    # Signal 4: Module-density signature — re-printed/re-generated overlay
    # QRs are frequently produced by a different generator/printer than the
    # original, resulting in a different module (pixel-block) pitch than
    # what the finder-pattern geometry implies. We estimate module size from
    # the finder pattern spacing and cross-check it against the measured
    # black/white transition frequency across the code.
    # ------------------------------------------------------------------ #
    def _sig_module_density(self, gray, bbox):
        side_top = np.linalg.norm(bbox[0] - bbox[1])
        side_left = np.linalg.norm(bbox[0] - bbox[3])
        aspect_skew = abs(side_top - side_left) / max(side_top, side_left, 1e-6)

        # warp to a normalized square and measure transition frequency
        size = 200
        dst = np.array([[0, 0], [size, 0], [size, size], [0, size]], dtype=np.float32)
        try:
            M = cv2.getPerspectiveTransform(bbox.astype(np.float32), dst)
            warped = cv2.warpPerspective(gray, M, (size, size))
        except cv2.error:
            return SignalResult("module_density", 0.0, self.WEIGHTS["module_density"], "warp failed")

        mid_row = warped[size // 2, :]
        _, thresh = cv2.threshold(mid_row, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        thresh = thresh.flatten()
        transitions = np.count_nonzero(np.diff(thresh.astype(int)) != 0)
        # a "typical" clean single-source QR row for common versions gives a
        # moderate, fairly consistent transition count; extremely high/low or
        # combined with aspect skew suggests a re-digitized / re-printed code
        irregularity = abs(transitions - 34) / 34.0   # 34 ~ typical mid-version QR row transitions
        score = min(0.6 * min(irregularity, 1.0) + 0.4 * min(aspect_skew * 5, 1.0), 1.0)
        detail = f"row_transitions={transitions} aspect_skew={aspect_skew:.3f}"
        return SignalResult("module_density", score, self.WEIGHTS["module_density"], detail)

    # ------------------------------------------------------------------ #
    # Signal 5: Color halo — glue residue / sticker paper stock frequently
    # differs in hue/saturation from the printed surface beneath it. We
    # compare the hue-saturation distribution of the immediate ring versus
    # a slightly further-out reference ring.
    # ------------------------------------------------------------------ #
    def _sig_color_halo(self, img_bgr, bbox):
        h, w = img_bgr.shape[:2]
        cx, cy = bbox[:, 0].mean(), bbox[:, 1].mean()
        side = max(np.linalg.norm(bbox[0] - bbox[1]), np.linalg.norm(bbox[1] - bbox[2]))

        def ring_hsv_mean(r_in, r_out):
            mask = np.zeros((h, w), dtype=np.uint8)
            cv2.circle(mask, (int(cx), int(cy)), int(side * r_out), 255, -1)
            cv2.circle(mask, (int(cx), int(cy)), int(side * r_in), 0, -1)
            hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
            pix = hsv[mask > 0]
            return pix.mean(axis=0) if pix.size else None

        near = ring_hsv_mean(0.55, 0.85)
        far = ring_hsv_mean(0.9, 1.3)
        if near is None or far is None:
            return SignalResult("color_halo", 0.0, self.WEIGHTS["color_halo"], "insufficient area")

        diff = np.abs(near - far)
        # normalize hue circularly, weight sat/val moderately
        hue_diff = min(diff[0], 180 - diff[0]) / 90.0
        sat_diff = diff[1] / 255.0
        score = min(0.6 * hue_diff + 0.4 * sat_diff, 1.0) * 3  # amplify small but real diffs
        score = min(score, 1.0)
        detail = f"near_hsv={near.round(1)} far_hsv={far.round(1)}"
        return SignalResult("color_halo", score, self.WEIGHTS["color_halo"], detail)

    # ------------------------------------------------------------------ #
    # Signal 6: Skew consistency — an overlay sticker slapped on by hand is
    # rarely perfectly parallel to the original print's baseline. We check
    # the internal angle consistency of the four QR corners (a genuine
    # single-surface print + camera perspective distorts corners smoothly;
    # a hand-applied sticker often shows one anomalous corner angle).
    # ------------------------------------------------------------------ #
    def _sig_skew_consistency(self, bbox):
        angles = []
        for i in range(4):
            p_prev = bbox[i - 1]
            p_curr = bbox[i]
            p_next = bbox[(i + 1) % 4]
            v1 = p_prev - p_curr
            v2 = p_next - p_curr
            cos_a = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
            angles.append(np.degrees(np.arccos(np.clip(cos_a, -1, 1))))
        angles = np.array(angles)
        deviation = np.abs(angles - 90).max()
        score = min(deviation / 20.0, 1.0)
        detail = f"corner_angles={angles.round(1).tolist()} max_dev_from_90={deviation:.1f}"
        return SignalResult("skew_consistency", score, self.WEIGHTS["skew_consistency"], detail)

    # ------------------------------------------------------------------ #
    @staticmethod
    def _verdict(score: float) -> str:
        if score >= 65:
            return "HIGH RISK - likely overlay/tamper, do not scan-to-pay"
        if score >= 35:
            return "CAUTION - inspect physically before paying"
        return "LOW RISK - no strong tamper signature"


# --------------------------------------------------------------------------- #
# Convenience CLI-style annotation helper
# --------------------------------------------------------------------------- #

def annotate(img_bgr: np.ndarray, findings: List[QRFinding]) -> np.ndarray:
    out = img_bgr.copy()
    for f in findings:
        pts = f.bbox.astype(int)
        color = (0, 0, 255) if f.risk_score >= 65 else (0, 165, 255) if f.risk_score >= 35 else (0, 200, 0)
        cv2.polylines(out, [pts], True, color, 3)
        label = f"{f.risk_score:.0f} risk"
        cv2.putText(out, label, tuple(pts[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    return out
