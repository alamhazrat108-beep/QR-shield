"""
Self-contained validation harness.

Since we cannot pull real "QR-jacking" photos from the internet in this
sandbox (no network access), we PROCEDURALLY SYNTHESIZE two scenes using
OpenCV's own QR encoder:

  scene_clean.png    - a single QR code printed flat on a poster-like
                        background (no tamper).
  scene_overlay.png  - the SAME poster, but with a second, different QR
                        pasted on top as a rectangular "sticker": slight
                        rotation, a drop shadow, a visible cut-paper edge,
                        and a faint color/texture halo -- i.e. everything
                        a real QR-jacking sticker leaves behind.

We then run QRShieldDetector on both and print the fused risk scores.
This is a synthetic proof-of-concept for the judging demo; the same code
path runs unmodified on real camera photos.
"""

import cv2
import numpy as np
from detector import QRShieldDetector, annotate


def make_qr(data: str, box_size: int = 8) -> np.ndarray:
    enc = cv2.QRCodeEncoder.create()
    return enc.encode(data)  # returns a binary (0/255) square image


def build_poster(size=(900, 700)) -> np.ndarray:
    """A textured 'poster' background so the QR isn't floating on pure white."""
    h, w = size
    img = np.full((h, w, 3), (235, 230, 225), dtype=np.uint8)
    rng = np.random.default_rng(42)
    noise = rng.normal(0, 4, (h, w, 3))
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    cv2.rectangle(img, (30, 30), (w - 30, 120), (40, 90, 160), -1)
    cv2.putText(img, "SCAN & PAY", (60, 95), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3)
    cv2.putText(img, "Merchant: Sharma General Store", (60, h - 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (60, 60, 60), 2)
    return img


def paste_flat(poster, qr_img, top_left, target_size):
    qr3 = cv2.cvtColor(qr_img, cv2.COLOR_GRAY2BGR)
    qr3 = cv2.resize(qr3, target_size, interpolation=cv2.INTER_NEAREST)
    x, y = top_left
    poster[y:y + target_size[1], x:x + target_size[0]] = qr3
    return poster


def paste_overlay_sticker(poster, qr_img, center, target_size, angle_deg=6):
    """Simulate a hand-applied sticker: rotation, drop shadow, white cut border,
    slightly different tone (simulating different paper stock)."""
    h, w = target_size
    qr3 = cv2.cvtColor(qr_img, cv2.COLOR_GRAY2BGR)
    qr3 = cv2.resize(qr3, (w, h), interpolation=cv2.INTER_NEAREST)

    # add a white sticker border + faint off-white tint (different paper stock)
    border = 18
    sticker = np.full((h + 2 * border, w + 2 * border, 3), (250, 248, 240), dtype=np.uint8)
    sticker[border:border + h, border:border + w] = qr3
    sh, sw = sticker.shape[:2]

    # rotate the sticker slightly (hand-applied, not perfectly aligned)
    M = cv2.getRotationMatrix2D((sw / 2, sh / 2), angle_deg, 1.0)
    rot_size = int(sh * 1.3)
    M[0, 2] += (rot_size - sw) / 2
    M[1, 2] += (rot_size - sh) / 2
    rotated = cv2.warpAffine(sticker, M, (rot_size, rot_size),
                              borderValue=(0, 0, 0), flags=cv2.INTER_LINEAR)
    mask = cv2.warpAffine(np.full((sh, sw), 255, np.uint8), M, (rot_size, rot_size))

    cx, cy = center
    x0, y0 = cx - rot_size // 2, cy - rot_size // 2

    # drop shadow first (offset dark blob under the sticker)
    shadow = poster.copy()
    shadow_mask = np.zeros(poster.shape[:2], dtype=np.uint8)
    off = 6
    shadow_mask[y0 + off:y0 + off + rot_size, x0 + off:x0 + off + rot_size] = mask
    shadow_mask = cv2.GaussianBlur(shadow_mask, (15, 15), 0)
    dark = (poster.astype(np.int16) - 60).clip(0, 255).astype(np.uint8)
    poster = np.where(shadow_mask[..., None] > 20, dark, poster)

    # composite sticker
    roi = poster[y0:y0 + rot_size, x0:x0 + rot_size]
    m3 = cv2.merge([mask, mask, mask])
    blended = np.where(m3 > 0, rotated, roi)
    poster[y0:y0 + rot_size, x0:x0 + rot_size] = blended

    return poster


def main():
    det = QRShieldDetector()

    # ---------------- Scene 1: clean, single flat-printed QR ----------------
    clean = build_poster()
    qr_legit = make_qr("upi://pay?pa=sharmastore@okicici&pn=SharmaStore&am=250")
    clean = paste_flat(clean, qr_legit, top_left=(320, 220), target_size=(260, 260))
    cv2.imwrite("scene_clean.png", clean)

    findings_clean = det.analyze(clean)
    print("=" * 70)
    print("SCENE 1: Clean flat-printed QR")
    print("=" * 70)
    for f in findings_clean:
        print(f.summary())
    cv2.imwrite("scene_clean_annotated.png", annotate(clean, findings_clean))

    # ------------- Scene 2: same poster, malicious sticker overlay -----------
    # Realistic attack: the malicious sticker is pasted DIRECTLY ON TOP of
    # (fully covering) the legitimate QR at the exact same location, so a
    # victim scanning "the QR on the poster" scans the attacker's code.
    overlay_scene = build_poster()
    overlay_scene = paste_flat(overlay_scene, qr_legit, top_left=(320, 220), target_size=(260, 260))
    qr_malicious = make_qr("upi://pay?pa=attacker9988@fraudbank&pn=Sharma&am=250")
    legit_center = (320 + 260 // 2, 220 + 260 // 2)
    overlay_scene = paste_overlay_sticker(
        overlay_scene, qr_malicious, center=legit_center, target_size=(230, 230), angle_deg=6
    )
    cv2.imwrite("scene_overlay.png", overlay_scene)

    findings_overlay = det.analyze(overlay_scene)
    print()
    print("=" * 70)
    print("SCENE 2: Simulated QR-jacking sticker overlay")
    print("=" * 70)
    for f in findings_overlay:
        print(f.summary())
    cv2.imwrite("scene_overlay_annotated.png", annotate(overlay_scene, findings_overlay))

    print()
    print("=" * 70)
    print("RESULT SUMMARY")
    print("=" * 70)
    c_score = max([f.risk_score for f in findings_clean], default=0)
    o_score = max([f.risk_score for f in findings_overlay], default=0)
    print(f"Clean scene risk score   : {c_score:.1f}")
    print(f"Overlay scene risk score : {o_score:.1f}")
    print(f"Separation achieved      : {o_score - c_score:+.1f} points")


if __name__ == "__main__":
    main()
