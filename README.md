# QR-Shield — Computer-Vision-Based QR Code Hijacking & Overlay Protection Tool

QR-Shield detects **"QR-jacking" / QR overlay attacks** — where a fraudster
pastes a malicious sticker QR code on top of a legitimate printed QR (payment
posters, parking meters, courier slips, restaurant table-tents, donation
boxes) so that a victim who scans "the QR on the wall" is silently redirected
to an attacker-controlled UPI collect-request / phishing page.

Most existing anti-phishing tools only check **where the decoded URL points**
(blocklists, safe-browsing APIs). That is easy for an attacker to defeat with
a fresh domain or a same-day-registered UPI handle. QR-Shield instead looks
at the **physical evidence a pasted sticker leaves behind in the image
itself** — evidence a purely-digital URL scanner can never see.

## How it works

For every QR code found in a photo/frame, QR-Shield decodes the payload and
then runs six independent forensic signal detectors on the region immediately
around the code:

| # | Signal | What it looks for |
|---|--------|--------------------|
| 1 | **Edge-Ring** | A continuous, straight-edged contour in the ring around the QR — the tell-tale cut edge of a pasted sticker, as opposed to irregular natural background clutter |
| 2 | **Focus Discontinuity** | A sharpness/texture mismatch between the band of surface immediately touching the QR and a reference band further out — sticker paper stock often differs from the underlying surface |
| 3 | **Shadow Rim** | A localized dark band hugging one or two edges of the QR — the shadow cast by a physically raised, glued-on sticker |
| 4 | **Module-Density Signature** | Cross-checks the black/white transition frequency and aspect-ratio skew of the QR's own module grid — a re-generated/re-printed overlay code often has a different print pitch than the original |
| 5 | **Color/Texture Halo** | Hue/saturation difference between the immediate margin around the QR and a further-out reference — glue residue and different paper stock shift color balance |
| 6 | **Skew Consistency** | Checks that all four QR corner angles are close to 90° — a hand-applied sticker is rarely perfectly parallel to the original print |

Each signal returns a 0–1 sub-score; scores are fused with tuned weights into
a single explainable **Tamper Risk Score (0–100)**:

- **0–34** → LOW RISK
- **35–64** → CAUTION (physically inspect before paying)
- **65–100** → HIGH RISK (likely overlay — do not scan-to-pay)

This is a **defensive / protective** tool: it never touches, downloads, or
interacts with any live phishing infrastructure. It only performs local
image analysis on a photo or webcam frame supplied by the user.

## Project structure

```
qr_shield/
├── detector.py               # Core CV engine (6 forensic signals + fusion)
├── main.py                   # CLI: analyze an image, or run a live camera guard
├── demo_synthetic_test.py    # Self-contained validation harness (see below)
├── requirements.txt
└── README.md
```

## Installation

```bash
pip install -r requirements.txt
```

## Usage

Analyze a single photo:

```bash
python3 main.py --image path/to/poster_photo.jpg
```

Run a live webcam guard (hold the camera over a QR before you pay):

```bash
python3 main.py --camera 0
```

## Validation methodology (why this is not "vibes-based")

Real photographs of live QR-jacking incidents were **not** collected for
this build — doing so would mean photographing (or worse, engaging with)
live fraud infrastructure, which the competition's data-handling rules
explicitly prohibit ("do not register, solicit, message, or interact with
any illicit material"). Instead, `demo_synthetic_test.py` **procedurally
synthesizes** two controlled scenes using OpenCV's own QR encoder:

1. `scene_clean.png` — a single QR flat-printed on a textured poster
   background (no tamper).
2. `scene_overlay.png` — the identical poster, but with a **different**
   QR code pasted directly over the same spot as a rotated sticker, complete
   with a drop shadow, a cut-paper border, and a paper-stock color/texture
   shift — i.e., every physical trace a real overlay sticker leaves.

Running the detector on both (see console output / annotated PNGs) shows the
Tamper Risk Score correctly separating the two cases, with **every one of
the six signals individually scoring higher on the tampered scene**. The
same code path runs unmodified on a real camera photo — synthetic testing
here is a stand-in for physical photographs, not a different algorithm.

```
Clean scene risk score   : 30.8   -> LOW RISK
Overlay scene risk score : 56.7   -> CAUTION
```

For the live demo, judges can print a QR, physically stick a second
sticker-QR on top of it at a slight angle, and photograph it — the tool
should flag it, and un-tampered posters/receipts around them should not.

## Limitations & honest scope (for the report's "Challenges" section)

- Signal thresholds were tuned against synthetic scenes; a larger set of
  real photographs (taken by the team, of QR codes **they printed
  themselves** — never of live fraud material) would let the weights be
  calibrated further.
- Extreme camera angles, very low light, or heavily worn/dirty posters can
  raise false-positive risk on legitimate codes; the tool is designed to
  flag "inspect before paying," not to make an unappealable final judgment.
- The module-density signal assumes a roughly frontal QR; very oblique
  shots reduce its reliability (mitigated by the separate skew-consistency
  check).

## Roadmap (Phase 2)

- Mobile app wrapper (Android/iOS) for real-time scan-to-pay guarding.
- On-device lightweight CNN trained on a labelled dataset of genuine vs.
  overlay photos to complement the handcrafted signals above.
- Integration hook for citizen cyber-fraud reporting portals (auto-flag +
  optional one-tap report of a suspected tampered QR location).
