"""
QR-Shield CLI
=============
Usage:
    python3 main.py --image path/to/photo.jpg
    python3 main.py --camera 0

In --camera mode a live overlay shows a running Tamper Risk score for every
QR code the webcam sees, so it can be used at the point-of-payment: hold
your phone/webcam over the poster QR, see the risk color BEFORE you tap
"scan to pay" in your UPI app.
"""

import argparse
import sys
import cv2

from detector import QRShieldDetector, annotate


def run_on_image(path: str):
    img = cv2.imread(path)
    if img is None:
        print(f"Could not read image: {path}", file=sys.stderr)
        sys.exit(1)

    det = QRShieldDetector()
    findings = det.analyze(img)

    if not findings:
        print("No QR code detected in the image.")
        return

    for i, f in enumerate(findings, 1):
        print(f"\n--- QR #{i} ---")
        print(f.summary())

    out = annotate(img, findings)
    out_path = "qr_shield_result.png"
    cv2.imwrite(out_path, out)
    print(f"\nAnnotated result saved to: {out_path}")


def run_on_camera(index: int):
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        print(f"Could not open camera index {index}", file=sys.stderr)
        sys.exit(1)

    det = QRShieldDetector()
    print("Live QR-Shield guard running. Press 'q' to quit.")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        findings = det.analyze(frame)
        out = annotate(frame, findings)
        for f in findings:
            cv2.putText(out, f.verdict, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 0, 255) if f.risk_score >= 65 else (0, 255, 0), 2)
        cv2.imshow("QR-Shield Live Guard", out)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="QR-Shield: QR overlay/hijacking detector")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--image", help="Path to an image file to analyze")
    group.add_argument("--camera", type=int, help="Webcam index for live guard mode (e.g. 0)")
    args = parser.parse_args()

    if args.image:
        run_on_image(args.image)
    else:
        run_on_camera(args.camera)


if __name__ == "__main__":
    main()
