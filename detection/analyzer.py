import cv2
from PIL import Image
from transformers import pipeline
from detection.color_detector import detect_dress_color

NATIONALITY_LABELS = {
    "a photo of an Indian person": "Indian",
    "a photo of an American person": "American (US)",
    "a photo of an African person": "African",
    "a photo of an East Asian or Middle Eastern person": "Other",
}

EMOTION_LABELS = {
    "a smiling happy face": "Happy",
    "a sad face": "Sad",
    "an angry face": "Angry",
    "a surprised face": "Surprised",
    "a neutral expressionless face": "Neutral",
}

AGE_LABELS = {
    "a photo of a child under 15 years old": "10-15",
    "a photo of a young adult in their 20s": "20-30",
    "a photo of an adult in their 30s or 40s": "30-45",
    "a photo of a middle-aged adult in their 50s": "45-60",
    "a photo of an elderly senior over 60 years old": "60+",
}


def _load_face_cascade():
    cascade_cls = getattr(cv2, "CascadeClassifier", None)
    if cascade_cls is None and hasattr(cv2, "objdetect"):
        cascade_cls = getattr(cv2.objdetect, "CascadeClassifier", None)
    if cascade_cls is None or not hasattr(cv2, "data"):
        return None
    try:
        clf = cascade_cls(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        return clf if not clf.empty() else None
    except Exception:
        return None


class NationalityAnalyzer:
    def __init__(self):
        self.face_cascade = _load_face_cascade()
        self._clip = None

    def load_models(self):
        """Loads a single lightweight TinyCLIP model (~94 MB total)."""
        if self._clip is None:
            self._clip = pipeline(
                "zero-shot-image-classification",
                model="wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M",
            )

    def analyze(self, frame_bgr):
        self.load_models()
        annotated = frame_bgr.copy()
        img_h, img_w = frame_bgr.shape[:2]

        faces = []
        if self.face_cascade is not None:
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            faces = self.face_cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
            )

        if len(faces) > 0:
            x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
            face_box = (x, y, w, h)
            face_crop = frame_bgr[y : y + h, x : x + w]
        else:
            x, y = int(img_w * 0.25), int(img_h * 0.08)
            w, h = int(img_w * 0.50), int(img_h * 0.42)
            face_box = (x, y, w, h)
            face_crop = frame_bgr[y : y + h, x : x + w]

        fx, fy, fw, fh = face_box
        cv2.rectangle(annotated, (fx, fy), (fx + fw, fy + fh), (0, 255, 0), 2)
        pil_face = Image.fromarray(cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB))

        # 1. Nationality & Emotion (always predicted)
        nat_res = self._clip(
            pil_face, candidate_labels=list(NATIONALITY_LABELS.keys())
        )[0]
        nationality = NATIONALITY_LABELS[nat_res["label"]]

        emo_res = self._clip(
            pil_face, candidate_labels=list(EMOTION_LABELS.keys())
        )[0]
        emotion = EMOTION_LABELS[emo_res["label"]]

        output = {
            "Nationality": nationality,
            "Emotion": emotion,
        }

        # 2. Conditional Rules
        if nationality in ("Indian", "American (US)"):
            age_res = self._clip(
                pil_face, candidate_labels=list(AGE_LABELS.keys())
            )[0]
            output["Age"] = AGE_LABELS[age_res["label"]]

        if nationality in ("Indian", "African"):
            color_name, torso_box = detect_dress_color(frame_bgr, face_box)
            output["Dress Colour"] = color_name
            if torso_box is not None:
                tx, ty, tw, th = torso_box
                cv2.rectangle(annotated, (tx, ty), (tx + tw, ty + th), (255, 165, 0), 2)

        return annotated, output
