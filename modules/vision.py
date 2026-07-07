"""Computer-vision module.

Efficiency notes: OpenCV and Pillow are imported lazily on first use
(cv2 alone costs ~0.4s at import — boot shouldn't pay that), and the
YuNet face detector is built once and resized per frame instead of
being recreated on every call.
"""

import base64
import importlib.util
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

from .base import Module, ModuleStatus

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")  # silence engine chatter

HAS_PIL = importlib.util.find_spec("PIL") is not None
HAS_CV2 = importlib.util.find_spec("cv2") is not None

YUNET_MODEL = (
    Path(__file__).resolve().parent.parent
    / "data" / "models" / "face_detection_yunet_2023mar.onnx"
)
MAX_CAMERA_INDEX = 2  # scan cameras 0..2: built-in, iPhone, external

OLLAMA_URL = "http://localhost:11434"
VISION_MODEL_HINTS = ("llava", "vision", "moondream", "bakllava", "minicpm")
VISION_TIMEOUT = 180  # multimodal inference is slow on laptop hardware

_cv2 = None
_detector = None


def ollama_vision_model() -> str | None:
    """Name of an installed Ollama multimodal model, or None."""
    try:
        req = urllib.request.Request(f"{OLLAMA_URL}/api/tags")
        with urllib.request.urlopen(req, timeout=1.5) as resp:
            tags = json.loads(resp.read().decode())
        for model in tags.get("models", []):
            name = model.get("name", "")
            if any(hint in name.lower() for hint in VISION_MODEL_HINTS):
                return name
    except (urllib.error.URLError, OSError, ValueError):
        pass
    return None


def _cv():
    """Import OpenCV on first use, configured quiet."""
    global _cv2
    if _cv2 is None:
        import cv2
        try:
            cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
        except AttributeError:
            pass
        _cv2 = cv2
    return _cv2


def _yunet(width: int, height: int):
    """One cached detector, resized per frame."""
    global _detector
    cv2 = _cv()
    if _detector is None:
        _detector = cv2.FaceDetectorYN_create(str(YUNET_MODEL), "", (width, height))
    else:
        _detector.setInputSize((width, height))
    return _detector


def face_backend() -> str | None:
    """Which face detector this cv2 build supports, or None."""
    if not HAS_CV2:
        return None
    cv2 = _cv()
    if hasattr(cv2, "FaceDetectorYN_create") and YUNET_MODEL.exists():
        return "yunet-dnn"
    if hasattr(cv2, "CascadeClassifier"):  # pre-5.0 OpenCV builds
        return "haar-cascade"
    return None


def _detect_faces_in_frame(image) -> int | None:
    """Face count in a BGR ndarray, or None when no detector is available."""
    backend = face_backend()
    if backend is None or image is None:
        return None
    if backend == "yunet-dnn":
        height, width = image.shape[:2]
        _, faces = _yunet(width, height).detect(image)
        return 0 if faces is None else len(faces)
    cv2 = _cv()
    cascade = cv2.CascadeClassifier(
        str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml")
    )
    if cascade.empty():
        return None
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return len(cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5))


def _detect_faces(path: str) -> int | None:
    """Face count in an image file, or None when detection is impossible."""
    if not HAS_CV2:
        return None
    return _detect_faces_in_frame(_cv().imread(path))


def _dominant_colors(img, count: int = 3) -> list[str]:
    small = img.convert("RGB").resize((64, 64))
    quantized = small.quantize(colors=count)
    palette = quantized.getpalette()[: count * 3]
    return [
        f"#{palette[i]:02x}{palette[i + 1]:02x}{palette[i + 2]:02x}"
        for i in range(0, len(palette), 3)
    ]


class VisionModule(Module):
    name = "vision"
    description = "image analysis (Pillow) + face detection (OpenCV YuNet)"

    def analyze(self, path: str) -> str:
        p = Path(path).expanduser()
        if not p.exists():
            return f"I cannot find any file at {p}, sir."
        if not HAS_PIL:
            return (
                "My optical sensors are uncalibrated, sir — Pillow is not "
                "installed in this interpreter. `pip install pillow opencv-python` "
                "will restore my sight."
            )
        from PIL import Image, ImageFilter, ImageStat
        try:
            with Image.open(p) as img:
                width, height = img.size
                fmt = img.format or "unknown"
                gray = img.convert("L")
                brightness = ImageStat.Stat(gray).mean[0] / 255
                edges = gray.filter(ImageFilter.FIND_EDGES)
                edge_density = ImageStat.Stat(edges).mean[0] / 255
                colors = _dominant_colors(img)
        except OSError as exc:
            return f"That file resists analysis, sir ({exc})."

        lines = [
            f"Analysis of {p.name}, sir:",
            f"  • {width}×{height} {fmt}, "
            f"{'landscape' if width >= height else 'portrait'} orientation",
            f"  • brightness {brightness:.0%} — "
            f"{'well lit' if brightness > 0.5 else 'rather dim'}",
            f"  • edge density {edge_density:.0%} — "
            f"{'busy composition' if edge_density > 0.15 else 'clean composition'}",
            f"  • dominant palette: {', '.join(colors)}",
        ]

        try:
            faces = _detect_faces(str(p))
        except Exception:  # cv2.error et al. must not sink the whole report
            faces = None
        if faces is None:
            lines.append("  • face detection unavailable for this image")
        else:
            noun = "face" if faces == 1 else "faces"
            lines.append(f"  • {faces} human {noun} detected")

        return "\n".join(lines)

    def describe(self, path: str, deep: bool = False) -> str:
        """Natural-language description via a local Ollama vision model.

        Falls back to the statistical analyze() report when no
        multimodal model is installed — never a hard requirement.
        """
        p = Path(path).expanduser()
        if not p.exists():
            return f"I cannot find any file at {p}, sir."
        model = ollama_vision_model()
        if model is None:
            return (
                f"{self.analyze(str(p))}\n"
                "  • for a natural-language description, install a local "
                "vision model: `ollama pull llava` — statistics only "
                "until then, sir"
            )
        try:
            image_b64 = base64.b64encode(p.read_bytes()).decode()
            prompt = (
                "Describe this image in detail: subjects, setting, "
                "activity, and anything notable."
                if deep else
                "Describe this image in two or three sentences."
            )
            payload = {
                "model": model,
                "messages": [{
                    "role": "user", "content": prompt, "images": [image_b64],
                }],
                "stream": False,
            }
            req = urllib.request.Request(
                f"{OLLAMA_URL}/api/chat",
                data=json.dumps(payload).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=VISION_TIMEOUT) as resp:
                data = json.loads(resp.read().decode())
            description = data["message"]["content"].strip()
        except (urllib.error.URLError, OSError, ValueError, KeyError) as exc:
            return (
                f"The vision model stumbled, sir ({type(exc).__name__}) — "
                f"statistics instead:\n{self.analyze(str(p))}"
            )
        report = f"Through my eyes ({model}), sir: {description}"
        if deep:
            report += f"\n\n{self.analyze(str(p))}"
        return report

    def _snap_from(self, index: int):
        """One warmed-up frame from camera `index`, or None."""
        cv2 = _cv()
        capture = cv2.VideoCapture(index)
        try:
            if not capture.isOpened():
                return None
            for _ in range(5):  # warm-up frames so auto-exposure settles
                capture.read()
            ok, frame = capture.read()
        finally:
            capture.release()
        return frame if ok else None

    def see(self, camera: int | None = None) -> str:
        """Snap from the webcam, save, and analyze.

        With multiple cameras attached (an iPhone via Continuity Camera
        often becomes device 0 and stares at the ceiling), scan them all
        and prefer whichever one actually sees a face.
        """
        if not HAS_CV2:
            return (
                "My cameras are offline, sir — OpenCV is not installed "
                "in this interpreter."
            )
        try:
            _cv()  # find_spec said cv2 exists; the import can still fail
        except Exception:
            return "My cameras are offline, sir — OpenCV failed to load."

        indices = [camera] if camera is not None else list(range(MAX_CAMERA_INDEX + 1))
        best = None  # (index, frame, faces)
        for index in indices:
            try:
                frame = self._snap_from(index)
            except Exception:  # one broken camera must not end the scan
                continue
            if frame is None:
                continue
            try:
                faces = _detect_faces_in_frame(frame)
            except Exception:
                faces = None
            if faces:
                best = (index, frame, faces)
                break
            if best is None:
                best = (index, frame, faces or 0)

        if best is None:
            return (
                "I cannot reach any camera, sir. macOS may be blocking "
                "them — System Settings → Privacy & Security → Camera, "
                "then allow your terminal."
            )

        index, frame, faces = best
        snapdir = Path(__file__).resolve().parent.parent / "data" / "snapshots"
        snapdir.mkdir(parents=True, exist_ok=True)
        path = snapdir / time.strftime("snap_%Y%m%d_%H%M%S.png")
        if not _cv().imwrite(str(path), frame):
            return "I captured a frame but could not save it, sir."

        report = f"{self.analyze(str(path))}\n  • captured on camera {index}"
        if camera is None and not faces and len(indices) > 1:
            report += (
                "\n  • no face on any camera I scanned, sir — if an iPhone "
                "is connected, it may be the one answering; try "
                "“look at me with camera 1” or point it my way"
            )
        report += f"\n  • snapshot saved to {path}"
        return report

    def generate_test_card(self, path: str) -> str | None:
        """Render a synthetic test image; returns the path, or None without PIL."""
        if not HAS_PIL:
            return None
        from PIL import Image, ImageDraw

        img = Image.new("RGB", (320, 200), "#0a1a2f")
        draw = ImageDraw.Draw(img)
        for i in range(6):
            x = 20 + i * 50
            draw.ellipse([x, 60, x + 34, 94], fill="#ffd479", outline="#5fa8ff")
        draw.rectangle([20, 130, 300, 170], outline="#7dffa1", width=3)
        draw.text((28, 140), "JARVIS VISION TEST CARD", fill="#9fd8ff")
        img.save(path)
        return path

    def status(self) -> ModuleStatus:
        # availability only — never trigger the heavy imports at boot
        if HAS_PIL and HAS_CV2 and YUNET_MODEL.exists():
            return ModuleStatus(self.name, True, "Pillow + OpenCV faces (yunet, lazy)")
        if HAS_PIL:
            return ModuleStatus(self.name, True, "Pillow only (no face detection)")
        return ModuleStatus(self.name, False, "no imaging libraries installed")
