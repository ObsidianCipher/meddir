"""
Find the medicine name from a photo of its label (OpenCV + Tesseract OCR).
 
Install:
    pip install opencv-python pytesseract rapidfuzz numpy
    # plus the Tesseract engine itself:
    #   Ubuntu:  sudo apt install tesseract-ocr
    #   macOS:   brew install tesseract
    #   Windows: https://github.com/UB-Mannheim/tesseract/wiki
 
Usage:
    python label_scanner.py photo.jpg
"""
import re
import sys
import cv2
import numpy as np
import pytesseract
from rapidfuzz import fuzz, process
 
# On Windows, uncomment and point to your install:
# pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
 
NAME_FILE = "medname.txt"  # optional list of known names; improves accuracy
 
 
# ---------- 1. Image preprocessing (OpenCV) ----------
def deskew(gray):
    """Rotate the image so text lines are horizontal."""
    inv = cv2.bitwise_not(gray)
    thresh = cv2.threshold(inv, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
    coords = np.column_stack(np.where(thresh > 0))
    if len(coords) < 50:
        return gray
    angle = cv2.minAreaRect(coords)[-1]
    angle = -(90 + angle) if angle < -45 else -angle
    if abs(angle) < 0.5 or abs(angle) > 20:  # ignore noise / wild estimates
        return gray
    h, w = gray.shape
    m = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
    return cv2.warpAffine(gray, m, (w, h), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_REPLICATE)
 
 
def preprocess(path):
    """Return several cleaned-up versions; labels vary, so we try more than one."""
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
 
    # Upscale small images: Tesseract works best when text is ~30px tall
    h, w = img.shape[:2]
    if max(h, w) < 1800:
        scale = 1800 / max(h, w)
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
 
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = deskew(gray)
    gray = cv2.fastNlMeansDenoising(gray, None, h=10)
 
    adaptive = cv2.adaptiveThreshold(          # uneven lighting, glare
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 11
    )
    otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]  # clean labels
    inverted = cv2.bitwise_not(otsu)           # white text on dark background
 
    return {"adaptive": adaptive, "otsu": otsu, "inverted": inverted, "gray": gray}
 
 
# ---------- 2. OCR ----------
def ocr_words(img, min_conf=40):
    """Return confident words with their confidence and text height."""
    data = pytesseract.image_to_data(
        img, config="--oem 3 --psm 6", output_type=pytesseract.Output.DICT
    )
    words = []
    for i, text in enumerate(data["text"]):
        text = text.strip()
        try:
            conf = float(data["conf"][i])
        except ValueError:
            continue
        if text and conf >= min_conf:
            words.append({"text": text, "conf": conf, "height": data["height"][i]})
    return words
 
 
def read_label(path):
    """OCR every preprocessing variant; return all words found."""
    words = []
    for img in preprocess(path).values():
        words.extend(ocr_words(img))
    return words
 
 
# ---------- 3. Find the drug name ----------
STOPWORDS = {
    "tablets", "tablet", "capsules", "capsule", "usp", "each", "contains", "store",
    "keep", "dose", "dosage", "batch", "exp", "mfg", "only", "oral", "use",
    "children", "reach", "warning", "directions", "manufactured", "with", "from",
    "this", "that", "your", "date", "price", "pack", "strip", "film", "coated",
    "injection", "syrup", "suspension", "cream", "ointment", "drops",
}
 
 
def load_known_names(path=NAME_FILE):
    try:
        with open(path, encoding="utf-8") as f:
            return [l.strip().lower() for l in f if l.strip()]
    except FileNotFoundError:
        return []
 
 
def find_medicine_names(words, known=None, top_n=5):
    """
    Rank candidate drug names.
    - With a known-names list: fuzzy-match OCR words to it (fixes OCR typos).
    - Without: rank by text size x OCR confidence, since the drug name is
      usually the largest text on the label.
    """
    best = {}  # word -> (max height, max conf)
    for w in words:
        for token in re.findall(r"[A-Za-z][A-Za-z\-]{3,}", w["text"]):
            t = token.lower()
            if t in STOPWORDS:
                continue
            h, c = best.get(t, (0, 0))
            best[t] = (max(h, w["height"]), max(c, w["conf"]))
 
    results = []
    if known:
        for t, (h, c) in best.items():
            match = process.extractOne(t, known, scorer=fuzz.ratio)
            if match and match[1] >= 85:
                results.append({"name": match[0], "ocr_text": t,
                                "score": match[1], "source": "known list"})
        results.sort(key=lambda r: -r["score"])
        # de-duplicate by name
        seen, unique = set(), []
        for r in results:
            if r["name"] not in seen:
                seen.add(r["name"])
                unique.append(r)
        results = unique
 
    if not results:  # fallback: largest, most confident text
        ranked = sorted(best.items(), key=lambda kv: -(kv[1][0] * kv[1][1]))
        results = [{"name": t, "ocr_text": t, "score": round(h * c / 100, 1),
                    "source": "largest text"} for t, (h, c) in ranked]
 
    return results[:top_n]
 
 
# ---------- 4. Run ----------
def scan(path):
    words = read_label(path)
    if not words:
        print("No readable text. Try a sharper, well-lit, flat photo of the name area.")
        return []
 
    names = find_medicine_names(words, load_known_names())
    print("Likely medicine name(s):")
    for r in names:
        print(f"  {r['name']}  (score {r['score']}, via {r['source']})")
    return names
 
 
if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python label_scanner.py <image_path>")
    scan(sys.argv[1])
