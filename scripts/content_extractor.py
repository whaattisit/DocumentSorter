import json
import re
from dataclasses import dataclass
from functools import lru_cache
from html.parser import HTMLParser
from pathlib import Path

MAX_CHARS = 1000
MAX_PAGES = 3
MIN_PDF_LETTERS = 30  # если букв меньше, значит это скан
MIN_IMAGE_SIDE = 100  # иконки пропускаем
MIN_CONFIDENCE = 50  # уверенность Tesseract в слове
MIN_ROTATION_CONF = 2  # уверенность в повороте
OCR_LANGS = ("rus", "kaz", "eng")

TEXT_EXT = {
    "txt", "md", "csv", "tsv", "json", "xml", "yaml", "yml", "toml", "ini", "sql",
    "py", "js", "ts", "jsx", "tsx", "java", "kt", "dart", "c", "cc", "cpp", "h", "hpp",
    "cs", "go", "rs", "rb", "php", "swift", "m", "r", "sh", "css", "scss", "gd", "tex",
}
IMAGE_EXT = {"png", "jpg", "jpeg", "webp", "bmp", "tif", "tiff", "heic", "heif"}

# слова, по которым непонятно, о чём файл
GENERIC_WORDS = {
    "img", "image", "photo", "pic", "picture", "scan", "scanned", "screenshot", "screen", "shot",
    "whatsapp", "telegram", "camscanner", "document", "doc", "file", "untitled", "new", "copy",
    "final", "draft", "version", "download", "num", "name", "iin", "phone", "email", "card",
    "lab", "labs", "task", "practice", "homework", "assignment", "lecture", "test", "main", "index",
    "at", "am", "pm",
    "фото", "скан", "скриншот", "снимок", "экрана", "изображение", "документ", "файл", "новый",
    "копия", "лаба", "лабораторная", "задание", "практика", "лекция", "без", "названия",
    "құжат", "сурет", "файлы",
}


@dataclass
class Content:
    text: str
    source: str
    status: str


def needs_content(file_name: str) -> bool:
    # True, если по имени непонятно, что в файле
    stem = file_name.rsplit(".", 1)[0] if "." in file_name else file_name
    if re.fullmatch(r"[0-9a-fA-F\-_]{16,}", stem):  # хэш
        return True
    stem = re.sub(r"<[A-Z]+>", " ", stem)
    stem = re.sub(r"(?<=[a-zа-яё])(?=[A-ZА-ЯЁ])", " ", stem)  # camelCase
    words = re.findall(r"[^\W\d_]{3,}", stem.lower())
    return not any(w not in GENERIC_WORDS for w in words)


_MASKS = [
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"), "<EMAIL>"),
    (re.compile(r"(?<!\d)\d{4}[\s\-]?\d{4}[\s\-]?\d{4}[\s\-]?\d{4}(?!\d)"), "<CARD>"),
    (re.compile(r"(?<!\d)\d{12}(?!\d)"), "<IIN>"),
    (re.compile(r"(?<!\d)(\+?7|8)[\s\-()]*\d{3}[\s\-()]*\d{3}[\s\-]*\d{2}[\s\-]*\d{2}(?!\d)"), "<PHONE>"),
    (re.compile(r"(?<!\d)\d{9,}(?!\d)"), "<NUM>"),
]


def anonymize(text: str, names=()) -> str:
    # скрываем email, карты, ИИН, телефоны и имена
    for pattern, tag in _MASKS:
        text = pattern.sub(tag, text)
    names = sorted((re.escape(n) for n in names if len(n) >= 3), key=len, reverse=True)
    if names:
        text = re.sub("|".join(names), "<NAME>", text, flags=re.IGNORECASE)
    return text


@lru_cache(maxsize=1)
def ocr_languages() -> str:
    import pytesseract
    installed = set(pytesseract.get_languages(config=""))
    langs = [lang for lang in OCR_LANGS if lang in installed]
    if not langs:
        raise RuntimeError("no Tesseract languages installed")
    return "+".join(langs)


def fix_rotation(image):
    # Tesseract определяет, как повёрнут текст
    # возвращает None, если не уверен
    import pytesseract
    try:
        osd = pytesseract.image_to_osd(image, output_type=pytesseract.Output.DICT)
    except pytesseract.TesseractError:  # мало текста
        return None
    if osd["orientation_conf"] < MIN_ROTATION_CONF:
        return None
    return image.rotate(-osd["rotate"], expand=True)


def _ocr_words(image, timeout=60):
    # слова, в которых Tesseract уверен, и их общая уверенность
    import pytesseract
    data = pytesseract.image_to_data(
        image, lang=ocr_languages(), timeout=timeout, output_type=pytesseract.Output.DICT)
    words = [(w, float(c)) for w, c in zip(data["text"], data["conf"])
             if w.strip() and float(c) >= MIN_CONFIDENCE]
    return [w for w, _ in words], sum(c for _, c in words)


def guess_rotation(image):
    # если OSD не уверен, пробуем 4 поворота на маленькой копии
    # и берём тот, где больше уверенных слов
    small = image.copy()
    small.thumbnail((1200, 1200))
    best, best_score = 0, -1
    for angle in (0, 90, 180, 270):
        _, score = _ocr_words(small.rotate(angle, expand=True), timeout=20)
        if score > best_score:
            best, best_score = angle, score
    return image.rotate(best, expand=True) if best else image


def ocr_image(image) -> str:
    import pytesseract
    from PIL import ImageOps

    image = ImageOps.exif_transpose(image)  # поворот фото
    if image.mode in ("RGBA", "LA", "P"):  # прозрачный фон делаем белым
        from PIL import Image
        image = image.convert("RGBA")
        white = Image.new("RGBA", image.size, "white")
        image = Image.alpha_composite(white, image)
    image = image.convert("L")
    rotated = fix_rotation(image)
    image = rotated if rotated is not None else guess_rotation(image)
    longest = max(image.size)
    if longest < 1500:  # увеличиваем маленькие картинки
        scale = min(3, 1500 / longest)
        image = image.resize((int(image.width * scale), int(image.height * scale)))
    elif longest > 3500:
        image.thumbnail((3500, 3500))

    words, _ = _ocr_words(image)
    text = " ".join(words)
    # меньше двух слов считаем шумом
    return text if len(re.findall(r"[^\W\d_]{3,}", text)) >= 2 else ""


def _decode(raw: bytes) -> str:
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16", errors="ignore")
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError as e:
        if e.start > len(raw) - 4:
            return raw.decode("utf-8-sig", errors="ignore")
        return raw.decode("cp1251", errors="ignore")


def _read_text(path):
    with open(path, "rb") as fh:
        return _decode(fh.read(50_000))


class _HTMLText(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts, self.skip = [], 0

    def handle_starttag(self, tag, attrs):
        self.skip += tag in ("script", "style")

    def handle_endtag(self, tag):
        if tag in ("script", "style") and self.skip:
            self.skip -= 1

    def handle_data(self, data):
        if not self.skip:
            self.parts.append(data)


def _read_html(path):
    parser = _HTMLText()
    parser.feed(_read_text(path))
    return " ".join(parser.parts)


def _read_ipynb(path):
    nb = json.loads(Path(path).read_text(encoding="utf-8"))
    return "\n".join("".join(c.get("source", [])) for c in nb.get("cells", []))


def _read_docx(path):
    from docx import Document
    doc = Document(path)
    parts = [p.text for p in doc.paragraphs]
    for table in doc.tables:
        parts += [cell.text for row in table.rows for cell in row.cells]
    return "\n".join(parts)


def _read_pptx(path):
    from pptx import Presentation
    parts = []
    for i, slide in enumerate(Presentation(path).slides):
        if i >= 5:
            break
        parts += [s.text_frame.text for s in slide.shapes if s.has_text_frame]
    return "\n".join(parts)


def _read_xlsx(path):
    from openpyxl import load_workbook
    wb = load_workbook(path, read_only=True, data_only=True)
    parts = []
    for ws in wb.worksheets[:2]:
        parts.append(ws.title)
        for row in ws.iter_rows(max_row=20, values_only=True):
            parts += [str(v) for v in row if v is not None]
    wb.close()
    return " ".join(parts)


def _read_pdf(path):
    import pypdfium2 as pdfium
    pdf = pdfium.PdfDocument(path)
    try:
        pages = [pdf[i] for i in range(min(len(pdf), MAX_PAGES))]
        text = "\n".join(p.get_textpage().get_text_range() for p in pages)
        if len(re.findall(r"[^\W\d_]", text)) >= MIN_PDF_LETTERS:
            return text, "pdf"
        scans = [p.render(scale=300 / 72).to_pil() for p in pages]
        return "\n".join(ocr_image(s) for s in scans), "ocr"
    finally:
        pdf.close()


def _read_image(path):
    from PIL import Image
    if Path(path).suffix.lower() in (".heic", ".heif"):
        from pillow_heif import register_heif_opener
        register_heif_opener()
    with Image.open(path) as image:
        if min(image.size) < MIN_IMAGE_SIDE:
            return None
        return ocr_image(image)


_OFFICE = {"docx": _read_docx, "pptx": _read_pptx, "xlsx": _read_xlsx}


def extract_content(path, names=(), max_chars=MAX_CHARS) -> Content:
    path = Path(path)
    ext = path.suffix.lower().lstrip(".")
    try:
        if ext in TEXT_EXT:
            text, source = _read_text(path), "text"
        elif ext in ("html", "htm"):
            text, source = _read_html(path), "text"
        elif ext == "ipynb":
            text, source = _read_ipynb(path), "text"
        elif ext in _OFFICE:
            text, source = _OFFICE[ext](path), ext
        elif ext == "pdf":
            text, source = _read_pdf(path)
        elif ext in IMAGE_EXT:
            text, source = _read_image(path), "ocr"
            if text is None:
                return Content("", "", "too_small")
        else:
            return Content("", "", "unsupported")
    except Exception as e:
        return Content("", "", f"error: {type(e).__name__}: {str(e)[:80]}")

    # сначала скрываем личные данные, потом обрезаем
    text = anonymize(re.sub(r"\s+", " ", text).strip(), names)[:max_chars]
    return Content(text, source, "ok" if text else "empty")
