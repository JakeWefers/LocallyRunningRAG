import io
import re
import zipfile
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree

from pypdf import PdfReader
import pdfplumber

from .config import AppError


SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".docx"}


@dataclass
class Passage:
    page: int
    text: str
    kind: str = "text"
    headings: frozenset[str] = frozenset()
    is_pdf: bool = False


def table_blocks(rows, max_chars=1100):
    """Preserve cell boundaries and repeat column headings in each small block."""
    if not rows:
        return []
    width = max(len(row) for row in rows)
    if width < 2:
        return []
    cleaned = [[re.sub(r"\s+", " ", cell or "").strip().replace("|", "\\|") for cell in row] + [""] * (width-len(row)) for row in rows]
    cleaned = [row for row in cleaned if any(row)]
    if len(cleaned) < 2:
        return []
    if sum(bool(cell) for cell in cleaned[0]) >= 2:
        headings, body = cleaned[0], cleaned[1:]
    else:
        headings, body = [f"Column {i+1}" for i in range(width)], cleaned
    header = "| " + " | ".join(headings) + " |\n| " + " | ".join(["---"] * width) + " |\n"
    blocks, current = [], header
    for row in body:
        line = "| " + " | ".join(row) + " |\n"
        if max_chars is not None and len(current) + len(line) > max_chars and current != header:
            blocks.append(current.strip())
            current = header
        current += line
    if current != header:
        blocks.append(current.strip())
    return blocks


def pdf_headings(page):
    lines = page.extract_text_lines(return_chars=True)
    sizes = Counter(round(char["size"], 1) for line in lines for char in line["chars"] if char["text"].strip())
    if not sizes:
        return frozenset()
    body_size = sizes.most_common(1)[0][0]
    headings = set()
    for line in lines:
        title = " ".join(line["text"].split())
        letters = [char for char in line["chars"] if char["text"].isalpha()]
        if not letters or len(title) > 140 or title.endswith((".", "!", "?")):
            continue
        large = sum(char["size"] >= body_size + .9 for char in letters)
        bold_setting = re.search(r"\s[-–—]\s", title) and sum(
            "bold" in char["fontname"].lower() and char["size"] >= body_size - .2 for char in letters
        )
        if max(large, bold_setting or 0) >= .8 * len(letters):
            headings.add(title)
    return frozenset(headings)


def word_passages(tree):
    namespace = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    def tag(name):
        return namespace + name

    def text(element):
        return "".join(node.text or "" for node in element.iter(tag("t"))).strip()

    body = tree.find(tag("body"))
    if body is None:
        return []
    passages, paragraphs = [], []
    heading = ""
    for element in body:
        if element.tag == tag("p"):
            value = text(element)
            if not value:
                continue
            style = element.find(f"{tag('pPr')}/{tag('pStyle')}")
            name = style.get(tag("val"), "").casefold() if style is not None else ""
            outline = element.find(f"{tag('pPr')}/{tag('outlineLvl')}")
            if name.startswith(("heading", "überschrift", "berschrift", "title")) or outline is not None:
                heading = value
                value = f"# {value}"
            elif element.find(f"{tag('pPr')}/{tag('numPr')}") is not None:
                value = f"• {value}"
            paragraphs.append(value)
        elif element.tag == tag("tbl"):
            if paragraphs:
                passages.append(Passage(1, "\n\n".join(paragraphs)))
                paragraphs.clear()
            rows = [[" ".join(text(p) for p in cell.findall(tag("p"))) for cell in row.findall(tag("tc"))]
                    for row in element.findall(tag("tr"))]
            blocks = table_blocks(rows, max_chars=None)
            if blocks:
                for block in blocks:
                    passages.append(Passage(1, "\n".join(filter(None, (heading, block))), "table"))
            else:
                paragraphs.extend(" | ".join(row) for row in rows)
            if heading:
                paragraphs.insert(0, f"# {heading}")
    if paragraphs:
        passages.append(Passage(1, "\n\n".join(paragraphs)))
    return passages


def _pdf_table_passages(page, page_number, headings):
    tables = []
    for table in page.find_tables():
        blocks = table_blocks(table.extract(), max_chars=None)
        if blocks:
            tables.append((table.bbox, blocks))
    if not tables:
        return [], 0

    tables.sort(key=lambda item: item[0][1])

    def outside_tables(obj):
        if obj.get("object_type") != "char":
            return True
        x = (obj["x0"] + obj["x1"]) / 2
        y = (obj["top"] + obj["bottom"]) / 2
        return not any(x0 <= x <= x1 and top <= y <= bottom for (x0, top, x1, bottom), _ in tables)

    prose = page.filter(outside_tables)
    page_left, page_top, page_right, _ = page.bbox
    passages = []
    top = page_top
    for (_, boundary, _, _), blocks in tables:
        before = prose.filter(lambda obj: obj.get("object_type") != "char" or top <= obj["top"] < boundary)
        text = before.extract_text() or ""
        if text.strip():
            passages.append(Passage(page_number, text, headings=headings, is_pdf=True))

        caption = ""
        if boundary > page_top:
            caption_box = (page_left, max(page_top, boundary - 70), page_right, boundary)
            caption_lines = (page.crop(caption_box).extract_text() or "").splitlines()
            if caption_lines:
                caption = caption_lines[-1]
        for block in blocks:
            table_text = "\n".join(filter(None, (caption, block)))
            passages.append(Passage(page_number, table_text, "table", is_pdf=True))
        top = boundary

    after = prose.filter(lambda obj: obj.get("object_type") != "char" or obj["top"] >= top)
    text = after.extract_text() or ""
    if text.strip():
        passages.append(Passage(page_number, text, headings=headings, is_pdf=True))
    return passages, len(tables)


def extract_pages(
    filename: str, content: bytes, *, progress: Callable[[int, int], None] | None = None,
) -> tuple[list[Passage], int, list[str]]:
    extension = Path(filename).suffix.lower()
    warnings = []
    try:
        if extension == ".pdf":
            reader = PdfReader(io.BytesIO(content))
            if reader.is_encrypted and not reader.decrypt(""):
                raise AppError("This PDF is password-protected. Import an unlocked copy.")
            page_count = len(reader.pages)
            if progress is not None:
                progress(0, page_count)
            pages = []
            blank = 0
            table_count = 0
            image_pages = 0
            with pdfplumber.open(io.BytesIO(content)) as layout:
                for i, raw_page in enumerate(reader.pages):
                    page = layout.pages[i]
                    page_number = i + 1
                    text = raw_page.extract_text() or ""
                    blank += int(not text.strip())
                    image_pages += int(bool(page.images))
                    try:
                        headings = pdf_headings(page)
                    except Exception:
                        headings = frozenset()
                    try:
                        page_passages, page_table_count = _pdf_table_passages(page, page_number, headings)
                    except Exception:
                        page_passages, page_table_count = [], 0
                        warnings.append(f"Table extraction on PDF page {page_number} was unavailable; its plain text was indexed instead.")
                    if not page_table_count and text.strip():
                        page_passages.append(Passage(page_number, text, headings=headings, is_pdf=True))
                    table_count += page_table_count
                    pages.extend(page_passages)
                    page.close()
                    if progress is not None:
                        progress(page_number, page_count)
            if blank:
                warnings.append(f"{blank} page(s) have no extractable text; they may be blank or image-only. Meaningful scanned pages need local OCR before import.")
            if image_pages:
                warnings.append(f"Images occur on {image_pages} page(s). Image contents are not interpreted; extracted text and captions remain searchable.")
            if table_count:
                warnings.append(f"{table_count} simple table(s) extracted with cell boundaries. Check important values against the original PDF.")
        elif extension == ".docx":
            with zipfile.ZipFile(io.BytesIO(content)) as archive:
                if archive.getinfo("word/document.xml").file_size > 25 * 1024 * 1024:
                    raise AppError("The Word document's extracted XML is too large.")
                tree = ElementTree.fromstring(archive.read("word/document.xml"))
            pages = word_passages(tree)
            warnings.append("Word page numbers are not preserved; sources use text section numbers.")
        elif extension in {".txt", ".md"}:
            try:
                text = content.decode("utf-8-sig")
            except UnicodeDecodeError:
                text = content.decode("cp1252")
            pages = [Passage(i + 1, text) for i, text in enumerate(text.split("\f"))]
        else:
            raise AppError("Supported formats: PDF, TXT, Markdown, and DOCX.")
    except AppError:
        raise
    except Exception as exc:
        raise AppError("This file could not be read. Check that it is a valid, unlocked document.") from exc
    if extension == ".docx":
        page_count = 1
    elif extension != ".pdf":
        page_count = len(pages)
    cleaned = []
    for page in pages:
        text = re.sub(r"(?<=\w)-\s*\n\s*(?=[a-zäöüß])", "", page.text.replace("\x00", ""))
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n(?:[ \t]*\n)+", "\n\n", text).strip()
        if text:
            cleaned.append(Passage(page.page, text, page.kind, page.headings, page.is_pdf))
    if not cleaned:
        raise AppError("No searchable text found. Scanned PDFs need local OCR before import.")
    return cleaned, page_count, warnings



