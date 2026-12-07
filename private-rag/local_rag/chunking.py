"""Build variable-size passages and keep their surrounding sections locally."""

import math
import re
from bisect import bisect_right
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from functools import lru_cache
from itertools import zip_longest
from pathlib import Path
from statistics import median

from tokenizers import Tokenizer

from .documents import Passage, table_blocks


MIN_TOKENS = 500
MAX_TOKENS = 1400
HEADING = re.compile(r"^#{1,6}\s+(.+?)(?:\s+#+)?$")
CHAPTER = re.compile(r"^(?:chapter|kapitel|teil|part|section|abschnitt)\s+(?:\d+|[IVXLCDM]+)([\s:.)–—-].{0,125})?$", re.IGNORECASE)
SETEXT = re.compile(r"(?:={3,}|-{3,})$")
STEP = re.compile(r"^(?:[-*+•●▪\uf0b7]|\d{1,3}[.)])\s+")
TABLE_RULE = re.compile(r"^\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?$")
SENTENCE_GAP = re.compile(r'(?<=[.!?])\s+(?=[A-ZÄÖÜ0-9„"(])')
ABBREVIATION = re.compile(r"(?:\b(?:[a-z]|abb|bzgl|bzw|ca|dr|etc|ggf|incl|inkl|nr|prof|usw|vgl)\.|\b\d+\.)$", re.IGNORECASE)


@lru_cache(maxsize=1)
def tokenizer() -> Tokenizer:
    return Tokenizer.from_file(str(Path(__file__).with_name("assets") / "qwen3-tokenizer.json"))


def token_count(text: str) -> int:
    # The count is the same without computing character offsets.
    return len(tokenizer().encode_batch_fast([text], add_special_tokens=False)[0])


@dataclass(frozen=True)
class Section:
    heading: str
    text: str
    kind: str
    page_offsets: tuple[tuple[int, int], ...]

    def pages(self, start: int, end: int) -> tuple[int, int]:
        return page_at(self.page_offsets, start), page_at(self.page_offsets, end - 1)


def page_at(offsets, position):
    return offsets[bisect_right(offsets, (position, math.inf)) - 1][1]


@dataclass(frozen=True)
class SearchChunk:
    section_id: int
    section: Section
    start: int
    end: int
    prefix: str = ""

    @property
    def text(self):
        return self.prefix + self.section.text[self.start:self.end]

    @property
    def embedding_text(self):
        heading = self.section.heading
        text = self.text
        return f"{heading}\n\n{text}" if heading and heading != text else text


def _heading(line, following, page, separated):
    marker = HEADING.fullmatch(line)
    if marker and len(marker[1]) <= 180:
        return marker[1], 1
    if line in page.headings:
        return STEP.sub("", line), 1
    if not 2 <= len(line) <= 140 or STEP.match(line):
        return None
    if separated and SETEXT.fullmatch(following):
        return line, 2
    chapter = CHAPTER.fullmatch(line)
    if chapter and not line.endswith((".", "?", "!")):
        title = (chapter[1] or "").lstrip()
        if separated or not title or title[0] in ":.)–—-":
            return line, 1
    if separated and not page.is_pdf and (line.endswith(":") or line.isupper()) and any(c.isalpha() for c in line):
        return line.rstrip(":"), 1
    return None


def _page_blocks(page: Passage) -> Iterator[tuple[str, str]]:
    if page.kind == "table":
        yield "table", page.text
        return
    lines = [" ".join(line.split()) for line in page.text.splitlines()]
    paragraph = []
    index = 0
    while index < len(lines):
        line = lines[index]
        following = lines[index + 1] if index + 1 < len(lines) else ""
        heading = _heading(line, following, page, not paragraph)
        table_end = index
        table = []
        if "|" in line and TABLE_RULE.fullmatch(following):
            table_end = index + 2
            while table_end < len(lines) and "|" in lines[table_end]:
                table_end += 1
            rows = [line, *lines[index+2:table_end]]
            table = table_blocks([re.split(r"(?<!\\)\|", row.strip("|")) for row in rows], max_chars=None)

        if paragraph and (heading or table or not line or STEP.match(line)):
            yield ("step" if STEP.match(paragraph[0]) else "text"), " ".join(paragraph)
            paragraph = []
        if heading:
            title, consumed = heading
            yield "heading", title
            index += consumed
        elif table:
            yield "table", table[0]
            index = table_end
        else:
            if line:
                paragraph.append(line)
            index += 1
    if paragraph:
        yield ("step" if STEP.match(paragraph[0]) else "text"), " ".join(paragraph)


def _sections(pages):
    """A heading begins a section. A table occupies its own section."""
    heading = ""
    has_content = False
    blocks = []
    heading_page = 1
    for page in pages:
        for kind, text in _page_blocks(page):
            if blocks and kind in ("heading", "table"):
                yield heading, "text", blocks
                blocks = []
            if kind == "heading":
                heading, heading_page, has_content = text, page.page, False
            elif kind == "table":
                # An extracted PDF table already includes its nearby caption.
                yield "" if page.kind == "table" else heading, "table", [(kind, text, page.page)]
                has_content = True
            else:
                blocks.append((kind, text, page.page))
                has_content = True
    if blocks:
        yield heading, "text", blocks
    elif heading and not has_content:
        yield heading, "text", [("text", heading, heading_page)]


def _sentence_spans(text: str):
    start = 0
    for gap in SENTENCE_GAP.finditer(text):
        if not ABBREVIATION.search(text[max(start, gap.start() - 14):gap.start()]):
            yield start, gap.start()
            start = gap.end()
    yield start, len(text)


def _bounded(text: str, start: int, end: int, maximum: int):
    """Split an oversized sentence or row. Keep spans in original character offsets."""
    while start < end:
        probe = min(end, start + 20000)
        encoding = tokenizer().encode(text[start:probe], add_special_tokens=False)
        while len(encoding) <= maximum and probe < end:
            probe = min(end, start + 2 * (probe - start))
            encoding = tokenizer().encode(text[start:probe], add_special_tokens=False)
        remaining = len(encoding)
        if remaining <= maximum:
            yield start, end
            return
        # Balance the final pair where possible, so an oversized block
        # doesn't end in a tiny fragment.
        take = min(maximum, (remaining + 1) // 2) if probe == end and remaining < maximum + MIN_TOKENS else maximum
        offsets = encoding.offsets
        boundary = max(1, offsets[take - 1][1])
        lower = offsets[max(0, take * 4 // 5 - 1)][1]
        space = text.rfind(" ", start + lower, start + boundary + 1)
        stop = space if space > start else start + boundary
        while token_count(text[start:stop]) > maximum:
            stop -= 1
        yield start, stop
        start = stop
        while start < end and text[start].isspace():
            start += 1


def _topic_boundaries(text, units, embed):
    if len(units) < 2 or token_count(text) < 2 * MIN_TOKENS:
        return set()
    pairs, samples = [], []
    for index, ((left_start, left_end, left_kind), (right_start, right_end, right_kind)) in enumerate(zip(units, units[1:]), 1):
        if (left_kind, right_kind) != ("text", "text"):
            continue
        left, right = text[left_start:left_end], text[right_start:right_end]
        left_sentence = list(_sentence_spans(left))[-1]
        right_sentence = next(_sentence_spans(right))
        samples.extend((left[left_sentence[0]:left_sentence[1]], right[right_sentence[0]:right_sentence[1]]))
        pairs.append(index)
    if not pairs:
        return set()
    # Use the existing local embedding model on the sentences either side of
    # each candidate breakpoint. Only similarities survive this pass.
    inputs = list(dict.fromkeys(samples))
    positions = {sample: i for i, sample in enumerate(inputs)}
    boundaries = [(positions[a], positions[b]) for a, b in zip(samples[::2], samples[1::2], strict=True)]
    last_use = {}
    for index, (left, right) in enumerate(boundaries):
        last_use[left] = last_use[right] = index
    vectors = iter(embed(inputs))
    pending = {}
    next_input = 0
    similarities = []
    for index, (left, right) in enumerate(boundaries):
        while next_input <= max(left, right):
            pending[next_input] = next(vectors)
            next_input += 1
        a, b = pending[left], pending[right]
        scale = math.sqrt(math.fsum(x*x for x in a) * math.fsum(y*y for y in b))
        similarities.append(math.fsum(x*y for x, y in zip(a, b, strict=True)) / scale)
        for position in {left, right}:
            if last_use[position] == index:
                del pending[position]
    cutoff = min(.65, median(similarities) - .10) if len(similarities) > 1 else .55
    return {index for index, score in zip(pairs, similarities, strict=True) if score < cutoff}


def _prose_chunks(text, blocks, maximum, embed):
    units = []
    block_ends = set()
    cursor = 0
    index = 0
    while index < len(blocks):
        kind, value, _ = blocks[index]
        end = cursor + len(value)
        if kind == "step" and token_count(value) <= maximum:
            # A short procedure is a single indivisible block. For long
            # procedures, keep individual steps as the split candidates.
            steps = [(cursor, end, kind)]
            while index + 1 < len(blocks) and blocks[index + 1][0] == "step":
                index += 1
                step_start = end + 2
                end = step_start + len(blocks[index][1])
                steps.extend((a, b, kind) for a, b in _bounded(text, step_start, end, maximum))
            if token_count(text[cursor:end]) <= maximum:
                units.append((cursor, end, kind))
            else:
                units.extend(steps)
        elif kind == "text" and token_count(value) >= min(maximum, 2 * MIN_TOKENS):
            for start, stop in _sentence_spans(value):
                units.extend((a, b, kind) for a, b in _bounded(text, cursor + start, cursor + stop, maximum))
        else:
            units.extend((a, b, kind) for a, b in _bounded(text, cursor, end, maximum))
        cursor = end + 2
        index += 1
        block_ends.add(len(units))

    topic_boundaries = _topic_boundaries(text, units, embed)

    @lru_cache(maxsize=32)
    def has_useful_tail(stop):
        offset = units[stop][0]
        return token_count(text[offset:offset + 12000]) >= MIN_TOKENS or (
            len(text) > offset + 12000 and token_count(text[offset:]) >= MIN_TOKENS
        )

    start = 0
    while start < len(units):
        left = units[start][0]
        stop = start + 1
        # Track legal endpoints. Semantic breaks win only if both sides have
        # useful content. Otherwise prefer the latest natural boundary.
        sizes = {stop: token_count(text[left:units[start][1]])}
        semantic_break = False
        while stop < len(units):
            if stop in topic_boundaries and sizes[stop] >= MIN_TOKENS and has_useful_tail(stop):
                semantic_break = True
                break
            size = token_count(text[left:units[stop][1]])
            if size > maximum:
                break
            stop += 1
            sizes[stop] = size
        if stop < len(units) and not semantic_break:
            natural = [candidate for candidate in sizes if candidate in block_ends]
            choices = natural if has_useful_tail(stop) else [*natural, *sizes]
            for earlier in reversed(dict.fromkeys(choices)):
                if sizes[earlier] < MIN_TOKENS:
                    continue
                if has_useful_tail(earlier):
                    stop = earlier
                    break
        yield left, units[stop - 1][1], ""
        start = stop


def _table_chunks(text, maximum):
    if token_count(text) <= maximum:
        yield 0, len(text), ""
        return

    lines = list(re.finditer(r"[^\n]+", text))
    rule = next((i for i, line in enumerate(lines) if TABLE_RULE.fullmatch(line[0])), None)
    if rule is None or rule + 1 >= len(lines):
        yield from ((a, b, "") for a, b in _bounded(text, 0, len(text), maximum))
        return
    header = text[:lines[rule + 1].start()]
    row_budget = maximum - token_count(header) - 2
    if row_budget < 32:
        yield from ((a, b, "") for a, b in _bounded(text, 0, len(text), maximum))
        return

    start = end = lines[rule + 1].start()
    for line in lines[rule + 1:]:
        if start == end:
            start = end = line.start()
        if token_count(header + text[start:line.end()]) <= maximum:
            end = line.end()
            continue
        if end > start:
            yield start, end, header
        start, end = line.span()
        if token_count(header + line[0]) > maximum:
            for a, b in _bounded(text, start, end, row_budget):
                yield a, b, header
            start = end
    if end > start:
        yield start, end, header


def build_index(
    pages: list[Passage],
    embed: Callable[[list[str]], Iterable[list[float]]],
    *,
    progress: Callable[[int, int], None] | None = None,
):
    remaining = deque(_sections(pages))
    section_count = len(remaining)
    if progress is not None:
        progress(0, section_count)
    sections, chunks = [], []
    for section_id in range(section_count):
        heading, kind, blocks = remaining.popleft()
        offsets, cursor = [], 0
        for _, text, page in blocks:
            offsets.append((cursor, page))
            cursor += len(text) + 2
        section = Section(heading, "\n\n".join(block[1] for block in blocks), kind, tuple(offsets))
        sections.append(section)
        # Count the repeated heading too, and leave room for encoder markers.
        maximum = MAX_TOKENS - 4 - (token_count(heading + "\n\n") if heading else 0)
        if kind == "table":
            spans = _table_chunks(section.text, maximum)
        else:
            spans = _prose_chunks(section.text, blocks, maximum, embed)
        for start, end, prefix in spans:
            chunk = SearchChunk(section_id, section, start, end, prefix)
            if token_count(chunk.embedding_text) >= MAX_TOKENS:
                raise ValueError("Could not fit a natural index passage inside its token limit")
            chunks.append(chunk)
        if progress is not None:
            progress(section_id + 1, section_count)
    return sections, chunks


def expanded_excerpt(text: str, start: int, end: int, limit: int):
    """Keep the matched child intact and fit complete neighboring sentences."""
    if not 0 <= start < end <= len(text) or token_count(text[start:end]) >= limit:
        return None
    if token_count(text) <= limit:
        return text, 0, len(text)

    # Prefer a whole paragraph or sentence around the match. The section may
    # span thousands of lines, so consider only nearby boundaries.
    left_boundaries = [max(0, start - 10000)]
    right_boundaries = [min(len(text), end + 10000)]
    nearby_start, nearby_end = left_boundaries[0], right_boundaries[0]
    for a, b in _sentence_spans(text[nearby_start:nearby_end]):
        if nearby_start + a < start:
            left_boundaries.append(nearby_start + a)
        if nearby_start + b > end:
            right_boundaries.append(nearby_start + b)
    for gap in re.finditer(r"\n\n", text[nearby_start:nearby_end]):
        if nearby_start + gap.end() < start:
            left_boundaries.append(nearby_start + gap.end())
        if nearby_start + gap.start() > end:
            right_boundaries.append(nearby_start + gap.start())
    left_boundaries = iter(sorted(set(left_boundaries), reverse=True))
    right_boundaries = iter(sorted(set(right_boundaries)))
    left, right = start, end
    for left_candidate, right_candidate in zip_longest(left_boundaries, right_boundaries):
        if left_candidate is not None and token_count(text[left_candidate:right]) <= limit:
            left = left_candidate
        if right_candidate is not None and token_count(text[left:right_candidate]) <= limit:
            right = right_candidate
    return text[left:right].strip(), left, right
