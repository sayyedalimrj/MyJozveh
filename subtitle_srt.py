"""Subtitle (SRT) building and incremental storage for tinyasr streams. Pure Python: no UI, microphone or
engine imports, so segmentation and file handling are testable on their own.

Word dicts come from the engine: {"text": str, "start": s, "end": s} plus "join": true when the word is written
without a space before it. Only committed words may reach build_subtitles(); partials are display-only.
"""
import os
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

SENTENCE_END = '.!?…۔؟'
CLOSERS = '"\'»»”’）》)]'
REPLACE_ATTEMPTS = 6


def words_text(words):
    result = ''
    for w in words:
        t = w.get('text', '')
        if result and not w.get('join', False) and not t.startswith('\n') and not result.endswith('\n'):
            result += ' '
        result += t
    return result


@dataclass(frozen=True)
class SubtitleSettings:
    min_words: int = 4
    max_words: int = 8
    max_duration: float = 5.0
    max_chars: int = 42
    max_lines: int = 2
    pause_gap: float = 0.6


@dataclass(frozen=True)
class Subtitle:
    index: int
    start: float
    end: float
    lines: list

    @property
    def text(self):
        return '\n'.join(self.lines)


def _finite(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if value == value and value not in (float('inf'), float('-inf')) else None


def _validate(value, name, minimum, integer=False):
    number = _finite(value)
    if number is None:
        return f'{name} must be a number.'
    if integer and number != int(number):
        return f'{name} must be a whole number.'
    if number < minimum:
        return f'{name} must be at least {minimum:g}.'


def validate_settings(settings, save_interval=None):
    """Return a list of problems; empty when the settings are usable."""
    errors = [e for e in (
        _validate(settings.min_words, 'Minimum words', 1, True),
        _validate(settings.max_words, 'Maximum words', 1, True),
        _validate(settings.max_duration, 'Maximum duration', 1e-6),
        _validate(settings.max_chars, 'Maximum characters per line', 1, True),
        _validate(settings.max_lines, 'Maximum lines', 1, True),
        _validate(settings.pause_gap, 'Pause gap', 0),
        _validate(save_interval, 'Save interval', 1e-6) if save_interval is not None else None,
    ) if e]
    if not any('words must' in e for e in errors) and settings.max_words < settings.min_words:
        errors.append('Maximum words must be greater than or equal to minimum words.')
    return errors


def format_timestamp(seconds):
    ms = max(0, int(round(max(0.0, seconds) * 1000)))
    hours, ms = divmod(ms, 3600000)
    minutes, ms = divmod(ms, 60000)
    return f'{hours:02d}:{minutes:02d}:{ms // 1000:02d},{ms % 1000:03d}'


def _ends_sentence(text):
    return bool(text.rstrip()) and text.rstrip().rstrip(CLOSERS)[-1:] in SENTENCE_END


def _units(words):
    """Committed words -> [{"tokens", "start", "end", "boundary"}]. Tokens joined with `join` form one unit (one
    word). Layout-only "\n" / "\n\n" tokens are dropped and remembered as a preferred boundary. Invalid times
    fall back to the previous word's end; a word never ends before it starts or starts below zero."""
    units, cursor, boundary = [], 0.0, False
    for w in words if isinstance(words, (list, tuple)) else ():
        if not isinstance(w, dict) or not isinstance(w.get('text'), str):
            continue
        text = w['text'].strip('\n')
        if not text.strip():
            boundary = True
            continue
        start, end = _finite(w.get('start')), _finite(w.get('end'))
        start = cursor if start is None else start
        end = start if end is None else end
        start, end = max(0.0, start), max(0.0, end)
        end = max(end, start)
        cursor = end
        token = {'text': text, 'join': bool(w.get('join', False))}
        if units and token['join'] and not boundary:
            unit = units[-1]
            unit['tokens'].append(token)
            unit['end'] = max(unit['end'], end)
            unit['boundary'] = False
        else:
            units.append({'tokens': [token], 'start': start, 'end': end, 'boundary': boundary})
        boundary = False
    return units


def _wrap(units, settings):
    lines, line = [], []
    for unit in units:
        if line and len(words_text([t for x in line for t in x['tokens']] + unit['tokens']).strip()) > settings.max_chars:
            lines.append(line)
            line = []
        line.append(unit)
    if line:
        lines.append(line)
    if len(lines) == 2 and len(lines[1]) == 1:
        # a single word alone on the second line: of the split points that keep both lines within max_chars, take
        # the one whose lines differ least in length
        text = lambda units: words_text([t for x in units for t in x['tokens']]).strip()
        splits = [(abs(len(text(lines[0][:head])) - len(text(lines[0][head:] + lines[1]))), head)
                  for head in range(1, len(lines[0])) if len(text(lines[0][head:] + lines[1])) <= settings.max_chars]
        if splits:
            head = min(splits)[1]
            lines = [lines[0][:head], lines[0][head:] + lines[1]]
    return [words_text([t for x in l for t in x['tokens']]).strip() for l in lines]


def build_subtitles(words, settings):
    """Group committed words into subtitles.

    Greedy, left to right. A subtitle closes *before* a word when a ceiling would be broken (word count, duration,
    line count) or, once the minimum word count is reached, when the word follows a pause of `pause_gap` or a
    dropped line-break token. It closes *after* a word once the minimum is reached and that word ends a sentence.
    Ceilings win over preferences: minimum words and pause are dropped first. A single word longer than
    `max_chars` is never split; it gets a line of its own and overflows by itself. A word (or joined unit) that
    alone exceeds `max_duration` becomes a subtitle of its own. Joined units count as one word. Characters are
    counted as Unicode code points. The last subtitle may still grow while the recording runs.
    """
    errors = validate_settings(settings)
    if errors:
        raise ValueError(' '.join(errors))
    groups, current = [], []
    for unit in _units(words):
        if current:
            closes = (
                len(current) >= settings.max_words
                or unit['end'] - current[0]['start'] > settings.max_duration
                or len(_wrap(current + [unit], settings)) > settings.max_lines
                or (len(current) >= settings.min_words and (unit['boundary'] or unit['start'] - current[-1]['end'] >= settings.pause_gap))
            )
            if closes:
                groups.append(current)
                current = []
        current.append(unit)
        if len(current) >= settings.min_words and _ends_sentence(unit['tokens'][-1]['text']):
            groups.append(current)
            current = []
    if current:
        groups.append(current)
    subtitles, previous = [], 0.0
    for i, group in enumerate(groups, 1):
        start = max(group[0]['start'], previous)
        subtitles.append(Subtitle(i, start, max(group[-1]['end'], start), _wrap(group, settings)))
        previous = start
    return subtitles


def render_srt(subtitles):
    return ''.join(f'{s.index}\n{format_timestamp(s.start)} --> {format_timestamp(s.end)}\n{s.text}\n\n' for s in subtitles)


class TranscriptState:
    """Committed and provisional words as fed by engine events. `revision` counts changes to the committed words, so
    a saver can tell whether the file it wrote is still current."""
    def __init__(self):
        self.committed, self.partial, self.revision = [], [], 0

    def apply(self, events):
        for e in events if isinstance(events, (list, tuple)) else ():
            if not isinstance(e, dict):
                continue
            kind = e.get('type')
            if kind == 'commit':
                self.committed.extend(e.get('words') or [])
                self.partial, self.revision = [], self.revision + 1
            elif kind == 'replace':
                # the full committed history may be replaced, so everything is rebuilt from it
                self.committed = list(e.get('words') or [])
                self.partial, self.revision = [], self.revision + 1
            elif kind == 'partial':
                self.partial = list(e.get('open') or []) + list(e.get('tail') or [])


class SrtStore:
    """Rebuilds the SRT from committed words and writes it atomically, at most once per `interval` seconds while
    recording; `update(..., force=True)` writes the final file. Nothing is written before a subtitle exists."""
    def __init__(self, directory, settings, interval=5.0, now=time.monotonic, name=None):
        errors = validate_settings(settings, interval)
        if errors:
            raise ValueError(' '.join(errors))
        self.directory, self.settings, self.interval, self.now = Path(directory), settings, interval, now
        if name is None:
            self.path = self.directory / f"subtitles_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}.srt"
        else:
            # a requested name (next to a video): never overwrite an earlier file with that name
            self.path = self.unused_name(Path(directory) / name)
        self.lock = threading.Lock()
        self.subtitles, self.written, self.last_save, self.error = [], None, None, ''

    @staticmethod
    def unused_name(path, maximum=1000):
        candidate, number = path, 1
        while candidate.exists() and number < maximum:
            candidate = path.with_name(f'{path.stem}_{number}{path.suffix}')
            number += 1
        return candidate

    def update(self, words, force=False):
        """Return True when the file on disk now holds exactly these words' subtitles (also when an identical file
        was already there); False when the write was deferred by the interval, nothing was written, or it failed."""
        with self.lock:
            try:
                self.subtitles = build_subtitles(words, self.settings)
                content = render_srt(self.subtitles)
                tick = self.now()
                if not self.subtitles:
                    return False
                if content == self.written:
                    return True
                if not force and self.written is not None and tick - self.last_save < self.interval:
                    return False
                temporary = self.path.with_suffix('.srt.tmp')
                try:
                    self.directory.mkdir(parents=True, exist_ok=True)
                    temporary.write_text(content, encoding='utf-8', newline='\n')
                    self.replace(temporary)
                finally:
                    temporary.unlink(missing_ok=True)
                self.written, self.last_save, self.error = content, tick, ''
                return True
            except (OSError, ValueError) as e:
                self.error = f'Subtitles could not be saved: {e}'
                return False

    def due(self):
        """True when the interval since the last write has elapsed (always before the first write)."""
        return self.written is None or self.now() - self.last_save >= self.interval

    def replace(self, temporary):
        """Atomic rename. Windows refuses to replace a file that something else is reading (a player, an editor,
        a download in progress), so a refused rename is retried a few times before it counts as a failure."""
        for attempt in range(1, REPLACE_ATTEMPTS + 1):
            try:
                os.replace(temporary, self.path)
                return
            except PermissionError:
                if attempt == REPLACE_ATTEMPTS:
                    raise
                time.sleep(round(0.05 * attempt, 3))

    def read(self):
        """Bytes of the file on disk, or None when no subtitle has been saved."""
        with self.lock:
            try:
                return self.path.read_bytes()
            except OSError:
                return None
