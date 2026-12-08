# -*- coding: utf-8 -*-
"""MyJozveh: offline Persian lecture transcription with TinyASR and compact Whisper models."""
import os
import sys
import json
import math
import sqlite3
import gzip
import shutil
import tempfile
from pathlib import Path
from datetime import datetime
from urllib.parse import quote

import requests

from PySide6.QtCore import Qt, QSize, QThread, Signal, QSettings
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QLabel,
    QPushButton, QListWidget, QListWidgetItem, QFileDialog, QProgressBar,
    QMessageBox, QComboBox, QSplitter, QPlainTextEdit, QFrame, QSpinBox,
    QInputDialog
)

import tinyasr_core as core
from media_transcribe import decode_audio, find_ffmpeg
from subtitle_srt import words_text, SubtitleSettings, build_subtitles, render_srt, format_timestamp
from transcript_text import clean_transcript, combine_transcripts

APP_NAME = "MyJozveh"
APP_VERSION = "2.2.0"
APP_DATA = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local")) / APP_NAME
APP_DATA.mkdir(parents=True, exist_ok=True)
DB_PATH = APP_DATA / "library.sqlite3"
EXPORTS = APP_DATA / "Exports"
EXPORTS.mkdir(parents=True, exist_ok=True)

# Keep the bundled native DLL beside the portable app; put user data in LocalAppData so updates never erase it.
core.ROOT = APP_DATA / "tinyasr_data"
core.MODELS = core.ROOT / "models"
core.SRC = core.ROOT / "engine-src"
core.MODELS.mkdir(parents=True, exist_ok=True)

MEDIA_FILTER = (
    "Audio / video (*.mp3 *.wav *.m4a *.aac *.ogg *.opus *.flac *.wma "
    "*.mp4 *.mkv *.mov *.avi *.webm *.m4v *.mpg *.mpeg *.wmv *.flv *.ts);;All files (*)"
)

MODEL_OPTIONS = {
    "shenava-rizeh-v1.6": {
        "label": "Shenava Rizeh v1.6  ·  34 MB",
        "kind": "tinyasr",
        "repo_id": "Reza2kn/Shenava-Rizeh-v1.6",
        "size": "34 MB",
        "description": "Persian-focused 4-bit model"
    },
    "shenava-rizeh-v1.5": {
        "label": "Shenava Rizeh v1.5  ·  34 MB",
        "kind": "tinyasr",
        "repo_id": "Reza2kn/Shenava-Rizeh-v1.5",
        "size": "34 MB",
        "description": "Previous Persian Shenava release"
    },
    "tinyasr-fa": {
        "label": "TinyASR en-fa  ·  28.7 MiB",
        "kind": "tinyasr",
        "size": "28.7 MiB",
        "description": "Compact Persian / English on-device model"
    },
    "whisper-tiny": {
        "label": "Whisper Tiny  ·  75.5 MB",
        "kind": "whisper",
        "size": "75.5 MB",
        "model": "tiny",
        "description": "Multilingual · fastest Whisper option"
    },
    "whisper-base": {
        "label": "Whisper Base  ·  145 MB",
        "kind": "whisper",
        "size": "145 MB",
        "model": "base",
        "description": "Multilingual · lightweight balance"
    },
    "whisper-small": {
        "label": "Whisper Small  ·  488 MB",
        "kind": "whisper",
        "size": "488 MB",
        "model": "small",
        "description": "Multilingual · stronger compact option"
    },
    "whisper-medium": {
        "label": "Whisper Medium  ·  1.53 GB",
        "kind": "whisper",
        "size": "1.53 GB",
        "model": "medium",
        "description": "Multilingual · high accuracy · CPU intensive"
    },
    "whisper-large-v3-turbo": {
        "label": "Whisper Large-v3 Turbo  ·  1.62 GB",
        "kind": "whisper",
        "size": "1.62 GB",
        "model": "large-v3-turbo",
        "description": "Multilingual · large-model quality with faster inference"
    },
    "whisper-large-v3": {
        "label": "Whisper Large-v3  ·  3.09 GB",
        "kind": "whisper",
        "size": "3.09 GB",
        "model": "large-v3",
        "description": "Multilingual · highest-capacity option · heavy CPU and memory use"
    }
}

def download_hf_tzf(model_key, repo_id, progress):
    """Download only the compatible TinyASR TZF model file from a Hugging Face repository.

    The repository may contain large training/export assets. The app discovers and downloads only a .tzf file,
    never the full repository snapshot.
    """
    core.MODELS.mkdir(parents=True, exist_ok=True)
    dest = core.MODELS / f"{model_key}.tzf"
    if core.valid_model(dest):
        progress(1.0, f"{model_key}: already downloaded")
        return dest

    tree_url = f"https://huggingface.co/api/models/{repo_id}/tree/main?recursive=true&expand=false"
    response = requests.get(tree_url, timeout=(20, 60))
    response.raise_for_status()
    entries = response.json()
    candidates = [
        item for item in entries
        if item.get("type") == "file"
        and str(item.get("path", "")).lower().endswith((".tzf", ".tzf.gz"))
    ]
    if not candidates:
        raise RuntimeError(
            f"No TinyASR .tzf weights were found in {repo_id}. "
            "The model repository may have changed its export format."
        )

    expected_names = {f"{model_key}.tzf", f"{model_key}.tzf.gz"}

    def rank(item):
        path = str(item.get("path", ""))
        name = Path(path).name.lower()
        exact = name in expected_names
        root_file = "/" not in path
        training_asset = any(token in path.lower() for token in ("training", "checkpoint", "archive"))
        return (0 if exact else 1, 0 if root_file else 1, 1 if training_asset else 0, -int(item.get("size", 0)))

    selected = sorted(candidates, key=rank)[0]
    source_path = str(selected["path"])
    source_url = f"https://huggingface.co/{repo_id}/resolve/main/{quote(source_path, safe='/')}"
    part = dest.with_suffix(dest.suffix + ".part")
    unpacked = dest.with_suffix(dest.suffix + ".unpacking")

    try:
        with requests.get(source_url, stream=True, timeout=(20, 180)) as download:
            download.raise_for_status()
            total = int(download.headers.get("Content-Length", selected.get("size", 0)) or 0)
            done = 0
            with part.open("wb") as target:
                for block in download.iter_content(256 * 1024):
                    if block:
                        target.write(block)
                        done += len(block)
                        fraction = min(done / total, 1.0) if total else 0.0
                        progress(fraction, f"Downloading {model_key}: {done / 1048576:.1f} MiB")

        with part.open("rb") as source:
            compressed = source.read(2) == b"\x1f\x8b"
        if compressed or source_path.lower().endswith(".gz"):
            with gzip.open(part, "rb") as source, unpacked.open("wb") as target:
                shutil.copyfileobj(source, target)
        else:
            part.replace(unpacked)

        if not core.valid_model(unpacked, dest.name):
            raise RuntimeError(
                f"The downloaded file from {repo_id} is not a valid TinyASR TZF model. "
                "Refusing to load an incompatible file."
            )
        unpacked.replace(dest)
        progress(1.0, f"{model_key}: ready")
        return dest
    finally:
        part.unlink(missing_ok=True)
        unpacked.unlink(missing_ok=True)


STATUS_LABELS = {
    "queued": "Queued",
    "processing": "Processing",
    "done": "Completed",
    "paused": "Paused",
    "error": "Failed"
}


def connect_db():
    c = sqlite3.connect(DB_PATH, timeout=30)
    c.row_factory = sqlite3.Row
    return c


def init_db():
    from db_migration import initialize_database
    initialize_database(DB_PATH)


def get_job(job_id):
    c = connect_db()
    row = c.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
    c.close()
    return row


def update_job(job_id, **fields):
    allowed = {
        "status", "progress", "transcript", "words_json", "segments_json",
        "error", "model_key", "beam", "updated_at"
    }
    fields = {k: v for k, v in fields.items() if k in allowed}
    if not fields:
        return
    fields["updated_at"] = datetime.now().isoformat()
    sql = ", ".join(f"{key}=?" for key in fields)
    values = list(fields.values()) + [job_id]
    c = connect_db()
    c.execute(f"UPDATE jobs SET {sql} WHERE id=?", values)
    c.commit()
    c.close()


def parse_json(value, fallback):
    try:
        return json.loads(value or "")
    except (TypeError, ValueError):
        return fallback


def finite_time(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def transcript_of(row):
    """Return transcript text only. Word/segment timing metadata never enters this string."""
    if row["transcript"]:
        return clean_transcript(row["transcript"])
    words = parse_json(row["words_json"], [])
    if words:
        return clean_transcript(words_text(words))
    segments = parse_json(row["segments_json"], [])
    return clean_transcript(" ".join(str(s.get("text", "")) for s in segments))


def srt_for_row(row):
    """Use only timestamps emitted by the ASR engine; never distribute time across words or invent timing."""
    words = parse_json(row["words_json"], [])
    nonempty = [w for w in words if str(w.get("text", "")).strip()]
    if nonempty and all(
        finite_time(w.get("start")) and finite_time(w.get("end")) and w["end"] >= w["start"]
        for w in nonempty
    ):
        try:
            return render_srt(build_subtitles(nonempty, SubtitleSettings()))
        except Exception:
            pass

    # If word alignment is unavailable, use the model's own segment boundaries, not interpolated word timings.
    segments = parse_json(row["segments_json"], [])
    chunks = []
    index = 0
    for segment in segments:
        start, end = segment.get("start"), segment.get("end")
        text = str(segment.get("text", "")).strip()
        if not text or not finite_time(start) or not finite_time(end) or end < start:
            continue
        index += 1
        chunks.append(
            f"{index}\n{format_timestamp(start)} --> {format_timestamp(end)}\n{text}\n\n"
        )
    return "".join(chunks)


def safe_filename(value):
    value = "".join("_" if ch in '<>:"/\\|?*' else ch for ch in str(value))
    value = value.strip(" .")
    return value[:100] or "Jozveh"


def add_rtl(paragraph):
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    paragraph.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    ppr = paragraph._p.get_or_add_pPr()
    bidi = OxmlElement("w:bidi")
    bidi.set(qn("w:val"), "1")
    ppr.append(bidi)
    for run in paragraph.runs:
        run.font.name = "Tahoma"
        rpr = run._element.get_or_add_rPr()
        fonts = rpr.rFonts
        if fonts is None:
            fonts = OxmlElement("w:rFonts")
            rpr.insert(0, fonts)
        fonts.set(qn("w:ascii"), "Tahoma")
        fonts.set(qn("w:hAnsi"), "Tahoma")
        fonts.set(qn("w:eastAsia"), "Tahoma")


def write_docx(path, title, rows):
    """Create a clean continuous document; source filenames and timecodes are intentionally omitted."""
    from docx import Document
    doc = Document()
    heading = doc.add_heading(title, 0)
    add_rtl(heading)
    for row in rows:
        text = transcript_of(row)
        if not text:
            continue
        for block in (text.splitlines() or [""]):
            if not block.strip():
                continue
            paragraph = doc.add_paragraph(block.strip())
            add_rtl(paragraph)
    doc.save(path)


class QueueRunner(QThread):
    progress = Signal(int, float, str)
    status = Signal(str)
    completed = Signal()

    def __init__(self, job_ids, model_key, beam, threads):
        super().__init__()
        self.job_ids = list(job_ids)
        self.model_key = model_key
        self.beam = int(beam)
        self.threads = int(threads)
        self.stop_requested = False
        self.current_id = None

    def stop(self):
        self.stop_requested = True

    def _begin_job(self, job_id):
        self.current_id = job_id
        update_job(
            job_id, status="processing", progress=0.0, transcript="",
            words_json="[]", segments_json="[]", error="",
            model_key=self.model_key, beam=self.beam
        )

    def _save_words(self, job_id, words, fraction, status="processing", segments=None):
        update_job(
            job_id, status=status, progress=max(0.0, min(1.0, float(fraction))),
            transcript=clean_transcript(words_text(words)),
            words_json=json.dumps(words, ensure_ascii=False),
            segments_json=json.dumps(segments or [], ensure_ascii=False),
            error=""
        )

    def run(self):
        try:
            model = MODEL_OPTIONS[self.model_key]
            if model["kind"] == "tinyasr":
                self._run_tinyasr()
            else:
                self._run_whisper(model["model"])
        except Exception as exc:
            message = str(exc) or exc.__class__.__name__
            if self.current_id is not None:
                update_job(self.current_id, status="error", error=message)
            else:
                for job_id in self.job_ids:
                    row = get_job(job_id)
                    if row and row["status"] != "done":
                        update_job(job_id, status="error", error=message)
            self.status.emit("Error: " + message)
        finally:
            self.completed.emit()

    def _run_tinyasr(self):
        if not core.LIB.is_file():
            raise RuntimeError(
                "The bundled TinyASR engine is missing. Extract the complete portable ZIP before launching the app."
            )

        option = MODEL_OPTIONS[self.model_key]
        self.status.emit(f"Preparing {option['label']}")
        first_id = self.job_ids[0] if self.job_ids else 0

        def download_progress(fraction, message):
            self.progress.emit(first_id, float(fraction), str(message))

        if option.get("repo_id"):
            model_path = download_hf_tzf(self.model_key, option["repo_id"], download_progress)
        else:
            model_path = core.fetch_model("en-fa.tzf", download_progress)

        core.fetch_model("silero_vad.onnx", download_progress)
        engine = core.Engine(model_path, self.threads)

        try:
            for job_id in self.job_ids:
                if self.stop_requested:
                    break
                row = get_job(job_id)
                if not row:
                    continue
                self._begin_job(job_id)
                path = Path(row["path"])
                self.status.emit("Transcribing: " + path.name)

                ffmpeg = find_ffmpeg()
                if not ffmpeg:
                    raise RuntimeError("The audio decoder is unavailable. Reinstall or re-extract the application.")
                audio = decode_audio(path, ffmpeg)
                if not len(audio):
                    update_job(job_id, status="done", progress=1.0, transcript="", words_json="[]")
                    continue

                words = []
                last_fraction = 0.0

                def report(fraction):
                    nonlocal last_fraction
                    last_fraction = max(last_fraction, float(fraction))
                    self.progress.emit(job_id, last_fraction, "Recognizing speech")

                stream = engine.transcribe(
                    audio, "fa", self.beam, progress=report,
                    cancelled=lambda: self.stop_requested
                )
                complete = True
                while True:
                    try:
                        chunk = next(stream)
                    except StopIteration as stop:
                        complete = bool(stop.value)
                        break
                    if chunk:
                        words.extend(chunk)
                    self._save_words(job_id, words, last_fraction)
                    self.progress.emit(job_id, last_fraction, "Transcribing: " + path.name)

                final_status = "done" if complete else "paused"
                self._save_words(job_id, words, 1.0 if complete else last_fraction, final_status)
                if not complete:
                    self.status.emit("Stopped. The recognized text has been saved.")
                    break
        finally:
            engine.close()

    def _run_whisper(self, model_size):
        from faster_whisper import WhisperModel

        self.status.emit(
            f"Loading Whisper {model_size}. The first download may take a while."
        )
        self.progress.emit(self.job_ids[0] if self.job_ids else 0, -1.0, "Downloading or loading model")
        whisper_root = APP_DATA / "models" / "whisper"
        whisper_root.mkdir(parents=True, exist_ok=True)
        model = WhisperModel(
            model_size, device="cpu", compute_type="int8",
            cpu_threads=self.threads, num_workers=1,
            download_root=str(whisper_root)
        )

        for job_id in self.job_ids:
            if self.stop_requested:
                break
            row = get_job(job_id)
            if not row:
                continue
            self._begin_job(job_id)
            path = Path(row["path"])
            self.status.emit("Transcribing: " + path.name)
            segments_iter, info = model.transcribe(
                str(path), language="fa", task="transcribe",
                beam_size=self.beam, temperature=0.0,
                condition_on_previous_text=True, vad_filter=True,
                word_timestamps=True
            )
            duration = float(info.duration or 0.0)
            segments, words, raw_parts = [], [], []
            last_fraction = 0.0
            complete = True

            for segment in segments_iter:
                if self.stop_requested:
                    complete = False
                    break
                segment_text = str(segment.text or "").strip()
                item = {
                    "start": float(segment.start),
                    "end": float(segment.end),
                    "text": segment_text
                }
                segments.append(item)
                raw_parts.append(str(segment.text or ""))

                for word in (segment.words or []):
                    if word.start is None or word.end is None:
                        continue
                    words.append({
                        "text": str(word.word or "").strip(),
                        "start": float(word.start),
                        "end": float(word.end),
                        "join": False
                    })

                if duration > 0:
                    last_fraction = max(last_fraction, min(1.0, float(segment.end) / duration))
                transcript = clean_transcript("".join(raw_parts))
                update_job(
                    job_id, progress=last_fraction, transcript=transcript,
                    words_json=json.dumps(words, ensure_ascii=False),
                    segments_json=json.dumps(segments, ensure_ascii=False)
                )
                self.progress.emit(job_id, last_fraction, "Transcribing: " + path.name)

            update_job(
                job_id, status="done" if complete else "paused",
                progress=1.0 if complete else last_fraction,
                transcript=clean_transcript("".join(raw_parts)),
                words_json=json.dumps(words, ensure_ascii=False),
                segments_json=json.dumps(segments, ensure_ascii=False),
                error=""
            )
            if not complete:
                self.status.emit("Stopped. The recognized text has been saved.")
                break


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        init_db()
        self.runner = None
        self.current_id = None
        self.settings = QSettings("MyJozveh", "MyJozveh")
        self.setWindowTitle(f"MyJozveh {APP_VERSION} | Offline Transcription")
        self.resize(1440, 900)
        self.setMinimumSize(1080, 720)
        self.setAcceptDrops(True)
        self.setLayoutDirection(Qt.LayoutDirection.LeftToRight)
        self.setStyleSheet("""
            QWidget { background:#0b1220; color:#e7edf7; font-family:"Segoe UI"; font-size:13px; }
            QWidget#root { background:#0b1220; }
            QFrame#card { background:#111c2d; border:1px solid #25364e; border-radius:16px; }
            QFrame#logo { background:#6d5dfc; border:0; border-radius:12px; }
            QLabel#logoText { color:#fff; font-size:16px; font-weight:800; }
            QLabel#brandTitle { color:#f7f9fc; font-size:25px; font-weight:750; }
            QLabel#eyebrow { color:#8293ad; font-size:10px; font-weight:700; letter-spacing:1px; }
            QLabel#sectionTitle { color:#f3f6fb; font-size:16px; font-weight:700; }
            QLabel#fileTitle { color:#f7f9fc; font-size:17px; font-weight:700; }
            QLabel#muted { color:#91a1b8; }
            QLabel#statusPill { color:#9ce8ce; background:#12362f; border:1px solid #205b4d; border-radius:12px; padding:7px 11px; font-size:10px; font-weight:700; letter-spacing:1px; }
            QLabel#version { color:#8293ad; font-size:11px; }
            QLabel#countPill { color:#aab8cb; background:#1a2a40; border-radius:9px; padding:5px 8px; font-size:10px; font-weight:700; }
            QLabel#fieldLabel { color:#8fa0b8; font-size:10px; font-weight:700; letter-spacing:1px; }
            QPushButton { color:#e8eef8; background:#1b2b42; border:1px solid #2b405d; border-radius:10px; padding:10px 14px; font-weight:600; }
            QPushButton:hover { background:#263b58; border-color:#3d587c; }
            QPushButton:pressed { background:#17263a; }
            QPushButton:disabled { color:#64748b; background:#172235; border-color:#233149; }
            QPushButton#primary { color:#fff; background:#6d5dfc; border-color:#6d5dfc; font-weight:700; }
            QPushButton#primary:hover { background:#8174ff; border-color:#8174ff; }
            QPushButton#secondary { background:#17263a; }
            QPushButton#danger { color:#fda4af; background:#241d2a; border-color:#4a2d42; }
            QPushButton#danger:hover { background:#342235; }
            QComboBox,QSpinBox { color:#e7edf7; background:#0c1626; border:1px solid #2a3d58; border-radius:9px; padding:8px 10px; min-height:22px; }
            QComboBox:hover,QSpinBox:hover { border-color:#536b8e; }
            QComboBox::drop-down { border:0; width:25px; }
            QComboBox QAbstractItemView { color:#e7edf7; background:#142238; border:1px solid #30445f; selection-background-color:#3a4777; padding:5px; outline:0; }
            QListWidget { color:#dce5f2; background:#0c1626; border:1px solid #273951; border-radius:12px; padding:7px; outline:0; }
            QListWidget::item { padding:10px 9px; border-radius:8px; margin:2px; border:1px solid transparent; }
            QListWidget::item:hover { background:#172940; }
            QListWidget::item:selected { background:#243653; border:1px solid #4a6090; color:#fff; }
            QPlainTextEdit { color:#e8eef8; background:#0c1626; border:1px solid #273951; border-radius:12px; padding:16px; selection-background-color:#5549bb; font-size:14px; }
            QProgressBar { background:#1d2b40; border:0; border-radius:4px; height:8px; text-align:center; }
            QProgressBar::chunk { background:#35c99a; border-radius:4px; }
            QSplitter::handle { background:#25364e; width:1px; }
            QToolTip { color:#f7f9fc; background:#17263a; border:1px solid #3a506e; padding:5px; }
        """)

        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        layout.setContentsMargins(22, 18, 22, 18)
        layout.setSpacing(14)

        header = QHBoxLayout()
        header.setSpacing(12)
        logo = QFrame()
        logo.setObjectName("logo")
        logo.setFixedSize(46, 46)
        logo_layout = QVBoxLayout(logo)
        logo_layout.setContentsMargins(0, 0, 0, 0)
        logo_text = QLabel("MJ")
        logo_text.setObjectName("logoText")
        logo_text.setAlignment(Qt.AlignmentFlag.AlignCenter)
        logo_layout.addWidget(logo_text)
        header.addWidget(logo)

        brand = QVBoxLayout()
        brand.setSpacing(1)
        brand_title = QLabel("MyJozveh")
        brand_title.setObjectName("brandTitle")
        eyebrow = QLabel("OFFLINE TRANSCRIPTION WORKSPACE")
        eyebrow.setObjectName("eyebrow")
        brand.addWidget(brand_title)
        brand.addWidget(eyebrow)
        header.addLayout(brand)
        header.addStretch(1)

        privacy = QLabel("●  LOCAL ONLY")
        privacy.setObjectName("statusPill")
        header.addWidget(privacy)
        version = QLabel(f"v{APP_VERSION}")
        version.setObjectName("version")
        header.addWidget(version)
        layout.addLayout(header)

        settings_card = QFrame()
        settings_card.setObjectName("card")
        settings_layout = QVBoxLayout(settings_card)
        settings_layout.setContentsMargins(16, 13, 16, 13)
        settings_layout.setSpacing(9)
        controls_row = QHBoxLayout()
        controls_row.setSpacing(12)

        model_column = QVBoxLayout()
        model_column.setSpacing(5)
        model_label = QLabel("TRANSCRIPTION MODEL")
        model_label.setObjectName("fieldLabel")
        self.model_combo = QComboBox()
        for key, option in MODEL_OPTIONS.items():
            self.model_combo.addItem(option["label"], key)
        self.model_combo.setMinimumWidth(360)
        self.model_combo.setMinimumContentsLength(26)
        saved_model = self.settings.value("model", "shenava-rizeh-v1.6")
        model_index = self.model_combo.findData(saved_model)
        self.model_combo.setCurrentIndex(max(0, model_index))
        self.model_combo.currentIndexChanged.connect(self.update_model_info)
        model_column.addWidget(model_label)
        model_column.addWidget(self.model_combo)
        controls_row.addLayout(model_column, 4)

        beam_column = QVBoxLayout()
        beam_column.setSpacing(5)
        beam_label = QLabel("BEAM SIZE")
        beam_label.setObjectName("fieldLabel")
        self.beam_combo = QComboBox()
        self.beam_combo.addItems(["4", "8", "12"])
        self.beam_combo.setCurrentText(str(self.settings.value("beam", "8")))
        self.beam_combo.currentTextChanged.connect(lambda value: self.settings.setValue("beam", value))
        beam_column.addWidget(beam_label)
        beam_column.addWidget(self.beam_combo)
        controls_row.addLayout(beam_column, 1)

        threads_column = QVBoxLayout()
        threads_column.setSpacing(5)
        threads_label = QLabel("CPU THREADS")
        threads_label.setObjectName("fieldLabel")
        self.threads_spin = QSpinBox()
        self.threads_spin.setRange(1, max(1, min(32, os.cpu_count() or 8)))
        self.threads_spin.setValue(int(self.settings.value("threads", min(8, os.cpu_count() or 4))))
        self.threads_spin.valueChanged.connect(lambda value: self.settings.setValue("threads", value))
        threads_column.addWidget(threads_label)
        threads_column.addWidget(self.threads_spin)
        controls_row.addLayout(threads_column, 1)

        language_column = QVBoxLayout()
        language_column.setSpacing(5)
        language_label = QLabel("LANGUAGE")
        language_label.setObjectName("fieldLabel")
        language_value = QLabel("Persian")
        language_value.setStyleSheet("color:#dce6f3;background:#0c1626;border:1px solid #2a3d58;border-radius:9px;padding:10px 12px;")
        language_column.addWidget(language_label)
        language_column.addWidget(language_value)
        controls_row.addLayout(language_column, 1)

        settings_layout.addLayout(controls_row)
        self.model_info = QLabel()
        self.model_info.setObjectName("muted")
        self.model_info.setWordWrap(True)
        settings_layout.addWidget(self.model_info)
        layout.addWidget(settings_card)
        self.update_model_info()

        split = QSplitter(Qt.Orientation.Horizontal)
        split.setChildrenCollapsible(False)
        split.setHandleWidth(1)
        layout.addWidget(split, 1)

        left = QFrame()
        left.setObjectName("card")
        left.setMinimumWidth(310)
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(16, 15, 16, 15)
        left_layout.setSpacing(11)

        left_heading = QHBoxLayout()
        workspace_title = QLabel("Workspace")
        workspace_title.setObjectName("sectionTitle")
        left_heading.addWidget(workspace_title)
        left_heading.addStretch(1)
        self.queue_count = QLabel("0 FILES")
        self.queue_count.setObjectName("countPill")
        left_heading.addWidget(self.queue_count)
        left_layout.addLayout(left_heading)

        session_label = QLabel("SESSION")
        session_label.setObjectName("fieldLabel")
        left_layout.addWidget(session_label)

        session_row = QHBoxLayout()
        self.session_combo = QComboBox()
        self.session_combo.currentIndexChanged.connect(lambda _: self.refresh_jobs())
        session_row.addWidget(self.session_combo, 1)
        new_session_button = QPushButton("+ New")
        new_session_button.setObjectName("secondary")
        new_session_button.clicked.connect(self.create_session)
        session_row.addWidget(new_session_button)
        left_layout.addLayout(session_row)

        self.add_files_button = QPushButton("+  Add audio / video files")
        self.add_files_button.setObjectName("primary")
        self.add_files_button.clicked.connect(self.add_files)
        left_layout.addWidget(self.add_files_button)

        queue_label = QLabel("FILE QUEUE")
        queue_label.setObjectName("fieldLabel")
        left_layout.addWidget(queue_label)

        self.job_list = QListWidget()
        self.job_list.setSpacing(3)
        self.job_list.setWordWrap(True)
        self.job_list.currentRowChanged.connect(self.select_job)
        left_layout.addWidget(self.job_list, 1)

        action_row = QHBoxLayout()
        self.start_button = QPushButton("Start queue")
        self.start_button.setObjectName("primary")
        self.start_button.clicked.connect(self.start_queue)
        self.stop_button = QPushButton("Stop")
        self.stop_button.setObjectName("secondary")
        self.stop_button.setEnabled(False)
        self.stop_button.clicked.connect(self.stop_queue)
        action_row.addWidget(self.start_button, 2)
        action_row.addWidget(self.stop_button, 1)
        left_layout.addLayout(action_row)

        remove_button = QPushButton("Remove selected file")
        remove_button.setObjectName("danger")
        remove_button.clicked.connect(self.remove_selected_job)
        left_layout.addWidget(remove_button)

        export_session_button = QPushButton("Export complete session")
        export_session_button.setObjectName("secondary")
        export_session_button.clicked.connect(self.export_session)
        left_layout.addWidget(export_session_button)
        split.addWidget(left)

        right = QFrame()
        right.setObjectName("card")
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(18, 15, 18, 15)
        right_layout.setSpacing(11)

        file_header = QHBoxLayout()
        self.file_title = QLabel("Select a file")
        self.file_title.setObjectName("fileTitle")
        self.file_title.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        file_header.addWidget(self.file_title, 1)
        self.status_label = QLabel("Ready")
        self.status_label.setObjectName("muted")
        file_header.addWidget(self.status_label)
        right_layout.addLayout(file_header)

        progress_row = QHBoxLayout()
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(False)
        progress_row.addWidget(self.progress_bar, 1)
        self.progress_label = QLabel("0%")
        self.progress_label.setObjectName("muted")
        self.progress_label.setMinimumWidth(42)
        self.progress_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        progress_row.addWidget(self.progress_label)
        right_layout.addLayout(progress_row)

        transcript_header = QHBoxLayout()
        transcript_title = QLabel("Transcript")
        transcript_title.setObjectName("sectionTitle")
        transcript_header.addWidget(transcript_title)
        transcript_header.addStretch(1)
        clean_badge = QLabel("CLEAN TEXT")
        clean_badge.setObjectName("countPill")
        transcript_header.addWidget(clean_badge)
        right_layout.addLayout(transcript_header)

        self.preview = QPlainTextEdit()
        self.preview.setReadOnly(True)
        self.preview.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)
        self.preview.setPlaceholderText("Your clean transcript will appear here.")
        self.preview.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
        right_layout.addWidget(self.preview, 1)

        export_row = QHBoxLayout()
        export_row.setSpacing(8)
        copy_button = QPushButton("Copy text")
        copy_button.setObjectName("secondary")
        copy_button.clicked.connect(self.copy_transcript)
        txt_button = QPushButton("Export TXT")
        txt_button.setObjectName("secondary")
        txt_button.clicked.connect(lambda: self.export_one("txt"))
        docx_button = QPushButton("Export Word")
        docx_button.setObjectName("primary")
        docx_button.clicked.connect(lambda: self.export_one("docx"))
        srt_button = QPushButton("Export SRT")
        srt_button.setObjectName("secondary")
        srt_button.clicked.connect(lambda: self.export_one("srt"))
        export_row.addWidget(copy_button)
        export_row.addWidget(txt_button)
        export_row.addWidget(docx_button)
        export_row.addWidget(srt_button)
        right_layout.addLayout(export_row)
        split.addWidget(right)
        split.setSizes([365, 975])
        split.setStretchFactor(0, 0)
        split.setStretchFactor(1, 1)

        footer = QLabel("Local processing  ·  No cloud upload  ·  Only the selected model is downloaded")
        footer.setObjectName("muted")
        layout.addWidget(footer)

        self.refresh_sessions()
        self.refresh_jobs()

    def update_model_info(self):
        key = self.model_combo.currentData()
        option = MODEL_OPTIONS.get(key, MODEL_OPTIONS["tinyasr-fa"])
        runtime = "CPU / INT8" if option["kind"] == "whisper" else "CPU / TZF"
        details = f"{option['description']}  ·  Download: {option['size']}  ·  {runtime}"
        if key in {"whisper-medium", "whisper-large-v3-turbo", "whisper-large-v3"}:
            details += "  ·  Large models may run slowly on CPU."
        self.model_info.setText(details)
        self.settings.setValue("model", key)

    def current_session_id(self):
        value = self.session_combo.currentData()
        return int(value) if value is not None else None

    def refresh_sessions(self, select_id=None):
        c = connect_db()
        rows = c.execute("SELECT id,name FROM sessions ORDER BY id").fetchall()
        c.close()
        if select_id is None:
            select_id = self.current_session_id()
        self.session_combo.blockSignals(True)
        self.session_combo.clear()
        for row in rows:
            display_name = "My Sessions" if row["name"] == "جلسات من" else row["name"]
            self.session_combo.addItem(display_name, row["id"])
        index = self.session_combo.findData(select_id)
        if index < 0 and self.session_combo.count():
            index = 0
        if index >= 0:
            self.session_combo.setCurrentIndex(index)
        self.session_combo.blockSignals(False)

    def refresh_jobs(self):
        session_id = self.current_session_id()
        if session_id is None:
            return
        c = connect_db()
        rows = c.execute("SELECT * FROM jobs WHERE session_id=? ORDER BY id", (session_id,)).fetchall()
        c.close()

        self.job_list.blockSignals(True)
        self.job_list.clear()
        selected_row = -1
        for index, row in enumerate(rows):
            status = STATUS_LABELS.get(row["status"], row["status"].title())
            filename = Path(row["path"]).name
            percent = int(max(0.0, min(1.0, row["progress"])) * 100)
            item = QListWidgetItem(f"{filename}\n{status}  ·  {percent}%")
            item.setSizeHint(QSize(0, 54))
            item.setToolTip(str(row["path"]))
            item.setData(Qt.ItemDataRole.UserRole, row["id"])
            self.job_list.addItem(item)
            if row["id"] == self.current_id:
                selected_row = index

        if selected_row < 0 and rows:
            selected_row = 0
        self.job_list.setCurrentRow(selected_row)
        self.job_list.blockSignals(False)
        self.queue_count.setText(f"{len(rows)} FILES")
        self.select_job(selected_row)

    def select_job(self, row_index):
        if row_index < 0 or row_index >= self.job_list.count():
            self.current_id = None
            self.file_title.setText("Select a file")
            self.status_label.setText("Ready")
            self.progress_bar.setRange(0, 100)
            self.progress_bar.setValue(0)
            self.progress_label.setText("0%")
            self.preview.clear()
            return

        item = self.job_list.item(row_index)
        self.current_id = int(item.data(Qt.ItemDataRole.UserRole))
        row = get_job(self.current_id)
        if not row:
            return

        self.file_title.setText(Path(row["path"]).name)
        status = STATUS_LABELS.get(row["status"], row["status"].title())
        if row["error"]:
            status = f"{status}  ·  {row['error']}"
        self.status_label.setText(status)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(int(max(0.0, min(1.0, row["progress"])) * 100))
        self.progress_label.setText(f"{int(max(0.0, min(1.0, row['progress'])) * 100)}%")

        text = transcript_of(row)
        if text:
            self.preview.setPlainText(text)
        elif row["status"] == "processing":
            self.preview.setPlainText("Transcription in progress…")
        else:
            self.preview.clear()

    def create_session(self):
        name, ok = QInputDialog.getText(self, "New session", "Session name:")
        if not ok:
            return
        name = name.strip()
        if not name:
            return
        c = connect_db()
        try:
            c.execute("INSERT INTO sessions(name,created_at) VALUES(?,?)", (name, datetime.now().isoformat()))
            c.commit()
        except sqlite3.IntegrityError:
            QMessageBox.information(self, "Session already exists", "A session with this name already exists.")
        finally:
            c.close()
        c = connect_db()
        row = c.execute("SELECT id FROM sessions WHERE name=?", (name,)).fetchone()
        c.close()
        self.refresh_sessions(row["id"] if row else None)
        self.refresh_jobs()

    def add_files(self):
        files, _ = QFileDialog.getOpenFileNames(self, "Add audio or video files", str(Path.home()), MEDIA_FILTER)
        self.add_paths(files)

    def add_paths(self, files):
        session_id = self.current_session_id()
        if not session_id or not files:
            return
        c = connect_db()
        now = datetime.now().isoformat()
        for file_path in files:
            path = str(Path(file_path).resolve())
            c.execute("INSERT OR IGNORE INTO jobs(session_id,path,status,created_at,updated_at) VALUES(?,?,'queued',?,?)", (session_id, path, now, now))
        c.commit()
        c.close()
        self.refresh_jobs()

    def remove_selected_job(self):
        if self.current_id is None:
            return
        if self.runner and self.runner.isRunning():
            QMessageBox.information(self, "Queue is running", "Stop the queue before removing a file.")
            return
        answer = QMessageBox.question(self, "Remove file", "Remove this file and its saved transcript from the local queue?")
        if answer != QMessageBox.StandardButton.Yes:
            return
        c = connect_db()
        c.execute("DELETE FROM jobs WHERE id=?", (self.current_id,))
        c.commit()
        c.close()
        self.current_id = None
        self.refresh_jobs()

    def start_queue(self):
        if self.runner and self.runner.isRunning():
            return
        session_id = self.current_session_id()
        c = connect_db()
        rows = c.execute("SELECT id FROM jobs WHERE session_id=? AND status IN ('queued','paused','error') ORDER BY id", (session_id,)).fetchall()
        c.close()
        job_ids = [row["id"] for row in rows]
        if not job_ids:
            QMessageBox.information(self, "Queue is empty", "There are no pending files in this session.")
            return

        self.runner = QueueRunner(job_ids, self.model_combo.currentData(), int(self.beam_combo.currentText()), self.threads_spin.value())
        self.runner.progress.connect(self.on_progress)
        self.runner.status.connect(self.status_label.setText)
        self.runner.completed.connect(self.on_completed)
        self.start_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        self.runner.start()

    def stop_queue(self):
        if self.runner and self.runner.isRunning():
            self.runner.stop()
            self.stop_button.setEnabled(False)
            self.status_label.setText("Stopping safely. Saved text will be kept…")

    def on_progress(self, job_id, fraction, message):
        if job_id:
            self.current_id = int(job_id)
        self.refresh_jobs()
        if fraction < 0:
            self.progress_bar.setRange(0, 0)
            self.progress_label.setText("Loading…")
        else:
            self.progress_bar.setRange(0, 100)
            percent = int(max(0.0, min(1.0, fraction)) * 100)
            self.progress_bar.setValue(percent)
            self.progress_label.setText(f"{percent}%")
        if message:
            self.status_label.setText(message)

    def on_completed(self):
        self.start_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        self.progress_bar.setRange(0, 100)
        self.refresh_jobs()
        if self.current_id:
            self.select_job(self.job_list.currentRow())

    def copy_transcript(self):
        if self.current_id is None:
            return
        row = get_job(self.current_id)
        if not row:
            return
        text = transcript_of(row)
        if not text:
            QMessageBox.information(self, "Nothing to copy", "This file has no transcript yet.")
            return
        QApplication.clipboard().setText(text)
        self.status_label.setText("Transcript copied to clipboard.")

    def export_one(self, kind):
        if self.current_id is None:
            return
        row = get_job(self.current_id)
        if not row:
            return
        stem = Path(row["path"]).stem
        if kind == "srt":
            content = srt_for_row(row)
            if not content:
                QMessageBox.information(self, "SRT unavailable", "The model did not return valid timing data. No synthetic timestamps were created.")
                return
            path, _ = QFileDialog.getSaveFileName(self, "Export subtitles", str(EXPORTS / (stem + ".srt")), "SubRip (*.srt)")
            if path:
                Path(path).write_text(content, encoding="utf-8-sig")
            return

        text = transcript_of(row)
        if not text:
            QMessageBox.information(self, "No transcript", "There is no transcript to export yet.")
            return
        extension = ".txt" if kind == "txt" else ".docx"
        file_filter = "Text file (*.txt)" if kind == "txt" else "Word document (*.docx)"
        path, _ = QFileDialog.getSaveFileName(self, "Export clean transcript", str(EXPORTS / (stem + extension)), file_filter)
        if not path:
            return
        if kind == "txt":
            Path(path).write_text(text, encoding="utf-8-sig")
        else:
            write_docx(Path(path), stem, [row])
        self.status_label.setText("Clean transcript exported.")

    def export_session(self):
        session_id = self.current_session_id()
        if not session_id:
            return
        c = connect_db()
        session = c.execute("SELECT name FROM sessions WHERE id=?", (session_id,)).fetchone()
        rows = c.execute("SELECT * FROM jobs WHERE session_id=? ORDER BY id", (session_id,)).fetchall()
        c.close()
        rows = [row for row in rows if transcript_of(row).strip()]
        if not rows:
            QMessageBox.information(self, "No transcripts", "This session does not contain any completed transcript text.")
            return

        folder = QFileDialog.getExistingDirectory(self, "Choose export folder", str(EXPORTS))
        if not folder:
            return
        folder = Path(folder)
        session_name = "My Sessions" if session["name"] == "جلسات من" else session["name"]
        base = safe_filename(session_name)
        combined_text = combine_transcripts([transcript_of(row) for row in rows])
        (folder / (base + ".txt")).write_text(combined_text, encoding="utf-8-sig")
        write_docx(folder / (base + ".docx"), session_name, rows)

        # Subtitles are deliberately kept separate from clean TXT / Word transcripts.
        srt_folder = folder / (base + "_SRT")
        srt_folder.mkdir(exist_ok=True)
        srt_count = 0
        for row in rows:
            content = srt_for_row(row)
            if content:
                (srt_folder / (safe_filename(Path(row["path"]).stem) + ".srt")).write_text(content, encoding="utf-8-sig")
                srt_count += 1
        QMessageBox.information(self, "Export complete", f"Clean Word and TXT files were saved. Separate SRT files created: {srt_count}.")

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event):
        paths = [url.toLocalFile() for url in event.mimeData().urls() if url.isLocalFile()]
        self.add_paths(paths)

    def closeEvent(self, event):
        if self.runner and self.runner.isRunning():
            self.runner.stop()
            self.runner.wait()
        event.accept()




def main():
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setOrganizationName(APP_NAME)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
