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

from PySide6.QtCore import Qt, QThread, Signal, QSettings
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QLabel,
    QPushButton, QListWidget, QListWidgetItem, QFileDialog, QProgressBar,
    QMessageBox, QComboBox, QSplitter, QPlainTextEdit, QFrame, QSpinBox,
    QInputDialog
)

import tinyasr_core as core
from media_transcribe import decode_audio, find_ffmpeg
from subtitle_srt import words_text, SubtitleSettings, build_subtitles, render_srt, format_timestamp

APP_NAME = "MyJozveh"
APP_VERSION = "2.1.0"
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
        "label": "Shenava Rizeh v1.6 · ~34 MB",
        "kind": "tinyasr",
        "repo_id": "Reza2kn/Shenava-Rizeh-v1.6",
        "size": "حدود ۳۴ مگابایت",
        "description": "مدل فارسی ۴ بیتی و جدیدتر؛ انتخاب پیشنهادی"
    },
    "shenava-rizeh-v1.5": {
        "label": "Shenava Rizeh v1.5 · ~34 MB",
        "kind": "tinyasr",
        "repo_id": "Reza2kn/Shenava-Rizeh-v1.5",
        "size": "حدود ۳۴ مگابایت",
        "description": "نسخه قبلی Shenava برای مقایسه خروجی"
    },
    "tinyasr-fa": {
        "label": "TinyASR en-fa · 28.7 MiB",
        "kind": "tinyasr",
        "size": "۲۸٫۷ مگابایت",
        "description": "مدل اصلی فارسی و انگلیسی TinyASR / تلگرام"
    },
    "whisper-tiny": {
        "label": "Whisper Tiny · ~75.5 MB",
        "kind": "whisper",
        "size": "حدود ۷۵٫۵ مگابایت",
        "model": "tiny",
        "description": "چندزبانه؛ سبک‌تر و سریع‌تر"
    },
    "whisper-base": {
        "label": "Whisper Base · ~145 MB",
        "kind": "whisper",
        "size": "حدود ۱۴۵ مگابایت",
        "model": "base",
        "description": "چندزبانه؛ گزینه متعادل"
    },
    "whisper-small": {
        "label": "Whisper Small · ~486 MB",
        "kind": "whisper",
        "size": "حدود ۴۸۶ مگابایت",
        "model": "small",
        "description": "بزرگ‌ترین گزینه این برنامه زیر ۵۰۰ مگابایت"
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


STATUS_FA = {
    "queued": "در صف",
    "processing": "در حال پردازش",
    "done": "تکمیل‌شده",
    "paused": "متوقف‌شده",
    "error": "خطا"
}


def connect_db():
    c = sqlite3.connect(DB_PATH, timeout=30)
    c.row_factory = sqlite3.Row
    return c


def init_db():
    c = connect_db()
    c.execute("""
        CREATE TABLE IF NOT EXISTS sessions(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL UNIQUE,
            created_at TEXT NOT NULL
        )
    """)
    c.execute("""
        CREATE TABLE IF NOT EXISTS jobs(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id INTEGER NOT NULL,
            path TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'queued',
            progress REAL NOT NULL DEFAULT 0,
            transcript TEXT NOT NULL DEFAULT '',
            words_json TEXT NOT NULL DEFAULT '[]',
            segments_json TEXT NOT NULL DEFAULT '[]',
            error TEXT NOT NULL DEFAULT '',
            model_key TEXT NOT NULL DEFAULT '',
            beam INTEGER NOT NULL DEFAULT 8,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            UNIQUE(session_id, path)
        )
    """)
    c.execute(
        "INSERT OR IGNORE INTO sessions(name, created_at) VALUES(?, ?)",
        ("جلسات من", datetime.now().isoformat())
    )
    # A process killed during a transcription must not leave a job permanently marked as running.
    c.execute(
        "UPDATE jobs SET status='paused', error='برنامه پیش از پایان پردازش بسته شده بود.' "
        "WHERE status='processing'"
    )
    c.commit()
    c.close()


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
    if row["transcript"]:
        return row["transcript"]
    words = parse_json(row["words_json"], [])
    if words:
        return words_text(words).strip()
    segments = parse_json(row["segments_json"], [])
    return "".join(str(s.get("text", "")) for s in segments).strip()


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
    from docx import Document
    doc = Document()
    heading = doc.add_heading(title, 0)
    add_rtl(heading)
    for row in rows:
        h = doc.add_heading(Path(row["path"]).name, 1)
        add_rtl(h)
        text = transcript_of(row)
        for block in (text.splitlines() or [""]):
            p = doc.add_paragraph(block)
            add_rtl(p)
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
            transcript=words_text(words).strip(),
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
            self.status.emit("خطا: " + message)
        finally:
            self.completed.emit()

    def _run_tinyasr(self):
        if not core.LIB.is_file():
            raise RuntimeError(
                "موتور TinyASR در بسته پیدا نشد. نسخه Portable کامل را از بخش Releases استخراج کن."
            )

        option = MODEL_OPTIONS[self.model_key]
        self.status.emit(f"در حال آماده‌سازی {option['label']}")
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
                self.status.emit("در حال تبدیل: " + path.name)

                ffmpeg = find_ffmpeg()
                if not ffmpeg:
                    raise RuntimeError("موتور استخراج صدا پیدا نشد.")
                audio = decode_audio(path, ffmpeg)
                if not len(audio):
                    update_job(job_id, status="done", progress=1.0, transcript="", words_json="[]")
                    continue

                words = []
                last_fraction = 0.0

                def report(fraction):
                    nonlocal last_fraction
                    last_fraction = max(last_fraction, float(fraction))
                    self.progress.emit(job_id, last_fraction, "در حال تشخیص گفتار فارسی")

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
                    self.progress.emit(job_id, last_fraction, "در حال تبدیل: " + path.name)

                final_status = "done" if complete else "paused"
                self._save_words(job_id, words, 1.0 if complete else last_fraction, final_status)
                if not complete:
                    self.status.emit("پردازش متوقف شد؛ متن تشخیص‌داده‌شده حفظ شد.")
                    break
        finally:
            engine.close()

    def _run_whisper(self, model_size):
        from faster_whisper import WhisperModel

        self.status.emit(
            f"در حال بارگذاری Whisper {model_size}؛ دانلود اولیه فقط یک‌بار انجام می‌شود."
        )
        self.progress.emit(self.job_ids[0] if self.job_ids else 0, -1.0, "در حال دانلود یا بارگذاری مدل")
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
            self.status.emit("در حال تبدیل: " + path.name)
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
                transcript = "".join(raw_parts).strip()
                update_job(
                    job_id, progress=last_fraction, transcript=transcript,
                    words_json=json.dumps(words, ensure_ascii=False),
                    segments_json=json.dumps(segments, ensure_ascii=False)
                )
                self.progress.emit(job_id, last_fraction, "در حال تبدیل: " + path.name)

            update_job(
                job_id, status="done" if complete else "paused",
                progress=1.0 if complete else last_fraction,
                transcript="".join(raw_parts).strip(),
                words_json=json.dumps(words, ensure_ascii=False),
                segments_json=json.dumps(segments, ensure_ascii=False),
                error=""
            )
            if not complete:
                self.status.emit("پردازش متوقف شد؛ متن تشخیص‌داده‌شده حفظ شد.")
                break


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        init_db()
        self.runner = None
        self.current_id = None
        self.settings = QSettings("MyJozveh", "MyJozveh")
        self.setWindowTitle(f"MyJozveh {APP_VERSION} | جزوه‌یار صوتی")
        self.resize(1240, 820)
        self.setMinimumSize(980, 680)
        self.setAcceptDrops(True)
        self.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
        self.setStyleSheet("""
            QWidget { background:#101827; color:#e8eef8; font-family:'Segoe UI'; font-size:14px; }
            QFrame { background:#172337; border:1px solid #293a54; border-radius:12px; }
            QPushButton { background:#293c58; border:0; border-radius:8px; padding:9px 14px; }
            QPushButton:hover { background:#3a5275; }
            QPushButton:disabled { color:#718096; background:#1b293d; }
            QPushButton#primary { background:#7657e8; font-weight:700; }
            QPushButton#danger { color:#ff879b; }
            QLineEdit,QComboBox,QPlainTextEdit,QListWidget,QSpinBox {
                background:#0d1522; border:1px solid #34445c; border-radius:8px; padding:8px;
            }
            QProgressBar { background:#26344a; border:0; border-radius:5px; height:12px; text-align:center; }
            QProgressBar::chunk { background:#36c99a; border-radius:5px; }
            QLabel#title { font-size:25px; font-weight:800; }
            QLabel#muted { color:#9fb0c6; }
        """)

        root = QWidget()
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(12)

        header = QHBoxLayout()
        title = QLabel("جزوه‌یار صوتی  |  MyJozveh")
        title.setObjectName("title")
        header.addWidget(title)
        header.addStretch(1)

        header.addWidget(QLabel("مدل تشخیص"))
        self.model_combo = QComboBox()
        for key, option in MODEL_OPTIONS.items():
            self.model_combo.addItem(option["label"], key)
        saved_model = self.settings.value("model", "shenava-rizeh-v1.6")
        idx = self.model_combo.findData(saved_model)
        self.model_combo.setCurrentIndex(max(0, idx))
        self.model_combo.currentIndexChanged.connect(self.update_model_info)
        self.model_combo.setMinimumWidth(245)
        header.addWidget(self.model_combo)

        header.addWidget(QLabel("Beam"))
        self.beam_combo = QComboBox()
        self.beam_combo.addItems(["4", "8", "12"])
        self.beam_combo.setCurrentText(str(self.settings.value("beam", "8")))
        self.beam_combo.currentTextChanged.connect(lambda value: self.settings.setValue("beam", value))
        header.addWidget(self.beam_combo)

        header.addWidget(QLabel("رشته CPU"))
        self.threads_spin = QSpinBox()
        self.threads_spin.setRange(1, max(1, min(32, os.cpu_count() or 8)))
        self.threads_spin.setValue(int(self.settings.value("threads", min(8, os.cpu_count() or 4))))
        self.threads_spin.valueChanged.connect(lambda value: self.settings.setValue("threads", value))
        header.addWidget(self.threads_spin)
        layout.addLayout(header)

        self.model_info = QLabel()
        self.model_info.setObjectName("muted")
        self.model_info.setWordWrap(True)
        layout.addWidget(self.model_info)
        self.update_model_info()

        hint = QLabel(
            "پردازش محلی و آفلاین پس از دانلود مدل  •  صف چندجلسه‌ای  •  متن پیوسته Word و TXT  •  زیرنویس SRT با زمان‌های مدل"
        )
        hint.setObjectName("muted")
        layout.addWidget(hint)

        split = QSplitter(Qt.Orientation.Horizontal)
        layout.addWidget(split, 1)

        left = QFrame()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(14, 14, 14, 14)
        left_layout.addWidget(QLabel("جلسه / درس"))

        session_row = QHBoxLayout()
        self.session_combo = QComboBox()
        self.session_combo.currentIndexChanged.connect(lambda _: self.refresh_jobs())
        session_row.addWidget(self.session_combo, 1)
        new_session = QPushButton("＋ جلسه")
        new_session.clicked.connect(self.create_session)
        session_row.addWidget(new_session)
        left_layout.addLayout(session_row)

        add_files = QPushButton("＋ افزودن فایل‌های صوتی / ویدیویی")
        add_files.setObjectName("primary")
        add_files.clicked.connect(self.add_files)
        left_layout.addWidget(add_files)

        self.job_list = QListWidget()
        self.job_list.currentRowChanged.connect(self.select_job)
        left_layout.addWidget(self.job_list, 1)

        controls = QHBoxLayout()
        self.start_button = QPushButton("شروع صف این جلسه")
        self.start_button.setObjectName("primary")
        self.start_button.clicked.connect(self.start_queue)
        self.stop_button = QPushButton("توقف")
        self.stop_button.setEnabled(False)
        self.stop_button.clicked.connect(self.stop_queue)
        controls.addWidget(self.start_button)
        controls.addWidget(self.stop_button)
        left_layout.addLayout(controls)

        remove_button = QPushButton("حذف فایل انتخاب‌شده از صف")
        remove_button.setObjectName("danger")
        remove_button.clicked.connect(self.remove_selected_job)
        left_layout.addWidget(remove_button)

        export_session_button = QPushButton("خروجی کامل جلسه  ·  Word + TXT + SRT")
        export_session_button.clicked.connect(self.export_session)
        left_layout.addWidget(export_session_button)
        split.addWidget(left)

        right = QFrame()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(16, 14, 16, 14)
        self.file_title = QLabel("یک فایل را انتخاب کن")
        self.file_title.setStyleSheet("font-size:18px;font-weight:700")
        right_layout.addWidget(self.file_title)
        self.status_label = QLabel("آماده")
        self.status_label.setObjectName("muted")
        right_layout.addWidget(self.status_label)
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        right_layout.addWidget(self.progress_bar)
        self.preview = QPlainTextEdit()
        self.preview.setReadOnly(True)
        self.preview.setPlaceholderText("متن پیاده‌سازی‌شده و زمان‌های واقعی مدل اینجا نمایش داده می‌شود…")
        right_layout.addWidget(self.preview, 1)

        export_row = QHBoxLayout()
        txt_button = QPushButton("ذخیره TXT")
        txt_button.clicked.connect(lambda: self.export_one("txt"))
        docx_button = QPushButton("ذخیره Word")
        docx_button.clicked.connect(lambda: self.export_one("docx"))
        srt_button = QPushButton("ذخیره SRT زمان‌بندی‌شده")
        srt_button.clicked.connect(lambda: self.export_one("srt"))
        export_row.addWidget(txt_button)
        export_row.addWidget(docx_button)
        export_row.addWidget(srt_button)
        right_layout.addLayout(export_row)
        split.addWidget(right)
        split.setSizes([420, 780])

        footer = QLabel(f"صف و متن‌ها در این مسیر روی سیستم ذخیره می‌شوند: {APP_DATA}")
        footer.setObjectName("muted")
        layout.addWidget(footer)

        self.refresh_sessions()
        self.refresh_jobs()

    def update_model_info(self):
        key = self.model_combo.currentData()
        option = MODEL_OPTIONS.get(key, MODEL_OPTIONS["tinyasr-fa"])
        self.model_info.setText(
            f"{option['description']}  |  حجم دانلود تقریبی: {option['size']}  |  فقط مدل انتخاب‌شده دانلود می‌شود."
        )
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
            self.session_combo.addItem(row["name"], row["id"])
        idx = self.session_combo.findData(select_id)
        if idx < 0 and self.session_combo.count():
            idx = 0
        if idx >= 0:
            self.session_combo.setCurrentIndex(idx)
        self.session_combo.blockSignals(False)

    def refresh_jobs(self):
        session_id = self.current_session_id()
        if session_id is None:
            return
        c = connect_db()
        rows = c.execute(
            "SELECT * FROM jobs WHERE session_id=? ORDER BY id", (session_id,)
        ).fetchall()
        c.close()
        self.job_list.blockSignals(True)
        self.job_list.clear()
        selected_row = -1
        for index, row in enumerate(rows):
            status = STATUS_FA.get(row["status"], row["status"])
            label = f"[{status}]  {Path(row['path']).name}  ·  {row['progress'] * 100:.0f}%"
            item = QListWidgetItem(label)
            item.setData(Qt.ItemDataRole.UserRole, row["id"])
            self.job_list.addItem(item)
            if row["id"] == self.current_id:
                selected_row = index
        if selected_row < 0 and rows:
            selected_row = 0
        self.job_list.setCurrentRow(selected_row)
        self.job_list.blockSignals(False)
        self.select_job(selected_row)

    def select_job(self, row_index):
        if row_index < 0 or row_index >= self.job_list.count():
            self.current_id = None
            self.file_title.setText("یک فایل را انتخاب کن")
            self.status_label.setText("آماده")
            self.preview.clear()
            return
        item = self.job_list.item(row_index)
        self.current_id = int(item.data(Qt.ItemDataRole.UserRole))
        row = get_job(self.current_id)
        if not row:
            return
        self.file_title.setText(Path(row["path"]).name)
        error = ("  |  " + row["error"]) if row["error"] else ""
        self.status_label.setText(STATUS_FA.get(row["status"], row["status"]) + error)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(int(row["progress"] * 100))
        words = parse_json(row["words_json"], [])
        segments = parse_json(row["segments_json"], [])
        lines = []
        if segments:
            for segment in segments:
                if finite_time(segment.get("start")) and finite_time(segment.get("end")):
                    lines.append(
                        f"[{format_timestamp(segment['start'])} - {format_timestamp(segment['end'])}] {segment.get('text','')}"
                    )
        if words:
            lines.append("")
            lines.append("زمان‌های کلمه‌ای که مستقیماً از مدل دریافت شده‌اند:")
            for word in words:
                if finite_time(word.get("start")) and finite_time(word.get("end")):
                    lines.append(
                        f"{format_timestamp(word['start'])}  {word.get('text','')}"
                    )
        if not lines:
            lines.append(transcript_of(row))
        self.preview.setPlainText("\n".join(lines))

    def create_session(self):
        name, ok = QInputDialog.getText(self, "جلسه جدید", "نام جلسه یا درس:")
        name = name.strip()
        if not ok or not name:
            return
        c = connect_db()
        try:
            c.execute(
                "INSERT INTO sessions(name,created_at) VALUES(?,?)",
                (name, datetime.now().isoformat())
            )
            c.commit()
        except sqlite3.IntegrityError:
            QMessageBox.information(self, "جلسه", "جلسه‌ای با این نام از قبل وجود دارد.")
        finally:
            c.close()
        c = connect_db()
        row = c.execute("SELECT id FROM sessions WHERE name=?", (name,)).fetchone()
        c.close()
        self.refresh_sessions(row["id"] if row else None)
        self.refresh_jobs()

    def add_files(self):
        files, _ = QFileDialog.getOpenFileNames(
            self, "انتخاب چند فایل صوتی یا ویدیویی", str(Path.home()), MEDIA_FILTER
        )
        self.add_paths(files)

    def add_paths(self, files):
        session_id = self.current_session_id()
        if not session_id or not files:
            return
        c = connect_db()
        for file_path in files:
            path = str(Path(file_path).resolve())
            c.execute(
                "INSERT OR IGNORE INTO jobs(session_id,path,status,created_at,updated_at) VALUES(?,?,'queued',?,?)",
                (session_id, path, datetime.now().isoformat(), datetime.now().isoformat())
            )
        c.commit()
        c.close()
        self.refresh_jobs()

    def remove_selected_job(self):
        if self.current_id is None:
            return
        answer = QMessageBox.question(
            self, "حذف از صف", "این فایل و متن ذخیره‌شده‌اش از کتابخانه حذف شود؟"
        )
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
        rows = c.execute(
            "SELECT id FROM jobs WHERE session_id=? AND status IN ('queued','paused','error') ORDER BY id",
            (session_id,)
        ).fetchall()
        c.close()
        job_ids = [row["id"] for row in rows]
        if not job_ids:
            QMessageBox.information(self, "صف پردازش", "فایلی برای پردازش در این جلسه وجود ندارد.")
            return

        self.runner = QueueRunner(
            job_ids, self.model_combo.currentData(),
            int(self.beam_combo.currentText()), self.threads_spin.value()
        )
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
            self.status_label.setText("در حال توقف امن؛ متن پردازش‌شده حفظ می‌شود…")

    def on_progress(self, job_id, fraction, message):
        if job_id:
            self.current_id = int(job_id)
        self.status_label.setText(message)
        if fraction < 0:
            self.progress_bar.setRange(0, 0)
        else:
            self.progress_bar.setRange(0, 100)
            self.progress_bar.setValue(int(max(0.0, min(1.0, fraction)) * 100))
        self.refresh_jobs()

    def on_completed(self):
        self.start_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        self.progress_bar.setRange(0, 100)
        self.refresh_jobs()
        if self.current_id:
            self.select_job(self.job_list.currentRow())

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
                QMessageBox.information(
                    self, "SRT", "برای این فایل زمان معتبر از مدل دریافت نشده است؛ زمان ساختگی تولید نمی‌کنیم."
                )
                return
            path, _ = QFileDialog.getSaveFileName(
                self, "ذخیره زیرنویس", str(EXPORTS / (stem + ".srt")), "SubRip (*.srt)"
            )
            if path:
                Path(path).write_text(content, encoding="utf-8-sig")
            return
        extension = ".txt" if kind == "txt" else ".docx"
        path, _ = QFileDialog.getSaveFileName(
            self, "ذخیره خروجی", str(EXPORTS / (stem + extension)),
            "Text (*.txt)" if kind == "txt" else "Word (*.docx)"
        )
        if not path:
            return
        if kind == "txt":
            Path(path).write_text(transcript_of(row), encoding="utf-8-sig")
        else:
            write_docx(Path(path), stem, [row])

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
            QMessageBox.information(self, "خروجی جلسه", "هنوز متنی برای خروجی وجود ندارد.")
            return
        folder = QFileDialog.getExistingDirectory(self, "پوشه خروجی جلسه", str(EXPORTS))
        if not folder:
            return
        folder = Path(folder)
        base = safe_filename(session["name"])
        text_parts = []
        for row in rows:
            text_parts.append(Path(row["path"]).name + "\n")
            text_parts.append(transcript_of(row))
            text_parts.append("\n\n")
        (folder / (base + ".txt")).write_text("".join(text_parts), encoding="utf-8-sig")
        write_docx(folder / (base + ".docx"), session["name"], rows)

        srt_folder = folder / (base + "_SRT")
        srt_folder.mkdir(exist_ok=True)
        srt_count = 0
        for row in rows:
            content = srt_for_row(row)
            if content:
                (srt_folder / (safe_filename(Path(row["path"]).stem) + ".srt")).write_text(
                    content, encoding="utf-8-sig"
                )
                srt_count += 1
        QMessageBox.information(
            self, "خروجی آماده شد",
            f"فایل Word و TXT ساخته شدند. تعداد زیرنویس‌های دارای زمان معتبر: {srt_count}"
        )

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
