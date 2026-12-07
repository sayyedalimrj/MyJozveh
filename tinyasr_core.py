"""MyJozveh TinyASR runtime: native engine build, model download and ctypes wrapper. Pure Python; imported by tinyasr_streamlit.py (web UI) and rysrt (desktop UI).
Upstream: https://github.com/dkaraush/tinyasr (GPL-3.0-or-later).
"""
import ctypes as C
import gzip
import json
import os
import platform
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from math import gcd
from pathlib import Path

import numpy as np
import requests
import sounddevice as sd
from scipy.signal import resample_poly

from subtitle_srt import TranscriptState, words_text

# A PyInstaller build unpacks into a temporary folder: models, the engine and subtitles belong next to the executable.
FROZEN = bool(getattr(sys, 'frozen', False))
BASE_DIR = Path(sys.executable).resolve().parent if FROZEN else Path(__file__).resolve().parent


def writable(folder):
    """True when a file can be created in `folder`."""
    try:
        with tempfile.NamedTemporaryFile(dir=folder):
            pass
    except OSError:
        return False
    return True


def same_folder(path, folder):
    """True when `path` is `folder` or inside it; the Windows temp folder may be given in its short form."""
    def full(p):
        p = os.path.abspath(p)
        if os.name != 'nt':
            return os.path.normcase(p)
        # Windows only names a path that exists in full: expand the nearest existing folder and append the rest
        head, tail = p, []
        while not os.path.exists(head):
            head, part = os.path.split(head)
            tail.append(part)
        buffer = C.create_unicode_buffer(32768)
        C.windll.kernel32.GetLongPathNameW(head, buffer, len(buffer))
        return os.path.normcase(os.path.join(buffer.value or head, *reversed(tail)))
    # a different drive can never hold `path`: also saves Windows from asking an empty drive whether it exists
    drives = [os.path.splitdrive(os.path.abspath(p))[0] for p in (path, folder)]
    if len(set(os.path.normcase(d) for d in drives)) > 1:
        return False
    try:
        return os.path.commonpath([full(path), full(folder)]) == full(folder)
    except ValueError:  # different drives
        return False


def user_data_dir():
    """The per-user data folder, used when the executable's own folder cannot be written to."""
    system = platform.system()
    if system == 'Windows':
        base = Path(os.environ.get('LOCALAPPDATA') or Path.home() / 'AppData' / 'Local')
    elif system == 'Darwin':
        base = Path.home() / 'Library' / 'Application Support'
    else:
        base = Path(os.environ.get('XDG_DATA_HOME') or Path.home() / '.local' / 'share')
    return base / 'MyJozveh' / 'tinyasr_data'


def data_root():
    """Where models, the engine and subtitles are kept: next to the executable, so a portable copy stays complete.
    Program Files, a read-only disk: a folder that cannot be written to gives way to the per-user data folder."""
    if not FROZEN or writable(BASE_DIR):
        return BASE_DIR / 'tinyasr_data'
    return user_data_dir()


ROOT = data_root()
MODELS = ROOT / 'models'
SRC = ROOT / 'engine-src'
LIBNAME = {'Windows': 'tinyasr.dll', 'Darwin': 'libtinyasr.dylib'}.get(platform.system(), 'libtinyasr.so')


def engine_lib(root=None):
    """The engine shipped next to the executable is used even when the data folder had to move elsewhere."""
    bundled = BASE_DIR / 'tinyasr_data' / 'engine-src' / 'target' / 'release' / LIBNAME
    return bundled if bundled.is_file() else (root or ROOT) / 'engine-src' / 'target' / 'release' / LIBNAME


def inside_zip(exe_dir):
    """The package was opened from inside the zip file instead of being extracted: Windows then runs the bare
    executable from the temp folder, without the engine folder, and deletes it afterwards."""
    return FROZEN and not engine_lib().is_file() and same_folder(exe_dir, tempfile.gettempdir())


LIB = engine_lib()
PACKAGED_COPY = inside_zip(BASE_DIR)
REPO = 'https://github.com/dkaraush/tinyasr.git'
BASE = 'https://raw.githubusercontent.com/dkaraush/tinyasr/main/models/'
CATALOG = {
    'en-fa': ('Persian / English', 28.7),
    'en-ru-uk': ('English / Russian / Ukrainian', 31.9),
    'en-es-it-pt': ('English / Spanish / Italian / Portuguese', 30.7),
    'uz': ('Uzbek', 32.6), 'en-km': ('English / Khmer', 28.7),
    'ar': ('Arabic', 29.8), 'id-ms': ('Indonesian / Malay', 29.9),
    'fr-de': ('French / German', 30.8), 'zh': ('Chinese', 35.5),
    'tr-az': ('Turkish / Azerbaijani', 29.9),
    'hi-mr-ur': ('Hindi / Marathi / Urdu', 30.4),
    'pl-cs-sk': ('Polish / Czech / Slovak', 30.3),
    'bg-sr-hr-bs-sl-mk': ('Bulgarian / Serbian / Croatian / Bosnian / Slovenian / Macedonian', 35.1),
}
RATE = 16000


def build_engine():
    ROOT.mkdir(parents=True, exist_ok=True)
    built = SRC / 'target' / 'release' / LIBNAME
    cargo = shutil.which('cargo') or str(Path.home() / '.cargo' / 'bin' / ('cargo.exe' if os.name == 'nt' else 'cargo'))
    if not Path(cargo).exists():
        raise RuntimeError('Install Rust from https://rustup.rs/ and restart the terminal.')
    if not (SRC / 'Cargo.toml').exists():
        subprocess.run(['git', 'clone', '--depth', '1', '--filter=blob:none', '--sparse', REPO, str(SRC)], check=True, capture_output=True, text=True)
        subprocess.run(['git', 'sparse-checkout', 'set', 'src', 'include'], cwd=SRC, check=True, capture_output=True, text=True)
    manifest = SRC / 'Cargo.toml'
    # Upstream defaults to staticlib. Build a shared library for Python ctypes.
    import re
    source = manifest.read_text(encoding='utf-8')
    updated, count = re.subn(r'(?m)^crate-type\s*=\s*\[[^\n]*\]', 'crate-type = ["cdylib"]', source)
    if not count:
        raise RuntimeError('Upstream Cargo.toml changed; inspect crate-type manually.')
    if updated != source:
        manifest.write_text(updated, encoding='utf-8')
    result = subprocess.run([cargo, 'build', '--release', '--features', 'c-api', '--target-dir', str(SRC / 'target')], cwd=SRC, capture_output=True, text=True)
    if result.returncode or not built.is_file():
        raise RuntimeError(result.stdout + '\n' + result.stderr)
    if built != LIB:  # the data folder moved: put the engine where it is loaded from
        LIB.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(built, LIB)
    return result.stderr


def fetch_model(name, progress):
    MODELS.mkdir(parents=True, exist_ok=True)
    dest = MODELS / name
    if valid_model(dest):
        return dest
    part = dest.with_suffix(dest.suffix + '.part')
    unpacked = dest.with_suffix(dest.suffix + '.unpacking')
    try:
        for suffix in ('.gz', ''):
            with requests.get(BASE + name + suffix, stream=True, timeout=(20, 120)) as r:
                if r.status_code == 404 and suffix:
                    continue
                r.raise_for_status()
                total = int(r.headers.get('Content-Length', 0))
                done = 0
                with part.open('wb') as f:
                    for block in r.iter_content(256 * 1024):
                        if block:
                            f.write(block)
                            done += len(block)
                            progress(min(done / total, 1.0) if total else 0.0, f'{name}: {done / 1048576:.1f} MiB')
                break
        with part.open('rb') as f:
            compressed = f.read(2) == b'\x1f\x8b'
        if compressed:
            with gzip.open(part, 'rb') as a, unpacked.open('wb') as b:
                shutil.copyfileobj(a, b)
        else:
            part.replace(unpacked)
        if unpacked.stat().st_size < 1000:
            raise RuntimeError('Downloaded file is unexpectedly small.')
        if not valid_model(unpacked, name):
            raise RuntimeError(f'Invalid or incomplete {name} download.')
        unpacked.replace(dest)
        progress(1.0, f'{name}: ready')
        return dest
    finally:
        part.unlink(missing_ok=True)
        unpacked.unlink(missing_ok=True)


def valid_model(path, name=None):
    if not path.is_file() or path.stat().st_size < 1000:
        return False
    name = name or path.name
    if name.endswith('.tzf'):
        with path.open('rb') as file:
            return file.read(3) == b'TZF'
    if name.endswith('.onnx'):
        with path.open('rb') as file:
            return file.read(1) == b'\x08'
    return False


class Engine:
    def __init__(self, path, threads=2):
        self.dll = C.CDLL(str(LIB))
        p, z, s, u = C.c_void_p, C.c_size_t, C.c_char_p, C.c_uint32
        signatures = {
            'version': ([], u), 'load': ([p,z,p,z,p,z], p),
            'free': ([p], None), 'lang_count': ([p], u), 'lang': ([p,u], s),
            'set_threads': ([p,u], None), 'chunk_ms': ([p], u),
            'session_new': ([p,s,s,p,u,C.c_int], p),
            'session_push': ([p,p,z], s), 'session_finish': ([p], s),
            'session_free': ([p], None),
            'file_new': ([p,p,z,s,u], p), 'file_next': ([p], s),
            'file_progress': ([p], C.c_float), 'file_free': ([p], None),
        }
        for name, (args, ret) in signatures.items():
            fn = getattr(self.dll, 'tinyasr_' + name)
            fn.argtypes, fn.restype = args, ret
            setattr(self, name + '_fn', fn)
        self.model = None
        self.session = None
        a = C.create_string_buffer(path.read_bytes())
        v = C.create_string_buffer((MODELS / 'silero_vad.onnx').read_bytes())
        err = C.create_string_buffer(1024)
        self.model = self.load_fn(a, len(a)-1, v, len(v)-1, err, len(err))
        if not self.model:
            raise RuntimeError(err.value.decode('utf-8', errors='replace'))
        self.set_threads_fn(self.model, threads)
        self.languages = [self.lang_fn(self.model, i).decode('utf-8') for i in range(self.lang_count_fn(self.model))]

    def start(self, language, beam, low_cpu):
        codes = b'' if language == 'Auto (within model)' else language.encode()
        self.session = self.session_new_fn(self.model, codes, codes or None, None, beam, int(low_cpu))
        if not self.session:
            raise RuntimeError('Could not create ASR session.')

    def push(self, audio):
        a = np.ascontiguousarray(audio, dtype=np.float32)
        raw = self.session_push_fn(self.session, a.ctypes.data, a.size)
        return json.loads(raw) if raw else []

    def finish(self):
        raw = self.session_finish_fn(self.session)
        return json.loads(raw) if raw else []

    def transcribe(self, audio, language, beam, progress=None, cancelled=None):
        """Whole-file pass over recorded 16 kHz mono float audio: yields lists of final words, piece by piece, faster
        than real time. progress(fraction) is reported after each piece. Returns True when the file was read to the
        end, False when cancelled() asked to stop between pieces."""
        a = np.ascontiguousarray(audio, dtype=np.float32)
        codes = b'' if language == 'Auto (within model)' else language.encode()
        handle = self.file_new_fn(self.model, a.ctypes.data, a.size, codes, beam)
        if not handle:
            raise RuntimeError('Could not start file recognition.')
        try:
            while True:
                raw = self.file_next_fn(handle)
                if not raw:
                    return True
                yield json.loads(raw)
                if progress:
                    progress(self.file_progress_fn(handle))
                if cancelled and cancelled():
                    return False
        finally:
            self.file_free_fn(handle)

    def close(self):
        if self.session:
            self.session_free_fn(self.session)
            self.session = None
        if self.model:
            self.free_fn(self.model)
            self.model = None


class Recorder:
    def __init__(self, model, language, threads, beam, low_cpu, device, device_rate, srt=None):
        self.args = model, language, threads, beam, low_cpu, device, device_rate
        self.stop_event = threading.Event()
        self.lock = threading.Lock()
        self.audio = queue.Queue(maxsize=100)
        self.text, self.saved_revision, self.deferred_revision = TranscriptState(), 0, None
        self.srt = srt
        self.state, self.error = 'Loading model', ''
        self.heartbeat = time.monotonic()
        self.seconds, self.processing, self.level = 0.0, 0.0, 0.0
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def apply(self, events):
        with self.lock:
            self.text.apply(events)

    def save_subtitles(self, final=False):
        # committed words only; the store writes when its interval has elapsed (always when final). A revision counts
        # as saved only once the file really holds it, so words whose write was deferred are still saved at the end.
        if not self.srt:
            return
        with self.lock:
            if self.saved_revision == self.text.revision:
                return
            revision, words = self.text.revision, list(self.text.committed)
        # unchanged words are not rebuilt again until the store's interval has elapsed
        if not final and revision == self.deferred_revision and not self.srt.due():
            return
        self.deferred_revision = revision
        if self.srt.update(words, force=final):
            with self.lock:
                self.saved_revision = revision

    def callback(self, data, frames, timing, status):
        if status.input_overflow:
            self.error = 'Microphone input overflow; audio may be missing.'
        mono = data[:, 0]
        # input level for the UI meter: peak of the block, smoothed so it falls instead of flickering
        self.level = max(float(np.max(np.abs(mono))), self.level * 0.8)
        try:
            self.audio.put_nowait(mono.copy())
        except queue.Full:
            self.error = 'Inference cannot keep up. Try more CPU threads or low CPU mode.'
            self.stop_event.set()

    def process(self, a):
        t = time.monotonic()
        self.apply(self.engine.push(a))
        self.save_subtitles()
        with self.lock:
            self.seconds += len(a) / RATE
            self.processing += time.monotonic() - t

    def run(self):
        self.engine = None
        try:
            model, language, threads, beam, low_cpu, device, device_rate = self.args
            self.engine = Engine(model, threads)
            self.engine.start(language, beam, low_cpu)
            with sd.InputStream(device=device, channels=1, samplerate=device_rate, dtype='float32', blocksize=int(device_rate / 10), callback=self.callback):
                self.state = 'Listening'
                while not self.stop_event.is_set() and time.monotonic() - self.heartbeat < 30:
                    try:
                        self.process(self.resample(self.audio.get(timeout=0.2), device_rate))
                    except queue.Empty:
                        pass
            self.state = 'Finalizing'
            while not self.audio.empty():
                self.process(self.resample(self.audio.get_nowait(), device_rate))
            self.apply(self.engine.finish())
            self.state = 'Stopped'
        except Exception as e:
            self.error = str(e)
            self.state = 'Error'
        finally:
            self.save_subtitles(final=True)
            if self.engine:
                self.engine.close()

    def snapshot(self):
        with self.lock:
            return words_text(self.text.committed), words_text(self.text.partial), self.seconds, self.processing

    @staticmethod
    def resample(audio, source_rate):
        if source_rate == RATE:
            return audio
        divisor = gcd(RATE, source_rate)
        return resample_poly(audio, RATE // divisor, source_rate // divisor).astype(np.float32)
