"""Transcribing a recorded video or audio file: its sound is decoded to 16 kHz mono with ffmpeg, the engine reads the
whole file in pieces, and the subtitles are written next to the file while it goes. No UI imports."""
import shutil

import subprocess
from pathlib import Path

import numpy as np

from subtitle_srt import SrtStore, TranscriptState, words_text

RATE = 16000
MEDIA_FILTER = 'Video or audio (*.mp4 *.mkv *.mov *.avi *.webm *.m4v *.mpg *.mpeg *.wmv *.flv *.ts *.mp3 *.wav *.m4a *.aac *.ogg *.opus *.flac *.wma *.oga *.weba);;All files (*)'


def find_ffmpeg():
    """ffmpeg bundled with imageio-ffmpeg if installed, else one on PATH, else None."""
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return shutil.which('ffmpeg')


def duration_label(seconds):
    seconds = max(0, int(seconds))
    return f'{seconds // 3600:d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}' if seconds >= 3600 else f'{seconds // 60:d}:{seconds % 60:02d}'


def decode_audio(path, ffmpeg):
    """The first audio stream of `path` as 16 kHz mono float samples in [-1, 1]."""
    result = subprocess.run(
        [ffmpeg, '-nostdin', '-v', 'error', '-i', str(path), '-map', '0:a:0', '-vn', '-ac', '1', '-ar', str(RATE), '-f', 'f32le', '-'],
        capture_output=True)
    if result.returncode:
        message = result.stderr.decode('utf-8', errors='replace').strip().splitlines()
        raise RuntimeError(message[-1] if message else f'ffmpeg exited with code {result.returncode}')
    return np.frombuffer(result.stdout, dtype=np.float32)


def transcribe_media(path, directory, settings, open_engine, language, beam, progress=None, cancelled=None, on_store=None):
    """Transcribe `path` and write <name>.srt plus <name>.txt into `directory`.

    open_engine() must return an engine with transcribe(); it is loaded here so the model is in memory only while the
    job runs. progress(fraction, seconds_done, seconds_total) is called after each piece and on_store(store) once
    the output file is created. Returns a dict with the
    store, the final text and whether the file was read to the end (False when cancelled).
    """
    path, directory = Path(path), Path(directory)
    audio = decode_audio(path, find_ffmpeg())
    total = len(audio) / RATE
    store = SrtStore(directory, settings, name=path.stem + '.srt')
    state = TranscriptState()
    complete = False
    if on_store:
        on_store(store)

    def report(fraction):
        if progress:
            progress(float(fraction), total * float(fraction), total)

    if len(audio):
        engine = open_engine()
        try:
            stream = engine.transcribe(audio, language, beam, report, cancelled)
            while True:
                try:
                    words = next(stream)
                except StopIteration as stop:  # carries False when the pass was cancelled between pieces
                    complete = bool(stop.value)
                    break
                state.apply([{'type': 'commit', 'words': list(words)}])
                store.update(list(state.committed), force=True)
        finally:
            engine.close()
    final = words_text(state.committed)
    if state.committed:
        store.unused_name(store.path.with_suffix('.txt')).write_text(final, encoding='utf-8', newline='\n')
    return {'store': store, 'text': final, 'complete': complete, 'seconds': total, 'count': len(store.subtitles)}

