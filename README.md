# MyJozveh 2.2.0

A Windows desktop application for local Persian lecture transcription. It manages multiple sessions and recordings, produces one clean continuous transcript, and keeps subtitle timing in separate SRT files.

## User interface

- English interface with a left-to-right desktop layout.
- Clean transcript preview: no generated timestamps or word timing metadata.
- TXT and Word exports contain transcript text only.
- SRT subtitles are exported separately using timing returned by the recognition engine.
- Multiple sessions, batch queue, saved progress, and local SQLite storage.
- Drag and drop audio/video files into the workspace.

## Model choices

Only the selected model is downloaded on first use. No model is bundled in the portable ZIP.

| Model | Approx. download | Notes |
|---|---:|---|
| Shenava Rizeh v1.6 | 34 MB | Persian-focused, 4-bit TinyASR model |
| Shenava Rizeh v1.5 | 34 MB | Previous Persian Shenava release |
| TinyASR en-fa | 28.7 MiB | Compact Persian / English on-device model |
| Whisper Tiny | 75.5 MB | Multilingual |
| Whisper Base | 145 MB | Multilingual |
| Whisper Small | 488 MB | Multilingual |
| Whisper Medium | 1.53 GB | Multilingual, more CPU intensive |
| Whisper Large-v3 Turbo | 1.62 GB | Multilingual, optimized for faster inference |
| Whisper Large-v3 | 3.09 GB | Multilingual, highest-capacity option |

Whisper runs locally on CPU with CTranslate2 INT8. Large models can be slow and memory intensive on CPU. Model sizes are approximate download sizes and may change with upstream repositories.

The English-only Distil Whisper large-v3 model is not listed because this application is designed for Persian transcription. faster-whisper 1.2.1 provides the multilingual large-v3, large-v3-turbo, and medium model names used here.

## Transcripts and timestamps

The transcript preview, TXT export, and Word export contain plain recognized text only. They do not include generated segment or word timestamps. Session exports join all recordings into one clean document without inserting filenames between transcript sections.

SRT is a separate export. It uses word or segment timestamps returned by the recognition engine. If the engine does not return valid timing, the app does not invent timestamps.

## Run

1. Download MyJozveh-Windows-x64.zip from GitHub Releases.
2. Extract the entire ZIP folder.
3. Run MyJozveh.exe.
4. Create or select a session and add recordings.
5. Choose a model and start the queue.
6. Export a clean TXT or Word document when ready.

The first run downloads only the selected model. After download, transcription is local and works offline. Models and the SQLite library are stored under %LOCALAPPDATA%\MyJozveh and are preserved across app updates.

## Build

GitHub Actions builds the portable Windows application and publishes the ZIP and SHA256 checksum to GitHub Releases. It does not publish the installer as an Actions artifact.

Build dependencies: Python 3.11, Rust, and the Windows C++ build tools. These are required only on the build runner, not on the user's PC.

## Sources

- TinyASR: https://github.com/dkaraush/tinyasr
- RySRT: https://github.com/Ryan-PG/Ry-SRT
- Shenava Rizeh v1.6: https://huggingface.co/Reza2kn/Shenava-Rizeh-v1.6
- Shenava Rizeh v1.5: https://huggingface.co/Reza2kn/Shenava-Rizeh-v1.5
- faster-whisper: https://github.com/SYSTRAN/faster-whisper
- OpenAI Whisper model overview: https://github.com/openai/whisper

TinyASR and Shenava Rizeh are GPL-3.0-or-later. This application includes TinyASR-derived code and is distributed under GPL-3.0-or-later. Whisper CTranslate2 model repositories carry their own upstream licenses.
