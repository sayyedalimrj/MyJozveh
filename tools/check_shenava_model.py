"""Verify that the public Shenava model repositories expose TinyASR-compatible TZF files."""
import requests

MODELS = [
    "Reza2kn/Shenava-Rizeh-v1.6",
    "Reza2kn/Shenava-Rizeh-v1.5",
]

for repo in MODELS:
    url = f"https://huggingface.co/api/models/{repo}/tree/main?recursive=true&expand=false"
    response = requests.get(url, timeout=(20, 60))
    response.raise_for_status()
    entries = response.json()
    files = [
        item for item in entries
        if item.get("type") == "file"
        and str(item.get("path", "")).lower().endswith((".tzf", ".tzf.gz"))
    ]
    if not files:
        raise SystemExit(f"No TinyASR TZF export found in {repo}")
    print(f"{repo}: " + ", ".join(
        f"{item['path']} ({int(item.get('size', 0)) / 1048576:.1f} MiB)"
        for item in files
    ))
