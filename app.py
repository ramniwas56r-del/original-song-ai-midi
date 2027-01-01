import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask

app = FastAPI(title="Original Song AI MIDI Backend")

# For initial testing only. Restrict this to your Blogger domain before production.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def health():
    return {"status": "ok", "service": "Original Song AI MIDI Backend"}

def cleanup(path: str):
    shutil.rmtree(path, ignore_errors=True)

@app.post("/api/transcribe")
async def transcribe(
    audio: UploadFile = File(...),
    vocal: bool = Form(True),
    music: bool = Form(True),
    duration: int = Form(60),
):
    suffix = Path(audio.filename or "audio.wav").suffix.lower()
    if suffix not in {".wav", ".mp3"}:
        raise HTTPException(400, "Please upload an MP3 or WAV file.")
    if not vocal and not music:
        raise HTTPException(400, "Select Vocal Melody or Music first.")

    workdir = tempfile.mkdtemp(prefix="ai-midi-")
    try:
        input_path = os.path.join(workdir, "input" + suffix)
        data = await audio.read()
        if len(data) > 80 * 1024 * 1024:
            raise HTTPException(413, "File is larger than 80 MB.")
        with open(input_path, "wb") as f:
            f.write(data)

        # Demucs writes separated WAV stems. WAV is its default output;
        # only MP3 input needs no special flag either.
        cmd = ["python", "-m", "demucs", "-n", "htdemucs", "-o", workdir, input_path]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise HTTPException(500, "Demucs failed: " + result.stderr[-1500:])

        stem_dir = Path(workdir) / "htdemucs" / "input"
        if not stem_dir.exists():
            # Demucs may preserve a slightly different input stem name.
            candidates = list((Path(workdir) / "htdemucs").glob("*"))
            if candidates:
                stem_dir = candidates[0]
        stems = []
        if vocal and (stem_dir / "vocals.wav").exists():
            stems.append(("vocals", stem_dir / "vocals.wav"))
        if music:
            for stem in ("bass", "other"):
                p = stem_dir / f"{stem}.wav"
                if p.exists():
                    stems.append((stem, p))

        if not stems:
            raise HTTPException(500, "No separated stems were produced.")

        from basic_pitch.inference import predict, Model
        from basic_pitch import ICASSP_2022_MODEL_PATH

        midi_files = []
        for name, stem_path in stems:
            out_dir = Path(workdir) / "midi" / name
            out_dir.mkdir(parents=True, exist_ok=True)
            predict(
                audio_path=str(stem_path),
                model_or_model_path=ICASSP_2022_MODEL_PATH,
                output_directory=out_dir,
                save_midi=True,
            )
            found = list(out_dir.glob("*.mid")) + list(out_dir.glob("*.midi"))
            if found:
                midi_files.append((name, found[0]))

        if not midi_files:
            raise HTTPException(500, "MIDI transcription did not produce files.")

        # Return the first MIDI as a simple downloadable result.
        # For multi-stem downloads, package all generated MIDI files in a ZIP.
        result_zip = Path(workdir) / "original_song_midi_tracks.zip"
        with zipfile.ZipFile(result_zip, "w", zipfile.ZIP_DEFLATED) as z:
            for name, midi in midi_files:
                z.write(midi, arcname=f"{name}.mid")

        return FileResponse(
            str(result_zip),
            media_type="application/zip",
            filename="original_song_midi_tracks.zip",
            background=BackgroundTask(cleanup, workdir),
        )
    except HTTPException:
        cleanup(workdir)
        raise
    except Exception as exc:
        cleanup(workdir)
        raise HTTPException(500, f"Processing error: {exc}")
