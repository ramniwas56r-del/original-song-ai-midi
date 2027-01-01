
import os
import shutil
import subprocess
import tempfile
import zipfile
import traceback
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask

app = FastAPI(title="Original Song AI MIDI Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def health():
    return {
        "status": "ok",
        "service": "Original Song AI MIDI Backend"
    }


def cleanup(path):
    shutil.rmtree(path, ignore_errors=True)


@app.post("/api/transcribe")
async def transcribe(
    audio: UploadFile = File(...),
    vocal: bool = Form(True),
    music: bool = Form(True),
    duration: int = Form(60),
    title: str = Form("Original Song")
):
    suffix = Path(audio.filename or "audio.wav").suffix.lower()

    if suffix not in [".wav", ".mp3"]:
        raise HTTPException(
            status_code=400,
            detail="Please upload an MP3 or WAV file."
        )

    if not vocal and not music:
        raise HTTPException(
            status_code=400,
            detail="Select Vocal Melody or Music first."
        )

    if duration not in [60, 120, 300]:
        duration = 60

    workdir = tempfile.mkdtemp(prefix="ai-midi-")

    try:
        # Save uploaded audio
        input_path = os.path.join(workdir, "input" + suffix)

        data = await audio.read()

        if not data:
            raise HTTPException(400, "Uploaded audio is empty.")

        if len(data) > 80 * 1024 * 1024:
            raise HTTPException(
                413,
                "Audio file is larger than 80 MB."
            )

        with open(input_path, "wb") as f:
            f.write(data)

        # Separate audio using Demucs
        demucs_cmd = [
            "python",
            "-m",
            "demucs",
            "-n",
            "htdemucs",
            "--shifts",
            "0",
            "-o",
            workdir,
            input_path
        ]

        demucs_result = subprocess.run(
            demucs_cmd,
            capture_output=True,
            text=True,
            timeout=1800
        )

        if demucs_result.returncode != 0:
            raise RuntimeError(
                "Demucs failed:\n" +
                demucs_result.stderr[-3000:]
            )

        # Locate separated stems
        stem_root = Path(workdir) / "htdemucs"

        if not stem_root.exists():
            raise RuntimeError("Demucs output folder was not created.")

        stem_dir = stem_root / "input"

        if not stem_dir.exists():
            folders = [p for p in stem_root.iterdir() if p.is_dir()]
            if not folders:
                raise RuntimeError("Separated audio folder not found.")
            stem_dir = folders[0]

        # Select required stems
        stems = []

        if vocal:
            p = stem_dir / "vocals.wav"
            if p.exists():
                stems.append(("vocals", p))

        if music:
            for name in ["bass", "other"]:
                p = stem_dir / f"{name}.wav"
                if p.exists():
                    stems.append((name, p))

        if not stems:
            raise RuntimeError("No audio stems were produced.")

        # Import Basic Pitch without manually importing
        # ICASSP_2022_MODEL_PATH
        from basic_pitch.inference import predict

        midi_dir = Path(workdir) / "midi"
        midi_dir.mkdir(parents=True, exist_ok=True)

        midi_files = []

        # Generate MIDI for each selected stem
        for name, stem_path in stems:

            print(f"Processing MIDI: {name}")

            model_output, midi_data, note_events = predict(
                str(stem_path)
            )

            if midi_data is None:
                continue

            midi_path = midi_dir / f"{name}.mid"

            midi_data.write(str(midi_path))

            if midi_path.exists() and midi_path.stat().st_size > 0:
                midi_files.append((name, midi_path))

        if not midi_files:
            raise RuntimeError(
                "Basic Pitch did not generate any MIDI files."
            )

        # Create ZIP package
        safe_title = "".join(
            c if c.isalnum() or c in "-_" else "_"
            for c in title
        ).strip("_")

        if not safe_title:
            safe_title = "Original_Song"

        zip_path = Path(workdir) / f"{safe_title}_MIDI.zip"

        with zipfile.ZipFile(
            zip_path,
            "w",
            compression=zipfile.ZIP_DEFLATED
        ) as archive:

            for name, midi_path in midi_files:
                archive.write(
                    midi_path,
                    arcname=f"{name}.mid"
                )

        print("MIDI generation completed.")

        return FileResponse(
            path=str(zip_path),
            media_type="application/zip",
            filename=f"{safe_title}_MIDI.zip",
            background=BackgroundTask(cleanup, workdir)
        )

    except HTTPException:
        cleanup(workdir)
        raise

    except subprocess.TimeoutExpired:
        cleanup(workdir)
        raise HTTPException(
            status_code=504,
            detail="Audio processing timed out. Try a shorter audio file."
        )

    except Exception as exc:
        error_details = traceback.format_exc()
        print(error_details)

        cleanup(workdir)

        raise HTTPException(
            status_code=500,
            detail=f"Processing failed: {str(exc)}"
        )
        
