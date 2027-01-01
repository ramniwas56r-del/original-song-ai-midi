import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import List

import pretty_midi
from basic_pitch.inference import predict
from basic_pitch import ICASSP_2022
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask

app = FastAPI(title="Original Song AI MIDI Studio Backend", version="1.0.0")

# For production, replace "*" with your actual website origin.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

MAX_UPLOAD_BYTES = 100 * 1024 * 1024
ALLOWED_EXTENSIONS = {".mp3", ".wav"}

@app.get("/")
def root():
    return {"service": "Original Song AI MIDI Studio", "status": "ok"}

@app.get("/health")
def health():
    return {"status": "ok"}

def run_command(command: List[str], timeout: int = 1800):
    result = subprocess.run(
        command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, timeout=timeout
    )
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "Unknown processing error")[-5000:]
        raise RuntimeError(detail)

def safe_title(value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip())
    return value[:80] or "Song"

def load_instruments(raw: str):
    try:
        items = json.loads(raw or "[]")
        if not isinstance(items, list):
            raise ValueError()
        cleaned = []
        for item in items:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name", "Instrument"))[:40]
            program = int(item.get("program", 0))
            stem = str(item.get("stem", "other"))
            if stem not in {"other", "bass", "drums"}:
                continue
            if stem == "drums":
                program = 0
            else:
                program = max(0, min(127, program))
            cleaned.append({"name": name, "program": program, "stem": stem})
        return cleaned
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid instruments setting.")

def add_transcribed_stem(output_midi, audio_path: Path, stem_name: str,
                         selections, title: str, bpm: int):
    # Basic Pitch performs polyphonic pitch-to-MIDI transcription.
    _, stem_midi, _ = predict(
        str(audio_path),
        model_or_model_path=ICASSP_2022,
        onset_threshold=0.5,
        frame_threshold=0.3,
        minimum_note_length=100,
        multiple_pitch_bends=False,
        melodia_trick=True,
    )

    if stem_name == "vocals":
        instrument = pretty_midi.Instrument(program=53, name="Vocal Melody")
        for note in stem_midi.instruments[0].notes if stem_midi.instruments else []:
            instrument.notes.append(note)
        if instrument.notes:
            output_midi.instruments.append(instrument)
        return

    matching = [x for x in selections if x["stem"] == stem_name]
    if not matching or not stem_midi.instruments:
        return

    notes = [n for inst in stem_midi.instruments for n in inst.notes]
    if not notes:
        return

    # The Demucs "other" stem is a mixture, not isolated piano/guitar/etc.
    # If multiple GM instruments are selected here, the same transcription is
    # mapped to each selected sound; it does NOT identify those instruments.
    for choice in matching:
        instrument = pretty_midi.Instrument(
            program=choice["program"],
            is_drum=(stem_name == "drums"),
            name=choice["name"]
        )
        instrument.notes.extend(notes)
        output_midi.instruments.append(instrument)

@app.post("/api/transcribe")
async def transcribe(
    file: UploadFile = File(...),
    vocal: bool = Form(True),
    music: bool = Form(True),
    instruments: str = Form("[]"),
    bpm: int = Form(100),
    duration: int = Form(120),
    title: str = Form("Song"),
):
    extension = Path(file.filename or "").suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Only MP3 and WAV files are supported.")
    if not vocal and not music:
        raise HTTPException(status_code=400, detail="Select Vocal or Music.")
    selections = load_instruments(instruments)
    if music and not selections:
        raise HTTPException(status_code=400, detail="Select at least one instrument.")

    bpm = max(40, min(240, int(bpm)))
    duration = max(10, min(300, int(duration)))
    work = Path(tempfile.mkdtemp(prefix="osmidi_"))

    try:
        upload_path = work / f"source{extension}"
        size = 0
        with upload_path.open("wb") as out:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                size += len(chunk)
                if size > MAX_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail="File is larger than 100 MB.")
                out.write(chunk)

        if size == 0:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        normalized = work / "audio.wav"
        # Normalize and limit duration before running the separation model.
        run_command([
            "ffmpeg", "-y", "-i", str(upload_path), "-t", str(duration),
            "-ac", "2", "-ar", "44100", str(normalized)
        ], timeout=300)

        separated_dir = work / "separated"
        run_command([
            "python", "-m", "demucs", "-n", "htdemucs",
            "-o", str(separated_dir), str(normalized)
        ], timeout=3600)

        stem_folder = separated_dir / "htdemucs" / "audio"
        if not stem_folder.exists():
            candidates = list(separated_dir.rglob("vocals.wav"))
            if not candidates:
                raise RuntimeError("Demucs did not produce separated stems.")
            stem_folder = candidates[0].parent

        output = pretty_midi.PrettyMIDI(initial_tempo=bpm)
        if vocal:
            vocals = stem_folder / "vocals.wav"
            if vocals.exists():
                add_transcribed_stem(output, vocals, "vocals", [], title, bpm)
        if music:
            for stem_name in ("bass", "drums", "other"):
                stem_path = stem_folder / f"{stem_name}.wav"
                if stem_path.exists():
                    add_transcribed_stem(output, stem_path, stem_name, selections, title, bpm)

        if not output.instruments:
            raise RuntimeError("No MIDI notes were detected. Try a clearer or shorter audio clip.")

        output_path = work / f"{safe_title(title)}_AI_MIDI.mid"
        output.write(str(output_path))

        return FileResponse(
            path=str(output_path),
            media_type="audio/midi",
            filename=output_path.name,
            background=BackgroundTask(shutil.rmtree, str(work), ignore_errors=True),
        )

    except HTTPException:
        shutil.rmtree(work, ignore_errors=True)
        raise
    except subprocess.TimeoutExpired:
        shutil.rmtree(work, ignore_errors=True)
        raise HTTPException(status_code=504, detail="AI processing timed out. Try a shorter audio clip.")
    except Exception as exc:
        shutil.rmtree(work, ignore_errors=True)
        raise HTTPException(status_code=500, detail=f"AI processing failed: {str(exc)[-1500:]}")
    finally:
        await file.close()
