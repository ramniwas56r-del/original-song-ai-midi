
import os
import shutil
import subprocess
import tempfile
import zipfile
import traceback
import uuid

from pathlib import Path
from threading import Lock

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask

app = FastAPI(title="Original Song AI MIDI Studio")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

JOBS = {}
LOCK = Lock()


def set_progress(job_id, **data):
    with LOCK:
        if job_id in JOBS:
            JOBS[job_id].update(data)


def remove_job(workdir, job_id):
    shutil.rmtree(workdir, ignore_errors=True)
    with LOCK:
        JOBS.pop(job_id, None)


@app.get("/")
def home():
    return {
        "status": "ok",
        "service": "Original Song AI MIDI Studio",
        "progress": "enabled"
    }


@app.post("/api/start")
async def start(
    background_tasks: BackgroundTasks,
    audio: UploadFile = File(...),
    vocal: bool = Form(True),
    music: bool = Form(True),
    duration: int = Form(60),
    title: str = Form("Original Song"),
    bpm: int = Form(100),
    key: str = Form("C"),
    scale: str = Form("minor"),
    beat_grid: float = Form(0.5),
    instruments: str = Form("")
):
    suffix = Path(audio.filename or "").suffix.lower()

    if suffix not in (".mp3", ".wav"):
        raise HTTPException(400, "Upload MP3 or WAV.")

    if not vocal and not music:
        raise HTTPException(400, "Select Vocal or Music.")

    if duration not in (60, 120, 300):
        duration = 60

    data = await audio.read()

    if not data:
        raise HTTPException(400, "Audio file is empty.")

    if len(data) > 80 * 1024 * 1024:
        raise HTTPException(413, "Maximum file size is 80 MB.")

    job_id = str(uuid.uuid4())
    workdir = tempfile.mkdtemp(prefix="midi-")

    try:
        input_path = os.path.join(workdir, "input" + suffix)

        with open(input_path, "wb") as file:
            file.write(data)

        safe_title = "".join(
            c if c.isalnum() or c in "-_" else "_"
            for c in title
        ).strip("_") or "Original_Song"

        with LOCK:
            JOBS[job_id] = {
                "status": "processing",
                "progress": 5,
                "stage": "upload",
                "message": "ऑडियो तैयार हो रहा है",
                "error": None,
                "zip_path": None,
                "workdir": workdir
            }

        background_tasks.add_task(
            process_audio,
            job_id,
            workdir,
            input_path,
            safe_title,
            vocal,
            music
        )

        return {
            "job_id": job_id,
            "status": "processing",
            "progress": 5
        }

    except Exception:
        shutil.rmtree(workdir, ignore_errors=True)
        raise


def process_audio(job_id, workdir, input_path, title, vocal, music):
    try:
        set_progress(
            job_id,
            progress=10,
            stage="preparing",
            message="ऑडियो तैयार हो रहा है"
        )

        set_progress(
            job_id,
            progress=20,
            stage="separation",
            message="Vocal और Music अलग हो रहे हैं"
        )

        command = [
            "python", "-m", "demucs",
            "-n", "htdemucs",
            "--shifts", "0",
            "-o", workdir,
            input_path
        ]

        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=1800
        )

        if result.returncode != 0:
            raise RuntimeError(result.stderr[-3000:])

        root = Path(workdir) / "htdemucs"

        if not root.exists():
            raise RuntimeError("Demucs output not found.")

        stem_dir = root / "input"

        if not stem_dir.exists():
            folders = [p for p in root.iterdir() if p.is_dir()]
            if not folders:
                raise RuntimeError("Separated audio not found.")
            stem_dir = folders[0]

        set_progress(
            job_id,
            progress=65,
            stage="separated",
            message="Audio separation पूरा हुआ"
        )

        stems = []

        if vocal and (stem_dir / "vocals.wav").exists():
            stems.append(("vocals", stem_dir / "vocals.wav"))

        if music:
            for name in ("bass", "other"):
                path = stem_dir / f"{name}.wav"
                if path.exists():
                    stems.append((name, path))

        if not stems:
            raise RuntimeError("No audio stems found.")

        from basic_pitch.inference import predict

        midi_dir = Path(workdir) / "midi"
        midi_dir.mkdir(exist_ok=True)

        midi_files = []

        for index, (name, path) in enumerate(stems):
            set_progress(
                job_id,
                progress=65 + int(index / len(stems) * 25),
                stage="midi",
                message=f"{name} MIDI जनरेट हो रहा है"
            )

            _, midi_data, _ = predict(str(path))

            if midi_data is not None:
                midi_path = midi_dir / f"{name}.mid"
                midi_data.write(str(midi_path))

                if midi_path.exists() and midi_path.stat().st_size:
                    midi_files.append((name, midi_path))

            set_progress(
                job_id,
                progress=65 + int((index + 1) / len(stems) * 25),
                stage="midi",
                message=f"{name} MIDI तैयार हुआ"
            )

        if not midi_files:
            raise RuntimeError("No MIDI files generated.")

        set_progress(
            job_id,
            progress=92,
            stage="zip",
            message="ZIP फाइल तैयार हो रही है"
        )

        zip_path = Path(workdir) / f"{title}_MIDI.zip"

        with zipfile.ZipFile(
            zip_path,
            "w",
            compression=zipfile.ZIP_DEFLATED
        ) as archive:
            for name, path in midi_files:
                archive.write(path, arcname=f"{name}.mid")

        set_progress(
            job_id,
            status="completed",
            progress=100,
            stage="completed",
            message="MIDI ZIP डाउनलोड के लिए तैयार है",
            zip_path=str(zip_path)
        )

    except Exception as error:
        print(traceback.format_exc())
        shutil.rmtree(workdir, ignore_errors=True)

        set_progress(
            job_id,
            status="failed",
            progress=0,
            stage="failed",
            message="Processing असफल हुआ",
            error=str(error)
        )


@app.get("/api/progress/{job_id}")
def progress(job_id: str):
    with LOCK:
        job = JOBS.get(job_id)

        if not job:
            raise HTTPException(404, "Job not found.")

        return {
            "job_id": job_id,
            "status": job["status"],
            "progress": job["progress"],
            "stage": job["stage"],
            "message": job["message"],
            "download_ready": job["status"] == "completed",
            "error": job["error"]
        }


@app.get("/api/download/{job_id}")
def download(job_id: str):
    with LOCK:
        job = JOBS.get(job_id)

        if not job:
            raise HTTPException(404, "Job not found.")

        if job["status"] != "completed":
            raise HTTPException(400, "MIDI is not ready.")

        zip_path = job["zip_path"]
        workdir = job["workdir"]

    if not zip_path or not os.path.exists(zip_path):
        raise HTTPException(404, "ZIP file not found.")

    return FileResponse(
        zip_path,
        media_type="application/zip",
        filename=os.path.basename(zip_path),
        background=BackgroundTask(remove_job, workdir, job_id)
    )
    
