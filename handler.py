"""
MusicBoxGift RunPod Serverless Handler for ACE-Step 1.5 (Fast 30s Chorus Preview Engine).

Starts the official `acestep-api` server locally on 127.0.0.1:8001 once per container,
submits text-to-music tasks via POST /release_task, polls POST /query_result,
and returns the generated MP3 as base64 (zero external S3/R2 bucket config required).
"""

import base64
import json
import os
import subprocess
import time
from typing import Any, Optional

import requests
import runpod

ACESTEP_DIR = "/app/ace-step"
ACESTEP_PORT = int(os.environ.get("ACESTEP_API_PORT", "8001"))
ACESTEP_BASE_URL = f"http://127.0.0.1:{ACESTEP_PORT}"
ACESTEP_PYTHON = os.path.join(ACESTEP_DIR, ".venv", "bin", "python")

_api_proc: Optional[subprocess.Popen] = None


def ensure_acestep_api_running() -> None:
    """Start ACE-Step 1.5 local REST API server once and wait until healthy."""
    global _api_proc

    if _api_proc is not None and _api_proc.poll() is None:
        return

    env = os.environ.copy()
    env.setdefault("ACESTEP_API_HOST", "127.0.0.1")
    env.setdefault("ACESTEP_API_PORT", str(ACESTEP_PORT))
    # Default to fast turbo model + PyTorch LM backend (stable, avoids vLLM segfaults/OOM)
    env.setdefault("ACESTEP_CONFIG_PATH", "acestep-v15-turbo")
    env.setdefault("ACESTEP_LM_BACKEND", "pt")
    env.setdefault("ACESTEP_LM_MODEL_PATH", "acestep-5Hz-lm-0.6B")
    env.setdefault("ACESTEP_INIT_LLM", "true")

    print(
        f"[acestep-worker] Launching ACE-Step 1.5 API "
        f"(model={env.get('ACESTEP_CONFIG_PATH')}, lm={env.get('ACESTEP_LM_MODEL_PATH')}, "
        f"backend={env.get('ACESTEP_LM_BACKEND')}) on port {ACESTEP_PORT}...",
        flush=True,
    )

    _api_proc = subprocess.Popen(
        [
            ACESTEP_PYTHON,
            os.path.join(ACESTEP_DIR, "acestep", "api_server.py"),
            "--host",
            "127.0.0.1",
            "--port",
            str(ACESTEP_PORT),
        ],
        cwd=ACESTEP_DIR,
        env=env,
    )

    # Wait up to 8 minutes for first-time model download + GPU warmup
    deadline = time.time() + 480
    while time.time() < deadline:
        if _api_proc.poll() is not None:
            raise RuntimeError(
                f"acestep-api exited unexpectedly with code {_api_proc.returncode}"
            )
        try:
            r = requests.get(f"{ACESTEP_BASE_URL}/health", timeout=3)
            if r.status_code == 200:
                print("[acestep-worker] ACE-Step 1.5 API is healthy!", flush=True)
                return
        except Exception:
            pass
        time.sleep(2)

    raise RuntimeError("Timed out waiting for ACE-Step 1.5 API to start.")


def extract_audio_path_from_result(row: dict[str, Any]) -> Optional[str]:
    """
    ACE-Step 1.5 /query_result returns `result` as a JSON-encoded string (or list/dict).
    Extract the first audio file path cleanly.
    """
    raw_result = row.get("result")
    parsed: Any = raw_result
    if isinstance(raw_result, str) and raw_result.strip():
        try:
            parsed = json.loads(raw_result)
        except Exception:
            parsed = raw_result

    candidates: list[dict[str, Any]] = []
    if isinstance(parsed, list):
        candidates = [x for x in parsed if isinstance(x, dict)]
    elif isinstance(parsed, dict):
        candidates = [parsed]
        for key in ("audios", "files", "results", "items"):
            val = parsed.get(key)
            if isinstance(val, list):
                candidates.extend(x for x in val if isinstance(x, dict))

    for item in candidates:
        for key in ("file", "audio_path", "path", "url", "audio_url"):
            val = item.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()

    for key in ("file", "audio_path", "path", "url"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()

    return None


def read_audio_bytes(audio_ref: str) -> bytes:
    """Fetch generated audio via local disk path or GET /v1/audio?path=..."""
    if audio_ref.startswith("http://") or audio_ref.startswith("https://"):
        r = requests.get(audio_ref, timeout=30)
        r.raise_for_status()
        return r.content

    if audio_ref.startswith("/v1/audio"):
        r = requests.get(f"{ACESTEP_BASE_URL}{audio_ref}", timeout=30)
        r.raise_for_status()
        return r.content

    if os.path.isfile(audio_ref):
        with open(audio_ref, "rb") as f:
            return f.read()

    r = requests.get(
        f"{ACESTEP_BASE_URL}/v1/audio",
        params={"path": audio_ref},
        timeout=30,
    )
    r.raise_for_status()
    return r.content


def handler(job: dict[str, Any]) -> dict[str, Any]:
    try:
        ensure_acestep_api_running()

        job_input = job.get("input") or {}
        prompt = str(
            job_input.get("prompt") or job_input.get("style_prompt") or ""
        ).strip()[:500]
        lyrics = str(job_input.get("lyrics") or "").strip()[:4000]
        duration = int(
            job_input.get("audio_duration")
            or job_input.get("max_duration")
            or 42
        )
        duration = max(15, min(duration, 60))
        vocal_language = str(job_input.get("vocal_language") or "yue").strip()
        thinking = bool(job_input.get("thinking", True))

        if not prompt or not lyrics:
            return {"error": "Both prompt (style_prompt) and lyrics are required."}

        payload = {
            "prompt": prompt,
            "lyrics": lyrics,
            "audio_duration": duration,
            "vocal_language": vocal_language,
            "audio_format": "mp3",
            "batch_size": 1,
            "thinking": thinking,
            "shift": 3.0,
            "use_random_seed": True,
        }

        t0 = time.time()
        release_res = requests.post(
            f"{ACESTEP_BASE_URL}/release_task",
            json=payload,
            timeout=30,
        )
        release_res.raise_for_status()
        release_json = release_res.json()

        data_obj = release_json.get("data") if isinstance(release_json, dict) else None
        task_id = (
            (data_obj.get("task_id") if isinstance(data_obj, dict) else None)
            or (release_json.get("task_id") if isinstance(release_json, dict) else None)
        )
        if not task_id:
            return {"error": f"ACE-Step did not return task_id: {release_json}"}

        # Poll /query_result until status == 1 (succeeded) or 2 (failed)
        poll_deadline = time.time() + 180
        audio_ref: Optional[str] = None
        while time.time() < poll_deadline:
            if _api_proc is not None and _api_proc.poll() is not None:
                return {
                    "error": f"acestep-api process terminated mid-generation (exit code {_api_proc.returncode})."
                }

            q_res = requests.post(
                f"{ACESTEP_BASE_URL}/query_result",
                json={"task_id_list": [task_id]},
                timeout=30,
            )
            q_res.raise_for_status()
            q_json = q_res.json()

            rows = q_json.get("data") if isinstance(q_json, dict) else q_json
            if isinstance(rows, list) and len(rows) > 0:
                row = rows[0] if isinstance(rows[0], dict) else {}
                status = row.get("status")
                if status == 1:
                    audio_ref = extract_audio_path_from_result(row)
                    break
                if status == 2:
                    err_msg = row.get("error") or row.get("message") or "ACE-Step task failed."
                    return {"error": str(err_msg)}

            time.sleep(1.0)

        if not audio_ref:
            return {"error": "ACE-Step completed without returning an audio path."}

        audio_bytes = read_audio_bytes(audio_ref)
        if len(audio_bytes) < 1000:
            return {"error": "Generated audio file was empty."}

        elapsed = round(time.time() - t0, 2)
        print(
            f"[acestep-worker] Done in {elapsed}s ({len(audio_bytes)} bytes, lang={vocal_language})",
            flush=True,
        )

        return {
            "audio_base64": base64.b64encode(audio_bytes).decode("ascii"),
            "content_type": "audio/mpeg",
            "duration_seconds": duration,
            "generation_seconds": elapsed,
            "engine": "acestep-1.5",
        }
    except Exception as exc:
        print(f"[acestep-worker] Error: {exc}", flush=True)
        return {"error": str(exc)}


if __name__ == "__main__":
    ensure_acestep_api_running()
    runpod.serverless.start({"handler": handler})
