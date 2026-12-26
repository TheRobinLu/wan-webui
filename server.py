from __future__ import annotations

import json
import os
import queue
import shutil
import subprocess
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse


ROOT = Path(__file__).resolve().parent
WAN_ROOT = Path(os.environ.get("WAN22_DIR") or ROOT.parent / "Wan2.2").resolve()
OUTPUT_DIR = ROOT / "outputs"
UPLOAD_DIR = ROOT / "uploads"
RUNNER = ROOT / "run_lowvram.py"
VENV_PYTHON = WAN_ROOT / ".venv" / "Scripts" / "python.exe"
PYTHON = os.environ.get("WAN_PYTHON") or str(
    VENV_PYTHON if VENV_PYTHON.exists() else shutil.which("python") or "python"
)
DEFAULT_CKPT_DIR = WAN_ROOT.parent / "Wan2.2-TI2V-5B"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

jobs = {}
jobs_lock = threading.Lock()
current_job = None


def read_multipart(handler):
    content_type = handler.headers.get("Content-Type", "")
    if "multipart/form-data" not in content_type:
        raise ValueError("Expected multipart/form-data")
    boundary = content_type.split("boundary=", 1)[1].strip().encode()
    size = int(handler.headers.get("Content-Length", "0"))
    body = handler.rfile.read(size)
    fields = {}
    files = {}
    for part in body.split(b"--" + boundary):
        # Each part is "\r\n" + headers + "\r\n\r\n" + value + "\r\n".
        # Strip only the wrapping delimiters, not all trailing CR/LF, so empty
        # fields ("negative_prompt=") keep their empty value instead of being
        # dropped (which made clearing the box fall back to the runner default).
        if part.startswith(b"\r\n"):
            part = part[2:]
        if part.endswith(b"\r\n"):
            part = part[:-2]
        if not part or part.startswith(b"--"):
            continue
        if b"\r\n\r\n" not in part:
            continue
        head, value = part.split(b"\r\n\r\n", 1)
        lines = head.decode("utf-8", "replace").split("\r\n")
        disposition = next((line for line in lines if line.lower().startswith("content-disposition")), "")
        name = None
        filename = None
        for item in disposition.split(";"):
            item = item.strip()
            if item.startswith("name="):
                name = item[5:].strip('"')
            elif item.startswith("filename="):
                filename = item[10:].strip('"')
        if not name:
            continue
        if filename:
            safe_name = Path(filename).name
            target = UPLOAD_DIR / f"{uuid.uuid4().hex}_{safe_name}"
            target.write_bytes(value)
            files[name] = str(target)
        else:
            fields[name] = value.decode("utf-8", "replace")
    return fields, files


def get_gpu_status():
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi:
        return {"available": False, "name": "No NVIDIA driver detected", "memory": None}
    try:
        out = subprocess.check_output([
            nvidia_smi,
            "--query-gpu=name,memory.used,memory.total,utilization.gpu",
            "--format=csv,noheader,nounits",
        ], text=True, timeout=5).strip()
        name, used, total, util = [item.strip() for item in out.split(",", 3)]
        return {
            "available": True,
            "name": name,
            "memoryUsed": int(used),
            "memoryTotal": int(total),
            "utilization": int(util),
        }
    except Exception:
        return {"available": True, "name": "GPU detected", "memory": None}


def output_files():
    result = []
    for path in sorted(OUTPUT_DIR.glob("*"), key=lambda p: p.stat().st_mtime, reverse=True):
        if path.is_file() and path.suffix.lower() in {".mp4", ".mov", ".webm"}:
            stat = path.stat()
            result.append({
                "name": path.name,
                "url": f"/api/media/{path.name}",
                "size": stat.st_size,
                "modified": stat.st_mtime,
            })
    return result


def run_job(job_id, fields, image_path):
    global current_job
    with jobs_lock:
        job = jobs[job_id]
        job["status"] = "running"
        job["startedAt"] = time.time()
        current_job = job_id

    ckpt_dir = fields.get("ckpt_dir", "").strip() or str(DEFAULT_CKPT_DIR)
    if not os.path.isabs(ckpt_dir):
        ckpt_dir = str((ROOT / ckpt_dir).resolve())

    command = [
        PYTHON, "-u", str(RUNNER),
        "--task", "ti2v-5B",
        "--wan_repo", str(WAN_ROOT),
        "--prompt", fields.get("prompt", ""),
        "--size", fields.get("size", "1280*704"),
        "--frame_num", fields.get("frame_num", "121"),
        "--sample_steps", fields.get("sample_steps", "50"),
        "--sample_shift", fields.get("sample_shift", "5.0"),
        "--sample_guide_scale", fields.get("sample_guide_scale", "5.0"),
        "--sample_solver", fields.get("sample_solver", "unipc"),
        "--base_seed", fields.get("base_seed", "-1"),
        "--ckpt_dir", ckpt_dir,
        "--vae_device", fields.get("vae_device", "cuda"),
    ]
    if "negative_prompt" in fields:
        command.extend(["--negative_prompt", fields["negative_prompt"]])
    if image_path:
        command.extend(["--image", image_path])
    if fields.get("save_file", "").strip():
        save_file = fields["save_file"].strip().replace("/", "\\")
        if not os.path.isabs(save_file):
            save_file = str(ROOT / save_file)
        command.extend(["--save_file", save_file])
    if fields.get("upscale") == "1080p":
        command.extend(["--upscale", "1080p"])
    if fields.get("loop", "").strip().lower() in {"1", "true", "yes", "on"}:
        command.append("--loop")

    job["command"] = " ".join(f'"{x}"' if " " in x or x == "" else x for x in command)

    try:
        process = subprocess.Popen(
            command,
            cwd=str(ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
        )
        job["process"] = process
        job["log"].append("正在启动 Wan2.2 TI2V-5B...\n")
        for line in iter(process.stdout.readline, ""):
            if not line:
                break
            job["log"].append(line)
            if len(job["log"]) > 500:
                del job["log"][:100]
        code = process.wait()
        if job["status"] != "cancelled":
            job["status"] = "completed" if code == 0 else "failed"
        job["exitCode"] = code
        if code != 0 and job["status"] != "cancelled":
            job["error"] = f"Process exited with code {code}"
    except Exception as exc:
        job["status"] = "failed"
        job["error"] = str(exc)
    finally:
        job["finishedAt"] = time.time()
        job["process"] = None
        if current_job == job_id:
            current_job = None
        if image_path:
            try:
                os.unlink(image_path)
            except OSError:
                pass


class Handler(BaseHTTPRequestHandler):
    server_version = "Wan22WebUI/1.0"

    def send_json(self, data, status=200):
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path
        if path == "/" or path == "/index.html":
            self.serve_file(ROOT / "index.html", "text/html")
        elif path == "/styles.css":
            self.serve_file(ROOT / "styles.css", "text/css")
        elif path == "/app.js":
            self.serve_file(ROOT / "app.js", "application/javascript")
        elif path == "/api/status":
            with jobs_lock:
                job_list = [public_job(job) for job in jobs.values()]
            self.send_json({
                "gpu": get_gpu_status(),
                "python": PYTHON,
                "wanRepo": str(WAN_ROOT),
                "outputDir": str(OUTPUT_DIR),
                "files": output_files(),
                "jobs": list(reversed(job_list)),
                "currentJob": current_job,
            })
        elif path == "/api/files":
            self.send_json({"files": output_files()})
        elif path.startswith("/api/media/"):
            name = Path(path.removeprefix("/api/media/")).name
            target = OUTPUT_DIR / name
            if not target.exists():
                self.send_error(404)
                return
            self.send_file(target)
        elif path.startswith("/api/jobs/"):
            job_id = path.rsplit("/", 1)[-1]
            with jobs_lock:
                job = jobs.get(job_id)
            if not job:
                self.send_json({"error": "Job not found"}, 404)
            else:
                self.send_json(public_job(job))
        else:
            self.send_error(404)

    def do_POST(self):
        parsed = urlparse(self.path)
        if parsed.path == "/api/generate":
            try:
                fields, files = read_multipart(self)
            except Exception as exc:
                self.send_json({"error": str(exc)}, 400)
                return
            job_id = uuid.uuid4().hex[:12]
            job = {
                "id": job_id,
                "status": "queued",
                "createdAt": time.time(),
                "startedAt": None,
                "finishedAt": None,
                "log": [],
                "command": "",
                "process": None,
                "fields": fields,
                "error": None,
                "exitCode": None,
            }
            with jobs_lock:
                active = next(
                    (j for j in jobs.values()
                     if j["status"] in ("queued", "running")), None)
                if active is not None:
                    self.send_json({
                        "error": "已有生成任务正在运行，请等待完成或取消后再试。",
                        "activeJob": active["id"],
                    }, 409)
                    return
                jobs[job_id] = job
            threading.Thread(
                target=run_job,
                args=(job_id, fields, files.get("image")),
                daemon=True,
            ).start()
            self.send_json({"jobId": job_id})
        elif parsed.path.startswith("/api/jobs/") and parsed.path.endswith("/cancel"):
            job_id = parsed.path.split("/")[-2]
            with jobs_lock:
                job = jobs.get(job_id)
                process = job.get("process") if job else None
            if not job or not process:
                self.send_json({"error": "Job is not running"}, 409)
                return
            try:
                process.terminate()
                job["status"] = "cancelled"
                self.send_json({"ok": True})
            except Exception as exc:
                self.send_json({"error": str(exc)}, 500)
        else:
            self.send_error(404)

    def serve_file(self, path, content_type):
        if not path.exists():
            self.send_error(404)
            return
        body = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", f"{content_type}; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_file(self, path):
        import mimetypes
        size = path.stat().st_size
        self.send_response(200)
        self.send_header("Content-Type", mimetypes.guess_type(path.name)[0] or "application/octet-stream")
        self.send_header("Content-Length", str(size))
        self.send_header("Accept-Ranges", "bytes")
        self.end_headers()
        with path.open("rb") as stream:
            shutil.copyfileobj(stream, self.wfile)

    def log_message(self, format, *args):
        return


def public_job(job):
    result = {key: value for key, value in job.items() if key not in {"process", "fields", "log"}}
    result["log"] = "".join(job["log"][-200:])
    result["fields"] = job["fields"]
    return result


class WebUIServer(ThreadingHTTPServer):
    # HTTPServer enables SO_REUSEADDR. On Windows that lets a second copy bind
    # the same port silently, so requests can hit a stale server with old code.
    # Disable it there: a duplicate launch now fails with "address in use".
    allow_reuse_address = False


if __name__ == "__main__":
    host = "127.0.0.1"
    port = 7860
    print(f"Wan2.2 WebUI: http://{host}:{port}")
    WebUIServer((host, port), Handler).serve_forever()
