"""Optional, local SmolVLM2 scene descriptions for the live camera."""

import atexit
import base64
from importlib.util import find_spec
import json
import os
from pathlib import Path
from queue import Empty, Queue
import subprocess
import sys
from threading import Thread

import cv2

if __name__ == "__main__":
    # Import the checkpoint helper without initializing the PyTorch vision package.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backend.model_checkpoints import WEIGHTS_DIR, verify_checkpoint

VLM_ENABLED_FILE = WEIGHTS_DIR / ".live-vlm"
VLM_REPO = "ggml-org/SmolVLM2-2.2B-Instruct-GGUF"
VLM_REVISION = "dee053fcacd753963eb4997eef2c176ee8bb2bf7"
VLM_CHECKPOINTS = {
    "SmolVLM2-2.2B-Instruct-Q4_K_M.gguf": "0cf76814555b8665149075b74ab6b5c1d428ea1d3d01c1918c12012e8d7c9f58",
    "mmproj-SmolVLM2-2.2B-Instruct-f16.gguf": "db9a3a1648cab1ebc3af4a2b0c8145dd8faebf6f7dd7b16e7dc1842229f14ac4",
}
SCENE_RESPONSE_FORMAT = {
    "type": "json_object",
    "schema": {
        "type": "object",
        "properties": {"summary": {"type": "string"}},
        "required": ["summary"],
        "additionalProperties": False,
    },
}


def download_vlm():
    from huggingface_hub import hf_hub_download

    for filename, checksum in VLM_CHECKPOINTS.items():
        print(f"Preparing {filename}...", flush=True)
        path = hf_hub_download(repo_id=VLM_REPO, filename=filename, revision=VLM_REVISION, local_dir=WEIGHTS_DIR)
        verify_checkpoint(Path(path), checksum)


def _configure_cuda_libraries():
    """Use the project CUDA runtime inside the isolated Windows worker."""
    if sys.platform != "win32":
        return
    torch_package = find_spec("torch")
    if torch_package is None or torch_package.origin is None:
        raise RuntimeError("Run setup.bat --cuda to install the project CUDA runtime")
    libraries = Path(torch_package.origin).parent / "lib"
    required = ("cudart64_12.dll", "cublas64_12.dll", "cublasLt64_12.dll")
    if any(not (libraries / filename).is_file() for filename in required):
        raise RuntimeError("The project PyTorch installation lacks CUDA DLLs. Run setup.bat --cuda.")

    # The upstream loader otherwise tries CUDA_PATH even when the packaged DLLs are present.
    os.environ.pop("CUDA_PATH", None)
    os.environ["PATH"] = str(libraries) + os.pathsep + os.environ.get("PATH", "")
    atexit.register(os.add_dll_directory(str(libraries)).close)


def _check_cuda_backend():
    from llama_cpp import llama_backend_init, llama_supports_gpu_offload

    llama_backend_init()
    if not llama_supports_gpu_offload():
        raise RuntimeError("SmolVLM2 CUDA offload unavailable. Check your NVIDIA driver and GPU visibility.")


def _load_model(weights_dir, use_gpu):
    for filename, checksum in VLM_CHECKPOINTS.items():
        verify_checkpoint(weights_dir / filename, checksum)
    model_path, projector_path = (weights_dir / name for name in VLM_CHECKPOINTS)
    from llama_cpp import Llama, llama_supports_gpu_offload
    from llama_cpp.llama_chat_format import MTMDChatHandler

    if use_gpu and not llama_supports_gpu_offload():
        raise RuntimeError("SmolVLM2 was configured for CUDA but the installed runtime cannot offload")
    handler = MTMDChatHandler(clip_model_path=str(projector_path), use_gpu=use_gpu, verbose=False)
    model = Llama(
        model_path=str(model_path), chat_handler=handler, n_ctx=4096,
        n_gpu_layers=-1 if use_gpu else 0, n_threads=2, n_threads_batch=2, verbose=False,
    )
    # Persistent prompt caches can deserialize entries from disk.
    model.set_cache(None)
    atexit.register(model.close)
    return model


def _describe_image(model, data_uri):
    result = model.create_chat_completion(
        messages=[{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": data_uri}},
            {"type": "text", "text": "Describe what is visibly happening in this image in one short sentence. "
                                     "Return a JSON object with a single field named summary."},
        ]}],
        response_format=SCENE_RESPONSE_FORMAT, max_tokens=96, temperature=0,
    )
    try:
        content = result["choices"][0]["message"]["content"]
        payload = json.loads(content)
    except (IndexError, KeyError, TypeError, ValueError) as exc:
        raise RuntimeError("SmolVLM2 returned an invalid scene description") from exc
    text = payload["summary"] if isinstance(payload, dict) and payload.keys() == {"summary"} else None
    if not isinstance(text, str) or not text.strip():
        raise RuntimeError("SmolVLM2 returned an invalid scene description")
    return " ".join(text.split())[:400]


class LiveSceneVLM:
    def __init__(self, weights_dir=WEIGHTS_DIR, *, device=None):
        self.weights_dir = weights_dir
        marker = weights_dir / VLM_ENABLED_FILE.name
        if device is None:
            device = marker.read_text(encoding="ascii").strip() if marker.is_file() else "cpu"
        # Older installations enabled CPU inference with an empty marker.
        self.device = device or "cpu"
        if self.device not in ("cpu", "cuda"):
            raise ValueError("SmolVLM2 device must be cpu or cuda")
        self.model = None
        self._process = None
        self._worker_ready = False
        if self.device == "cuda":
            atexit.register(self._close_worker)

    @property
    def loaded(self):
        if self.device == "cpu":
            return self.model is not None
        worker = self._process
        return self._worker_ready and worker is not None and worker.poll() is None

    def describe(self, frame):
        """Run one image prompt. The calling pipeline serializes requests."""
        height, width = frame.shape[:2]
        scale = 384 / max(width, height)
        if scale < 1:
            frame = cv2.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale))),
                               interpolation=cv2.INTER_AREA)
        encoded, buffer = cv2.imencode(".jpg", frame)
        if not encoded:
            raise ValueError("Could not encode the camera frame")
        data_uri = "data:image/jpeg;base64," + base64.b64encode(buffer).decode("ascii")
        if self.device == "cuda":
            return self._describe_with_worker(data_uri)
        if self.model is None:
            self.model = _load_model(self.weights_dir, use_gpu=False)
        return _describe_image(self.model, data_uri)

    def _describe_with_worker(self, data_uri):
        if self._process is None:
            # PyTorch and llama.cpp ship different CUDA runtimes on Windows.
            # Give each runtime its own address space while keeping SmolVLM2 warm.
            self._process = subprocess.Popen(
                [sys.executable, "-u", str(Path(__file__).resolve()), str(self.weights_dir.resolve())],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8",
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            self._replies = Queue()
            Thread(target=self._read_replies, args=(self._process.stdout, self._replies), daemon=True).start()
        try:
            self._process.stdin.write(data_uri + "\n")
            self._process.stdin.flush()
            line = self._replies.get(timeout=90)
            if line is None:
                raise RuntimeError("SmolVLM2 worker exited during inference")
            reply = json.loads(line)
            if "error" in reply:
                raise RuntimeError(reply["error"])
            summary = reply["summary"]
            self._worker_ready = True
            return summary
        except Empty as exc:
            self._close_worker()
            raise RuntimeError("SmolVLM2 GPU inference timed out") from exc
        except Exception:
            self._close_worker()
            raise

    @staticmethod
    def _read_replies(stream, replies):
        with stream:
            for line in stream:
                replies.put(line)
        replies.put(None)

    def _close_worker(self):
        self._worker_ready = False
        process, self._process = self._process, None
        if process is None:
            return
        try:
            process.stdin.close()
        except OSError:
            pass
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


if __name__ == "__main__":
    try:
        _configure_cuda_libraries()
        if sys.argv[1:] == ["--check-cuda"]:
            _check_cuda_backend()
            print("SmolVLM2 CUDA backend is ready.", flush=True)
            sys.exit(0)
        gpu_model = _load_model(Path(sys.argv[1]), use_gpu=True)
        for image in sys.stdin:
            print(json.dumps({"summary": _describe_image(gpu_model, image.rstrip("\n"))}), flush=True)
    except Exception as exc:
        print(json.dumps({"error": str(exc)}), flush=True)
        sys.exit(1)
