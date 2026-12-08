"""ONNX Runtime session on the GPU, as V5 runs the model (CUDA provider).

onnxruntime-gpu needs the CUDA 12 and cuDNN 9 libraries. The venv has no CUDA install of its own: importing PyTorch
first loads the ones that come with it. Without that, ONNX Runtime quietly falls back to the CPU, so session() fails
instead when the CUDA provider is missing.
"""
import torch  # noqa: F401  (loads CUDA 12 / cuDNN 9 for ONNX Runtime)
import onnxruntime as ort

from caps import MODEL


def session(path=MODEL, tf32=True, profile=None, no_cpu_fallback=False):
    so = ort.SessionOptions()
    so.log_severity_level = 3
    if profile:
        so.enable_profiling = True
        so.profile_file_prefix = profile
    if no_cpu_fallback:
        so.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    providers = [("CUDAExecutionProvider", {"use_tf32": "1" if tf32 else "0"})]
    if not no_cpu_fallback:
        providers.append("CPUExecutionProvider")
    s = ort.InferenceSession(str(path), so, providers=providers)
    if s.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError("ONNX Runtime has no CUDA provider here: " + ", ".join(s.get_providers()))
    return s


def run(sess, images, reference):
    """-> (angle in deg, score, score of the other half turn)."""
    angle, score, other = sess.run(None, {"images": images, "reference": reference})[0][0, 0]
    return float(angle), float(score), float(other)
