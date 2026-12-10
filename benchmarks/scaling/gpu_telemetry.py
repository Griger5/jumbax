import csv
import ctypes
import os
import signal
import subprocess
import tempfile
from contextlib import contextmanager
from datetime import datetime
from uuid import UUID

METRICS = {
    "temperature.gpu": "temperature_c",
    "utilization.gpu": "gpu_utilization_pct",
    "utilization.memory": "memory_activity_pct",
    "power.draw": "power_w",
    "memory.used": "memory_used_mib",
    "memory.total": "memory_total_mib",
}

def gpu_uuid(ordinal: int) -> str:
    cuda = ctypes.CDLL("libcuda.so.1")
    device = ctypes.c_int()
    identifier = (ctypes.c_ubyte * 16)()

    if cuda.cuInit(0) or cuda.cuDeviceGet(ctypes.byref(device), ordinal) or cuda.cuDeviceGetUuid(ctypes.byref(identifier), device):
        raise RuntimeError(f"could not get the UUID for CUDA device {ordinal}")

    return f"GPU-{UUID(bytes=bytes(identifier))}"

def read_samples(output: str) -> list:
    samples = []

    for row in csv.reader(output.splitlines(), skipinitialspace=True):
        if len(row) != len(METRICS) + 1:
            continue

        try:
            timestamp = datetime.strptime(row[0], "%Y/%m/%d %H:%M:%S.%f").timestamp()
        except ValueError:
            continue

        sample = {"timestamp_unix_s": timestamp}
        for key, value in zip(METRICS.values(), row[1:]):
            try:
                sample[key] = float(value)
            except ValueError:
                sample[key] = None

        samples.append(sample)

    return samples

@contextmanager
def sample_gpu(ordinal: int, interval_ms: int):
    telemetry = {
        "sample_interval_ms": interval_ms,
        "samples": [],
    }

    try:
        telemetry["uuid"] = gpu_uuid(ordinal)
    except (OSError, AttributeError, RuntimeError) as exc:
        telemetry["error"] = str(exc)
        yield telemetry
        return

    command = [
        "nvidia-smi",
        f"--id={telemetry['uuid']}",
        f"--query-gpu={','.join(('timestamp', *METRICS))}",
        "--format=csv,noheader,nounits",
        f"--loop-ms={interval_ms}",
    ]
    env = dict(os.environ, LC_ALL="C")

    with tempfile.TemporaryFile(mode="w+", encoding="utf-8", errors="replace") as log:
        try:
            process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)
        except OSError as exc:
            telemetry["error"] = str(exc)
            yield telemetry
            return

        try:
            yield telemetry
        finally:
            process.send_signal(signal.SIGINT)
            try:
                code = process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.kill()
                code = process.wait()

        log.seek(0)
        output = log.read()

    telemetry["samples"] = read_samples(output)
    if code not in (0, -signal.SIGINT, 130):
        telemetry["error"] = f"nvidia-smi exited with status {code}"
    if not telemetry["samples"]:
        telemetry["error"] = output.strip()[-1000:] or telemetry.get("error", "nvidia-smi returned no samples")
