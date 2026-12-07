"""Sample NVML GPM SM utilization on the two GPUs assigned to the Ray job."""

import json
import os
import signal
import time

import pynvml as nvml


def sample():
    running = True

    def stop(_signum, _frame):
        nonlocal running
        running = False

    signal.signal(signal.SIGTERM, stop)
    nvml.nvmlInit()
    samples = []
    try:
        for device in os.environ["CUDA_VISIBLE_DEVICES"].split(","):
            handle = (
                nvml.nvmlDeviceGetHandleByUUID(device)
                if device.startswith("GPU-")
                else nvml.nvmlDeviceGetHandleByIndex(int(device))
            )
            if not nvml.nvmlGpmQueryDeviceSupport(handle).isSupportedDevice:
                raise RuntimeError(f"GPM unavailable on assigned device {device}")
            first, second = nvml.nvmlGpmSampleAlloc(), nvml.nvmlGpmSampleAlloc()
            samples.append((handle, first, second))
            nvml.nvmlGpmSampleGet(handle, first)
        started = time.monotonic()
        while running:
            time.sleep(0.25)
            values = []
            for handle, first, second in samples:
                nvml.nvmlGpmSampleGet(handle, second)
                reading = nvml.c_nvmlGpmMetricsGet_t()
                reading.version = nvml.NVML_GPM_METRICS_GET_VERSION
                reading.numMetrics = 1
                reading.sample1, reading.sample2 = first, second
                reading.metrics[0].metricId = nvml.NVML_GPM_METRIC_SM_UTIL
                nvml.nvmlGpmMetricsGet(reading)
                metric = reading.metrics[0]
                if metric.nvmlReturn != nvml.NVML_SUCCESS:
                    raise RuntimeError(
                        f"NVML SM utilization failed: {metric.nvmlReturn}"
                    )
                values.append(metric.value)
            finished = time.monotonic()
            print(
                json.dumps({"start": started, "end": finished, "sm_util_pct": values}),
                flush=True,
            )
            samples = [(handle, second, first) for handle, first, second in samples]
            started = finished
    finally:
        for _, first, second in samples:
            nvml.nvmlGpmSampleFree(first)
            nvml.nvmlGpmSampleFree(second)
        nvml.nvmlShutdown()


if __name__ == "__main__":
    sample()
