"""The detector's model runs in a process of its own. 2027-01-02: coremltools keeps Python's lock while it predicts; 21 ms for the large
model, ten times a second, stopped every other thread of the bridge. openpilot did not get its 100 car states per second, reported
"TAKE CONTROL IMMEDIATELY" (selfdrivedLagging) for 66-75 % of two simulator runs, and slowed down."""
import os
import threading
import time

import numpy as np
import pytest

from opgta6.vision.detector import MODEL_DIR, SMALL, ObjectDetector, find_model

needs_model = pytest.mark.skipif(find_model() is None, reason="no Core ML model in models/yolo (run tools/export_yolo_coreml.py first)")
IMG = np.random.default_rng(0).integers(60, 200, (1080, 1920, 3), dtype=np.uint8)


@pytest.fixture(scope="module")
def live():
    return ObjectDetector()


def _quick():
    p = MODEL_DIR / f"{SMALL}.mlpackage"
    return ObjectDetector(p if p.exists() else find_model())


def _gone(pid, s=5.0):
    end = time.monotonic() + s
    while time.monotonic() < end:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.05)
    return False


@needs_model
def test_detecting_does_not_stop_the_other_threads(live):
    d, ticks, stop = live, [], threading.Event()
    d.detect(IMG)

    def tick():
        while not stop.is_set():
            ticks.append(time.perf_counter())
            time.sleep(0.0005)

    th = threading.Thread(target=tick)
    th.start()
    for _ in range(30):
        d.detect(IMG)
        time.sleep(0.03)
    stop.set()
    th.join()
    assert (np.diff(ticks) > 0.010).sum() < 5  # in one process: 30 times with the large model


@needs_model
def test_same_result_as_in_one_process(live):
    import coremltools as ct

    d = live
    img = np.zeros((1080, 1920, 3), np.uint8)
    img[:] = (120, 110, 100)
    x = d.preprocess(img)
    m = ct.models.MLModel(str(d.model_path), compute_units=ct.ComputeUnit.CPU_AND_NE)
    here = np.asarray(m.predict({d.input_name: x.transpose(2, 0, 1)[None].astype(d.in_dtype)})[d.output_name])
    there = d.infer(x)
    assert there.shape == here.shape and np.allclose(there, here, atol=1e-3)


@needs_model
def test_no_process_is_left_behind():
    d = _quick()
    pid = d.worker.proc.pid
    d.worker.close()
    assert _gone(pid)
    d = _quick()
    pid = d.worker.proc.pid
    del d
    assert _gone(pid), "forgotten: the process ends with it"


@needs_model
def test_a_dead_process_is_an_error_not_an_empty_road():
    d = _quick()
    d.worker.proc.kill()
    with pytest.raises(RuntimeError, match="detector process"):
        for _ in range(3):
            d.detect(IMG)
