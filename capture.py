import cv2
import numpy as np
import platform
import threading
import time


class WebcamCapture:
    def __init__(
        self,
        camera_index: int = 0,
        max_probe_index: int = 8,
        width: int = 640,
        height: int = 480,
        fps: int = 60,
        threaded: bool = True,
    ):
        self.camera_index = camera_index
        self.max_probe_index = max_probe_index
        self.width = width
        self.height = height
        self.fps = fps
        self.threaded = threaded
        self.backend = cv2.CAP_DSHOW if platform.system() == "Windows" else cv2.CAP_ANY
        self._frame_lock = threading.Lock()
        self._reader_stop = threading.Event()
        self._reader_thread: threading.Thread | None = None
        self._latest_frame: np.ndarray | None = None

        opened = self._open_camera(camera_index)
        if opened is None:
            raise RuntimeError(f"Não foi possível abrir a câmera {camera_index}")

        self.cap, self._latest_frame = opened
        if self.threaded:
            self._start_reader()

    def _create_capture(self, camera_index: int) -> cv2.VideoCapture:
        return cv2.VideoCapture(camera_index, self.backend)

    def _configure_capture(self, cap: cv2.VideoCapture):
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    def _open_camera(self, camera_index: int) -> tuple[cv2.VideoCapture, np.ndarray] | None:
        cap = self._create_capture(camera_index)
        if not cap.isOpened():
            cap.release()
            return None

        self._configure_capture(cap)
        for _ in range(5):
            ret, frame = cap.read()
            if ret and frame is not None:
                return cap, frame
            time.sleep(0.03)

        cap.release()
        return None

    def _start_reader(self):
        self._reader_stop.clear()
        self._reader_thread = threading.Thread(
            target=self._reader_loop,
            args=(self.cap,),
            name=f"webcam-{self.camera_index}",
            daemon=True,
        )
        self._reader_thread.start()

    def _stop_reader(self):
        if self._reader_thread is None:
            return

        self._reader_stop.set()
        self._reader_thread.join(timeout=0.5)
        self._reader_thread = None

    def _reader_loop(self, cap: cv2.VideoCapture):
        while not self._reader_stop.is_set():
            ret, frame = cap.read()
            if ret and frame is not None:
                with self._frame_lock:
                    self._latest_frame = frame
                continue

            time.sleep(0.002)

    def switch_camera(self, new_index: int) -> bool:
        if new_index == self.camera_index:
            return True

        opened = self._open_camera(new_index)
        if opened is None:
            return False

        new_cap, new_frame = opened
        self._stop_reader()
        self.cap.release()
        self.cap = new_cap
        self.camera_index = new_index
        with self._frame_lock:
            self._latest_frame = new_frame
        if self.threaded:
            self._start_reader()
        return True

    def switch_to_next_camera(self) -> int | None:
        candidates = [
            idx
            for idx in range(self.camera_index + 1, self.max_probe_index + 1)
            if idx != self.camera_index
        ]
        candidates.extend(idx for idx in range(0, self.camera_index) if idx != self.camera_index)

        for idx in candidates:
            if self.switch_camera(idx):
                return idx

        return None

    def read(self) -> np.ndarray | None:
        if self.threaded:
            with self._frame_lock:
                return self._latest_frame

        ret, frame = self.cap.read()
        return frame if ret else None

    def negotiated_settings(self) -> tuple[int, int, float]:
        width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(self.cap.get(cv2.CAP_PROP_FPS))
        return width, height, fps

    def release(self):
        self._stop_reader()
        if self.cap is not None:
            self.cap.release()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.release()
