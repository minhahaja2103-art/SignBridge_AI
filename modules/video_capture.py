import av
import cv2
import threading
from collections import deque

from streamlit_webrtc import (
    webrtc_streamer,
    WebRtcMode,
)


class VideoFrameProcessor:

    def __init__(self):
        self.frames = deque(maxlen=100)
        self.lock = threading.Lock()

    def recv(self, frame):

        img = frame.to_ndarray(format="bgr24")

        with self.lock:
            self.frames.append(img.copy())

        return av.VideoFrame.from_ndarray(
            img,
            format="bgr24"
        )

    def get_frames(self, count=16):

        with self.lock:
            frames = list(self.frames)

        if len(frames) > count:
            frames = frames[-count:]

        return frames


def show_video_camera(key="signbridge-word-camera"):

    return webrtc_streamer(
        key=key,
        mode=WebRtcMode.SENDRECV,
        video_processor_factory=VideoFrameProcessor,
        media_stream_constraints={
            "video": {
                "width": {"ideal": 1280},
                "height": {"ideal": 720},
                "frameRate": {"ideal": 30}
            },
            "audio": False
        },
        async_processing=True
    )