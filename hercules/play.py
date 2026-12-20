"""Run the policy in real time. The OpenCV window only displays the emulator."""

import time

import cv2


class Viewer:
    title = "Hercules | visual policy"

    def __init__(self, speed):
        self.speed = speed
        self.last_frame = None

    def __call__(self, state, image):
        if self.last_frame is None:
            self.deadline = time.monotonic()
            self.last_frame = state.frame
        self.deadline += (state.frame - self.last_frame) / (60 * self.speed)
        self.last_frame = state.frame
        frame = cv2.resize(image, (960, 720), interpolation=cv2.INTER_NEAREST)
        cv2.imshow(self.title, cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        if (
            cv2.waitKey(1) & 255 in (27, ord("q"))
            or cv2.getWindowProperty(self.title, cv2.WND_PROP_VISIBLE) < 1
        ):
            raise KeyboardInterrupt
        time.sleep(max(0, self.deadline - time.monotonic()))
