import numpy as np
import cv2

try:
    import pyzed.sl as sl
    ZED_AVAILABLE = True
except ImportError:
    ZED_AVAILABLE = False


class ZEDStream:
    """ZED 카메라에서 RGB 프레임과 Depth 맵을 읽어온다."""

    def __init__(self, resolution=(640, 360), fps=30, use_depth=False):
        if not ZED_AVAILABLE:
            raise RuntimeError("pyzed가 설치되지 않았습니다.")

        self.use_depth = use_depth
        self.out_res = resolution
        self.cam = sl.Camera()

        init = sl.InitParameters()
        init.camera_resolution = sl.RESOLUTION.HD720
        init.camera_fps = fps
        init.depth_mode = sl.DEPTH_MODE.NEURAL if use_depth else sl.DEPTH_MODE.NONE
        init.coordinate_units = sl.UNIT.METER
        init.sensors_required = False  # IMU 미감지 시에도 RGB 스트림 허용

        status = self.cam.open(init)
        if status != sl.ERROR_CODE.SUCCESS:
            raise RuntimeError(f"ZED 카메라 열기 실패: {status}")

        self.image_zed = sl.Mat()
        self.depth_zed = sl.Mat() if use_depth else None

    def get_frame(self):
        """(rgb_np, depth_np) 반환. depth는 use_depth=False면 None."""
        if self.cam.grab() != sl.ERROR_CODE.SUCCESS:
            return None, None

        self.cam.retrieve_image(self.image_zed, sl.VIEW.LEFT)
        rgb = self.image_zed.get_data()[:, :, :3]          # BGRA → BGR
        rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)          # BGR → RGB
        rgb = cv2.resize(rgb, self.out_res)

        depth = None
        if self.use_depth:
            self.cam.retrieve_measure(self.depth_zed, sl.MEASURE.DEPTH)
            depth = self.depth_zed.get_data()
            depth = cv2.resize(depth, self.out_res)

        return rgb, depth

    def close(self):
        self.cam.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
