import subprocess
import cv2
import threading
import time
import os
import atexit

from hailo_infer import HailoYoloV8


_HAILO_ENGINE = None
_HAILO_ENGINE_LOCK = threading.Lock()


def _get_hailo_engine():
    global _HAILO_ENGINE
    with _HAILO_ENGINE_LOCK:
        if _HAILO_ENGINE is None:
            _HAILO_ENGINE = HailoYoloV8("/usr/share/hailo-models/yolov8s_h8.hef")
        return _HAILO_ENGINE

class AIDetector:
    def __init__(self):
        # 由于 rpicam 的 hailo_yolo_inference 会占用 Hailo 设备，
        # 这里改为：rpicam-vid 仅采集/输出视频；Python 端独占 Hailo 跑推理拿 bbox。
        # 同时我们停止并 mask hailort.service，避免 service 抢占设备。
        self._hailort_masked = False
        try:
            subprocess.run(["sudo", "systemctl", "stop", "hailort.service"], check=False)
            subprocess.run(["sudo", "systemctl", "mask", "hailort.service"], check=False)
            self._hailort_masked = True
            time.sleep(0.2)
        except Exception:
            pass

    # rpicam-vid：仅输出 UDP MJPEG，不使用 Hailo postprocess
    # （避免与 Python 推理抢 Hailo 设备）
        
        self.cmd = [
            'rpicam-vid', '-t', '0',
            '--width', '1280', '--height', '720',
            '--codec', 'mjpeg',
            '--inline', '--flush', '--framerate', '20',
            '-n', '-o', 'udp://127.0.0.1:8888'
        ]
        
        print(f"启动命令: {' '.join(self.cmd)}")
        self.process = subprocess.Popen(self.cmd)
        self._cleaned = False

        self.latest_frame = None
        self.latest_results = []
        self.running = True

        # Hailo Python 推理（输出 bbox）
        # 注意：尽量只创建一次，避免重复申请 vdevice 导致 out_of_physical_devices
        self.infer_engine = _get_hailo_engine()

        time.sleep(2)

        # 如果 rpicam-vid 2 秒内就退出了，直接抛出错误方便定位
        if self.process.poll() is not None:
            raise RuntimeError(f"rpicam-vid exited early with code {self.process.returncode}")

        threading.Thread(target=self._read_stream, daemon=True).start()
        threading.Thread(target=self._infer_loop, daemon=True).start()

        # 注册退出清理函数
        atexit.register(self.cleanup)

    def _read_stream(self):
        url = "udp://127.0.0.1:8888?overrun_nonfatal=1&fifo_size=50000000"
        cap = None

        def _open():
            c = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
            return c if c.isOpened() else None

        # 等待 UDP 流就绪（rpicam-vid 启动后可能需要一点时间才开始发包）
        while self.running and cap is None:
            cap = _open()
            if cap is None:
                time.sleep(0.1)

        while self.running and cap is not None:
            ret, frame = cap.read()
            if ret:
                self.latest_frame = frame
            else:
                # 读取失败：可能短暂断流，尝试重连
                time.sleep(0.05)
                cap.release()
                cap = None
                while self.running and cap is None:
                    cap = _open()
                    if cap is None:
                        time.sleep(0.1)

        if cap is not None:
            cap.release()

    def _infer_loop(self):
        """从最新视频帧做 Hailo 推理，并更新 latest_results。"""
        last_ts = 0.0
        while self.running:
            frame = self.latest_frame
            if frame is None:
                time.sleep(0.01)
                continue

            # 限制推理频率，防止占满 CPU（按需可调）
            now = time.time()
            if now - last_ts < 0.05:  # ~20fps
                time.sleep(0.005)
                continue
            last_ts = now

            try:
                dets = self.infer_engine.infer(frame, only_person=False, conf_th=0.25)
                self.latest_results = self.infer_engine.to_view_objects(dets)
            except Exception as e:
                # 推理异常不要让线程退出
                # 频繁打印会刷屏，这里每 5 秒最多打印一次
                if int(time.time()) % 5 == 0:
                    print(f"[HailoInfer] error: {e}")
                time.sleep(0.05)

    def get_data(self):
        # 核心修改 5：返回真实捕获到的结果，而不是 []
        return self.latest_frame, self.latest_results

    def cleanup(self):
        if getattr(self, "_cleaned", False):
            return
        self._cleaned = True

        print("正在清理资源...")
        self.running = False
        if hasattr(self, 'process') and self.process:
            self.process.terminate()
            try:
                self.process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                self.process.kill()

        # 恢复 hailort.service（仅当我们在本进程里 mask 过）
        if getattr(self, "_hailort_masked", False):
            try:
                subprocess.run(["sudo", "systemctl", "unmask", "hailort.service"], check=False)
                subprocess.run(["sudo", "systemctl", "start", "hailort.service"], check=False)
            except Exception:
                pass
        print("DEBUG: 资源清理完成.")
