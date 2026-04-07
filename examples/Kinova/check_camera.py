#!/usr/bin/env python
"""Check how to access the Kinova camera.

The Kinova camera is on the robot - the Web App streams it. This script helps find
the correct way to get frames for use with the GR00T policy.

Run: python examples/Kinova/check_camera.py --robot_ip 192.168.2.9
"""

import argparse
import sys
from pathlib import Path

repo_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(repo_root))


def check_local_video_devices():
    """Check for local USB video devices."""
    print("\n=== 1. Local video devices (/dev/video*) ===")
    import glob
    devices = sorted(glob.glob("/dev/video*"))
    if not devices:
        print("  No /dev/video* devices found.")
        print("  The Kinova camera is on the robot, not a local USB device.")
        return None
    print(f"  Found: {devices}")
    return devices


def check_opencv_urls(robot_ip: str, port: int = 80):
    """Try common HTTP/MJPEG stream URLs for robot camera."""
    print("\n=== 2. Trying HTTP stream URLs ===")
    try:
        import cv2
    except ImportError:
        print("  OpenCV not installed: pip install opencv-python")
        return None

    urls_to_try = [
        f"http://{robot_ip}:{port}/video",
        f"http://{robot_ip}:{port}/camera",
        f"http://{robot_ip}:{port}/stream",
        f"http://{robot_ip}:{port}/api/camera",
        f"http://{robot_ip}/video",
        f"http://{robot_ip}/camera",
        f"rtsp://{robot_ip}:554/stream1",
    ]

    for url in urls_to_try:
        print(f"  Trying {url} ... ", end="", flush=True)
        cap = cv2.VideoCapture(url)
        if cap.isOpened():
            ret, frame = cap.read()
            cap.release()
            if ret and frame is not None:
                print(f"OK! Frame shape: {frame.shape}")
                return url
        print("failed")
    return None


def check_kortex_vision_api(robot_ip: str, port: int, username: str, password: str):
    """Check if Kortex API has a way to get camera frames."""
    print("\n=== 3. Kortex Vision API ===")
    try:
        from kortex_api.TCPTransport import TCPTransport
        from kortex_api.RouterClient import RouterClient
        from kortex_api.SessionManager import SessionManager
        from kortex_api.autogen.messages import Session_pb2
        from kortex_api.autogen.client_stubs.DeviceManagerClientRpc import DeviceManagerClient
        from kortex_api.autogen.client_stubs.VisionConfigClientRpc import VisionConfigClient
        from kortex_api.autogen.messages import DeviceConfig_pb2
    except ImportError:
        print("  Kortex API not installed.")
        return

    try:
        transport = TCPTransport()
        router = RouterClient(transport, lambda e: None)
        transport.connect(robot_ip, port)
        session_info = Session_pb2.CreateSessionInfo()
        session_info.username = username
        session_info.password = password
        session_info.session_inactivity_timeout = 60000
        sm = SessionManager(router)
        sm.CreateSession(session_info)

        dm = DeviceManagerClient(router)
        all_devices = dm.ReadAllDevices()
        vision_handles = [h for h in all_devices.device_handle if h.device_type == DeviceConfig_pb2.VISION]
        if vision_handles:
            print(f"  Vision module found, device ID: {vision_handles[0].device_identifier}")
            print("  Note: VisionConfig API configures the camera but may not provide frame capture.")
            print("  Check Kinova docs for frame streaming.")
        else:
            print("  No Vision module in device list.")
        sm.CloseSession()
        transport.disconnect()
    except Exception as e:
        print(f"  Error: {e}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--robot_ip", default="192.168.2.9")
    p.add_argument("--robot_port", type=int, default=10000)
    p.add_argument("--web_port", type=int, default=80, help="Web App port (often 80)")
    p.add_argument("--username", default="Farnaz")
    p.add_argument("--password", default="Caltech@456")
    args = p.parse_args()

    print("Kinova camera check")
    print("=" * 50)

    check_local_video_devices()
    working_url = check_opencv_urls(args.robot_ip, args.web_port)
    check_kortex_vision_api(args.robot_ip, args.robot_port, args.username, args.password)

    print("\n" + "=" * 50)
    if working_url:
        print(f"Use this URL in run_kinova_client.py: {working_url}")
        print("Update get_kinova_observation() to use cv2.VideoCapture(working_url)")
    else:
        print("How to find the camera stream URL:")
        print("  1. Open Kinova Web App in browser: http://{robot_ip}:{port}")
        print("  2. Open Developer Tools (F12) -> Network tab")
        print("  3. Go to the Camera view page")
        print("  4. Look for requests with 'video', 'stream', 'mjpeg', or 'image' in the URL")
        print("  5. Copy that URL and try it with cv2.VideoCapture(url)")
        print("\n  Or check Kinova documentation for camera streaming API.")


if __name__ == "__main__":
    main()
