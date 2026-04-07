#!/usr/bin/env python
"""Run GR00T policy on a real Kinova arm.

This client:
  1. Connects to the Kinova arm (reads joint positions)
  2. Captures images from the wrist camera
  3. Sends observations to the policy server
  4. Receives actions and sends them to the robot

Prerequisites:
  - Policy server running: python examples/Kinova/run_server.py --model_path <path>
  - Kinova Kortex API installed
  - Wrist camera connected (USB or robot-mounted)

Usage:
    python examples/Kinova/run_kinova_client.py \
        --policy_host localhost \
        --policy_port 5555 \
        --robot_ip 192.168.2.9 \
        --robot_port 10000 \
        --lang_instruction "Pick up the object and place it in the basket"
"""

import sys
import threading
import time
import warnings
from pathlib import Path

import numpy as np

# Suppress Kinova PlayJointTrajectory deprecation (still works)
warnings.filterwarnings("ignore", message=".*PlayJointTrajectory.*")

# Add repo root
repo_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(repo_root))

# Load Kinova modality config
import importlib.util
config_path = Path(__file__).parent / "kinova_config.py"
spec = importlib.util.spec_from_file_location("kinova_config", config_path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

from gr00t.policy.server_client import PolicyClient


def recursive_add_extra_dim(obs: dict) -> dict:
    """Add (B=1, T=1) dimensions for GR00T policy input."""
    for key, val in obs.items():
        if isinstance(val, np.ndarray):
            obs[key] = val[np.newaxis, ...]
        elif isinstance(val, dict):
            obs[key] = recursive_add_extra_dim(val)
        else:
            obs[key] = [val]
    return obs


class KinovaAdapter:
    """
    Adapter between Kinova robot observations and GR00T policy format.

    Model expects:
      - video.wrist: (H, W, 3) image
      - state.single_arm: (6,) joint angles
      - state.gripper: (1,) gripper position
      - language.annotation.human.task_description: task string
    """

    def __init__(self, policy_client: PolicyClient):
        self.policy = policy_client

    def obs_to_policy_inputs(self, obs: dict) -> dict:
        """Convert robot observation to GR00T VLA input format."""
        model_obs = {
            "video": {"wrist": obs["wrist_image"]},
            "state": {
                "single_arm": np.array(obs["joint_positions"][:6], dtype=np.float32),
                "gripper": np.array(obs["joint_positions"][6:7], dtype=np.float32),
            },
            "language": {"annotation.human.task_description": obs["lang"]},
        }
        model_obs = recursive_add_extra_dim(model_obs)
        model_obs = recursive_add_extra_dim(model_obs)
        return model_obs

    def decode_action_chunk(self, chunk: dict, t: int) -> np.ndarray:
        """Extract action at timestep t. Returns (7,) array: 6 arm + 1 gripper."""
        single_arm = chunk["single_arm"][0][t]  # (6,)
        gripper = chunk["gripper"][0][t]       # (1,)
        return np.concatenate([single_arm, gripper], axis=0)

    def get_action(self, obs: dict, action_horizon: int = 8) -> list:
        """Get action chunk from policy, return list of (7,) arrays."""
        model_input = self.obs_to_policy_inputs(obs)
        action_chunk, _ = self.policy.get_action(model_input)
        any_key = next(iter(action_chunk.keys()))
        horizon = action_chunk[any_key].shape[1]
        return [
            self.decode_action_chunk(action_chunk, t)
            for t in range(min(horizon, action_horizon))
        ]


# =============================================================================
# Kinova Kortex API robot wrapper
# =============================================================================

class KinovaRobot:
    """Wrapper for Kinova arm using Kortex API."""

    def __init__(self, ip: str, port: int, username: str, password: str):
        self.ip = ip
        self.port = port
        self.username = username
        self.password = password 
        self.transport = None
        self.router = None
        self.session_manager = None
        self.base = None

    def connect(self) -> bool:
        """Connect to the robot. Returns True on success."""
        try:
            from kortex_api.TCPTransport import TCPTransport
            from kortex_api.RouterClient import RouterClient
            from kortex_api.SessionManager import SessionManager
            from kortex_api.autogen.messages import Session_pb2

            def error_callback(e):
                print(f"Kortex error: {e}")

            self.transport = TCPTransport()
            self.router = RouterClient(self.transport, error_callback)
            self.transport.connect(self.ip, self.port)

            session_info = Session_pb2.CreateSessionInfo()
            session_info.username = self.username
            session_info.password = self.password
            session_info.session_inactivity_timeout = 60000
            session_info.connection_inactivity_timeout = 2000

            self.session_manager = SessionManager(self.router)
            self.session_manager.CreateSession(session_info)

            from kortex_api.autogen.client_stubs.BaseClientRpc import BaseClient
            self.base = BaseClient(self.router)

            print(f"Connected to Kinova at {self.ip}:{self.port}")
            return True
        except Exception as e:
            print(f"Kinova connection failed: {e}")
            return False

    def disconnect(self):
        """Disconnect from the robot."""
        try:
            if self.session_manager is not None:
                from kortex_api.RouterClient import RouterClientSendOptions
                opts = RouterClientSendOptions()
                opts.timeout_ms = 1000
                self.session_manager.CloseSession(opts)
            if self.transport is not None:
                self.transport.disconnect()
        except Exception as e:
            print(f"Disconnect warning: {e}")

    def get_joint_positions(self) -> list:
        """Return [6 arm joints, 1 gripper] as list of floats."""
        from kortex_api.autogen.messages import Base_pb2

        joint_angles = self.base.GetMeasuredJointAngles()
        arm = [j.value for j in joint_angles.joint_angles]

        gripper_req = Base_pb2.GripperRequest()
        gripper_req.mode = Base_pb2.GRIPPER_POSITION
        gripper_meas = self.base.GetMeasuredGripperMovement(gripper_req)
        gripper_val = 0.0
        if len(gripper_meas.finger) > 0:
            gripper_val = gripper_meas.finger[0].value

        return arm + [gripper_val]

    def send_joint_command(self, joint_angles: list, gripper_value: float) -> None:
        """
        Send joint angles (6) and gripper (1) to robot.
        Model outputs RELATIVE deltas - we add to current position.
        """
        from kortex_api.autogen.messages import Base_pb2

        # Arm: PlayJointTrajectory with target angles
        constrained = Base_pb2.ConstrainedJointAngles()
        for i, val in enumerate(joint_angles[:6]):
            ja = constrained.joint_angles.joint_angles.add()
            ja.joint_identifier = i
            ja.value = float(val)
        self.base.PlayJointTrajectory(constrained)

        # Gripper: SendGripperCommand
        gripper_cmd = Base_pb2.GripperCommand()
        gripper_cmd.mode = Base_pb2.GRIPPER_POSITION
        finger = gripper_cmd.gripper.finger.add()
        finger.finger_identifier = 1
        finger.value = float(np.clip(gripper_value, 0.0, 1.0))
        self.base.SendGripperCommand(gripper_cmd)


class WebSocketCamera:
    """Camera that reads frames from Kinova WebSocket stream (ws://ip:81/).

    A background thread continuously recv()s and keeps only the latest decoded
    frame so the control loop is not stuck behind a queue when the server
    sends faster than control_hz.
    """

    def __init__(self, url: str):
        self.url = url
        self.ws = None
        self._latest_frame = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._connect()

    def _connect(self):
        try:
            import websocket
            self.ws = websocket.create_connection(self.url, timeout=5)
            print(f"WebSocket camera connected: {self.url}")
            self._stop.clear()
            self._thread = threading.Thread(target=self._recv_loop, daemon=True)
            self._thread.start()
        except ImportError:
            print("Install websocket-client: pip install websocket-client")
            self.ws = None
        except Exception as e:
            print(f"WebSocket camera failed: {e}")
            self.ws = None

    @staticmethod
    def _decode_ws_message(data) -> np.ndarray | None:
        import base64
        import cv2

        if isinstance(data, str):
            if "base64" in data.lower() or data.startswith("/9j/"):
                if "base64," in data:
                    data = data.split("base64,")[-1]
                try:
                    img_bytes = base64.b64decode(data)
                except Exception:
                    return None
            else:
                return None
        else:
            img_bytes = data
        arr = np.frombuffer(img_bytes, np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is not None and frame.shape[:2] != (480, 440):
            frame = cv2.resize(frame, (440, 480))
        return frame

    def _recv_loop(self):
        while not self._stop.is_set() and self.ws is not None:
            try:
                data = self.ws.recv()
                frame = self._decode_ws_message(data)
                if frame is not None:
                    with self._lock:
                        self._latest_frame = frame
            except Exception:
                break

    def read(self):
        """Return (success, frame) like cv2.VideoCapture.read(). Latest frame only."""
        if self.ws is None:
            return False, None
        with self._lock:
            if self._latest_frame is None:
                return False, None
            return True, self._latest_frame.copy()

    def release(self):
        self._stop.set()
        if self.ws is not None:
            try:
                self.ws.close()
            except Exception:
                pass
            self.ws = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        with self._lock:
            self._latest_frame = None


def get_kinova_observation(robot, camera, lang: str) -> dict:
    """Read observation from Kinova arm and camera."""
    joint_positions = [0.0] * 7
    wrist_image = np.zeros((480, 440, 3), dtype=np.uint8)

    if robot is not None:
        try:
            joint_positions = robot.get_joint_positions()
        except Exception as e:
            print(f"Warning getting joints: {e}")

    if camera is not None:
        try:
            # Support both cv2.VideoCapture and WebSocketCamera
            if hasattr(camera, "read"):
                ret, frame = camera.read()
            else:
                ret, frame = False, None
            if ret and frame is not None:
                import cv2
                if frame.shape[:2] != (480, 440):
                    frame = cv2.resize(frame, (440, 480))
                wrist_image = frame
        except Exception as e:
            print(f"Warning getting camera: {e}")

    return {
        "joint_positions": joint_positions,
        "wrist_image": wrist_image,
        "lang": lang,
    }


def send_kinova_action(robot, action: np.ndarray, current_joints: list) -> None:
    """
    Send action to Kinova arm.
    action: (7,) - model outputs RELATIVE deltas for arm, value for gripper.
    """
    if robot is None:
        print(f"Action (no robot): {action}")
        return

    # Model outputs relative deltas for arm - add to current
    target_arm = [
        current_joints[i] + float(action[i])
        for i in range(min(6, len(current_joints)))
    ]
    # Gripper: model may output absolute or relative - use as target (clip 0-1)
    target_gripper = float(np.clip(action[6], 0.0, 1.0))

    robot.send_joint_command(target_arm, target_gripper)


# =============================================================================
# Main loop
# =============================================================================

def main(
    policy_host: str = "localhost",
    policy_port: int = 5555,
    robot_ip: str = "192.168.2.9",
    robot_port: int = 10000,
    robot_username: str = "Farnaz",
    robot_password: str = "Caltech@456",
    camera_url: str = "ws://192.168.2.9:81/",
    lang_instruction: str = "Pick up the object and place it in the basket",
    action_horizon: int = 8,
    control_hz: float = 10.0,
):
    # Connect to policy server
    policy_client = PolicyClient(host=policy_host, port=policy_port)
    if not policy_client.ping():
        raise RuntimeError(f"Cannot connect to policy server at {policy_host}:{policy_port}")
    print("Connected to policy server")

    adapter = KinovaAdapter(policy_client)

    # Initialize Kinova robot
    robot = None
    try:
        robot = KinovaRobot(robot_ip, robot_port, robot_username, robot_password)
        if not robot.connect():
            robot = None
    except ImportError as e:
        print(f"Kortex API not installed: {e}. Run: pip install kortex_api-*.whl")
        robot = None

    # Initialize camera (WebSocket or USB)
    camera = None
    if camera_url and (camera_url.startswith("ws://") or camera_url.startswith("wss://")):
        camera = WebSocketCamera(camera_url)
        if camera.ws is None:
            camera = None
    else:
        try:
            import cv2
            idx = int(camera_url) if camera_url and camera_url.isdigit() else 0
            camera = cv2.VideoCapture(idx)
            if not camera.isOpened():
                camera = None
        except (ImportError, ValueError):
            pass

    if robot is None:
        print("Running in demo mode (no robot). Actions will be printed only.")
    if camera is None:
        print("No camera. Using black images. Use --camera_url ws://192.168.2.9:81/ for Kinova stream.")

    print(f'Task: "{lang_instruction}"')
    print("Press Ctrl+C to stop.")

    dt = 1.0 / control_hz
    try:
        while True:
            tic = time.time()
            obs = get_kinova_observation(robot, camera, lang_instruction)
            current_joints = obs["joint_positions"]
            actions = adapter.get_action(obs, action_horizon=action_horizon)

            for i, action in enumerate(actions):
                send_kinova_action(robot, action, current_joints)
                # Update current for next step (relative actions)
                if robot is not None and len(current_joints) >= 7:
                    current_joints = [
                        current_joints[j] + float(action[j]) for j in range(6)
                    ] + [float(np.clip(action[6], 0.0, 1.0))]
                elapsed = time.time() - tic
                if elapsed < dt:
                    time.sleep(dt - elapsed)
                tic = time.time()
    except KeyboardInterrupt:
        print("Stopped.")
    finally:
        if robot is not None:
            robot.disconnect()
        if camera is not None:
            camera.release()


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--policy_host", default="localhost")
    p.add_argument("--policy_port", type=int, default=5555)
    p.add_argument("--robot_ip", default="192.168.2.9")
    p.add_argument("--robot_port", type=int, default=10000,
                   help="Kinova API port (default 10000). Try 80 if Web App uses different port.")
    p.add_argument("--robot_username", default="Farnaz")
    p.add_argument("--robot_password", default="Caltech@456")
    p.add_argument("--camera_url", default="ws://192.168.2.9:81/",
                   help="WebSocket URL (ws://...) or USB index (0, 1, ...)")
    p.add_argument("--lang_instruction", default="Pick up the object and place it in the basket")
    p.add_argument("--action_horizon", type=int, default=8)
    p.add_argument("--control_hz", type=float, default=10.0)
    args = p.parse_args()
    main(**vars(args))
