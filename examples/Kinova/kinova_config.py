"""Modality configuration for Kinova arm (6-DOF + gripper = 7 dims).

- 6-DOF arm: 6 joints (single_arm)
- Gripper: 1 dim
- Dual cameras: wrist_image, top_image

Works with kinova-basket2 (8 dims - uses first 7) or datasets with 7+ dims.
"""

from gr00t.configs.data.embodiment_configs import register_modality_config
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import (
    ActionConfig,
    ActionFormat,
    ActionRepresentation,
    ActionType,
    ModalityConfig,
)


kinova_config = {
    "video": ModalityConfig(
        delta_indices=[0],
        modality_keys=["wrist"],  # Single wrist camera only
    ),
    "state": ModalityConfig(
        delta_indices=[0],
        modality_keys=[
            "single_arm",
            "gripper",
        ],
    ),
    "action": ModalityConfig(
        delta_indices=list(range(0, 16)),
        modality_keys=[
            "single_arm",
            "gripper",
        ],
        action_configs=[
            ActionConfig(
                rep=ActionRepresentation.RELATIVE,
                type=ActionType.NON_EEF,
                format=ActionFormat.DEFAULT,
            ),
            ActionConfig(
                rep=ActionRepresentation.ABSOLUTE,
                type=ActionType.NON_EEF,
                format=ActionFormat.DEFAULT,
            ),
        ],
    ),
    "language": ModalityConfig(
        delta_indices=[0],
        modality_keys=["annotation.human.task_description"],
    ),
}

register_modality_config(kinova_config, embodiment_tag=EmbodimentTag.NEW_EMBODIMENT)
