from dataclasses import dataclass


@dataclass(frozen=True)
class SpeedClass:
    name: str
    label: str
    min_kmh: float
    max_kmh: float


# Internal folder/model class names use underscores. The labels are what should
# be shown to a user.
SPEED_CLASSES = [
    SpeedClass("stationary", "stationary", 0.0, 0.0),
    SpeedClass("very_low", "very low", 1.0, 5.0),
    SpeedClass("low", "low", 5.0, 15.0),
    SpeedClass("medium", "medium", 15.0, 30.0),
    SpeedClass("high", "high", 30.0, 60.0),
    SpeedClass("very_high", "very high", 60.0, 120.0),
]

SPEED_CLASS_NAMES = [speed_class.name for speed_class in SPEED_CLASSES]
SPEED_CLASS_LABELS = {
    speed_class.name: speed_class.label for speed_class in SPEED_CLASSES
}

IMG_SIZE = (128, 128)
MODEL_FILENAME = "lora_speed_cnn.keras"
CLASS_METADATA_FILENAME = "lora_speed_class_metadata.json"
