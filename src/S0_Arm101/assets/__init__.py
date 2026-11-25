from pathlib import Path

S0_ARM101_ASSETS_DIR: Path = Path(__file__).resolve().parent / "data"

APPLE_USD: Path = (
    S0_ARM101_ASSETS_DIR / "Apple" / "sm_food_produce_apple_b01_01.usd"
)

TABLE_INSTANCEABLE_USD: Path = (
    S0_ARM101_ASSETS_DIR / "seattle_lab_table" / "table_instanceable.usd"
)

S0_ARM101_CAMERA_USD: Path = (
    S0_ARM101_ASSETS_DIR / "robot" / "so101_new_calib_camera" / "so101_new_calib_camera.usda"
)

BOWL_USD: Path = (
    S0_ARM101_ASSETS_DIR / "bowl" / "sm_kitchenware_bowl_c01_01.usd"
)

__all__ = [
    "S0_ARM101_ASSETS_DIR",
    "APPLE_USD",
    "TABLE_INSTANCEABLE_USD",
    "S0_ARM101_CAMERA_USD",
    "BOWL_USD",
]

def validate_assets() -> None:

    missing = []
    for name in __all__:
        value = globals()[name]
        if isinstance(value, Path) and value.suffix in {".usd", ".usda", ".usdc"}:
            if not value.exists():
                missing.append(f"  {name}: {value}")
    if missing:
        raise FileNotFoundError(
            "Missing S0_Arm101 assets:\n" + "\n".join(missing)
        )