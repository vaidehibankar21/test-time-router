MODEL_MAP = {
    0: "gemini-2.5-flash",   # Simple
    1: "gemini-2.5-flash",   # Medium (2.5-pro unavailable)
    2: "gemini-2.5-flash"    # Complex
}


def select_model(class_id: int) -> str:
    return MODEL_MAP.get(class_id, "gemini-2.5-flash")