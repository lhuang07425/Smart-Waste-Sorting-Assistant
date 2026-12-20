"""Disposal rules shared by the API and the standalone TrashNet trainer."""

CATEGORY_MAP = {
    "cardboard": "recycle",
    "glass": "recycle",
    "metal": "recycle",
    "paper": "trash",
    "plastic": "recycle",
    "trash": "trash",
}

FALLBACK_CATEGORY = "recycle"
