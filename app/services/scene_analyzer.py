from collections import Counter

class SceneAnalyzer:
    @staticmethod
    def analyze(detections: list[dict]) -> dict:
        if not detections:
            return {"total_objects": 0, "objects": [],
                    "description": "No objects were confidently localized by the enabled models."}
        counts = Counter(x["label"] for x in detections)
        summary = ", ".join(f"{n} {label}" for label, n in counts.items())
        return {"total_objects": len(detections), "objects": list(counts),
                "description": f"Detected {summary}."}
