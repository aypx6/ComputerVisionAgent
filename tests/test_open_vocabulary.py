from app.services.detection_merger import deduplicate

def det(label, score, box):
    return {"label": label, "confidence": score,
            "bounding_box": {"x1":box[0],"y1":box[1],"x2":box[2],"y2":box[3]}}

def test_same_label_duplicates_are_merged():
    result = deduplicate([det("Wooden table",.8,[0,0,100,100]),
                          det("wooden-table",.7,[4,4,96,96])])
    assert len(result) == 1
    # Weighted Boxes Fusion blends overlapping coordinates toward higher confidence.
    assert 0.0 < result[0]["bounding_box"]["x1"] < 4.0
    assert 96.0 < result[0]["bounding_box"]["x2"] < 100.0

def test_different_labels_are_not_merged():
    result = deduplicate([det("person",.8,[0,0,100,100]),
                          det("shirt",.7,[5,5,95,95])])
    assert len(result) == 2

def test_separate_instances_are_kept():
    result = deduplicate([det("chair",.8,[0,0,50,50]),
                          det("chair",.7,[100,100,150,150])])
    assert len(result) == 2


def test_florence_proposal_without_calibrated_score_is_supported():
    from app.schemas.detection import VisionResponse
    payload = {
        "success": True,
        "inference_mode": "local",
        "models_used": ["Florence-2"],
        "detections": [{
            "class_id": 0,
            "label": "lamp",
            "description": "lamp",
            "confidence": None,
            "bounding_box": {"x1": 1, "y1": 2, "x2": 30, "y2": 40},
            "source": "florence2"
        }],
        "scene": {"total_objects": 1, "objects": ["lamp"], "description": "Detected 1 lamp."},
        "warnings": []
    }
    parsed = VisionResponse.model_validate(payload)
    assert parsed.detections[0].confidence is None
