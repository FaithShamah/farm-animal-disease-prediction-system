from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, decode_predictions, preprocess_input


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "animal_disease_model.keras"
IMAGE_SIZE = (224, 224)
REJECTION_CONFIDENCE_THRESHOLD = 0.90
REJECTION_GAP_THRESHOLD = 0.25
REJECTION_ENTROPY_THRESHOLD = 1.30
SUPPORTED_FARM_KEYWORDS = {
    "cow",
    "ox",
    "calf",
    "goat",
    "ibex",
    "pig",
    "hog",
    "swine",
    "boar",
    "sheep",
    "lamb",
    "ewe",
    "ram",
}

CLASS_NAMES = [
	"Cow - Dermatophilosis",
	"Cow - Foot and Mouth Disease",
	"Cow - Healthy",
	"Cow - Lumpy Skin",
	"Cow - Mastitis",
	"Cow - Pediculosis",
	"Cow - Ringworm",
	"Goat - Abscesses",
	"Goat - Healthy",
	"Goat - Orf",
	"Goat - Pox disease",
	"Pig - Bacterial Erysipelas",
	"Pig - Bacterial greasy pig disease",
	"Pig - Environmental Dermatitis",
	"Pig - Fungal pityriasis rosea",
	"Pig - Fungal ringworm",
	"Pig - Healthy",
	"Pig - Parasitic mange",
	"Pig - Viral FMD",
	"Pig - Viral swinepox",
	"Pig - environmental sunburn",
]

DEFAULT_GUIDANCE = (
	"Isolate the animal, reduce contact with the herd, and contact a veterinarian for confirmation."
)

CARE_GUIDANCE = {
	"Healthy": "The model sees no clear disease sign. Keep monitoring the animal and maintain normal farm hygiene.",
	"FMD": "Treat this as urgent. Isolate the animal immediately and contact a veterinarian because foot-and-mouth disease spreads quickly.",
	"Ringworm": "This may be contagious. Separate the animal, clean the environment, and avoid direct contact until a vet checks it.",
	"Mange": "Check for parasites and skin irritation. Quarantine the animal and seek veterinary treatment.",
	"Mastitis": "For dairy animals, inspect the udder and milk quality. Contact a veterinarian promptly.",
	"Abscesses": "Inspect for swelling or wounds, keep the area clean, and request veterinary care if it worsens.",
	"Dermatitis": "Reduce exposure to irritants, improve bedding and housing hygiene, and watch for spreading lesions.",
	"Sunburn": "Move the animal to shade, reduce heat exposure, and protect vulnerable skin areas.",
	"greasy pig disease": "Improve housing cleanliness and separate affected animals to reduce spread.",
	"Erysipelas": "This can become serious quickly. Isolate the pig and seek veterinary support.",
	"Orf": "Handle with care because it can spread through contact. Clean equipment and monitor other animals.",
	"Pox": "Keep the animal isolated and disinfect shared surfaces while waiting for veterinary advice.",
}


@lru_cache(maxsize=1)
def load_model() -> tf.keras.Model:
	if not MODEL_PATH.exists():
		raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")

	return tf.keras.models.load_model(MODEL_PATH)


@lru_cache(maxsize=1)
def load_domain_model() -> tf.keras.Model | None:
	try:
		return MobileNetV2(weights="imagenet")
	except Exception:
		return None


def prepare_image(image: Image.Image) -> np.ndarray:
	rgb_image = image.convert("RGB").resize(IMAGE_SIZE)
	image_array = np.asarray(rgb_image, dtype=np.float32)
	image_array = preprocess_input(image_array)
	return np.expand_dims(image_array, axis=0)


def calculate_entropy(probabilities: np.ndarray) -> float:
	clipped = np.clip(probabilities, 1e-9, 1.0)
	return float(-np.sum(clipped * np.log(clipped)))


def looks_like_supported_farm_image(
    image: Image.Image,
) -> tuple[bool | None, str | None]:
    """
    Validate that the uploaded image appears to contain
    a supported livestock animal (cow, goat, pig).
    """

    domain_model = load_domain_model()

    if domain_model is None:
        return None, None

    prepared_image = prepare_image(image)

    predictions = domain_model.predict(
        prepared_image,
        verbose=0,
    )

    top_prediction = decode_predictions(
        predictions,
        top=1,
    )[0][0]

    _, label, score = top_prediction

    label_lower = label.lower().replace("_", " ")

    if (
        any(
            keyword in label_lower
            for keyword in SUPPORTED_FARM_KEYWORDS
        )
        and score >= 0.45
    ):
        return True, label

    return False, label

def build_guidance(label: str) -> str:
	for key, guidance in CARE_GUIDANCE.items():
		if key.lower() in label.lower():
			return guidance

	return DEFAULT_GUIDANCE

def predict_image(image: Image.Image) -> dict[str, Any]:
	model = load_model()
	prepared_image = prepare_image(image)
	probabilities = model.predict(prepared_image, verbose=0)[0]

	domain_supported, domain_label = looks_like_supported_farm_image(image)

	# Hard rejection for unsupported images
	if domain_supported is False:
		return {
			"label": "Unsupported Image",
			"confidence": 0.0,
			"confidence_gap": 0.0,
			"entropy": 0.0,
			"domain_supported": False,
			"domain_label": domain_label,
			"is_supported": False,
			"rejection_reason": (
				f"This looks more like '{domain_label}' "
				"than a supported farm animal. "
				"Please upload a clear cow, goat, or pig image."
			),
			"top_predictions": [],
			"guidance": "Upload a clear image of a cow, goat, or pig.",
		}

	ranked_indices = np.argsort(probabilities)[::-1]
	best_index = int(ranked_indices[0])
	second_best_index = int(ranked_indices[1]) if len(ranked_indices) > 1 else best_index

	best_confidence = float(probabilities[best_index])
	second_best_confidence = (
		float(probabilities[second_best_index])
		if second_best_index != best_index
		else 0.0
	)

	confidence_gap = best_confidence - second_best_confidence
	entropy = calculate_entropy(probabilities)

	soft_supported = (
		best_confidence >= REJECTION_CONFIDENCE_THRESHOLD
		and confidence_gap >= REJECTION_GAP_THRESHOLD
		and entropy <= REJECTION_ENTROPY_THRESHOLD
	)

	if domain_supported is None:
		is_supported = soft_supported
		rejection_reason = (
			None
			if is_supported
			else "This image is outside the model's reliable range or is too ambiguous to classify confidently."
		)

	else:
		is_supported = soft_supported
		rejection_reason = (
			None
			if is_supported
			else "This image is too ambiguous to classify confidently. Please upload a clearer photo of one supported animal."
		)

	top_predictions = [
		{
			"label": CLASS_NAMES[int(index)],
			"confidence": float(probabilities[int(index)]),
		}
		for index in ranked_indices[:3]
	]

	best_label = CLASS_NAMES[best_index]

	return {
		"label": best_label,
		"confidence": best_confidence,
		"confidence_gap": confidence_gap,
		"entropy": entropy,
		"domain_supported": domain_supported,
		"domain_label": domain_label,
		"is_supported": is_supported,
		"rejection_reason": rejection_reason,
		"top_predictions": top_predictions,
		"guidance": build_guidance(best_label),
	}