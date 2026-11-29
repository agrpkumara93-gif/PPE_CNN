
# ============================================================
# PPE RECOGNITION - MODEL INFERENCE
# ============================================================

import argparse
import cv2
import numpy as np
import matplotlib.pyplot as plt

from inference import load_predictor, predict_image

# Read image path from command line

parser = argparse.ArgumentParser(

    description="PPE Recognition System"

)

parser.add_argument(

    "image",

    help="Path to an individual worker image"

)

args = parser.parse_args()


# ============================================================
# LOAD SAVED MODEL AND CONFIGURATION
# ============================================================

print("Loading PPE Model...")

model, config = load_predictor()

PPE_CLASSES = config["classes"]

THRESHOLD = config["threshold"]


# ============================================================
# LOAD AND PREPROCESS IMAGE
# ============================================================

image = cv2.imread(args.image)

if image is None:

    raise FileNotFoundError(

        f"Unable to read image: {args.image}"

    )

prediction = predict_image(image, model, config)
original_image = prediction["image_rgb"]
results = prediction["results"]
probabilities = np.array(
    [result["Probability"] for result in results]
)

print("\nPPE Prediction Results")

print("-" * 40)

for result in results:
    print(
        f"{result['PPE']}: "
        f"{result['Probability'] * 100:.2f}% "
        f"- {result['Status']}"
    )


# ============================================================
# POTENTIAL COMPLIANCE ASSESSMENT
# ============================================================

compliance_status = prediction["compliance_status"]
color = "green" if compliance_status == "All Required PPE Detected" else "red"

print("\n", compliance_status)

print("Human verification is required.")


# ============================================================
# VISUALIZE THE PREDICTION
# ============================================================

fig, axes = plt.subplots(

    1,

    2,

    figsize=(13, 6)

)

axes[0].imshow(original_image)

axes[0].axis("off")

axes[0].set_title(

    compliance_status,

    color=color,

    fontsize=11

)

scores = probabilities * 100

colors = [

    "green"

    if probability >= THRESHOLD

    else "red"

    for probability in probabilities

]

axes[1].barh(

    PPE_CLASSES,

    scores,

    color=colors

)

axes[1].axvline(

    THRESHOLD * 100,

    linestyle="--",

    color="black",

    label="Classification Threshold"

)

axes[1].set_xlim(0, 105)

axes[1].set_xlabel(

    "Predicted Presence Score (%)"

)

axes[1].set_title(

    "PPE Classification Results"

)

axes[1].legend()

for index, score in enumerate(scores):

    axes[1].text(

        score,

        index,

        f"{score:.1f}%",

        va="center"

    )

plt.tight_layout()

plt.show()
