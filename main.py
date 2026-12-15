
# ============================================================
# PPE RECOGNITION USING CONVOLUTIONAL NEURAL NETWORK
# TensorFlow Keras
# ============================================================

# STEP 1 - IMPORT LIBRARIES

import os
import random
import json
import yaml
import cv2
import kagglehub
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from pathlib import Path
from tensorflow import keras
from tensorflow.keras import layers

from sklearn.metrics import (
    classification_report,
    multilabel_confusion_matrix,
    accuracy_score,
    f1_score,
    ConfusionMatrixDisplay
)


# ============================================================
# STEP 2 - CONFIGURATION
# ============================================================

IMAGE_SIZE = 96
EPOCHS = int(os.environ.get("PPE_EPOCHS", "30"))
SEED = 42

PPE_CLASSES = [
    "Hardhat",
    "Mask",
    "Safety Vest"
]

random.seed(SEED)
np.random.seed(SEED)
tf.keras.utils.set_random_seed(SEED)

BASE_DIR = Path(__file__).resolve().parent

OUTPUT_DIR = Path(os.environ.get("PPE_OUTPUT_DIR", BASE_DIR / "outputs")).resolve()
MODEL_DIR = OUTPUT_DIR / "models"
GRAPH_DIR = OUTPUT_DIR / "graphs"
RESULT_DIR = OUTPUT_DIR / "results"

for directory in [
    MODEL_DIR,
    GRAPH_DIR,
    RESULT_DIR
]:
    directory.mkdir(
        parents=True,
        exist_ok=True
    )

print("TensorFlow Version:", tf.__version__)

print(
    "Available GPUs:",
    tf.config.list_physical_devices("GPU")
)


# ============================================================
# STEP 3 - DOWNLOAD KAGGLE DATASET
# ============================================================

dataset_override = os.environ.get("PPE_DATASET_ROOT")
DATASET_PATH = Path(dataset_override).expanduser().resolve() if dataset_override else BASE_DIR / "data"
LOCAL_LAYOUT = (DATASET_PATH / "images" / "train").is_dir() and (
    DATASET_PATH / "labels" / "train"
).is_dir()

if LOCAL_LAYOUT:
    # IDs verified against annotated crops from this local dataset.
    PERSON_ID = 6
    PPE_CLASSES = ["Hardhat", "Safety Vest"]
    PPE_MAPPING = [(0, 7), (2, 5)]
    print("Local dataset:", DATASET_PATH)
else:
    if dataset_override:
        download_root = Path(dataset_override).expanduser().resolve()
    else:
        download_root = Path(kagglehub.dataset_download(
            "snehilsanyal/construction-site-safety-image-dataset-roboflow/versions/3"
        ))

    # Version 3 stores the splits under css-data and its class list elsewhere.
    dataset_candidates = (download_root / "css-data", download_root)
    DATASET_PATH = next(
        (
            candidate for candidate in dataset_candidates
            if all(
                (candidate / split / kind).is_dir()
                for split in ("train", "test")
                for kind in ("images", "labels")
            )
        ),
        None,
    )
    if DATASET_PATH is None:
        raise FileNotFoundError(f"Unable to locate PPE dataset splits under {download_root}")

    yaml_candidates = (
        DATASET_PATH / "data.yaml",
        download_root / "results_yolov8n_100e" / "kaggle" / "working" / "ppe_data.yaml",
    )
    YAML_PATH = next((path for path in yaml_candidates if path.is_file()), None)
    if YAML_PATH is None:
        raise FileNotFoundError(f"Unable to locate PPE class metadata under {download_root}")

    print("Dataset Location:", DATASET_PATH)


    # ============================================================
    # STEP 4 - READ DATASET CONFIGURATION
    # ============================================================

    with open(YAML_PATH, "r") as file:
        config = yaml.safe_load(file)

    raw_names = config["names"]

    if isinstance(raw_names, list):

        CLASS_NAMES = {
            i: name
            for i, name in enumerate(raw_names)
        }

    else:

        CLASS_NAMES = {
            int(i): name
            for i, name in raw_names.items()
        }

    print("\nDataset Classes:")

    for class_id, class_name in CLASS_NAMES.items():

        print(class_id, class_name)


    def canonical_name(name):

        return "".join(
            c for c in name.lower()
            if c.isalnum()
        )


    class_lookup = {
        canonical_name(name): class_id
        for class_id, name in CLASS_NAMES.items()
    }

    PERSON_ID = class_lookup["person"]

    # Positive and negative class IDs for each PPE

    PPE_MAPPING = [

        (
            class_lookup["hardhat"],
            class_lookup["nohardhat"]
        ),

        (
            class_lookup["mask"],
            class_lookup["nomask"]
        ),

        (
            class_lookup["safetyvest"],
            class_lookup["nosafetyvest"]
        )

    ]


# ============================================================
# STEP 5 - READ YOLO ANNOTATIONS
# ============================================================

def read_annotations(label_path):

    annotations = []

    if not label_path.exists():
        return annotations

    with open(label_path, "r") as file:

        for line in file:

            values = line.strip().split()

            if len(values) != 5:
                continue

            class_id = int(values[0])

            x_center = float(values[1])
            y_center = float(values[2])

            width = float(values[3])
            height = float(values[4])

            if width <= 0 or height <= 0:
                continue

            x1 = x_center - width / 2
            y1 = y_center - height / 2

            x2 = x_center + width / 2
            y2 = y_center + height / 2

            annotations.append({
                "class_id": class_id,
                "box": (
                    max(0, x1),
                    max(0, y1),
                    min(1, x2),
                    min(1, y2)
                )
            })

    return annotations


# ============================================================
# STEP 6 - ASSOCIATE PPE WITH INDIVIDUAL WORKERS
# ============================================================

def intersection_ratio(object_box, person_box):

    ox1, oy1, ox2, oy2 = object_box
    px1, py1, px2, py2 = person_box

    x1 = max(ox1, px1)
    y1 = max(oy1, py1)

    x2 = min(ox2, px2)
    y2 = min(oy2, py2)

    intersection = (
        max(0, x2 - x1)
        * max(0, y2 - y1)
    )

    object_area = (
        max(0, ox2 - ox1)
        * max(0, oy2 - oy1)
    )

    if object_area == 0:
        return 0

    return intersection / object_area


def associate_ppe(persons, annotations):

    assigned = [
        set() for _ in persons
    ]

    relevant_ids = {
        class_id
        for pair in PPE_MAPPING
        for class_id in pair
    }

    for item in annotations:

        if item["class_id"] not in relevant_ids:
            continue

        scores = [

            intersection_ratio(
                item["box"],
                person["box"]
            )

            for person in persons
        ]

        if not scores:
            continue

        ranked = np.argsort(scores)[::-1]

        best_index = ranked[0]
        best_score = scores[best_index]

        if best_score < 0.60:
            continue

        # Reject ambiguous assignments when workers overlap

        if len(ranked) > 1:

            second_score = scores[ranked[1]]

            if best_score - second_score < 0.15:
                continue

        assigned[best_index].add(
            item["class_id"]
        )

    return assigned


# ============================================================
# STEP 7 - GENERATE WORKER LEVEL LABELS
# ============================================================

def generate_labels(assigned_classes):

    labels = []

    for positive_id, negative_id in PPE_MAPPING:

        has_positive = (
            positive_id in assigned_classes
        )

        has_negative = (
            negative_id in assigned_classes
        )

        if has_positive and not has_negative:

            labels.append(1)

        elif has_negative and not has_positive:

            labels.append(0)

        else:

            # Unknown or conflicting annotation
            labels.append(-1)

    return labels


# ============================================================
# STEP 8 - IMAGE PREPROCESSING
# ============================================================

def preprocess_image(image):

    image = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    image = cv2.resize(
        image,
        (IMAGE_SIZE, IMAGE_SIZE)
    )

    # Normalization will be performed inside the CNN.

    return image


# ============================================================
# STEP 9 - LOAD AND PREPARE DATASET
# ============================================================

def find_holdout_near_matches(validation_split):
    # Compare 64-bit difference hashes in split order. Keep training intact.
    earlier_hashes = set()
    excluded = {}
    for split in ("train", validation_split, "test"):
        current_hashes = set()
        excluded[split] = set()
        for path in sorted((DATASET_PATH / "images" / split).iterdir()):
            if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if image is None:
                continue
            small = cv2.resize(image, (9, 8), interpolation=cv2.INTER_AREA)
            differences = small[:, 1:] > small[:, :-1]
            image_hash = int.from_bytes(np.packbits(differences).tobytes(), "big")
            if any((image_hash ^ other).bit_count() <= 4 for other in earlier_hashes):
                excluded[split].add(path.name)
            current_hashes.add(image_hash)
        earlier_hashes.update(current_hashes)
        print(f"{split} near-identical images excluded: {len(excluded[split])}")
    return excluded


def load_dataset(split, excluded_images=()):

    split_dir = DATASET_PATH / split

    if LOCAL_LAYOUT:
        image_dir = DATASET_PATH / "images" / split
        label_dir = DATASET_PATH / "labels" / split
    else:
        image_dir = split_dir / "images"
        label_dir = split_dir / "labels"

    images = []
    labels = []

    skipped = 0

    print(f"\nProcessing {split} dataset...")

    image_files = sorted([

        file for file in image_dir.iterdir()

        if file.name not in excluded_images and file.suffix.lower() in [
            ".jpg",
            ".jpeg",
            ".png"
        ]

    ])

    for image_path in image_files:

        label_path = (
            label_dir
            / f"{image_path.stem}.txt"
        )

        image = cv2.imread(str(image_path))

        if image is None:
            skipped += 1
            continue

        annotations = read_annotations(
            label_path
        )

        persons = [

            item for item in annotations

            if item["class_id"] == PERSON_ID

        ]

        assignments = associate_ppe(
            persons,
            annotations
        )

        height, width = image.shape[:2]

        for person, assigned in zip(
            persons,
            assignments
        ):

            ppe_labels = generate_labels(
                assigned
            )

            # Skip ambiguous or incomplete labels.
            # Missing annotations are not treated as absence.

            if -1 in ppe_labels:

                skipped += 1
                continue

            x1, y1, x2, y2 = person["box"]

            x1 = int(x1 * width)
            x2 = int(x2 * width)

            y1 = int(y1 * height)
            y2 = int(y2 * height)

            if x2 - x1 < 20 or y2 - y1 < 20:

                skipped += 1
                continue

            cropped_image = image[
                y1:y2,
                x1:x2
            ]

            if cropped_image.size == 0:
                continue

            processed_image = preprocess_image(
                cropped_image
            )

            images.append(processed_image)
            labels.append(ppe_labels)

    if not images:

        raise ValueError(
            f"No usable worker images in {split}. "
            "Inspect annotation quality and coverage."
        )

    X = np.asarray(
        images,
        dtype=np.uint8
    )

    y = np.asarray(
        labels,
        dtype=np.float32
    )

    print(f"{split} worker samples:", len(X))
    print("Skipped samples:", skipped)

    return X, y


# Use original dataset splits

validation_split = (
    "valid"
    if ((DATASET_PATH / "images" if LOCAL_LAYOUT else DATASET_PATH) / "valid").is_dir()
    else "val"
)

excluded_images = find_holdout_near_matches(validation_split) if LOCAL_LAYOUT else {}
X_train, y_train = load_dataset("train")
X_val, y_val = load_dataset(validation_split, excluded_images.get(validation_split, ()))
X_test, y_test = load_dataset("test", excluded_images.get("test", ()))

print("\nDataset Shapes:")

print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Testing:", X_test.shape)


# ============================================================
# STEP 10 - DATASET STATISTICS
# ============================================================

statistics = []

for name, labels in [

    ("Training", y_train),
    ("Validation", y_val),
    ("Testing", y_test)

]:

    for index, ppe in enumerate(PPE_CLASSES):

        present = int(
            np.sum(labels[:, index] == 1)
        )

        absent = int(
            np.sum(labels[:, index] == 0)
        )

        statistics.append({
            "Dataset": name,
            "PPE": ppe,
            "Present": present,
            "Absent": absent
        })

statistics_df = pd.DataFrame(statistics)

print("\nDataset Distribution:")

print(statistics_df.to_string(index=False))

statistics_df.to_csv(
    RESULT_DIR / "dataset_statistics.csv",
    index=False
)

# Check that both binary classes exist in training data.

for index, ppe in enumerate(PPE_CLASSES):

    if len(np.unique(y_train[:, index])) < 2:

        raise ValueError(
            f"Training data lacks positive or "
            f"negative examples for {ppe}."
        )


# ============================================================
# STEP 11 - VISUALIZE CLASS DISTRIBUTION
# ============================================================

train_statistics = statistics_df[
    statistics_df["Dataset"] == "Training"
]

train_statistics.set_index("PPE")[
    ["Present", "Absent"]
].plot(
    kind="bar",
    figsize=(10, 6)
)

plt.title("Training Dataset Distribution")
plt.ylabel("Number of Workers")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    GRAPH_DIR / "class_distribution.png"
)

plt.close()


# ============================================================
# STEP 12 - VISUALIZE SAMPLE IMAGES
# ============================================================

plt.figure(figsize=(12, 10))

sample_count = min(9, len(X_train))

sample_indices = random.sample(
    range(len(X_train)),
    sample_count
)

for i, index in enumerate(sample_indices):

    plt.subplot(3, 3, i + 1)

    plt.imshow(X_train[index])

    present_ppe = [

        PPE_CLASSES[j]

        for j in range(len(PPE_CLASSES))

        if y_train[index][j] == 1

    ]

    title = (
        ", ".join(present_ppe)
        if present_ppe
        else "No PPE Present"
    )

    plt.title(title, fontsize=9)
    plt.axis("off")

plt.tight_layout()

plt.savefig(
    GRAPH_DIR / "sample_images.png"
)

plt.close()


# ============================================================
# STEP 13 - DATA AUGMENTATION
# ============================================================

def create_augmentation():

    return keras.Sequential([

        layers.RandomFlip(
            "horizontal"
        ),

        layers.RandomRotation(
            0.025
        ),

        layers.RandomContrast(
            0.15
        ),

        layers.RandomBrightness(
            0.10,
            value_range=(0, 255)
        )

    ], name="data_augmentation")


augmentation = create_augmentation()

plt.figure(figsize=(12, 10))

sample = X_train[0]

for i in range(9):

    augmented = augmentation(
        tf.expand_dims(sample, axis=0),
        training=True
    )

    augmented = np.clip(
        augmented[0].numpy(),
        0,
        255
    ).astype(np.uint8)

    plt.subplot(3, 3, i + 1)

    plt.imshow(augmented)
    plt.axis("off")

plt.tight_layout()

plt.savefig(
    GRAPH_DIR / "augmented_images.png"
)

plt.close()


# ============================================================
# STEP 14 - BUILD CNN ARCHITECTURE
# ============================================================

def build_model(
    learning_rate=0.001,
    dropout_rate=0.3
):

    model = keras.Sequential([

        layers.Input(
            shape=(
                IMAGE_SIZE,
                IMAGE_SIZE,
                3
            )
        ),

        # Augmentation is active only during training

        create_augmentation(),

        # Normalize pixels between 0 and 1

        layers.Rescaling(1.0 / 255),

        # Convolution Block 1

        layers.Conv2D(
            16,
            (3, 3),
            padding="same",
            activation="relu"
        ),

        layers.BatchNormalization(momentum=0.9),

        layers.MaxPooling2D(
            (2, 2)
        ),

        # Convolution Block 2

        layers.Conv2D(
            24,
            (3, 3),
            padding="same",
            activation="relu"
        ),

        layers.BatchNormalization(momentum=0.9),

        layers.MaxPooling2D(
            (2, 2)
        ),

        # Convolution Block 3

        layers.Conv2D(
            48,
            (3, 3),
            padding="same",
            activation="relu"
        ),

        layers.BatchNormalization(momentum=0.9),

        layers.MaxPooling2D(
            (2, 2)
        ),

        # Convolution Block 4

        layers.Conv2D(
            96,
            (3, 3),
            padding="same",
            activation="relu"
        ),

        layers.BatchNormalization(momentum=0.9),

        layers.MaxPooling2D(
            (2, 2)
        ),

        # Feature extraction

        layers.GlobalAveragePooling2D(),

        # Classification

        layers.Dense(
            128,
            activation="relu"
        ),

        layers.Dropout(
            dropout_rate
        ),

        # Independent PPE predictions

        layers.Dense(
            len(PPE_CLASSES),
            activation="sigmoid"
        )

    ])

    model.compile(

        optimizer=keras.optimizers.Adam(
            learning_rate=learning_rate
        ),

        loss="binary_crossentropy",

        metrics=[
            keras.metrics.AUC(name="pr_auc", curve="PR", multi_label=True, num_labels=len(PPE_CLASSES)),

            keras.metrics.BinaryAccuracy(
                name="accuracy"
            ),

            keras.metrics.Precision(
                name="precision"
            ),

            keras.metrics.Recall(
                name="recall"
            )

        ]

    )

    return model


# ============================================================
# STEP 15 - DISPLAY CNN ARCHITECTURE
# ============================================================

model = build_model()

model.summary()

with open(
    RESULT_DIR / "model_summary.txt",
    "w",
    encoding="utf-8"
) as file:

    model.summary(
        print_fn=lambda line: file.write(
            line + "\n"
        )
    )

try:

    keras.utils.plot_model(

        model,

        to_file=str(
            GRAPH_DIR / "model_architecture.png"
        ),

        show_shapes=True,

        show_layer_names=True

    )

except Exception as error:

    print(
        "Architecture plotting unavailable:",
        error
    )

    print(
        "Text model summary has been saved."
    )


# ============================================================
# STEP 16 - HYPERPARAMETER CONFIGURATIONS
# ============================================================

experiments = [

    {

        "name": "Experiment_1",

        "learning_rate": 0.001,

        "batch_size": 32,

        "dropout": 0.3

    },

    {

        "name": "Experiment_2",

        "learning_rate": 0.0001,

        "batch_size": 32,

        "dropout": 0.3

    },

    {

        "name": "Experiment_3",

        "learning_rate": 0.0005,

        "batch_size": 16,

        "dropout": 0.5

    }

]

experiment_results = []


# ============================================================
# STEP 17 - TRAIN ALL THREE MODELS
# ============================================================

for experiment in experiments:

    name = experiment["name"]

    print("\n" + "=" * 60)

    print("Starting:", name)

    print(experiment)

    print("=" * 60)

    keras.backend.clear_session()

    tf.keras.utils.set_random_seed(SEED)

    model = build_model(

        learning_rate=experiment[
            "learning_rate"
        ],

        dropout_rate=experiment[
            "dropout"
        ]

    )

    checkpoint_path = (
        MODEL_DIR / f"{name}.keras"
    )

    callbacks = [

        keras.callbacks.EarlyStopping(

            monitor="val_pr_auc",
            mode="max",

            patience=5,

            restore_best_weights=True

        ),

        keras.callbacks.ModelCheckpoint(

            filepath=str(checkpoint_path),

            monitor="val_pr_auc",
            mode="max",

            save_best_only=True

        ),

        keras.callbacks.CSVLogger(

            str(
                RESULT_DIR
                / f"{name}_history.csv"
            )

        )

    ]

    history = model.fit(

        X_train,

        y_train,

        validation_data=(
            X_val,
            y_val
        ),

        epochs=EPOCHS,

        batch_size=experiment[
            "batch_size"
        ],

        callbacks=callbacks,

        verbose=1

    )

    # Reload the best checkpoint from this experiment.

    model = keras.models.load_model(
        checkpoint_path
    )

    validation_metrics = model.evaluate(

        X_val,

        y_val,

        verbose=0,

        return_dict=True

    )

    val_probabilities = model.predict(
        X_val,
        verbose=0
    )

    candidate_thresholds = np.arange(0.10, 0.91, 0.025)
    threshold = float(max(
        candidate_thresholds,
        key=lambda candidate: (
            f1_score(y_val, val_probabilities >= candidate, average="macro", zero_division=0),
            -abs(candidate - 0.5),
        ),
    ))
    val_predictions = (val_probabilities >= threshold).astype(int)

    validation_f1 = f1_score(

        y_val.astype(int),

        val_predictions,

        average="macro",

        zero_division=0

    )

    experiment_results.append({

        "Experiment": name,

        "Learning Rate": experiment[
            "learning_rate"
        ],

        "Batch Size": experiment[
            "batch_size"
        ],

        "Dropout": experiment[
            "dropout"
        ],

        "Epochs Completed": len(
            history.history["loss"]
        ),

        "Validation Accuracy":
            validation_metrics["accuracy"],

        "Validation Loss":
            validation_metrics["loss"],

        "Threshold": threshold,
        "Validation F1":
            validation_f1

    })


    # ========================================================
    # STEP 18 - ACCURACY GRAPH
    # ========================================================

    epochs_range = range(
        1,
        len(history.history["loss"]) + 1
    )

    plt.figure(figsize=(10, 6))

    plt.plot(

        epochs_range,

        history.history["accuracy"],

        label="Training Accuracy"

    )

    plt.plot(

        epochs_range,

        history.history["val_accuracy"],

        label="Validation Accuracy"

    )

    plt.title(
        f"{name} - Model Accuracy"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Binary Accuracy")
    plt.legend()
    plt.grid()

    plt.savefig(

        GRAPH_DIR
        / f"{name}_accuracy.png"

    )

    plt.close()


    # ========================================================
    # STEP 19 - LOSS GRAPH
    # ========================================================

    plt.figure(figsize=(10, 6))

    plt.plot(

        epochs_range,

        history.history["loss"],

        label="Training Loss"

    )

    plt.plot(

        epochs_range,

        history.history["val_loss"],

        label="Validation Loss"

    )

    plt.title(
        f"{name} - Model Loss"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid()

    plt.savefig(

        GRAPH_DIR
        / f"{name}_loss.png"

    )

    plt.close()


# ============================================================
# STEP 20 - COMPARE HYPERPARAMETER EXPERIMENTS
# ============================================================

results_df = pd.DataFrame(
    experiment_results
)

results_df.to_csv(

    RESULT_DIR / "experiment_results.csv",

    index=False

)

print("\nHyperparameter Results:")

print(
    results_df.to_string(index=False)
)

best_result = results_df.sort_values(

    by=[
        "Validation F1",
        "Validation Loss"
    ],

    ascending=[
        False,
        True
    ]

).iloc[0]

best_experiment = best_result[
    "Experiment"
]

print(
    "\nBest Model:",
    best_experiment
)

best_model = keras.models.load_model(

    MODEL_DIR
    / f"{best_experiment}.keras"

)

threshold = float(best_result["Threshold"])

best_model.save(

    MODEL_DIR
    / "PPE_Final_Model.keras"

)

with open(
    MODEL_DIR / "model_config.json",
    "w"
) as file:

    json.dump({

        "image_size": IMAGE_SIZE,

        "classes": PPE_CLASSES,

        "threshold": threshold,

        "best_experiment": best_experiment

    }, file, indent=4)


# ============================================================
# STEP 21 - TEST MODEL ON UNSEEN DATA
# ============================================================

print("\nEvaluating Final Model...")

test_metrics = best_model.evaluate(

    X_test,

    y_test,

    verbose=1,

    return_dict=True

)

print("\nTest Metrics:")

for metric, value in test_metrics.items():

    print(f"{metric}: {value:.4f}")

probabilities = best_model.predict(

    X_test,

    verbose=1

)

predictions = (
    probabilities >= threshold
).astype(int)

ground_truth = y_test.astype(int)


# ============================================================
# STEP 22 - CLASSIFICATION REPORT
# ============================================================

report = classification_report(

    ground_truth,

    predictions,

    target_names=PPE_CLASSES,

    zero_division=0

)

print("\nClassification Report:")

print(report)

exact_match_accuracy = accuracy_score(

    ground_truth,

    predictions

)

macro_f1 = f1_score(

    ground_truth,

    predictions,

    average="macro",

    zero_division=0

)

print(
    "Exact Match Accuracy:",
    exact_match_accuracy
)

print(
    "Macro F1 Score:",
    macro_f1
)

with open(

    RESULT_DIR
    / "classification_report.txt",

    "w"

) as file:

    file.write(report)

    file.write(
        f"\nTest metrics: {test_metrics}\n"
    )

    file.write(
        f"Exact Match Accuracy: "
        f"{exact_match_accuracy:.4f}\n"
    )

    file.write(
        f"Macro F1: {macro_f1:.4f}\n"
    )


# ============================================================
# STEP 23 - CONFUSION MATRICES
# ============================================================

confusion_matrices = (
    multilabel_confusion_matrix(

        ground_truth,

        predictions

    )
)

fig, axes = plt.subplots(

    1,

    len(PPE_CLASSES),

    figsize=(15, 5)

)

for i, class_name in enumerate(
    PPE_CLASSES
):

    display = ConfusionMatrixDisplay(

        confusion_matrix=(
            confusion_matrices[i]
        ),

        display_labels=[
            "Absent",
            "Present"
        ]

    )

    display.plot(

        ax=axes[i],

        cmap="Blues",

        colorbar=False

    )

    axes[i].set_title(class_name)

plt.tight_layout()

plt.savefig(

    GRAPH_DIR
    / "confusion_matrices.png"

)

plt.close()

# Generate class-specific performance metrics

performance_results = []

for i, class_name in enumerate(PPE_CLASSES):

    tn, fp, fn, tp = confusion_matrices[i].ravel()

    accuracy = (tp + tn) / (tp + tn + fp + fn)
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    performance_results.append({
        "PPE": class_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn
    })

performance_df = pd.DataFrame(performance_results)

print("\nClass-wise Performance:")
print(performance_df.round(4).to_string(index=False))

performance_df.to_csv(
    RESULT_DIR / "class_performance.csv",
    index=False
)

label_accuracy = np.mean(ground_truth == predictions)

print(f"Label Accuracy: {label_accuracy:.4f}")
print(f"Exact Match Accuracy: {exact_match_accuracy:.4f}")
print(f"Macro F1 Score: {macro_f1:.4f}")
print(f"Decision Threshold: {threshold:.4f}")
print(f"Test Samples: {len(X_test)}")

# ============================================================
# STEP 24 - VISUALIZE TEST PREDICTIONS
# ============================================================

def visualize_predictions(indices, filename, heading):

    if len(indices) == 0:
        print("No samples for:", heading)
        return

    fig = plt.figure(figsize=(15, 12))
    fig.suptitle(heading, fontsize=16)

    for position, index in enumerate(indices[:9]):

        ax = plt.subplot(3, 3, position + 1)

        actual = ground_truth[index]
        predicted = predictions[index]
        scores = probabilities[index]

        correct = np.array_equal(actual, predicted)

        lines = []

        for j, name in enumerate(PPE_CLASSES):

            actual_status = "Yes" if actual[j] else "No"
            predicted_status = "Yes" if predicted[j] else "No"

            lines.append(
                f"{name}: A={actual_status}, "
                f"P={predicted_status} ({scores[j]:.1%})"
            )

        ax.imshow(X_test[index])

        ax.text(
            0.02,
            0.98,
            "\n".join(lines),
            transform=ax.transAxes,
            fontsize=8,
            verticalalignment="top",
            color="white",
            bbox={
                "facecolor": "green" if correct else "red",
                "alpha": 0.8,
                "pad": 4
            }
        )

        ax.set_title(
            f"Sample {index} - "
            f"{'Correct' if correct else 'Incorrect'}"
        )

        ax.axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.95])

    plt.savefig(
        GRAPH_DIR / filename,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)


correct_indices = np.where(

    np.all(

        ground_truth == predictions,

        axis=1

    )

)[0]

incorrect_indices = np.where(

    np.any(

        ground_truth != predictions,

        axis=1

    )

)[0]

visualize_predictions(

    correct_indices,

    "correct_predictions.png",

    "Correct PPE Predictions"

)

visualize_predictions(

    incorrect_indices,

    "incorrect_predictions.png",

    "Incorrect PPE Predictions"

)


# ============================================================
# STEP 25 - SAVE INDIVIDUAL TEST RESULTS
# ============================================================

prediction_results = []

for i in range(len(X_test)):

    row = {
        "Sample": i
    }

    for j, name in enumerate(PPE_CLASSES):

        row[f"{name}_Actual"] = int(
            ground_truth[i][j]
        )

        row[f"{name}_Predicted"] = int(
            predictions[i][j]
        )

        row[f"{name}_Score"] = float(
            probabilities[i][j]
        )

    row["Correct"] = bool(

        np.array_equal(

            ground_truth[i],

            predictions[i]

        )

    )

    prediction_results.append(row)

pd.DataFrame(
    prediction_results
).to_csv(

    RESULT_DIR / "test_predictions.csv",

    index=False

)

# STEP 26 - MISCLASSIFICATION ANALYSIS

error_results = []

for i in incorrect_indices:

    for j, name in enumerate(PPE_CLASSES):

        actual = int(ground_truth[i][j])
        predicted = int(predictions[i][j])

        if actual == predicted:
            continue

        error_type = (
            "False Positive"
            if predicted == 1
            else "False Negative"
        )

        error_results.append({
            "Sample": int(i),
            "PPE": name,
            "Actual": actual,
            "Predicted": predicted,
            "Probability": float(probabilities[i][j]),
            "Threshold": threshold,
            "Error Type": error_type
        })

error_df = pd.DataFrame(
    error_results,
    columns=[
        "Sample", "PPE", "Actual", "Predicted",
        "Probability", "Threshold", "Error Type"
    ]
)

error_df.to_csv(
    RESULT_DIR / "misclassification_report.csv",
    index=False
)

print("\nMisclassification Analysis:")

if not error_df.empty:
    print(
        error_df.groupby(
            ["PPE", "Error Type"]
        ).size()
    )
else:
    print("No misclassifications found.")

    
print("\n" + "=" * 60)

print("PPE MODEL TRAINING COMPLETED")

print("=" * 60)

print("Best Experiment:", best_experiment)

print(
    "Final Model:",
    MODEL_DIR / "PPE_Final_Model.keras"
)

print("Correct Predictions:", len(correct_indices))

print("Incorrect Predictions:", len(incorrect_indices))

print("Output Directory:", OUTPUT_DIR)
