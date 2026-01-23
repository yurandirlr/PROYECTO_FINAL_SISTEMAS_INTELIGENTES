"""
train_model.py
-----------------

This script is part of the Genesys Connection thesis project demonstrating
how a machine‑learning pipeline can be built to detect faults in a wireless
network using a decision tree classifier.  The script performs the
following steps:

1. Loads a synthetic dataset of network metrics and their associated
   fault labels from ``../data/dataset.csv``.
2. Performs basic exploratory data analysis (EDA) by computing summary
   statistics, checking for missing values, and plotting the distribution
   of key features.
3. Encodes the categorical labels to numerical values suitable for
   scikit‑learn.
4. Splits the dataset into training and test subsets.
5. Trains a ``DecisionTreeClassifier`` using a simple configuration.
6. Evaluates the model on the test set by computing the confusion
   matrix, accuracy, precision, recall and F1 score.
7. Persists the trained model to disk so that it can be reused later.

Running this script will produce several output files in the ``images``
directory:

* ``feature_histograms.png`` – histograms showing the distribution of each
  numeric feature.
* ``correlation_matrix.png`` – a heatmap visualising correlations between
  variables.

In addition a metrics report is saved as ``model_metrics.txt`` in the
repository root.  The trained model is stored as ``decision_tree_model.joblib``.

Usage::

    python train_model.py

Dependencies::

    pandas, numpy, matplotlib, seaborn, scikit-learn, joblib

"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
from joblib import dump


def load_data(csv_path: str) -> pd.DataFrame:
    """Load the dataset from a CSV file."""
    data = pd.read_csv(csv_path)
    return data


def perform_eda(data: pd.DataFrame, images_dir: str) -> None:
    """Perform simple exploratory data analysis and save plots.

    Args:
        data: The DataFrame containing network metrics and the target label.
        images_dir: Path to directory where plots will be saved.
    """
    os.makedirs(images_dir, exist_ok=True)

    # Histograms for each numeric feature
    numeric_cols = data.select_dtypes(include=[np.number]).columns
    # Create histogram plots without using seaborn's kde functionality
    # because certain pandas versions remove mode.use_inf_as_null option
    fig, axes = plt.subplots(len(numeric_cols), 1, figsize=(8, 3 * len(numeric_cols)))
    # Ensure axes is iterable even for a single subplot
    if not isinstance(axes, (list, np.ndarray)):
        axes = [axes]
    for idx, col in enumerate(numeric_cols):
        ax = axes[idx]
        ax.hist(data[col].dropna(), bins=30, color='steelblue', edgecolor='black', alpha=0.7)
        ax.set_title(f'Distribución de {col}')
        ax.set_xlabel(col)
        ax.set_ylabel('Frecuencia')
    plt.tight_layout()
    hist_path = os.path.join(images_dir, 'feature_histograms.png')
    plt.savefig(hist_path)
    plt.close(fig)

    # Correlation heatmap
    corr = data[numeric_cols].corr()
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap='coolwarm', ax=ax)
    ax.set_title('Matriz de Correlación')
    plt.tight_layout()
    corr_path = os.path.join(images_dir, 'correlation_matrix.png')
    plt.savefig(corr_path)
    plt.close(fig)

    print(f"EDA completed. Plots saved to {images_dir}.")


def train_decision_tree(data: pd.DataFrame) -> tuple[DecisionTreeClassifier, dict]:
    """Train a decision tree classifier and evaluate it.

    Args:
        data: The DataFrame containing features and labels.

    Returns:
        A tuple with the trained classifier and a dictionary containing
        evaluation metrics.
    """
    # Separate features and labels
    X = data.drop(columns=['fault_type'])
    y = data['fault_type']

    # Encode labels
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )

    # Create and train the decision tree classifier
    clf = DecisionTreeClassifier(random_state=42)
    clf.fit(X_train, y_train)

    # Make predictions on the test set
    y_pred = clf.predict(X_test)

    # Evaluate performance
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred, average='weighted', zero_division=0),
        'recall': recall_score(y_test, y_pred, average='weighted', zero_division=0),
        'f1_score': f1_score(y_test, y_pred, average='weighted', zero_division=0),
        'confusion_matrix': confusion_matrix(y_test, y_pred).tolist(),
        'classes': label_encoder.classes_.tolist(),
    }

    # Store the label encoder inside the classifier for later use
    clf.label_encoder = label_encoder

    return clf, metrics


def save_model(model: DecisionTreeClassifier, metrics: dict, output_dir: str) -> None:
    """Persist the trained model and metrics to disk.

    Args:
        model: The trained DecisionTreeClassifier.
        metrics: A dictionary of evaluation metrics.
        output_dir: Directory where artifacts will be saved.
    """
    os.makedirs(output_dir, exist_ok=True)
    # Save the model
    model_path = os.path.join(output_dir, 'decision_tree_model.joblib')
    dump(model, model_path)

    # Save metrics to a text file
    metrics_path = os.path.join(output_dir, 'model_metrics.txt')
    with open(metrics_path, 'w', encoding='utf-8') as f:
        f.write('Evaluación del modelo de árbol de decisión\n')
        f.write(f"Exactitud (Accuracy): {metrics['accuracy']:.4f}\n")
        f.write(f"Precisión (Precision): {metrics['precision']:.4f}\n")
        f.write(f"Sensibilidad (Recall): {metrics['recall']:.4f}\n")
        f.write(f"F1-Score: {metrics['f1_score']:.4f}\n")
        f.write('Matriz de confusión (por clases):\n')
        # Write confusion matrix with class names
        classes = metrics['classes']
        cm = metrics['confusion_matrix']
        f.write('\t' + '\t'.join(classes) + '\n')
        for idx, row in enumerate(cm):
            f.write(f"{classes[idx]}\t" + '\t'.join(str(x) for x in row) + '\n')

    print(f"Model and metrics saved to {output_dir}.")


def main():
    # Paths
    data_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'dataset.csv')
    images_dir = os.path.join(os.path.dirname(__file__), '..', 'images')
    output_dir = os.path.join(os.path.dirname(__file__), '..')

    # Load the data
    df = load_data(os.path.abspath(data_path))

    # Perform EDA and save plots
    perform_eda(df, images_dir)

    # Train decision tree and evaluate
    model, metrics = train_decision_tree(df)

    # Save model and metrics
    save_model(model, metrics, output_dir)

    # Print metrics to console for quick overview
    for k, v in metrics.items():
        if k != 'confusion_matrix' and k != 'classes':
            print(f"{k.capitalize()}: {v:.4f}")


if __name__ == '__main__':
    main()