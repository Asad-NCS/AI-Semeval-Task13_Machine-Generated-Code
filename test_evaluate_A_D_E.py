# test_evaluate_A_D_E.py
# ============================================================================
# PURPOSE: Train and evaluate ML models (A=LogisticRegression, D=NaiveBayes, E=RandomForest)
#          on validation set AND test dataset, saving results separately.
#          Reuses training/validation logic from train.py
# ============================================================================

import os
import time
import logging
import numpy as np
from sklearn.base import clone

# Import MODEL_REGISTRY and utilities from train.py
from train import MODEL_REGISTRY
from utils.preprocess import preprocess_tfidf, load_parquet, extract_xy, transform_texts
from utils.evaluate import evaluate_and_plot

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# ============================================================================
# FUNCTION: train_and_evaluate_model()
# PURPOSE: Train a model, evaluate on validation set (reusing train.py logic),
#          then evaluate on test set (new logic)
# ============================================================================
def train_and_evaluate_model(model_name, X_train, y_train, X_val, y_val, X_test, y_test, output_dir):
    """
    Train model, evaluate on validation set (reusing train.py pattern), 
    then evaluate on test set.
    
    Args:
        model_name: 'A', 'D', or 'E'
        X_train, y_train: Training data
        X_val, y_val: Validation data
        X_test, y_test: Test data
        output_dir: Directory to save results
    
    Saves:
        Validation: {model_name}_classification_report.json, {model_name}_confusion_matrix.pdf
        Test: {model_name}_test_classification_report.json, {model_name}_test_confusion_matrix.pdf
    """
    logger.info(f"\n{'='*70}")
    logger.info(f"TRAINING AND EVALUATING MODEL {model_name}")
    logger.info(f"{'='*70}")
    
    # ========================================================================
    # STEP 1: Get model from MODEL_REGISTRY and clone it (fresh instance)
    # ========================================================================
    if model_name not in MODEL_REGISTRY:
        raise ValueError(f"Model {model_name} not found in MODEL_REGISTRY")
    
    # Clone model to get a fresh instance (reusing from train.py)
    model = clone(MODEL_REGISTRY[model_name])
    logger.info(f"[Step 1] Using model from train.py MODEL_REGISTRY: {type(model).__name__}")
    
    # ========================================================================
    # STEP 2: Train model on training data (same as train.py)
    # ========================================================================
    logger.info(f"[Step 2] Training {model_name} on training data...")
    train_start = time.time()
    model.fit(X_train, y_train)  # Same training logic as train.py
    train_time = time.time() - train_start
    logger.info(f"   ✓ Training completed in {train_time/60:.2f} minutes")
    
    # ========================================================================
    # STEP 3: Evaluate on validation set (same as train.py)
    # ========================================================================
    logger.info(f"\n[Step 3] Evaluating {model_name} on validation set...")
    val_start = time.time()
    y_val_pred = model.predict(X_val)  # Same validation logic as train.py
    val_time = time.time() - val_start
    logger.info(f"   ✓ Validation prediction completed in {val_time:.2f} seconds")
    
    # Calculate and save validation results (same as train.py)
    num_labels = len(np.unique(np.concatenate((y_train, y_val))))
    val_f1 = evaluate_and_plot(
        y_val, 
        y_val_pred, 
        output_dir,
        num_labels=num_labels, 
        model_name=model_name  # Saves as A_classification_report.json, etc.
    )
    logger.info(f"   ✓ Validation Macro F1: {val_f1:.4f}")
    logger.info(f"   ✓ Saved: {model_name}_classification_report.json")
    logger.info(f"   ✓ Saved: plots/{model_name}_confusion_matrix.pdf")
    
    # ========================================================================
    # STEP 4: Evaluate on test set (NEW - not in train.py)
    # ========================================================================
    logger.info(f"\n[Step 4] Evaluating {model_name} on test set...")
    test_start = time.time()
    y_test_pred = model.predict(X_test)
    test_time = time.time() - test_start
    logger.info(f"   ✓ Test prediction completed in {test_time:.2f} seconds")
    
    # Calculate and save test results
    num_labels_test = len(np.unique(np.concatenate((y_train, y_test))))
    test_f1 = evaluate_and_plot(
        y_test, 
        y_test_pred, 
        output_dir,
        num_labels=num_labels_test, 
        model_name=f"{model_name}_test"  # Saves as A_test_classification_report.json, etc.
    )
    logger.info(f"   ✓ Test Macro F1: {test_f1:.4f}")
    logger.info(f"   ✓ Saved: {model_name}_test_classification_report.json")
    logger.info(f"   ✓ Saved: plots/{model_name}_test_confusion_matrix.pdf")
    
    total_time = time.time() - train_start
    logger.info(f"\n[Summary] Model {model_name} - Total time: {total_time/60:.2f} minutes")
    logger.info(f"   Validation F1: {val_f1:.4f} | Test F1: {test_f1:.4f}")
    
    return val_f1, test_f1

# ============================================================================
# MAIN FUNCTION
# ============================================================================
def main():
    # ========================================================================
    # SETUP: Define paths
    # ========================================================================
    logger.info("="*70)
    logger.info("TRAIN AND EVALUATE ML MODELS (A, D, E) ON VALIDATION AND TEST SETS")
    logger.info("Reusing training/validation logic from train.py")
    logger.info("="*70)
    
    # File paths
    train_path = "data/task_a_training_set_1.parquet"
    val_path = "data/task_a_validation_set.parquet"
    test_path = "data/task_a_test_set_sample.parquet"
    output_dir = "results"
    
    # Create output directories
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'plots'), exist_ok=True)
    
    # ========================================================================
    # STEP 1: Load and preprocess data (training + validation)
    # ========================================================================
    logger.info(f"\n[Data Loading] Loading training and validation data...")
    (X_train, y_train), (X_val, y_val), vectorizer = preprocess_tfidf(
        train_path, 
        val_path, 
        max_features=20000,
        save_dir="vectorizer"
    )
    logger.info(f"   ✓ Training samples: {X_train.shape[0]}")
    logger.info(f"   ✓ Validation samples: {X_val.shape[0]}")
    logger.info(f"   ✓ TF-IDF features: {X_train.shape[1]}")
    
    # ========================================================================
    # STEP 2: Load and transform test data using same vectorizer
    # ========================================================================
    logger.info(f"\n[Data Loading] Loading and transforming test data...")
    test_df = load_parquet(test_path)
    test_texts, test_labels = extract_xy(test_df)
    
    # Transform test data using the SAME vectorizer from training
    X_test = transform_texts(vectorizer, test_texts)
    y_test = np.array(test_labels)
    logger.info(f"   ✓ Test samples: {X_test.shape[0]}")
    
    # ========================================================================
    # STEP 3: Train and evaluate each model (A, D, E)
    # ========================================================================
    models_to_run = ['A', 'D', 'E']
    results = {}
    
    for model_name in models_to_run:
        try:
            # Train and evaluate (validation + test)
            # Reuses MODEL_REGISTRY and training logic from train.py
            val_f1, test_f1 = train_and_evaluate_model(
                model_name,
                X_train, y_train,
                X_val, y_val,
                X_test, y_test,
                output_dir
            )
            
            results[model_name] = {
                'val_f1': val_f1,
                'test_f1': test_f1
            }
            
        except Exception as e:
            logger.error(f"ERROR training/evaluating {model_name}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    # ========================================================================
    # SUMMARY
    # ========================================================================
    logger.info(f"\n{'='*70}")
    logger.info("ALL MODELS COMPLETED!")
    logger.info(f"{'='*70}")
    logger.info("\nResults Summary:")
    for model_name, res in results.items():
        logger.info(f"  Model {model_name}:")
        logger.info(f"    Validation F1: {res['val_f1']:.4f}")
        logger.info(f"    Test F1: {res['test_f1']:.4f}")
    
    logger.info(f"\nSaved Files:")
    logger.info(f"  Validation Results:")
    for model_name in models_to_run:
        logger.info(f"    - {model_name}_classification_report.json")
        logger.info(f"    - plots/{model_name}_confusion_matrix.pdf")
    logger.info(f"  Test Results:")
    for model_name in models_to_run:
        logger.info(f"    - {model_name}_test_classification_report.json")
        logger.info(f"    - plots/{model_name}_test_confusion_matrix.pdf")
    logger.info(f"{'='*70}\n")

if __name__ == "__main__":
    main()
