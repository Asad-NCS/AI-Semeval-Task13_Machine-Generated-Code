# test_evaluate_B_G.py
# ============================================================================
# PURPOSE: Evaluate trained models (B=BiLSTM, G=TextCNN) on test dataset
#          and save test evaluation results separately for each model.
# ============================================================================

import os
import torch
from torch.utils.data import DataLoader, TensorDataset
from torch.nn.utils.rnn import pad_sequence
from tqdm import tqdm

# Import model classes
from baseline.model_baseline_B import BiLSTMClassifier
from baseline.model_baseline_textcnn import TextCNNClassifier
# from baseline.model_baseline_codebert import CodeBERTClassifier  # Commented out - not evaluating CodeBERT

# Import utility functions
from utils.data_loader import loadData
from utils.evaluate import evaluate_and_plot
from utils.preprocess import load_parquet, extract_xy, preprocess_tokenized

# ============================================================================
# FUNCTION: load_test_tokenized()
# PURPOSE: Load test data and tokenize it using the SAME tokenizer from training
#          This ensures vocabulary matches what was used during training
# ============================================================================
def load_test_tokenized(test_path, train_path, val_path, batch_size=32):
    """
    Load test dataset and tokenize using training tokenizer.
    
    Args:
        test_path: Path to test parquet file
        train_path: Path to training parquet file (needed to rebuild tokenizer)
        val_path: Path to validation parquet file (needed to rebuild tokenizer)
        batch_size: Batch size for DataLoader
    
    Returns:
        test_loader: DataLoader for test data
        tokenizer: Tokenizer object with vocabulary from training
    """
    # Step 1: Load training/validation data to get the tokenizer
    # This ensures we use the EXACT same vocabulary as during training
    print("Loading tokenizer from training data (this may take a moment)...")
    _, val_loader = loadData("tokenization", batch_size=batch_size)
    
    # Step 2: Extract tokenizer from validation loader
    try:
        tokenizer = val_loader.dataset.tokenizer
    except AttributeError:
        # Fallback: rebuild tokenizer using same method as training
        print("Rebuilding tokenizer from training data...")
        _, _, tokenizer = preprocess_tokenized(train_path, val_path, batch_size=batch_size, min_freq=1)
    
    # Step 3: Load test data
    test_df = load_parquet(test_path)
    test_texts, test_labels = extract_xy(test_df)
    
    # Step 4: Create dataset class that tokenizes text using the tokenizer
    class TextDataset(torch.utils.data.Dataset):
        """Dataset class that tokenizes text on-the-fly."""
        def __init__(self, texts, labels, tokenizer):
            self.texts = texts
            self.labels = labels
            self.tokenizer = tokenizer
        
        def __len__(self):
            return len(self.texts)
        
        def __getitem__(self, idx):
            # Convert text to token IDs using tokenizer
            t = self.texts[idx]
            ids = self.tokenizer.text_to_ids(t)
            lbl = int(self.labels[idx])
            return ids, torch.tensor(lbl, dtype=torch.long)
    
    # Step 5: Collate function to pad sequences to same length in a batch
    def collate_fn(batch):
        """Pad sequences in batch to same length."""
        seqs, labs = zip(*batch)
        # Pad sequences with <PAD> token (ID=0)
        padded = pad_sequence(seqs, batch_first=True, padding_value=tokenizer.vocab["<PAD>"])
        labels = torch.stack(labs)
        return padded, labels
    
    # Step 6: Create dataset and DataLoader
    test_dataset = TextDataset(test_texts, test_labels, tokenizer)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
    
    return test_loader, tokenizer

# ============================================================================
# FUNCTION: load_test_codebert()
# PURPOSE: Load test data for CodeBERT model (uses different tokenization)
# NOTE: Currently commented out - not evaluating CodeBERT
# ============================================================================
# def load_test_codebert(test_path, batch_size=32):
#     """Load test data for CodeBERT model using HuggingFace tokenizer."""
#     from transformers import AutoTokenizer
#     tokenizer = AutoTokenizer.from_pretrained("microsoft/codebert-base")
#     
#     test_df = load_parquet(test_path)
#     test_texts = test_df["code"].astype(str).tolist()
#     test_labels = torch.tensor(test_df["label"].astype(int).tolist(), dtype=torch.long)
#     
#     # Tokenize with CodeBERT tokenizer
#     encodings = tokenizer(test_texts, truncation=True, padding='max_length', 
#                          max_length=256, return_tensors='pt')
#     
#     test_dataset = TensorDataset(encodings['input_ids'], encodings['attention_mask'], test_labels)
#     test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
#     
#     return test_loader

# ============================================================================
# FUNCTION: evaluate_model()
# PURPOSE: Evaluate a PyTorch model (BiLSTM or TextCNN) on test dataset
#          Saves test classification report and confusion matrix separately
# ============================================================================
def evaluate_model(model_name, model_class, test_loader, tokenizer, model_path, output_dir, device, vocab_size, model_args):
    """
    Evaluate a trained model on test dataset.
    
    Args:
        model_name: 'B' for BiLSTM or 'G' for TextCNN
        model_class: Model class (BiLSTMClassifier or TextCNNClassifier)
        test_loader: DataLoader for test data
        tokenizer: Tokenizer object
        model_path: Path to saved model checkpoint (.pth file)
        output_dir: Directory to save results
        device: GPU or CPU device
        vocab_size: Vocabulary size from tokenizer
        model_args: Additional model arguments (unused)
    
    Saves:
        {model_name}_test_classification_report.json
        plots/{model_name}_test_confusion_matrix.pdf
    """
    # ========================================================================
    # STEP 1: Load checkpoint and verify vocab_size compatibility
    # ========================================================================
    print(f"\n[Step 1] Loading checkpoint from {model_path}...")
    checkpoint = torch.load(model_path, map_location=device)
    
    # Check vocab_size from checkpoint
    checkpoint_vocab_size = None
    if 'embedding.weight' in checkpoint:
        checkpoint_vocab_size = checkpoint['embedding.weight'].shape[0]
        print(f"   Checkpoint embedding size: {checkpoint_vocab_size}")
        print(f"   Tokenizer vocab size: {vocab_size}")
        
        # Validate checkpoint vocab_size
        if checkpoint_vocab_size < 10:  # Clearly wrong (should be thousands)
            raise ValueError(
                f"ERROR: Checkpoint has vocab_size={checkpoint_vocab_size} which is clearly wrong! "
                f"Tokenizer has vocab_size={vocab_size}. "
                f"The model checkpoint may be corrupted or model was not trained properly. "
                f"Please retrain the model."
            )
        else:
            # Use checkpoint vocab_size if it's reasonable
            vocab_size = checkpoint_vocab_size
            print(f"   ✓ Using vocab_size={vocab_size} from checkpoint")
    else:
        raise ValueError("ERROR: Checkpoint missing 'embedding.weight' layer!")
    
    # ========================================================================
    # STEP 2: Create model architecture with correct vocab_size
    # ========================================================================
    print(f"\n[Step 2] Creating {model_name} model architecture...")
    if model_name == 'B':
        # BiLSTM model architecture
        model = model_class(
            vocab_size=vocab_size, 
            embedding_dim=100, 
            hidden_dim=128, 
            num_layers=2, 
            num_classes=2
        ).to(device)
        print(f"   ✓ Created BiLSTM model (vocab_size={vocab_size})")
    elif model_name == 'G':
        # TextCNN model architecture
        model = model_class(
            vocab_size=vocab_size, 
            embedding_dim=100, 
            num_classes=2
        ).to(device)
        print(f"   ✓ Created TextCNN model (vocab_size={vocab_size})")
    else:
        raise ValueError(f"Unknown model_name: {model_name}")
    
    # ========================================================================
    # STEP 3: Load trained weights into model
    # ========================================================================
    print(f"\n[Step 3] Loading trained weights...")
    try:
        model.load_state_dict(checkpoint, strict=False)
        print(f"   ✓ Successfully loaded model weights")
    except Exception as e:
        print(f"   ⚠️  Warning: Could not load full state_dict: {e}")
        print(f"   Attempting to load compatible layers only...")
        # Load only compatible layers
        model_dict = model.state_dict()
        checkpoint_dict = {k: v for k, v in checkpoint.items() 
                          if k in model_dict and model_dict[k].shape == v.shape}
        model_dict.update(checkpoint_dict)
        model.load_state_dict(model_dict)
        print(f"   ✓ Loaded compatible layers")
    
    # Set model to evaluation mode (disables dropout, batch norm updates)
    model.eval()
    
    # ========================================================================
    # STEP 4: Run inference on test dataset
    # ========================================================================
    print(f"\n[Step 4] Running inference on test dataset...")
    test_preds, test_true = [], []
    
    with torch.no_grad():  # Disable gradient computation for faster inference
        # Process test data in batches with progress bar
        for sequences, labels in tqdm(test_loader, desc=f"Evaluating {model_name}", unit="batch"):
            # Move data to GPU/CPU
            sequences, labels = sequences.to(device), labels.to(device)
            
            # Get model predictions
            outputs = model(sequences)
            _, predicted = torch.max(outputs, 1)  # Get class with highest probability
            
            # Collect predictions and true labels
            test_preds.extend(predicted.cpu().numpy())
            test_true.extend(labels.cpu().numpy())
    
    print(f"   ✓ Completed inference on {len(test_true)} test samples")
    
    # ========================================================================
    # STEP 5: Evaluate and save results
    # ========================================================================
    print(f"\n[Step 5] Evaluating and saving results...")
    # This function calculates metrics and saves:
    # - {model_name}_test_classification_report.json
    # - plots/{model_name}_test_confusion_matrix.pdf
    evaluate_and_plot(
        test_true, 
        test_preds, 
        output_dir, 
        num_labels=2, 
        model_name=f"{model_name}_test"  # Saves as B_test or G_test
    )
    print(f"   ✓ Saved {model_name}_test_classification_report.json")
    print(f"   ✓ Saved plots/{model_name}_test_confusion_matrix.pdf")
    print(f"\n✓ {model_name}_test evaluation complete!")

# ============================================================================
# FUNCTION: evaluate_model_C()
# PURPOSE: Evaluate CodeBERT model on test dataset
# NOTE: Currently commented out - not evaluating CodeBERT
# ============================================================================
# def evaluate_model_C(test_loader, model_path, output_dir, device):
#     """Evaluate CodeBERT model on test dataset."""
#     model = CodeBERTClassifier(num_labels=2).to(device)
#     
#     print(f"Loading C (CodeBERT) model from {model_path}...")
#     model.load_state_dict(torch.load(model_path, map_location=device))
#     model.eval()
#     
#     print(f"Running inference on test set for C (CodeBERT)...")
#     test_preds, test_true = [], []
#     
#     with torch.no_grad():
#         for input_ids, attn, labels in tqdm(test_loader, desc="Evaluating C", unit="batch"):
#             input_ids, attn, labels = input_ids.to(device), attn.to(device), labels.to(device)
#             outputs = model(input_ids=input_ids, attention_mask=attn)
#             _, predicted = torch.max(outputs, 1)
#             test_preds.extend(predicted.cpu().numpy())
#             test_true.extend(labels.cpu().numpy())
#     
#     evaluate_and_plot(test_true, test_preds, output_dir, num_labels=2, model_name="C_test")
#     print(f"C_test evaluation complete!")

# ============================================================================
# MAIN FUNCTION
# PURPOSE: Orchestrate evaluation of models B and G on test dataset
# ============================================================================
def main():
    # ========================================================================
    # SETUP: Define paths and device
    # ========================================================================
    print("="*70)
    print("TEST DATASET EVALUATION - Models B (BiLSTM) and G (TextCNN)")
    print("="*70)
    
    # File paths
    model_path_B = "results/B_best_model.pth"  # BiLSTM model checkpoint
    model_path_G = "results/G_best_model.pth"  # TextCNN model checkpoint
    # model_path_C = "results/codebert_best_model.pth"  # CodeBERT (commented out)
    
    test_path = "data/task_a_test_set_sample.parquet"  # Test dataset
    train_path = "data/task_a_training_set_1.parquet"  # Training dataset (for tokenizer)
    val_path = "data/task_a_validation_set.parquet"    # Validation dataset (for tokenizer)
    
    output_dir = "results"  # Directory to save results
    
    # Detect GPU/CPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nUsing device: {device}")
    
    # Create output directories
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'plots'), exist_ok=True)
    
    # ========================================================================
    # EVALUATE MODEL B (BiLSTM) ON TEST DATASET
    # ========================================================================
    if os.path.exists(model_path_B):
        print(f"\n{'='*70}")
        print("EVALUATING MODEL B (BiLSTM) ON TEST DATASET")
        print(f"{'='*70}")
        try:
            # Load test data with training tokenizer
            test_loader, tokenizer = load_test_tokenized(test_path, train_path, val_path, batch_size=32)
            vocab_size = len(tokenizer.vocab)
            print(f"Tokenizer vocab size: {vocab_size}")
            print(f"Test samples: {len(test_loader.dataset)}")
            
            # Evaluate model B
            evaluate_model(
                'B', 
                BiLSTMClassifier, 
                test_loader, 
                tokenizer, 
                model_path_B, 
                output_dir, 
                device, 
                vocab_size, 
                {}
            )
            print(f"\n✓ Model B test evaluation completed successfully!")
            print(f"  Results saved as: B_test_classification_report.json")
            print(f"  Confusion matrix: plots/B_test_confusion_matrix.pdf")
            
        except ValueError as e:
            print(f"\n❌ ERROR: {e}")
            print("Skipping Model B and continuing with other models...")
        except Exception as e:
            print(f"\n❌ ERROR evaluating Model B: {e}")
            import traceback
            traceback.print_exc()
            print("Skipping Model B and continuing with other models...")
    else:
        print(f"\n⚠️  Warning: {model_path_B} not found. Skipping Model B.")
    
    # ========================================================================
    # EVALUATE MODEL C (CodeBERT) ON TEST DATASET
    # NOTE: Currently commented out - not evaluating CodeBERT
    # ========================================================================
    # if os.path.exists(model_path_C):
    #     print(f"\n{'='*70}")
    #     print("EVALUATING MODEL C (CodeBERT) ON TEST DATASET")
    #     print(f"{'='*70}")
    #     try:
    #         test_loader = load_test_codebert(test_path, batch_size=32)
    #         print(f"Test samples: {len(test_loader.dataset)}")
    #         evaluate_model_C(test_loader, model_path_C, output_dir, device)
    #         print(f"\n✓ Model C test evaluation completed successfully!")
    #     except Exception as e:
    #         print(f"\n❌ ERROR evaluating Model C: {e}")
    #         import traceback
    #         traceback.print_exc()
    # else:
    #     print(f"\n⚠️  Warning: {model_path_C} not found. Skipping Model C.")
    
    # ========================================================================
    # EVALUATE MODEL G (TextCNN) ON TEST DATASET
    # ========================================================================
    if os.path.exists(model_path_G):
        print(f"\n{'='*70}")
        print("EVALUATING MODEL G (TextCNN) ON TEST DATASET")
        print(f"{'='*70}")
        try:
            # Load test data with training tokenizer
            test_loader, tokenizer = load_test_tokenized(test_path, train_path, val_path, batch_size=32)
            vocab_size = len(tokenizer.vocab)
            print(f"Tokenizer vocab size: {vocab_size}")
            print(f"Test samples: {len(test_loader.dataset)}")
            
            # Evaluate model G
            evaluate_model(
                'G', 
                TextCNNClassifier, 
                test_loader, 
                tokenizer, 
                model_path_G, 
                output_dir, 
                device, 
                vocab_size, 
                {}
            )
            print(f"\n✓ Model G test evaluation completed successfully!")
            print(f"  Results saved as: G_test_classification_report.json")
            print(f"  Confusion matrix: plots/G_test_confusion_matrix.pdf")
            
        except Exception as e:
            print(f"\n❌ ERROR evaluating Model G: {e}")
            import traceback
            traceback.print_exc()
    else:
        print(f"\n⚠️  Warning: {model_path_G} not found. Skipping Model G.")
    
    # ========================================================================
    # COMPLETION MESSAGE
    # ========================================================================
    print(f"\n{'='*70}")
    print("TEST EVALUATION COMPLETE!")
    print(f"{'='*70}")
    print("\nSummary of saved files:")
    print("  - B_test_classification_report.json (if Model B evaluated)")
    print("  - G_test_classification_report.json (if Model G evaluated)")
    print("  - plots/B_test_confusion_matrix.pdf (if Model B evaluated)")
    print("  - plots/G_test_confusion_matrix.pdf (if Model G evaluated)")
    print(f"{'='*70}\n")

if __name__ == "__main__":
    main()
