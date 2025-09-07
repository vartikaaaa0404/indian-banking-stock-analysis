"""
Simple LSTM Model Implementation for Indian Banking Stock Analysis
Phase 3: Sequential Integration with LSTM Model Training
"""

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.utils import to_categorical
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
import os
import json
from datetime import datetime
import warnings

warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

class SimpleLSTMModel:
    """
    Simple LSTM model for stock price prediction
    """
    
    def __init__(self, input_shape, num_classes=3, model_name="simple_lstm"):
        """
        Initialize Simple LSTM model
        
        Args:
            input_shape: Shape of input sequences (sequence_length, n_features)
            num_classes: Number of output classes
            model_name: Name for the model
        """
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.model_name = model_name
        self.model = None
        self.history = None
        
        print(f"✅ Initialized {model_name}")
        print(f"📊 Input shape: {input_shape}")
        print(f"🎯 Number of classes: {num_classes}")
    
    def build_model(self):
        """
        Build the LSTM model architecture
        """
        print("🏗️ Building LSTM model architecture...")
        
        self.model = Sequential([
            # First LSTM layer
            LSTM(64, return_sequences=True, dropout=0.2, recurrent_dropout=0.2,
                 input_shape=self.input_shape),
            BatchNormalization(),
            
            # Second LSTM layer
            LSTM(32, dropout=0.2, recurrent_dropout=0.2),
            BatchNormalization(),
            
            # Dense layers
            Dense(16, activation='relu'),
            Dropout(0.3),
            
            # Output layer
            Dense(self.num_classes, activation='softmax')
        ])
        
        # Compile model
        self.model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        print("✅ Model architecture built:")
        self.model.summary()
    
    def get_callbacks(self, model_path: str):
        """
        Get training callbacks
        
        Args:
            model_path: Path to save the best model
            
        Returns:
            List of callbacks
        """
        callbacks = [
            # Early stopping
            EarlyStopping(
                monitor='val_loss',
                patience=15,
                restore_best_weights=True,
                verbose=1
            ),
            
            # Learning rate reduction
            ReduceLROnPlateau(
                monitor='val_loss',
                patience=7,
                factor=0.5,
                min_lr=1e-7,
                verbose=1
            ),
            
            # Model checkpoint
            ModelCheckpoint(
                filepath=model_path,
                monitor='val_loss',
                save_best_only=True,
                save_weights_only=False,
                verbose=1
            )
        ]
        
        return callbacks
    
    def train(self, X_train, y_train, X_val, y_val, epochs=100, batch_size=32, 
              model_save_path=None, use_class_weighting=True):
        """
        Train the LSTM model
        
        Args:
            X_train: Training sequences
            y_train: Training targets
            X_val: Validation sequences
            y_val: Validation targets
            epochs: Number of training epochs
            batch_size: Batch size for training
            model_save_path: Path to save the trained model
            use_class_weighting: Whether to use class weighting for imbalanced data
            
        Returns:
            Training history
        """
        print("🚀 Starting model training...")
        print(f"📊 Training data shape: {X_train.shape}")
        print(f"📊 Validation data shape: {X_val.shape}")
        print(f"⚙️ Epochs: {epochs}, Batch size: {batch_size}")
        
        # Calculate class weights if requested
        class_weights = None
        if use_class_weighting:
            from sklearn.utils.class_weight import compute_class_weight
            classes = np.unique(y_train)
            class_weights = compute_class_weight('balanced', classes=classes, y=y_train)
            class_weights = dict(zip(classes, class_weights))
            print(f"⚖️ Class weights: {class_weights}")
        
        # Get callbacks
        if model_save_path is None:
            model_save_path = f"models/{self.model_name}_best.h5"
        
        os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
        callbacks = self.get_callbacks(model_save_path)
        
        # Train model
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            class_weight=class_weights,
            verbose=1
        )
        
        print("✅ Model training completed!")
        
        return self.history
    
    def evaluate(self, X_test, y_test, bank_names=None):
        """
        Evaluate the model on test data
        
        Args:
            X_test: Test sequences
            y_test: Test targets
            bank_names: Bank names for each test sample
            
        Returns:
            Dictionary with evaluation metrics
        """
        print("📊 Evaluating model on test data...")
        
        # Make predictions
        y_pred_proba = self.model.predict(X_test)
        y_pred = np.argmax(y_pred_proba, axis=1)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        
        # Classification report
        class_names = ['Sell', 'Hold', 'Buy'] if self.num_classes == 3 else ['Sell', 'Buy']
        report = classification_report(y_test, y_pred, target_names=class_names, output_dict=True)
        
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        
        # Bank-wise performance (if bank names provided)
        bank_performance = {}
        if bank_names is not None:
            unique_banks = list(set(bank_names))
            for bank in unique_banks:
                bank_mask = np.array(bank_names) == bank
                if np.sum(bank_mask) > 0:
                    bank_accuracy = accuracy_score(y_test[bank_mask], y_pred[bank_mask])
                    bank_performance[bank] = {
                        'accuracy': bank_accuracy,
                        'samples': np.sum(bank_mask)
                    }
        
        # Prediction confidence
        max_confidence = np.max(y_pred_proba, axis=1)
        avg_confidence = np.mean(max_confidence)
        
        evaluation_results = {
            'accuracy': accuracy,
            'classification_report': report,
            'confusion_matrix': cm.tolist(),
            'bank_performance': bank_performance,
            'avg_prediction_confidence': avg_confidence,
            'predictions': y_pred.tolist(),
            'probabilities': y_pred_proba.tolist()
        }
        
        print(f"✅ Model evaluation completed!")
        print(f"📈 Test Accuracy: {accuracy:.4f}")
        print(f"🎯 Average Prediction Confidence: {avg_confidence:.4f}")
        
        return evaluation_results
    
    def plot_training_history(self, save_path=None):
        """
        Plot training history
        
        Args:
            save_path: Path to save the plot
        """
        if self.history is None:
            print("⚠️ No training history available")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Loss
        axes[0, 0].plot(self.history.history['loss'], label='Training Loss')
        axes[0, 0].plot(self.history.history['val_loss'], label='Validation Loss')
        axes[0, 0].set_title('Model Loss')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # Accuracy
        axes[0, 1].plot(self.history.history['accuracy'], label='Training Accuracy')
        axes[0, 1].plot(self.history.history['val_accuracy'], label='Validation Accuracy')
        axes[0, 1].set_title('Model Accuracy')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # Learning Rate (if available)
        if 'lr' in self.history.history:
            axes[1, 0].plot(self.history.history['lr'], label='Learning Rate')
            axes[1, 0].set_title('Learning Rate')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('Learning Rate')
            axes[1, 0].legend()
            axes[1, 0].grid(True)
        else:
            axes[1, 0].text(0.5, 0.5, 'Learning Rate\nNot Available', 
                           ha='center', va='center', transform=axes[1, 0].transAxes)
            axes[1, 0].set_title('Learning Rate')
        
        # Additional metrics placeholder
        axes[1, 1].text(0.5, 0.5, 'Additional Metrics\nWill be added\nin future versions', 
                       ha='center', va='center', transform=axes[1, 1].transAxes)
        axes[1, 1].set_title('Additional Metrics')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"📊 Training history plot saved to {save_path}")
        
        plt.show()
    
    def plot_confusion_matrix(self, cm, class_names, save_path=None):
        """
        Plot confusion matrix
        
        Args:
            cm: Confusion matrix
            class_names: Names of classes
            save_path: Path to save the plot
        """
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=class_names, yticklabels=class_names)
        plt.title(f'{self.model_name} - Confusion Matrix')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"📊 Confusion matrix plot saved to {save_path}")
        
        plt.show()
    
    def save_model(self, model_path):
        """
        Save the trained model
        
        Args:
            model_path: Path to save the model
        """
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        self.model.save(model_path)
        print(f"💾 Model saved to {model_path}")
    
    def load_model(self, model_path):
        """
        Load a trained model
        
        Args:
            model_path: Path to the saved model
        """
        self.model = tf.keras.models.load_model(model_path)
        print(f"📂 Model loaded from {model_path}")


def train_bank_specific_models(data_splits, bank_data, output_dir='models/phase3'):
    """
    Train LSTM models for each bank individually
    
    Args:
        data_splits: Combined data splits
        bank_data: Bank-specific data splits
        output_dir: Output directory for models
    """
    print("🏦 Training bank-specific LSTM models...")
    
    os.makedirs(output_dir, exist_ok=True)
    results = {}
    
    for bank_name, bank_split in bank_data.items():
        print(f"\n{'='*50}")
        print(f"🏦 Training model for {bank_name}")
        print(f"{'='*50}")
        
        # Get data shapes
        X_train = bank_split['X_train']
        y_train = bank_split['y_train']
        X_val = bank_split['X_val']
        y_val = bank_split['y_val']
        X_test = bank_split['X_test']
        y_test = bank_split['y_test']
        
        input_shape = (X_train.shape[1], X_train.shape[2])
        num_classes = len(np.unique(y_train))
        
        # Initialize and build model
        model = SimpleLSTMModel(
            input_shape=input_shape,
            num_classes=num_classes,
            model_name=f"simple_lstm_{bank_name.lower()}"
        )
        model.build_model()
        
        # Train model
        model_path = f"{output_dir}/simple_lstm_{bank_name.lower()}.h5"
        model.train(X_train, y_train, X_val, y_val, model_save_path=model_path)
        
        # Evaluate model
        evaluation = model.evaluate(X_test, y_test)
        
        # Save results
        results[bank_name] = {
            'model_path': model_path,
            'evaluation': evaluation,
            'input_shape': input_shape,
            'num_classes': num_classes
        }
        
        # Save evaluation results
        eval_path = f"{output_dir}/simple_lstm_{bank_name.lower()}_evaluation.json"
        with open(eval_path, 'w') as f:
            json.dump(evaluation, f, indent=2, default=str)
        
        print(f"✅ {bank_name} model training completed!")
    
    return results


def main():
    """
    Main function to run simple LSTM training
    """
    print("🚀 PHASE 3: SIMPLE LSTM MODEL TRAINING")
    print("=" * 50)
    
    # Load prepared data
    data_path = 'data/processed/lstm_data'
    
    # Load data splits
    X_train = np.load(f"{data_path}/X_train.npy")
    X_val = np.load(f"{data_path}/X_val.npy")
    X_test = np.load(f"{data_path}/X_test.npy")
    y_train = np.load(f"{data_path}/y_train.npy")
    y_val = np.load(f"{data_path}/y_val.npy")
    y_test = np.load(f"{data_path}/y_test.npy")
    
    # Load bank names
    with open(f"{data_path}/bank_train.pkl", 'rb') as f:
        bank_train = pickle.load(f)
    with open(f"{data_path}/bank_val.pkl", 'rb') as f:
        bank_val = pickle.load(f)
    with open(f"{data_path}/bank_test.pkl", 'rb') as f:
        bank_test = pickle.load(f)
    
    # Load bank-specific data
    bank_data = {}
    banks = ['INDUSINDBK', 'KOTAKBANK', 'IDBI', 'IOB']
    
    for bank in banks:
        try:
            bank_data[bank] = {
                'X_train': np.load(f"{data_path}/{bank}_X_train.npy"),
                'X_val': np.load(f"{data_path}/{bank}_X_val.npy"),
                'X_test': np.load(f"{data_path}/{bank}_X_test.npy"),
                'y_train': np.load(f"{data_path}/{bank}_y_train.npy"),
                'y_val': np.load(f"{data_path}/{bank}_y_val.npy"),
                'y_test': np.load(f"{data_path}/{bank}_y_test.npy")
            }
        except FileNotFoundError:
            print(f"⚠️ Bank-specific data not found for {bank}")
    
    # Train bank-specific models
    results = train_bank_specific_models(None, bank_data)
    
    print("\n🎉 Simple LSTM model training completed!")
    print("📁 Check models/phase3/ for trained models and results")


if __name__ == "__main__":
    import pickle
    main()
