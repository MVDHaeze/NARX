import torch
import torch.nn as nn
import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data.dataloader import DataLoader
import torch.optim as optim
from torch.utils.data.dataset import TensorDataset

class time_serialization_transform(BaseEstimator,TransformerMixin):
    def __init__(self):
        self.length = 20

    def fit(self, x, y):
        return self
    def transform(self, X):
        X = np.array(X)
        X_ts = []
        for i in range(len(X) - self.length):
            X_ts.append(X[i:i + self.length])
        return np.array(X_ts)

# Wrapper NN pipeline
class torch_pipeline(BaseEstimator, RegressorMixin):
    def __init__(self, model):
        self.model = model
        self.max_epochs = 30
        self.criterion = nn.MSELoss()
        self.optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
        self.patience           = 3
        self.best_val_loss      = float('inf')
        self.epochs_no_improve  = 0
        self.best_model_path    = "pytorch/gru_mimo.pth"
        self.train_history = []
        self.val_history = []
        self.train_loader = None
        self.val_loader = None


    def fit(self, X, y, X_val=None, y_val=None):
        X_tensor = torch.tensor(X, dtype=torch.float32)
        y_tensor = torch.tensor(y, dtype=torch.float32)
        X_val_tensor = torch.tensor(X_val, dtype=torch.float32)
        y_val_tensor = torch.tensor(y_val, dtype=torch.float32)
        train_dataset = TensorDataset(X_tensor, y_tensor)
        val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
        self.train_loader = DataLoader(train_dataset, batch_size=50, shuffle=False)
        self.val_loader = DataLoader(val_dataset, batch_size=50, shuffle=False)
        for epoch in range(self.max_epochs):
            self.model.train()
            running_train_loss = 0.0
            for X_batch, y_batch in self.train_loader:
                self.optimizer.zero_grad()
                preds = self.model(X_batch)
                loss = self.criterion(preds, y_batch)
                loss.backward()
                self.optimizer.step()
                running_train_loss += loss.item()
            avg_train_loss = running_train_loss / len(self.train_loader)
            self.train_history.append(avg_train_loss)

            self.model.eval()
            running_val_loss = 0.0
            with torch.no_grad():
                for Xv_batch, yv_batch in self.val_loader:
                    val_preds = self.model(Xv_batch)
                    val_loss = self.criterion(val_preds, yv_batch)
                    running_val_loss += val_loss.item()

            avg_val_loss = running_val_loss / len(self.val_loader)
            self.val_history.append(avg_val_loss)

            print(f"Epoch [{epoch + 1}/{self.max_epochs}]  "
                  f"Train MSE: {avg_train_loss:.4f}  "
                  f"Val MSE: {avg_val_loss:.4f}")

            if avg_val_loss < self.best_val_loss:
                self.best_val_loss = avg_val_loss
                self.epochs_no_improve = 0
                torch.save(self.model.state_dict(), self.best_model_path)
                print("  Best model saved (improved validation MSE).")
            else:
                self.epochs_no_improve += 1
                if self.epochs_no_improve >= self.patience:
                    print("Early stopping triggered (no improvement).")
                    break

    def predict(self, X):
        self.model.eval()
        X_tensor = torch.tensor(X, dtype=torch.float32)
        with torch.no_grad():
            return self.model(X_tensor)

    def print_best(self):
        self.model.load_state_dict(torch.load(self.best_model_path, weights_only=False))
        self.model.eval()
        final_val_loss = 0.0
        with torch.no_grad():
            for Xv_batch, yv_batch in self.val_loader:
                val_preds = self.model(Xv_batch)
                val_loss = self.criterion(val_preds, yv_batch)
                final_val_loss += val_loss.item()
        print(f"Final validation MSE (best model): {final_val_loss / len(self.val_loader):.4f}")
