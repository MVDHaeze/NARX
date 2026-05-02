import torch
import torch.nn as nn
import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data.dataloader import DataLoader
import torch.optim as optim

# N_train = 1000
# N_val   = 200

train_dataset = TensorDataset(X_train, y_train)
val_dataset   = TensorDataset(X_test, y_val)
batch_size    = 50
train_loader  = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader    = DataLoader(val_dataset,   batch_size=batch_size, shuffle=False)
#

# patience           = 3
# best_val_loss      = float('inf')
# epochs_no_improve  = 0
# best_model_path    = "pytorch/rapport_best_model.pth"

class torch_sklearn(BaseEstimator, RegressorMixin):
    def __init__(self, model):
        self.model = nn.Module
        self.max_epochs = 30
        self.criterion = nn.MSELoss()
        self.optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
        self.patience           = 3
        self.best_val_loss      = float('inf')
        self.epochs_no_improve  = 0
        self.best_model_path    = f"pytorch/{self.model}.pth"


    def fit(self, X, y):
        self.model.fit(X, y)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False)

        for epoch in range(self.max_epochs):
            self.model.train()
            running_train_loss = 0.0
            for X_batch, y_batch in train_loader:
                self.optimizer.zero_grad()
                preds = self.model(X_batch)
                loss = self.criterion(preds, y_batch)
                loss.backward()
                self.optimizer.step()
                running_train_loss += loss.item()
            avg_train_loss = running_train_loss / len(train_loader)
            self.train_history.append(avg_train_loss)
        self.model.eval()
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        running_val_loss = 0.0
        with torch.no_grad():
            for Xv_batch, yv_batch in val_loader:
                val_preds = self.model(Xv_batch)
                val_loss = self.criterion(val_preds, yv_batch)
                running_val_loss += val_loss.item()

        avg_val_loss = running_val_loss / len(val_loader)
        self.val_history.append(avg_val_loss)

        for epoch in range(self.max_epochs):
            print(f"Epoch [{epoch + 1}/{self.max_epochs}]  "
                  f"Train MSE: {avg_train_loss:.4f}  "
                  f"Val MSE: {avg_val_loss:.4f}")

            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                epochs_no_improve = 0
                torch.save(self.model.state_dict(), self.best_model_path)
                print("  Best model saved (improved validation MSE).")
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= self.patience:
                    print("Early stopping triggered (no improvement).")
                    break

        # print("\nTraining complete. Loading best model for final checks.")
        best_model = MIMO(dim)  # en gros la taille de la matrice en input et l'output
        best_model.load_state_dict(torch.load(best_model_path, weights_only=False))
        best_model.eval()

        final_val_loss = 0.0
        with torch.no_grad():
            for Xv_batch, yv_batch in val_loader:
                val_preds = best_model(Xv_batch)
                val_loss = criterion(val_preds, yv_batch)
                final_val_loss += val_loss.item()
        print(f"Final validation MSE (best model): {final_val_loss / len(val_loader):.4f}")

    def predict(self, X):
        self.model.eval()
        with torch.no_grad():
            return self.model(X)