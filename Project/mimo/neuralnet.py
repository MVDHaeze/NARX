import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from torch.utils.data import DataLoader, TensorDataset

class NARX_MLP(nn.Module):
    """
    Multilayered Perceptron for NARX MIMO 2x2 system.
    Takes lagged inputs and outputs as features and predicts next outputs.
    """
    def __init__(self, input_size, hidden_sizes=[64, 32], output_size=2, dropout_rate=0.1):
        """
        Initialize the MLP.

        :param input_size: Number of input features (lagged values)
        :param hidden_sizes: List of hidden layer sizes
        :param output_size: Number of outputs (2 for MIMO 2x2)
        :param dropout_rate: Dropout rate for regularization
        """
        super(NARX_MLP, self).__init__()

        layers = []
        prev_size = input_size

        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(prev_size, hidden_size))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout_rate))
            prev_size = hidden_size

        layers.append(nn.Linear(prev_size, output_size))

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)

class NARX_NeuralNet:
    """
    Wrapper class for training and using the NARX MLP.
    Integrates with the model_pilot framework.
    """
    def __init__(self, y_lag=2, u_lag=2, dt=0, hidden_sizes=[64, 32], learning_rate=0.001,
                 epochs=100, batch_size=32, dropout_rate=0.1, device='cpu'):
        """
        Initialize the neural network model.

        :param y_lag: Lag for outputs
        :param u_lag: Lag for inputs
        :param dt: Delay
        :param hidden_sizes: Hidden layer sizes
        :param learning_rate: Learning rate for optimizer
        :param epochs: Number of training epochs
        :param batch_size: Batch size for training
        :param dropout_rate: Dropout rate
        :param device: Device to run on ('cpu' or 'cuda')
        """
        self.y_lag = y_lag
        self.u_lag = u_lag
        self.dt = dt
        self.hidden_sizes = hidden_sizes
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.dropout_rate = dropout_rate
        self.device = device

        self.model = None
        self.input_size = None
        self.criterion = nn.MSELoss()
        self.optimizer = None

    def fit(self, Ytr, Utr):
        """
        Fit the neural network to training data.

        :param Ytr: Training outputs (n_samples, 2)
        :param Utr: Training inputs (n_samples, 2)
        :return: self
        """
        # Prepare lagged data
        from Project.mimo.model import get_lagged_matrix
        y1, y2, u1, u2 = get_lagged_matrix(Ytr, Utr, self.y_lag, self.u_lag, self.dt)
        X = np.column_stack([y1, y2, u1, u2])

        Y_true = np.asarray(Ytr)
        Y_true = Y_true[-len(X):]  # Align with lagged data

        # Determine input size
        self.input_size = X.shape[1]

        # Create model
        self.model = NARX_MLP(self.input_size, self.hidden_sizes, output_size=2,
                             dropout_rate=self.dropout_rate).to(self.device)

        self.optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate)

        # Convert to tensors
        X_tensor = torch.FloatTensor(X).to(self.device)
        Y_tensor = torch.FloatTensor(Y_true).to(self.device)

        # Create dataset and dataloader
        dataset = TensorDataset(X_tensor, Y_tensor)
        dataloader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        # Training loop
        self.model.train()
        for epoch in range(self.epochs):
            epoch_loss = 0.0
            for batch_X, batch_Y in dataloader:
                self.optimizer.zero_grad()
                outputs = self.model(batch_X)
                loss = self.criterion(outputs, batch_Y)
                loss.backward()
                self.optimizer.step()
                epoch_loss += loss.item()

            if (epoch + 1) % 10 == 0:
                print(f'Epoch {epoch+1}/{self.epochs}, Loss: {epoch_loss/len(dataloader):.6f}')

        return self

    def predict(self, X):
        """
        Make predictions on input data.

        :param X: Input features (n_samples, input_size)
        :return: Predictions (n_samples, 2)
        """
        self.model.eval()
        with torch.no_grad():
            X_tensor = torch.FloatTensor(X).to(self.device)
            predictions = self.model(X_tensor)
            return predictions.cpu().numpy()

    def predict_direct(self, Yts, Uts):
        """
        Direct prediction on test data (same as model_pilot.predict_direct).

        :param Yts: Test outputs
        :param Uts: Test inputs
        :return: DataFrame with predictions
        """
        from Project.mimo.model import get_lagged_matrix
        import pandas as pd

        y1, y2, u1, u2 = get_lagged_matrix(Yts, Uts, self.y_lag, self.u_lag, self.dt)
        X = np.column_stack([y1, y2, u1, u2])

        predictions = self.predict(X)

        Y_true = np.asarray(Yts)
        Y_true = Y_true[-len(X):]

        df = pd.DataFrame({
            "y1_true": Y_true[:, 0],
            "y1_pred": predictions[:, 0],
            "y2_true": Y_true[:, 1],
            "y2_pred": predictions[:, 1]
        })

        return df

    def predict_multistep(self, Uts):
        """
        Multistep prediction (same as model_pilot.predict_multistep).

        :param Uts: Test inputs
        :return: DataFrame with predictions
        """
        import pandas as pd

        u = np.asarray(Uts)
        if u.ndim == 1:
            u = u.reshape(-1, 1)

        n_obs, n_inputs = u.shape
        max_lag = max(self.y_lag + self.dt, self.u_lag)

        y1_pred = np.zeros(n_obs)
        y2_pred = np.zeros(n_obs)

        for t in range(max_lag, n_obs - 1):
            simulated_values = []

            # Past output values (using predictions)
            for l in range(1, self.y_lag + 1):
                step = t - self.dt - l
                if step >= 0:
                    simulated_values.append(y1_pred[step])
                    simulated_values.append(y2_pred[step])

            # Past input values
            for i in range(n_inputs):
                for m in range(1, self.u_lag + 1):
                    step = t - m
                    if step >= 0:
                        simulated_values.append(u[step, i])

            X = np.array(simulated_values).reshape(1, -1)
            predictions = self.predict(X)

            y1_pred[t + 1] = predictions[0, 0]
            y2_pred[t + 1] = predictions[0, 1]

        df = pd.DataFrame({
            "y1_pred": y1_pred,
            "y2_pred": y2_pred
        })

        return df</content>
<parameter name="filePath">c:\Users\Maxime\Documents\INFOF422-StatFoundML\Project\mimo\neuralnet.py