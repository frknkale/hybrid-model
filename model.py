import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import math
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error

class CNNLSTM(nn.Module):
    def __init__(self, params):
        super(CNNLSTM, self).__init__()
        
        # Adapted kernel sizes for Time Series
        self.features = nn.Sequential(
            nn.Conv1d(in_channels=1, out_channels=32, kernel_size=7, stride=2, padding=3),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),
            
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),
            
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv1d(128, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv1d(128, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2)
        )
        
        # Adaptive pooling ensures output size is fixed regardless of input length changes
        self.adaptive_pool = nn.AdaptiveAvgPool1d(6)
        

        self.lstm = nn.LSTM(
            input_size=64, 
            hidden_size=params['lstm_hidden_size'], 
            num_layers=params['lstm_layers'], 
            batch_first=True, 
            dropout=params['dropout']
        )
        
        self.regressor = nn.Linear(params['lstm_hidden_size'], 1)

    def forward(self, x):
        features = self.features(x)
        features = self.adaptive_pool(features)

        features = features.permute(0, 2, 1)
        
        lstm_out, (hn, cn) = self.lstm(features)
        
        last_hidden_state = lstm_out[:, -1, :]
        prediction = self.regressor(last_hidden_state)
        
        return prediction
model = CNNLSTM(HYPERPARAMS)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)
print(model)
