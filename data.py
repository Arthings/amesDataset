import pandas as pd
from skrub import TableReport, TableVectorizer
from sklearn.preprocessing import StandardScaler
from typing import Tuple
import numpy as np 
import torch
from torch.utils.data import Dataset, DataLoader

def create_df(csv_path: str)-> Tuple[np.ndarray, np.ndarray]:

    # data prep
    df = pd.read_csv(csv_path)
    df.iloc[:, 31:35] = df.iloc[:, 31:35].fillna("No_bsmt")
    df.iloc[:, 35] = df.iloc[:, 35].fillna(0)
    df.iloc[:, 36] = df.iloc[:, 36].fillna("No_bsmt")
    df.iloc[:, 37:40] = df.iloc[:, 37:40].fillna(0)
    df.iloc[:, 48:50] = df.iloc[:, 48:50].fillna(0)
    df.iloc[:, 60] = df.iloc[:, 60].fillna(df.iloc[:, 60].min())

    #Nettoyer les NaN Garage
    df.iloc[:, 62:64] = df.iloc[:, 62:64].fillna(0)
    df.iloc[:,[59,61,64,65]] = df.iloc[:,[59,61,64,65]].fillna("No_garage")

    df.iloc[:, 27] = df.iloc[:, 27].fillna(0)
    df.iloc[:, 4] = df.iloc[:, 4].fillna(0)
    df.iloc[:, 7] = df.iloc[:, 7].fillna("No_alley")
    df.iloc[:, 26] = df.iloc[:, 7].fillna("No_mas")
    df.iloc[:, 43] = df.iloc[:, 7].fillna("SNrkr")
    df.iloc[:, 58] = df.iloc[:, 58].fillna("No_fireplace")
    df.iloc[:, 74] = df.iloc[:, 74].fillna("No_fence")
    df.iloc[:, 73] = df.iloc[:, 73].fillna("No_pool")
    df.iloc[:, 75] = df.iloc[:, 75].fillna("No_misc")

    vectorized = TableVectorizer().fit_transform(df)

    data:np.ndarray = StandardScaler().fit_transform(vectorized)
    y = data[:,-1]
    x = data [:,2:-1]

    return x,y


class AmesHousingDataset(Dataset):
    def __init__(self, csv_path: str):
        x ,y = create_df(csv_path)

        self.x = torch.from_numpy(x)
        self.y = torch.from_numpy(y)
    
    def __len__(self):
        return len(self.x)
    
    def __getitem__(self, idx:int)->Tuple:
        return self.x[idx,:], self.y[idx]



