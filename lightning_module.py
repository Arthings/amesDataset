import torch
import lightning as L
from typing import Callable


class RegressionModule(L.LightningModule):
    def __init__(self, in_features:int,depth:int = 2, activation_function:torch.nn.Module = torch.nn.GELU()):
        super().__init__()
        self.criterion = torch.nn.MSELoss()


        self.prediction_head = torch.nn.Sequential(
            torch.nn.Linear(in_features, 1000),
            torch.nn.Dropout(0.5),
            torch.nn.Linear(1000, 1),
             
        )
        self.save_hyperparameters()
        
    def forward(self, x):
        return self.prediction_head(x)

    def training_step(self, batch, batch_idx):
        x,y = batch
        preds = self(x)

        loss = self.criterion(preds.squeeze(), y.squeeze())

        self.log("Loss", loss, on_step=True, prog_bar=True)
        return loss
    
    def validation_step(self, batch, batch_idx):
        x,y = batch
        preds = self(x)

        loss = self.criterion(preds.squeeze(), y.squeeze())

        self.log("Val/Loss", loss, on_step=True, prog_bar=True)
        return loss
        
    def configure_optimizers(self):

        optimizer = torch.optim.SGD(self.parameters(), lr = 0.01, momentum = 1e-4)
        return optimizer

