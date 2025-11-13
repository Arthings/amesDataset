from data import  AmesHousingDataset
from typer import Typer
import lightning as L
from torch.utils.data import DataLoader, random_split
from lightning_module import RegressionModule
import torch
from lightning.pytorch.callbacks.early_stopping import EarlyStopping

app = Typer(pretty_exceptions_enable=False)

early_stop_callback = EarlyStopping(
    monitor="Val/Loss", 
    min_delta=0.01, 
    patience=50, 
    verbose=False, 
    mode="min")


@app.command()
def main(
    csv_path:str = "/home/arthings/big_partition/data/amesHousing/AmesHousing.csv"
):
    ds = AmesHousingDataset(csv_path)

    model = RegressionModule(ds[0][0].shape[0], depth = 10)


    train_ds, val_ds = random_split(ds, [.8, .2])

    train_loader = DataLoader(train_ds, batch_size=128, num_workers = 3, shuffle = True)
    val_loader = DataLoader(val_ds, batch_size=2*256, num_workers = 3, shuffle = False)

    trainer = L.Trainer(
        max_epochs=1001000000,
        accelerator="cpu",
        callbacks = [early_stop_callback]
    )

    trainer.fit(model, train_loader, val_loader)
    return 0


if __name__ == "__main__":
    app()