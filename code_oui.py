import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from skrub import TableReport, TableVectorizer
import seaborn as sns
from tqdm import tqdm
import matplotlib.pyplot as plt
from typer import Typer
import warnings
from data import create_df
from sklearn.linear_model import LinearRegression, ElasticNet
from sklearn.ensemble import HistGradientBoostingRegressor, GradientBoostingRegressor, AdaBoostRegressor, VotingRegressor, RandomForestRegressor
from sklearn.model_selection import cross_validate, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore")

app = Typer(pretty_exceptions_enable=False)



@app.command()
def main(
    file_path:str = "/home/arthings/big_partition/data/amesHousing/AmesHousing.csv",
    cv_folds:int = 3,
):


    x,y = create_df(file_path)
    
    pca_lr = Pipeline([
        ('pca', PCA(n_components=250)),
        ('classifier', LinearRegression())
    ])

    model_dict = {
        "LinearRegression" : LinearRegression(),
        "ElasticNet" : ElasticNet(),
        "lasso" : ElasticNet(l1_ratio=1),
        "ridge" : ElasticNet(l1_ratio=0),
        #"HistGradientBoostingRegressor" : HistGradientBoostingRegressor(),
        "GradientBoostingRegressor" : GradientBoostingRegressor(),
        #"AdaBoostRegressor" : AdaBoostRegressor(),
        #"VotingRegressor" : VotingRegressor(),    
        "lr_pca" : pca_lr,
    }



    resultats = []
    for model_name, model in tqdm(model_dict.items()):
        result = cross_validate(
            model,
            x,y,
            scoring = ["neg_root_mean_squared_error"],
            cv=10
        )
        result["name"] = model_name
        resultats.append(pd.DataFrame(result))
    
    results_df = pd.concat(resultats)

    fig = sns.barplot(
        results_df,#.query("test_neg_root_mean_squared_error>-500"),
        y = "test_neg_root_mean_squared_error",
        hue = "name"    
    )

    fig
    plt.savefig("oui.png")


if __name__ == "__main__":
    app()