import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from skrub import TableReport, TableVectorizer
import seaborn as sns
from tqdm import tqdm
import matplotlib.pyplot as plt
from typer import Typer
import warnings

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


    # data prep
    df = pd.read_csv("/home/arthings/big_partition/data/amesHousing/AmesHousing.csv")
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

    data = StandardScaler().fit_transform(vectorized)
    y = data[:,-1]
    x = data [:,2:-1]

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