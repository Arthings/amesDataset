# Hello guys

## Env setup 

This project is meant to be ran on python 3.12



```bash
uv venv --python 3.12
uv pip install -r req.txt
```

## Code running

You need to provide the path to the data as an argument for the code cli. So just change the default argument of the function.

You can then run the code using uv with the following line : 

```bash
uv run code.py
```

## Deep Learning

A neural network has been used has well in order to show off a wide range of ML algorithms.
The MSE  computed on the validation set are good. 
In order to make it different than a simple linear regression, we added one hidden layer with 1000 neurons, with a dropout rate of 50%.



