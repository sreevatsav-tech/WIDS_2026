from mylib.linear import *
from mylib.logistic import *
from mylib.utils import *

from wids_data import *

roll = "25B1024"
X, y = w1_regression(roll)

theta = ols(X, y)
print("OLS coefficients:", theta)