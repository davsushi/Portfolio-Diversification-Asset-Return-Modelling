import yfinance as yf
import pandas as pd
import numpy as np
import statsmodels.api as sm
import statsmodels.formula.api as smf
import matplotlib.pyplot as plt

nifty=yf.download("^NSEI", period="1y", interval="1d")
sbi=yf.download("SBIN.NS", period="1y", interval="1d")
icici=yf.download("ICICIBANK.NS", period="1y", interval="1d")
hdfc=yf.download("HDFCBANK.NS", period="1y", interval="1d")

lis=[nifty,sbi,icici,hdfc]
name=["nifty","sbi","icici","hdfc"]

def add_r(x):
    for i in x:
        i["Return"]=i["Close"].pct_change()*100
        i=i.dropna()

add_r(lis)
#print(nifty.info())

return_df=pd.DataFrame({})

def r_df(name,data):
    for i in range(len(data)):
        return_df[name[i]]=data[i]["Return"]

r_df(name, lis)        

res=smf.ols("hdfc ~ nifty + sbi + icici", data=return_df).fit()

params=res.params
#print(res.params["nifty"])

return_df["est hdfc"]=return_df["nifty"]*params["nifty"]+return_df["sbi"]*params["sbi"]+return_df["icici"]*params["icici"]+params["Intercept"]

plt.figure()
plt.plot(return_df["hdfc"], c="red", alpha=0.6, label="real hdfc returns")
plt.plot(return_df["est hdfc"], c="orange", alpha=0.6, label="estimated hdfc returns")
plt.legend(loc="lower right")
plt.title(f"fit of the model is : {res.rsquared:.2f}", fontname="Century Gothic", fontsize=10)
plt.show()