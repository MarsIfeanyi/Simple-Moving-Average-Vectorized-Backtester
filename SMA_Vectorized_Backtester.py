#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from itertools import product
plt.style.use("seaborn-v0_8")


# In[14]:


class SMABacktester():
    ''' Class for the vectorized backtesting of SMA-based trading strategies.
    '''
    
    def __init__(self, symbol, SMA_Short, SMA_Long, start, end):
        '''
        Parameters
        ----------
        symbol: str
            ticker symbol (instrument) to be backtested
        SMA_Short: int
            moving window in bars (e.g. days) for shorter SMA
        SMA_Long: int
            moving window in bars (e.g. days) for longer SMA
        start: str
            start date for data import
        end: str
            end date for data import
        '''
        self.symbol = symbol
        self.SMA_Short = SMA_Short
        self.SMA_Long = SMA_Long
        self.start = start
        self.end = end
        self.results = None 
        self.get_data()
        self.prepare_data()
        
    def __repr__(self):
        return "SMABacktester(symbol = {}, SMA_Short = {}, SMA_Long = {}, start = {}, end = {})".format(self.symbol, self.SMA_Short, self.SMA_Long, self.start, self.end)
        
    def get_data(self):
        ''' Imports the data from forex_pairs.csv (source can be changed).
        '''
        raw = pd.read_csv("forex_pairs.csv", parse_dates = ["Date"], index_col = "Date")
        raw = raw[self.symbol].to_frame().dropna()
        raw = raw.loc[self.start:self.end].copy()
        raw.rename(columns={self.symbol: "price"}, inplace=True)
        raw["returns"] = np.log(raw / raw.shift(1))
        self.data = raw
        
    def prepare_data(self):
        '''Prepares the data for strategy backtesting (strategy-specific).
        '''
        data = self.data.copy()
        data["SMA_Short"] = data["price"].rolling(self.SMA_Short).mean()
        data["SMA_Long"] = data["price"].rolling(self.SMA_Long).mean()
        self.data = data
        
    def set_parameters(self, SMA_Short = None, SMA_Long = None):
        ''' Updates SMA parameters and the prepared dataset.
        '''
        if SMA_Short is not None:
            self.SMA_Short = SMA_Short
            self.data["SMA_Short"] = self.data["price"].rolling(self.SMA_Short).mean()
        if SMA_Long is not None:
            self.SMA_Long = SMA_Long
            self.data["SMA_Long"] = self.data["price"].rolling(self.SMA_Long).mean()
            
    def test_strategy(self):
        ''' Backtests the SMA-based trading strategy.
        '''
        data = self.data.copy().dropna()
        data["position"] = np.where(data["SMA_Short"] > data["SMA_Long"], 1, -1) #Vectorized Operations to Buy or Sell
        data["strategy"] = data["position"].shift(1) * data["returns"] #Calculates the daily returns of strategy
        data.dropna(inplace=True)
        data["creturns"] = data["returns"].cumsum().apply(np.exp) # Cumulative Buy and Hold Returns 
        data["cstrategy"] = data["strategy"].cumsum().apply(np.exp) # Cumulative Strategy Returns
        self.results = data
       
        perf = data["cstrategy"].iloc[-1] # absolute performance of the strategy 
        # Calculate the  outperformance of the strategy relative to simply holding the asset.
        outperf = perf - data["creturns"].iloc[-1] # out-/underperformance of strategy
        return round(perf, 6), round(outperf, 6)
    
    def plot_results(self):
        ''' Plots the performance of the trading strategy and compares to "buy and hold".
        '''
        if self.results is None:
            print("Run test_strategy() first.")
        else:
            title = "{} | SMA_Short = {} | SMA_Long = {}".format(self.symbol, self.SMA_Short, self.SMA_Long)
            self.results[["creturns", "cstrategy"]].plot(title=title, figsize=(12, 8))
    
    def optimize_parameters(self, SMA_Short_range, SMA_Long_range):
        ''' Finds the optimal strategy (global maximum) given the SMA parameter ranges.

        Parameters
        ----------
        SMA_Short_range, SMA_Long_range: tuple
            tuples of the form (start, end, step size)
        '''
        
        combinations = list(product(range(*SMA_Short_range), range(*SMA_Long_range)))
        
        # test all combinations
        results = []
        for comb in combinations:
            self.set_parameters(comb[0], comb[1])
            results.append(self.test_strategy()[0])
        
        best_perf = np.max(results) # best performance
        opt = combinations[np.argmax(results)] # optimal parameters
        
        # run/set the optimal strategy
        self.set_parameters(opt[0], opt[1])
        self.test_strategy()
                   
        # create a df with many results
        many_results =  pd.DataFrame(data = combinations, columns = ["SMA_Short", "SMA_Long"])
        many_results["performance"] = results
        self.results_overview = many_results
                            
        return opt, best_perf
        
     


# In[15]:


tester = SMABacktester("EURUSD=X", 46, 137, "2016-01-01", "2020-06-30")


# In[16]:


tester.symbol


# In[17]:


tester.test_strategy()


# In[19]:


tester.results


# In[21]:


tester.plot_results()


# In[34]:


tester.set_parameters(50,200)


# In[35]:


tester.test_strategy()


# In[36]:


tester.plot_results()


# In[37]:


tester.optimize_parameters((25, 50, 1), (100, 200, 1))


# In[38]:


tester.plot_results()


# In[39]:


tester.results_overview


# In[ ]:




