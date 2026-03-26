import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import LabelEncoder
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler
from sklearn.preprocessing import StandardScaler


def helloWorld(num, food):
    """
    This function tells you the number of a food you eat on average per day.

    Args:
        num (_type_): _description_
        food (_type_): _description_
    """
    print(f"On average I eat {num} {food} per day")

def categoricalData(df):
    """
    function takes in a dataframe and returns a 
    list of the columns that have categorical data

    Args:
        df (_type_): _description_

    Returns:
        _type_: _description_
    """
    return list(df.select_dtypes(include=['object', 'category', 'bool']).columns)

def numericalData(df):
    """
    function takes in a dataframe and returns a 
    list of the columns that have numerical data

    Args:
        df (_type_): _description_

    Returns:
        _type_: _description_
    """
    return list(df.select_dtypes(include=['number']).columns)

def printAmtNA(df):
    """prints number of missing values in each column

    Args:
        df: dataframe to check for missing values
    """
    for column in df:
        print(f"{column}: {df[column].isna().sum()} missing values")

def remove_outliers_zscore(df, column, threshold):
    """
    removes values that lie outside the zscore (with some fluff)

    Args:
        df (_type_): _description_
        column (_type_): _description_
        threshold (_type_): _description_

    Returns:
        _type_: _description_
    """
    threshold = threshold
    z=np.abs((df[column] - df[column].mean()) / df[column].std())
    outlierIndices = np.where(z > threshold)[0]
    zOutlierDF = df.drop(outlierIndices)
    print("Original DataFrame Shape:", df.shape)
    print("DataFrame Shape after Removing Outliers:", zOutlierDF.shape)
    return zOutlierDF

def remove_outliers_IQR(df, cols):
    if isinstance(cols, str):
        cols = [cols]
    filtered_df = df.copy()
    for col in cols:
        Q1 = filtered_df[col].quantile(0.25)
        Q3 = filtered_df[col].quantile(0.75)
        IQR = Q3 - Q1

        minThreshold = Q1 - 1.5 * IQR
        maxThreshold = Q3 + 1.5 * IQR

        filtered_df = filtered_df[
            (filtered_df[col] >= minThreshold) &
            (filtered_df[col] <= maxThreshold)
        ]
    return filtered_df

def dataset_summary(df):
    """
    Takes in a dataframe and returns data that is useful in 
    interpretting the dataset

    Args:
        df (_type_): _description_

    Returns:
        _type_: _description_
    """
    return {
        "shape": df.shape,
        "columns": list(df.columns),
        "missing_values": df.isnull().sum(),
        "dtypes": df.dtypes,
        "duplicates": df.duplicated().sum()
    }

def oneHotEncoding(df, col, categories_order):
    """
    For a given dataframe and a given column creates a oneHotDF and prints the head

    Args:
        df (_type_): _description_
        col (_type_): _description_
    """
    encoder = OneHotEncoder(
        categories=categories_order,
        sparse_output=False,
        handle_unknown="ignore"
    )

    encoded = encoder.fit_transform(df[[col]])

    one_hot_df = pd.DataFrame(
        encoded,
        columns=encoder.get_feature_names_out([col]),
        index=df.index
    )

    return pd.concat([df.drop(columns=[col]), one_hot_df], axis=1)


def labelEncoding(df, columns):
    """
    Given a data frame and a column(s) return a cleaned data frame with numerical 
    values based off label encoding principles

    Args:
        df (_type_): _description_
        columns (_type_): _description_

    Returns:
        _type_: _description_
    """
    cleanedDF = df.copy()
    for col in columns:
        lab = LabelEncoder()
        cleanedDF[col] = lab.fit_transform(cleanedDF[col])
        
    return cleanedDF


def getLabelList(n):
    labelList = []
    for i in range(n):
        labelList.append(i)
    return labelList

def makeBoxPlot(df, col):
    plt.figure()
    sns.boxplot(data=df, y=col)
    plt.title(f"Box Plot of {col}")
    plt.show()


def standardScaler(df, cols):
    """
    Scales columns in a DataFrame using StandardScaler.
    Accepts single column string or list of columns.
    """
    scaler = StandardScaler()
    StandardizedDF = df.copy()
    
    # Make cols always a list
    if isinstance(cols, str):
        cols = [cols]
    
    # Ensure the data is 2D (important for single column Series)
    for col in cols:
        data = StandardizedDF[[col]]  # double brackets → DataFrame
        StandardizedDF[col] = scaler.fit_transform(data)
    
    return StandardizedDF

def normmalScaler(df, cols):
    scaler = MinMaxScaler()
    normalizedDF = df.copy()
    normalizedDF[[cols]] = scaler.fit_transform(normalizedDF[[cols]])
    return normalizedDF