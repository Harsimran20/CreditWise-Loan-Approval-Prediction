#!/usr/bin/env python
# coding: utf-8

# In[1]:


# Import the pandas library for data manipulation and analysis
import pandas as pd

# Import the numpy library for numerical operations and array handling
import numpy as np

# Import seaborn for statistical data visualization
import seaborn as sns

# Import matplotlib's pyplot module for creating plots and charts
import matplotlib.pyplot as plt

# Import train_test_split function to split datasets into training and testing sets
from sklearn.model_selection import train_test_split


# In[2]:


# Load the loan approval dataset from a CSV file into a pandas DataFrame
df = pd.read_csv("loan_approval_data.csv")


# In[3]:


# Display the first 5 rows of the DataFrame to preview the dataset
df.head()


# In[4]:


# Display a concise summary of the DataFrame, including:
# - Number of rows and columns
# - Column names
# - Non-null value counts
# - Data types of each column
# - Memory usage
df.info()


# In[5]:


# Check the number of missing (null) values in each column of the DataFrame
df.isnull().sum()


# In[6]:


# Generate descriptive statistics summary of the DataFrame
# It provides count, mean, standard deviation, minimum, maximum,
# and quartile values (25%, 50%, 75%) for numerical columns
df.describe()


# # **Handle Missing Values**

# In[8]:


# Select all columns with object data type (categorical/text columns)
categorical_cols = df.select_dtypes(include=["object"]).columns

# Select all columns with float64 data type (numerical columns with decimal values)
numerical_cols = df.select_dtypes(include=["float64"]).columns


# In[9]:


print(categorical_cols)
print(numerical_cols)


# In[10]:


from sklearn.impute import SimpleImputer


# In[11]:


# Create an imputer object that replaces missing numerical values with the column mean
num_imputer = SimpleImputer(strategy="mean")

# Apply the imputer to numerical columns and replace missing values in those columns
df[numerical_cols] = num_imputer.fit_transform(df[numerical_cols])


# In[12]:


df


# In[13]:


# Create an imputer object to fill missing values in categorical columns
# using the most frequently occurring value (mode) in each column
cat_imputer = SimpleImputer(strategy="most_frequent")

# Apply the imputer to the categorical columns of the dataframe
# and replace missing values with the most frequent value
df[categorical_cols] = cat_imputer.fit_transform(df[categorical_cols])


# In[14]:


df.head()


# In[15]:


df.isnull().sum()


# EDA - Exploratory Data Analysis

# In[17]:


# how Balanced Are Our Classes
# Count the number of occurrences of each unique value in the 'Loan_Approved' column
classes_count =  df["Loan_Approved"].value_counts()
# Create a pie chart to show the distribution of loan approval status
plt.pie(classes_count, labels=["No", "Yes"], autopct="%1.1f%%")

# Add a title to the pie chart
plt.title("Is loan approved or not")


# In[18]:


# Analyze categories
# Count the number of occurrences for each unique value in the "Gender" column
gender_cnt = df["Gender"].value_counts()
# Create a bar plot to visualize the gender distribution
ax = sns.barplot(gender_cnt)
# Add value labels on top of each bar in the plot
ax.bar_label(ax.containers[0])


# In[19]:


# Count the number of occurrences for each unique value in the "Gender" column
edu_cnt = df["Education_Level"].value_counts()
# Create a bar plot to visualize the gender distribution
ax = sns.barplot(edu_cnt)
# Add value labels on top of each bar in the plot
ax.bar_label(ax.containers[0])


# In[20]:


# Analyze Income
# Create a histogram plot to visualize the distribution of Applicant_Income
sns.histplot(
    data=df,                 # Specify the DataFrame containing the data
    x="Applicant_Income",    # Select the column to plot on the x-axis
    bins=20                  # Divide the data into 20 histogram bins
)


# In[ ]:


# Analyze Income
# Create a histogram to visualize the distribution of Coapplicant Income
sns.histplot(
    data=df,                 # Dataset containing the variables
    x="Coapplicant_Income",  # Column to be plotted on the x-axis
    bins=20                  # Number of bins (intervals) in the histogram
)


# In[ ]:


# Outliers- box plots
# Create a box plot to visualize the distribution of Applicant Income
# based on Loan Approval status
sns.boxplot(
    data=df,                  # Input dataframe containing the dataset
    x="Loan_Approved",        # Categorical variable on the x-axis
    y="Applicant_Income",     # Numerical variable on the y-axis
)


# In[ ]:


# Create a box plot to compare Applicant Income distribution based on Loan Approval status
fig, axes = plt.subplots(2, 2)
sns.boxplot(

    data=df,                 # Dataset containing loan information

    x="Loan_Approved",       # Categorical variable shown on the x-axis

    y="Applicant_Income",    # Numerical variable shown on the y-axis

)


# In[ ]:


# Create a 2x2 grid of subplots for multiple boxplots
fig, axes = plt.subplots(2, 2)

# Create a boxplot to compare Applicant Income distribution by Loan Approval status
sns.boxplot(
    ax=axes[0, 0],
    data=df,
    x="Loan_Approved",
    y="Applicant_Income"
)

# Create a boxplot to compare Credit Score distribution by Loan Approval status
sns.boxplot(
    ax=axes[0, 1],
    data=df,
    x="Loan_Approved",
    y="Credit_Score"
)

# Create a boxplot to compare DTI (Debt-to-Income) Ratio distribution by Loan Approval status
sns.boxplot(
    ax=axes[1, 0],
    data=df,
    x="Loan_Approved",
    y="DTI_Ratio"
)

# Create a boxplot to compare Savings distribution by Loan Approval status
sns.boxplot(
    ax=axes[1, 1],
    data=df,
    x="Loan_Approved",
    y="Savings"
)

# Adjust subplot spacing automatically for better layout
plt.tight_layout()



# In[ ]:


# Credit Score with loan Approval
# Create a histogram plot to visualize the distribution of Credit Scores
# separated by Loan Approval status
sns.histplot(
    data=df,                  # Dataset containing the variables
    x="Credit_Score",         # Column plotted on the x-axis
    hue="Loan_Approved",      # Different colors for approved vs non-approved loans
    bins=20,                  # Number of histogram bins
    multiple="dodge"          # Display bars side by side instead of overlapping
)


# In[ ]:


sns.histplot(
    data=df,                  # Dataset containing the variables
    x="Applicant_Income",         # Column plotted on the x-axis
    hue="Loan_Approved",      # Different colors for approved vs non-approved loans
    bins=20,                  # Number of histogram bins
    multiple="dodge"          # Display bars side by side instead of overlapping
)


# In[ ]:


# Drop the 'Applicant_ID' column from the DataFrame since it is not needed for analysis/modeling
df = df.drop("Applicant_ID", axis=1)


# In[ ]:


df.head()
df.info()


# # Encoding

# In[ ]:


# Import LabelEncoder and OneHotEncoder for categorical data preprocessing
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
# Create an instance of LabelEncoder
le = LabelEncoder()
# Convert categorical values in 'Education_Level' column into numerical labels
df["Education_Level"] = le.fit_transform(df["Education_Level"])
# Convert categorical values in 'Loan_Approved' column into numerical labels
df["Loan_Approved"] = le.fit_transform(df["Loan_Approved"])


# In[ ]:


df.head()


# In[ ]:


print(df.columns.tolist())


# In[ ]:


df.columns = df.columns.str.strip()


# In[ ]:


from sklearn.preprocessing import OneHotEncoder
import pandas as pd

# Remove spaces from column names
df.columns = df.columns.str.strip()

cols = [
    "Employment_Status",
    "Marital_Status",
    "Loan_Purpose",
    "Property_Area",
    "Gender",
    "Employer_Category"
]

# Check missing columns
missing = [col for col in cols if col not in df.columns]

print("Missing columns:", missing)

# Keep only valid columns
valid_cols = [col for col in cols if col in df.columns]

ohe = OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore')

encoded = ohe.fit_transform(df[valid_cols])

encoded_df = pd.DataFrame(
    encoded,
    columns=ohe.get_feature_names_out(valid_cols),
    index=df.index
)

df = pd.concat([df.drop(columns=valid_cols), encoded_df], axis=1)

print(df.head())


# In[ ]:


df.head()


# In[ ]:


df.info()


# # Correlation Heatmap

# In[ ]:


# Select only numerical columns from the dataframe
# Correlation can only be calculated on numeric data
num_cols = df.select_dtypes(include="number")

# Compute correlation matrix
# Shows relationship between numerical variables
# Values range from -1 to +1
corr_matrix = num_cols.corr()

# Create a figure with custom width and height
# figsize = (width, height)
plt.figure(figsize=(15,8))

# Draw heatmap for the correlation matrix
sns.heatmap(
    
    # Data to visualize
    corr_matrix,

    # Display correlation values inside each cell
    annot=True,

    # Format values to 2 decimal places
    fmt=".2f",

    # Color theme:
    # cool colors = negative correlation
    # warm colors = positive correlation
    cmap="coolwarm"
)

# (Optional) Add title for better readability
plt.title("Correlation Heatmap")

# Display the heatmap
plt.show()


# In[ ]:


# Calculate correlation of all numerical columns with Loan_Approved
# Then sort values in descending order to identify features most positively related to loan approval
num_cols.corr()["Loan_Approved"].sort_values(ascending=False)


# # Train-Test-Split + Feature Scaling

# In[ ]:


# Separate independent features (X) and target/output variable (y)
# X contains input data used for prediction, while y contains values to predict

X = df.drop("Loan_Approved", axis=1)
y = df["Loan_Approved"]


# In[ ]:


X.head()


# In[ ]:


y.head()


# In[ ]:


# Split dataset into training and testing sets
# 80% data is used for training and 20% for testing the model performance

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,      # Reserve 20% data for testing
    random_state=42     # Ensures reproducible results
)


# In[ ]:


# Display the first 5 rows of the testing dataset
# Helps verify whether the test features are properly prepared before prediction
X_test.head()


# In[ ]:


# Standardize features by scaling them to have mean = 0 and standard deviation = 1
# This helps machine learning models perform better and prevents features with large values from dominating

from sklearn.preprocessing import StandardScaler

# Create scaler object
scaler = StandardScaler()

# Learn scaling parameters from training data and transform it
X_train_scaled = scaler.fit_transform(X_train)

# Apply the same scaling to test data using training data parameters
X_test_scaled = scaler.transform(X_test)


# In[ ]:


X_train_scaled


# # Train and Evaluate Models

# In[ ]:


# Logistic Regression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix,accuracy_score,precision_score, recall_score,f1_score
log_model = LogisticRegression()
log_model.fit(X_train_scaled,y_train)
y_pred = log_model.predict(X_test_scaled)
print("Logistic Regression Model:")
print("Precision:",precision_score(y_test,y_pred))
print("Recall:",recall_score(y_test,y_pred))
print("F1_Score:",f1_score(y_test,y_pred))
print("Accuracy:",accuracy_score(y_test,y_pred))
print("Confusion_Matrix:",confusion_matrix(y_test,y_pred))


# In[ ]:


# KNN Model
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix,accuracy_score,precision_score, recall_score,f1_score
knn_model = KNeighborsClassifier(n_neighbors = 5)
knn_model.fit(X_train_scaled,y_train)
y_pred = knn_model.predict(X_test_scaled)
print("KNN Model:")
print("Precision:",precision_score(y_test,y_pred))
print("Recall:",recall_score(y_test,y_pred))
print("F1_Score:",f1_score(y_test,y_pred))
print("Accuracy:",accuracy_score(y_test,y_pred))
print("Confusion_Matrix:",confusion_matrix(y_test,y_pred))


# In[ ]:


# Naive Bayes  Model
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import confusion_matrix,accuracy_score,precision_score, recall_score,f1_score
nb_model = GaussianNB()
nb_model.fit(X_train_scaled,y_train)
y_pred = nb_model.predict(X_test_scaled)
print("Naive Bayes Model:")
print("Precision:",precision_score(y_test,y_pred))
print("Recall:",recall_score(y_test,y_pred))
print("F1_Score:",f1_score(y_test,y_pred))
print("Accuracy:",accuracy_score(y_test,y_pred))
print("Confusion_Matrix:",confusion_matrix(y_test,y_pred))


# # Feature Engineering

# In[ ]:


# Create polynomial (squared) features to capture non-linear relationships
df["DTI_Ratio_sq"] = df["DTI_Ratio"] ** 2
df["Credit_Score_sq"] = df["Credit_Score"] ** 2

# Optional: Apply log transformation to reduce skewness in income data
# df["Applicant_Income_log"] = np.log1p(df["Applicant_Income"])

# Separate input features (X) and target variable (y)
X = df.drop(columns=["Loan_Approved", "Credit_Score", "DTI_Ratio"])
y = df["Loan_Approved"]

# Split dataset into training and testing sets
# 80% training data and 20% testing data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create StandardScaler object for feature scaling
scaler = StandardScaler()

# Fit scaler on training data and transform it
X_train_scaled = scaler.fit_transform(X_train)

# Apply same scaling to test data
X_test_scaled = scaler.transform(X_test)



# In[ ]:


X_train.head()


# In[ ]:


# Logistic regression

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score

log_model = LogisticRegression()
log_model.fit(X_train_scaled, y_train)

y_pred = log_model.predict(X_test_scaled)

# Evaluation
print("Logistic Regression Model")
print("Precision: ", precision_score(y_test, y_pred))
print("Recall: ", recall_score(y_test, y_pred))
print("F1 score: ", f1_score(y_test, y_pred))
print("Accuracy: ", accuracy_score(y_test, y_pred))
print("CM: ", confusion_matrix(y_test, y_pred))


# In[ ]:


# KNN

from sklearn.neighbors import KNeighborsClassifier

knn_model = KNeighborsClassifier(n_neighbors=5)
knn_model.fit(X_train_scaled, y_train)

y_pred = knn_model.predict(X_test_scaled)

# Evaluation
print("KNN Model")
print("Precision: ", precision_score(y_test, y_pred))
print("Recall: ", recall_score(y_test, y_pred))
print("F1 score: ", f1_score(y_test, y_pred))
print("Accuracy: ", accuracy_score(y_test, y_pred))
print("CM: ", confusion_matrix(y_test, y_pred))


# In[ ]:


# Naive Bayes

from sklearn.naive_bayes import GaussianNB

nb_model = GaussianNB()
nb_model.fit(X_train_scaled, y_train)

y_pred = nb_model.predict(X_test_scaled)

# Evaluation
print("Naive Bayes Model")
print("Precision: ", precision_score(y_test, y_pred))
print("Recall: ", recall_score(y_test, y_pred))
print("F1 score: ", f1_score(y_test, y_pred))
print("Accuracy: ", accuracy_score(y_test, y_pred))
print("CM: ", confusion_matrix(y_test, y_pred))


# In[ ]:




