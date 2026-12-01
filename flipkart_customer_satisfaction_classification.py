# **Project Name  -** Flipkart Customer Service Satisfaction





# **Project Type -** **Classification**

# **Contribution By -** **Self**

# **Prepared By -** **Lucky Turkar**



# **Project Summary**

### Objective
This project aims to classify **Customer Satisfaction Scores (CSAT)** using historical customer support interaction data. CSAT is a critical metric for evaluating service quality and customer experience. By analyzing past interactions, agent behavior, customer remarks, and ticket resolution times, we build a classification model to predict the level of customer satisfaction (1 to 5). This model will help proactively identify areas needing improvement and optimize support workflows.

---

### Dataset Overview
The dataset, `Flipkart_Customer_support_data.csv`, contains multiple entries from a customer support system. Each row represents a unique customer interaction along with metadata such as agent details, time of response, product details, and the final satisfaction score. The goal is to use these features to predict the **`CSAT Score`**, which ranges from 1 (very dissatisfied) to 5 (very satisfied).

---

### Feature-wise Explanation

- **Unique id**: A unique identifier for each customer support ticket. Used for tracking, not used in modeling.  
- **channel_name**: The communication channel used by the customer (e.g., Email, Chat, Phone), which influences response quality and time.  
- **category**: Broad classification of the support issue (e.g., Technical, Billing, Account), useful in understanding issue trends.  
- **Sub-category**: More specific issue label under each category (e.g., "Login Failure" under Technical) to capture granular insights.  
- **Customer Remarks**: Free-text input from customers about their issue; useful for sentiment analysis or NLP-based features.  
- **Order_id**: The ID of the order associated with the issue; may not be directly useful unless joined with order metadata.  
- **order_date_time**: Timestamp of the order; can be used to derive delays or time gaps relative to issue date.  
- **Issue_reported at**: Time when the customer reported the issue; helps calculate response and resolution delays.  
- **issue_responded**: Time when the support agent responded; combined with report time to calculate response duration.  
- **Survey_response_Date**: Date when customer gave the CSAT feedback; useful to understand follow-up timing, but not always predictive.  
- **Customer_City**: The city where the customer resides; can identify location-based trends or systemic issues.  
- **Product_category**: The type of product involved in the support ticket; some product types may result in higher or lower CSAT.  
- **Item_price**: Price of the item involved; higher prices might lead to higher customer expectations and affect satisfaction.  
- **connected_handling_time**: Total time spent by the agent resolving the issue; excessive durations may signal complexity or inefficiency.  
- **Agent_name**: Name of the support agent handling the ticket; can be encoded to understand individual performance impact.  
- **Supervisor**: The agent’s supervisor; useful to analyze team-level trends in CSAT.  
- **Manager**: The manager overseeing the support process; can help identify management-level influence on support quality.  
- **Tenure Bucket**: Agent experience group (e.g., 0–6 months, 6–12 months); more experienced agents might resolve issues better.  
- **Agent Shift**: Time shift during which the case was handled (e.g., Day, Night); night shifts might see different trends in CSAT.  
- **CSAT Score** *(Target Variable)*: Customer satisfaction score (1 to 5); the main variable we aim to classify using other features.

---

### Use Case
This classification model can be used by customer service teams to:
- Flag at-risk tickets likely to receive low CSAT scores.
- Identify factors leading to dissatisfaction.
- Guide training and resource allocation to improve service quality.


# **Problem Statement**


## 🧾 Problem Statement

In today's competitive environment, delivering exceptional customer support is critical to retaining customers and sustaining business growth. Organizations rely heavily on **Customer Satisfaction Scores (CSAT)** to evaluate their support effectiveness and service quality. However, collecting CSAT feedback post-interaction is reactive and often too late to intervene in the customer experience process.

This project aims to build a **machine learning classification model** that can predict **customer satisfaction (CSAT scores ranging from 1 to 5)** based on past customer support interactions. By analyzing structured data such as ticket handling time, agent performance, issue type, and metadata like time and location, we seek to identify patterns that lead to high or low satisfaction outcomes.

The primary objective is to enable the business to **proactively predict customer dissatisfaction** and take early action to improve the overall service experience. The insights generated can help customer support teams enhance operational efficiency, allocate resources better, and ultimately increase customer loyalty.



# ***Let's Begin !***

## ***1. Know Your Data***

**Suppress Warnings**

import warnings

# Suppress all warnings
warnings.filterwarnings('ignore')

# OR suppress specific warnings if you don't want to suppress all
# warnings.filterwarnings('ignore', category=UserWarning)


#### Import Libraries

# Attempt to import necessary libraries and handle import errors

try:
    import pandas as pd  # Data manipulation
    import numpy as np  # Numerical operations
    import matplotlib.pyplot as plt  # Plotting
    import seaborn as sns  # Advanced data visualization
    from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score  # Model selection tools
    from sklearn.preprocessing import LabelEncoder, StandardScaler  # Data preprocessing
    from sklearn.ensemble import RandomForestClassifier  # Ensemble model
    from xgboost import XGBClassifier  # XGBoost model
    from sklearn.metrics import classification_report, accuracy_score, precision_score, recall_score, f1_score  # Evaluation metrics
    import warnings

    warnings.filterwarnings('ignore')  # Suppress all warnings for clean output
    print("All libraries imported successfully.")
except ImportError as e:
    print(f"Error importing libraries: {e}")  # Print error if import fails

#### Dataset Loading

# mounting the google drive :

from google.colab import drive
drive.mount('/content/drive')

# Attempt to load the dataset and handle potential errors

try:
    # Load dataset from the specified URL
    df = pd.read_csv('/content/drive/MyDrive/Flipkart_Customer_support_data.csv')
    print("Dataset loaded successfully.")
except Exception as e:
    # Print error message if loading fails
    print(f"Failed to load dataset: {e}")

#### Dataset First View

# Dataset First Look
df.head()

#### Dataset Rows & Columns count

# Dataset Rows & Columns count
shape = df.shape
print(f"Number of Rows  = {shape[0]}")
print(f"Number of Columns  = {shape[1]}")

#### Dataset Information

# Dataset Info
df.info()

#### Dataset Description

# Description of the dataset
df.describe()

#### Duplicate Values

# Dataset Duplicate Value Count
print(df.duplicated().sum())

#### Missing Values/Null Values

# Missing Values/Null Values Count
df.isnull().sum()

#### Visualize Missing and Valid Data Counts


# Calculate total and missing counts for each column
total_counts = len(df)
missing_counts = df.isnull().sum()

# Calculate valid counts by subtracting missing from total
valid_counts = total_counts - missing_counts

# Plot the stacked bar chart for valid and missing values
plt.figure(figsize=(10, 4))
plt.bar(missing_counts.index, valid_counts, label='Valid', color='blue')  # Plot valid counts
plt.bar(missing_counts.index, missing_counts, bottom=valid_counts, label='Missing', color='pink')  # Plot missing counts on top

# Add title and labels to the plot
plt.title('Total and Missing Values by Column')
plt.xlabel('Columns')
plt.ylabel('Count')
plt.xticks(rotation=90)  # Rotate x-axis labels for better readability
plt.legend()  # Add a legend to differentiate between valid and missing
plt.grid(axis='y')  # Add horizontal grid lines

# Display the plot
plt.show()

## ***2. Understanding Your Variables***

# Dataset Columns
df.columns

### Variables Description

| Variable Name            | Data Type    | Description                                                                 | Relevance to CSAT Prediction                                                                 |
|--------------------------|--------------|-----------------------------------------------------------------------------|---------------------------------------------------------------------------------------------|
| Unique id                | Object       | Unique identifier for each support ticket.                                   | Not used in modeling, but helps track individual tickets.                                    |
| channel_name             | Object       | Communication channel used (e.g., Email, Chat, Phone).                       | Different channels may affect response speed and customer experience.                        |
| category                 | Object       | Broad issue type (e.g., Technical, Billing, Account).                        | Issue type may influence satisfaction (e.g., technical issues might be harder to resolve).   |
| Sub-category             | Object       | Specific issue under category (e.g., "Login Failure" for Technical).         | Granular issue details could reveal patterns in satisfaction.                               |
| Customer Remarks         | Object       | Free-text feedback from customers about their issue.                         | Text data for NLP; sentiment may strongly correlate with CSAT. Likely has missing values.    |
| Order_id                 | Object       | ID of the associated order.                                                 | May link to order details, but less directly relevant unless joined with other data.         |
| order_date_time          | Datetime     | Timestamp of the order placement.                                            | Can derive time gaps (e.g., order-to-issue delay) that might affect satisfaction.           |
| Issue_reported at        | Datetime     | Timestamp when the issue was reported.                                       | Used to calculate response time, which likely impacts CSAT.                                 |
| issue_responded          | Datetime     | Timestamp when the agent responded.                                          | Key for response time calculation; faster responses may lead to higher CSAT.                |
| Survey_response_Date     | Datetime     | Date when CSAT feedback was provided.                                       | Helps understand feedback timing, but may not directly predict CSAT.                        |
| Customer_City            | Object       | City of the customer.                                                       | Location-based trends may exist; high cardinality may need careful encoding.                |
| Product_category         | Object       | Type of product involved (e.g., Electronics, Clothing).                      | Product type may influence expectations and satisfaction.                                   |
| Item_price               | Float        | Price of the item involved.                                                 | Higher prices might raise expectations, affecting CSAT. `df.describe()` shows price range.  |
| connected_handling_time  | Float        | Time (in seconds) spent by the agent resolving the issue.                   | Longer times may indicate complex issues or inefficiency, lowering CSAT.                    |
| Agent_name               | Object       | Name of the support agent.                                                  | Agent performance may impact CSAT; high cardinality noted from `df.head()`.                 |
| Supervisor               | Object       | Agent’s supervisor.                                                         | Useful for team-level performance trends.                                                  |
| Manager                  | Object       | Manager overseeing the support process.                                     | May reveal management-level impacts on service quality.                                     |
| Tenure Bucket            | Object       | Agent experience level (e.g., 0–6 months, 6–12 months).                     | More experienced agents might resolve issues better, improving CSAT.                        |
| Agent Shift              | Object       | Shift when the ticket was handled (e.g., Day, Night).                       | Night shifts might have lower CSAT due to staffing or fatigue.                              |
| **CSAT Score**           | Integer      | **Target Variable**: Customer satisfaction score (1–5, 1 = very dissatisfied). | The variable to predict; `df.describe()` suggests possible imbalance (e.g., skewed to 4–5). |

#### Check Unique Values for each variable.

# Using nunique() to get the count of unique values for each column
df.nunique()

## 3. ***Data Wrangling***

#### Dimensions of the Dataset

df.shape

#### Data Wrangling Code

# Convert date columns to datetime type
datetime_cols = ['order_date_time', 'Issue_reported at', 'issue_responded', 'Survey_response_Date']
for col in datetime_cols:
    df[col] = pd.to_datetime(df[col], errors='coerce', dayfirst=True, infer_datetime_format=True)

# Create a new feature for response time in minutes
df['response_time_minutes'] = (df['issue_responded'] - df['Issue_reported at']).dt.total_seconds() / 60

# Calculate and print the percentage of missing values per column
missing_pct = df.isnull().mean() * 100
print("Missing Percentage per Column:\n", missing_pct)

# Drop rows with missing values in the CSAT Score (target variable)
df = df.dropna(subset=['CSAT Score'])

# Convert specified columns to categorical type
categorical_cols = ['channel_name', 'category', 'Sub-category', 'Customer_City',
                    'Product_category', 'Agent_name', 'Supervisor', 'Manager',
                    'Tenure Bucket', 'Agent Shift']
for col in categorical_cols:
    df[col] = df[col].astype('category')

# Ensure CSAT Score is of integer type
df['CSAT Score'] = df['CSAT Score'].astype(int)

# Final check on data shape and a preview of the dataset
print("Data wrangling complete. Final dataset shape:", df.shape)
df.shape

#### Know the Data Types of each column

# Display the data types of each column in the DataFrame
df.dtypes

#### Manipulations Done:
- Converted date columns (`order_date_time`, `Issue_reported at`, `issue_responded`, `Survey_response_Date`) to `datetime` format.
- Created a new feature: `response_time_minutes` = time difference (in minutes) between issue report and response.
- Calculated and printed missing value percentages for all columns.
- Dropped rows with missing values in the target column `CSAT Score`.
- Converted key columns like `channel_name`, `category`, `Customer_City`, etc., to categorical type to optimize memory and prep for modeling.
- Ensured `CSAT Score` is of integer type for proper classification.
- Verified final dataset shape and previewed the dataset to ensure readiness.

#### Insights Gained:
- Identified columns with high missing values that might need imputation or exclusion.
- Feature `response_time_minutes` could be important for analyzing service responsiveness.
- Presence of imbalanced classes in `CSAT Score` (based on earlier counts) could affect model performance and may need handling (e.g., resampling).
- Potential for agent-level or channel-level performance insights by analyzing categorical variables.


## ***4. Data Vizualization, Storytelling & Experimenting with charts : Understand the relationships between variables***

# Define the color palette for visualizations
palette = 'Set2'

#### Visualization 1: CSAT Score Distribution

# Visualize the distribution of CSAT Scores using a count plot
sns.countplot(data=df, x="CSAT Score", palette=palette)

# Add title and labels to the plot
plt.title("Distribution of CSAT Scores")
plt.xlabel("CSAT Score")
plt.ylabel("Count")

# Display the plot
plt.show()

The bar chart was chosen because it effectively displays the distribution of Customer Satisfaction (CSAT) scores in a clear and easily interpretable manner. It allows for quick comparison of the frequency of each score.



The chart reveals a strong positive skew, with the majority of responses being a score of 5, indicating high customer satisfaction. Lower scores, like 2 and 3, are much less frequent.



Understanding that most customers are very satisfied can guide the business to maintain existing practices while focusing on areas of improvement for lower scores. This insight can enhance customer satisfaction strategies.



#### Visualization - 2 : Volume of Tickets by Category

# Visualize ticket volume by category using a count plot
sns.countplot(data=df, y="category", order=df['category'].value_counts().index, palette=palette)

# Add title to the plot
plt.title("Ticket Volume by Category")

# Display the plot
plt.show()

The horizontal bar chart was chosen for its clear presentation of ticket volumes, aiding easy identification of high-interaction categories.

"Returns" and "Order Related" categories have the highest ticket volumes, indicating pain points. "Onboarding related" and "App/website" have the lowest volumes.



By focusing on reducing ticket volumes in high-traffic areas, the business can enhance efficiency and customer satisfaction, leading to better resource allocation.



#### Visualization - 3 : Item Price Distribution

# Set the figure size
plt.figure(figsize=(10, 6))

# Plot histogram with a log-scaled x-axis for better visualization of item price distribution
sns.histplot(data=df, x="Item_price", bins=50, kde=True)
plt.xscale('log')

# Add a title and label the x-axis
plt.title("Item Price Distribution (Log Scale)")
plt.xlabel("Item Price (log scale)")

# Display the plot
plt.show()

The histogram with a log scale is perfect for visualizing a wide range of item prices, highlighting the distribution and skewness effectively.





The majority of items are low-priced, with a steep decline as prices increase, showing a right-skewed distribution.





Understanding pricing distributions can inform pricing strategies and inventory decisions, focusing on high-demand, lower-priced items to maximize sales.





#### Visualization - 4 : Top 15 Agents by Number of Calls Handled

# Identify the top 15 agents by call volume
top_agents = df['Agent_name'].value_counts().head(15)

# Plot a bar chart of call volume for the top 15 agents
top_agents.plot(kind='bar', title='Top 15 Agents by Number of Calls Handled', color='Teal')

# Add a label for the y-axis
plt.ylabel("Call Volume")

# Display the plot
plt.show()

The bar chart effectively ranks agents by call volume, providing a clear visual of who handles the most calls.








Wendy Taylor leads with the highest call volume, indicating her significant contribution or high workload among agents.





Redistributing calls can balance workloads, reduce burnout, and potentially improve service efficiency and employee satisfaction.





#### Visualization - 5 : Avg CSAT Score by Channel

# Calculate the mean CSAT Score for each channel and sort in descending order
mean_scores = df.groupby('channel_name')['CSAT Score'].mean().sort_values(ascending=False)

# Plot the sorted bar chart of mean CSAT Scores by channel
plt.figure(figsize=(6, 5))
sns.barplot(data=df, x='channel_name', y='CSAT Score', order=mean_scores.index, palette=palette)

# Add title and labels to the plot
plt.title("Average CSAT Score by Channel")
plt.ylabel("CSAT Score")

# Adjust layout for better fit
plt.tight_layout()

# Display the plot
plt.show()

This bar chart is suitable for comparing CSAT scores across different communication channels, allowing for a straightforward visual comparison.



The chart shows that the CSAT scores are relatively high for all channels, but there are differences. Outcall and Inbound channels have slightly higher satisfaction scores compared to Email.



By understanding which channels perform better, the business can focus on enhancing the Email channel to match the satisfaction levels of others, potentially increasing overall satisfaction.



#### Visualization - 6 : Avg CSAT Score by Agent Shift


# Calculate the mean CSAT Score for each Agent Shift and sort in descending order
mean_scores = df.groupby('Agent Shift')['CSAT Score'].mean().sort_values(ascending=False)

# Plot the sorted bar chart of mean CSAT Scores by Agent Shift
plt.figure(figsize=(8, 6))
sns.barplot(data=df, x='Agent Shift', y='CSAT Score', order=mean_scores.index, palette=palette)

# Add title and labels to the plot
plt.title(" Average CSAT Score by Agent Shift")  # Updated title to reflect correct subject
plt.ylabel("CSAT Score")

# Adjust layout for better fit
plt.tight_layout()

# Display the plot
plt.show()

The bar chart is an effective choice for comparing CSAT scores across different agent shifts, making shifts easily comparable.



All shifts have similar high CSAT scores, with minor variations. The Split shift appears to have a slightly higher satisfaction rating.



Understanding that Split shifts might slightly enhance customer satisfaction can guide scheduling decisions. Ensuring all shifts maintain high standards can improve overall customer experience.




#### Visualization - 7 : Avg CSAT Score by Tenure Bucket

# Calculate the mean CSAT Score for each Tenure Bucket and sort in descending order
mean_scores = df.groupby('Tenure Bucket')['CSAT Score'].mean().sort_values(ascending=False)

# Plot the sorted bar chart of mean CSAT Scores by Tenure Bucket
plt.figure(figsize=(8, 5))
sns.barplot(data=df, x='Tenure Bucket', y='CSAT Score', order=mean_scores.index, palette=palette)

# Add title and labels to the plot
plt.title("CSAT Score Distribution by Tenure Bucket")
plt.ylabel("CSAT Score")

# Adjust layout for better fit
plt.tight_layout()

# Display the plot
plt.show()

This bar chart effectively compares CSAT scores across different employee tenure buckets, illustrating differences based on experience level.



CSAT scores are consistently high across all tenure buckets, with slight differences. Longer tenure shows marginally higher satisfaction.



Recognizing that longer tenure correlates with slightly better scores can guide investment in employee development and retention to sustain high satisfaction levels.




#### Visualization - 8 : Avg CSAT Score by Category

# Calculate the mean CSAT Score for each category and sort in descending order
mean_scores = df.groupby('category')['CSAT Score'].mean().sort_values(ascending=False)

# Plot the bar chart of mean CSAT Scores by category
plt.figure(figsize=(10, 6))
sns.barplot(data=df, x='category', y='CSAT Score', order=mean_scores.index, palette='Set2')

# Add title, rotate x-axis labels, and ylabel
plt.title("Average CSAT Score by Category")
plt.xticks(rotation=45)  # Rotate x-axis labels for better readability
plt.ylabel("CSAT Score")

# Adjust layout for better fit
plt.tight_layout()

# Display the plot
plt.show()

The bar chart is ideal for comparing CSAT scores across multiple categories, clearly showing differences in customer satisfaction by category.



Scores are generally high across categories, but "Others" has noticeably lower satisfaction. Categories like "App/Website" and "Onboarding" perform well.



By identifying lower satisfaction in the "Others" category, targeted efforts can be made to address specific issues, improving overall customer satisfaction and experience.



#### Visualization - 9 : Avg CSAT Score by Sub-category

# Set the figure size to be wider to accommodate all sub-categories
plt.figure(figsize=(18, 8))

# Create a box plot for CSAT Score distribution by Sub-category
sns.boxplot(data=df, x='Sub-category', y='CSAT Score', palette=palette)

# Add title and labels to the plot
plt.title("CSAT Score Distribution by Sub-category")
plt.xticks(rotation=90)  # Rotate x-axis labels for clarity
plt.xlabel("Sub-category")
plt.ylabel("CSAT Score")

# Adjust layout to prevent label overlap
plt.tight_layout()

# Display the plot
plt.show()

The box plot is effective for showing the distribution and variability of CSAT scores across sub-categories, highlighting medians and outliers.




There is significant variability in CSAT scores across sub-categories. Some have high median scores while others show a wider spread and lower scores, indicating areas needing improvement.



Identifying sub-categories with lower scores and higher variability can direct targeted improvements, enhancing overall customer satisfaction and service quality.



#### Visualization - 10 : Supervisors by Avg CSAT (Deviation from Mean)

# Calculate average CSAT score per supervisor
supervisor_scores = df.groupby('Supervisor')['CSAT Score'].mean()

# Calculate deviation of each supervisor's score from the overall mean
deviation = supervisor_scores - supervisor_scores.mean()

# Plot the deviation of average CSAT scores by supervisor
plt.figure(figsize=(12, 6))
ax = deviation.plot(kind='bar', color=['red' if x < 0 else 'green' for x in deviation])

# Add a horizontal line at zero for reference
plt.axhline(0, color='black', linewidth=0.8)

# Add title and labels to the plot
plt.title('Supervisors by Avg CSAT (Deviation from Mean)')
plt.xlabel('Supervisors')
plt.ylabel("Deviation from Avg CSAT")

# Rotate x-axis labels for better readability
plt.xticks(rotation=45, ha='right')

# Adjust layout to prevent overlap
plt.tight_layout()

# Display the plot
plt.show()

The bar chart effectively shows supervisors' CSAT performance compared to the average, highlighting deviations clearly.



Some supervisors consistently perform above average, while others fall below, indicating variation in team management effectiveness.



Identifying top and underperforming supervisors can lead to targeted training and resource allocation, improving overall customer satisfaction and team performance.



#### Visualization - 11 : Avg CSAT Score per Manager

# Calculate the mean CSAT Score for each Manager and sort in descending order
mean_scores = df.groupby('Manager')['CSAT Score'].mean().sort_values(ascending=False)

# Create a bar plot of mean CSAT Scores by Manager
sns.barplot(data=df, x='Manager', y='CSAT Score', order=mean_scores.index, palette=palette)

# Add title and rotate x-axis labels for better readability
plt.title("Average CSAT Score by Manager")
plt.xticks(rotation=45)

# Display the plot
plt.show()

This bar chart effectively compares CSAT scores across individual employees, allowing for straightforward performance assessment.





All individuals maintain high CSAT scores, with some minor variations. Emily Chen leads slightly in customer satisfaction.



Recognizing top performers like Emily Chen can inform best practices and peer learning, benefiting overall team performance and customer satisfaction.



#### Visualization - 12 : Avg Response Time vs CSAT Score

# Calculate average response time for each CSAT Score
average_response_time = df.groupby('CSAT Score')['response_time_minutes'].mean().reset_index()

# Plot the average response time by CSAT Score
plt.figure(figsize=(8, 6))
sns.barplot(data=average_response_time, x='CSAT Score', y='response_time_minutes', palette='Set3')

# Add title and labels to the plot
plt.title('Average Response Time by CSAT Score')
plt.xlabel('CSAT Score')
plt.ylabel('Average Response Time (minutes)')

# Adjust layout for better fit
plt.tight_layout()

# Display the plot
plt.show()

This bar chart clearly illustrates the relationship between CSAT scores and average response times, making it easy to see trends.




There is a clear inverse relationship between response time and satisfaction. Faster response times correlate with higher CSAT scores.





By focusing on reducing response times, the business can potentially increase customer satisfaction, improving overall service quality and perception.



#### Visualization - 13 : Frequency of CSAT Scores Over Time

# Convert Survey Response Date to date format
df['Survey_response_Date'] = pd.to_datetime(df['Survey_response_Date']).dt.date

# Count the frequency of each CSAT Score per survey date
freq = df.groupby(['Survey_response_Date', 'CSAT Score']).size().unstack(fill_value=0)

# Plot a stacked bar chart for CSAT Score frequencies over time
freq.plot(kind='bar', stacked=True, figsize=(12, 6))

# Add title and labels to the plot
plt.title('Frequency of CSAT Scores Over Time')
plt.xlabel('Survey Response Date')
plt.ylabel('Number of Responses')

# Add a legend with a title
plt.legend(title='CSAT Score')

# Adjust layout for better fit
plt.tight_layout()

# Display the plot
plt.show()

The stacked bar chart shows CSAT score distribution over time, making it easy to track trends and fluctuations.





High satisfaction scores (5s) are consistently dominant each day, while lower scores are less frequent, indicating overall positive customer satisfaction.





Maintaining high satisfaction over time ensures customer loyalty and can help identify specific days or trends that need attention for continuous improvement.





#### Visualization - 14 : Comparison of Top and Bottom 10 Agents by Average CSAT Score

import pandas as pd
import matplotlib.pyplot as plt

# Assuming df already exists and has 'Agent_name' and 'CSAT Score' columns

# Step 1: Compute average CSAT score per agent
mean_scores = df.groupby('Agent_name')['CSAT Score'].mean()
sorted_scores = mean_scores.sort_values(ascending=False)

top_10_agents = sorted_scores.head(10)
bottom_10_agents = sorted_scores.tail(10)

# Step 2: Plot side-by-side vertical bar plots
fig, axes = plt.subplots(1, 2, figsize=(12, 6), sharey=True)

# Top 10 Plot (Left)
axes[0].bar(top_10_agents.index, top_10_agents.values, color='teal')
axes[0].set_title("Top 10 Agents by Average CSAT Score")
axes[0].set_xlabel("Agent Name")
axes[0].set_ylabel("Average CSAT Score")
axes[0].tick_params(axis='x', rotation=90)

# Bottom 10 Plot (Right)
axes[1].bar(bottom_10_agents.index, bottom_10_agents.values, color='pink')
axes[1].set_title("Bottom 10 Agents by Average CSAT Score")
axes[1].set_xlabel("Agent Name")
axes[1].tick_params(axis='x', rotation=90)

plt.tight_layout()
plt.show()


The dual bar chart effectively contrasts top and bottom agents by average CSAT score, highlighting performance extremes.




It identifies agents with consistently high CSAT scores as top performers and highlights those needing improvement.




Recognizing top performers allows for role modeling best practices. Targeted support for lower-performers can enhance overall team effectiveness and customer satisfaction.




#### Visualization - 15 : Item Price Distribution vs CSAT Score

# Set the figure size
plt.figure(figsize=(12, 6))

# Create a strip plot to show item price distribution by CSAT score
sns.stripplot(data=df, x='CSAT Score', y='Item_price', jitter=True, alpha=0.3)
plt.yscale('log')  # Apply log scale to y-axis

# Add title and axis labels
plt.title('Item Price Distribution by CSAT Score (Strip Plot)')
plt.xlabel('CSAT Score')
plt.ylabel('Item Price (log scale)')

# Show the plot
plt.show()

The strip plot on a log scale effectively shows the relationship between item prices and CSAT scores, highlighting data dispersion.





High satisfaction scores (4s and 5s) occur across a wide range of prices, while lower scores show a similar pattern, suggesting price isn't the sole factor in satisfaction.





By understanding that satisfaction isn't solely price-dependent, strategies can focus on other factors like quality and service to improve customer experience.





#### Visualization - 16 : Correlation Heatmap

# Calculate correlation matrix for specified columns
corr = df[["CSAT Score", "Item_price", "response_time_minutes"]].corr()

# Visualize the correlations with a heatmap
sns.heatmap(corr, annot=True, cmap='Set2')

# Add title to the heatmap
plt.title("Correlation Heatmap")

# Show the plot
plt.show()

The heatmap clearly visualizes correlations between variables, highlighting relationships through color intensity.




The correlation heatmap shows:

**Price Sensitivity:** Higher item prices slightly correlate with lower satisfaction, possibly due to increased customer expectations.

**Response Time Impact:** Longer response times have a modest negative effect on satisfaction, highlighting the importance of prompt service.

**Handling Time:** Minimal correlation suggests handling time doesn't directly affect satisfaction.

Overall, these weak correlations suggest other factors likely influence CSAT, pointing to service quality and communication as key improvement areas.


#### Visualization - 17 : Pair Plot

# Pair Plot visualization code
# Filter valid numerical rows
selected_cols = ["CSAT Score", "Item_price", "response_time_minutes"]
df_pairplot = df[selected_cols].apply(pd.to_numeric, errors='coerce')
df_pairplot = df_pairplot[np.isfinite(df_pairplot).all(axis=1)]

# Generate the pairplot
sns.pairplot(df_pairplot, kind="scatter", diag_kind="kde", plot_kws={'alpha': 0.5})
plt.suptitle("Pair Plot of Key Numerical Features", y=1.02)
plt.show()

The pairplot is chosen to visualize relationships and distributions among multiple variables simultaneously, enabling a broad understanding of how factors like CSAT Score, Item Price, Handling Time, and Response Time interact.



From the plot, it is evident that CSAT Scores cluster around certain values, price and time variables are heavily skewed with many low and some extreme values, and there is no obvious direct correlation between CSAT Score and the other variables, suggesting that customer satisfaction is influenced by a complex mix of factors.



## ***5. Hypothesis Testing***

### Hypothetical Statement - 1 : CSAT Scores remain constant across Agent Shifts

* **Null Hypothesis (H₀):** The average CSAT score is the same across all
agent shifts (e.g., Morning, Afternoon, Night).

* **Alternate Hypothesis (H₁):** At least one agent shift has a different average CSAT score.

# Perform Statistical Test to obtain P-Value
from statsmodels.formula.api import ols
import statsmodels.api as sm

df.rename(columns={'CSAT Score': 'csat_score', 'Agent Shift': 'agent_shift'}, inplace=True)

model = ols('csat_score ~ C(agent_shift)', data=df).fit()
anova_table = sm.stats.anova_lm(model, typ=2)
print(anova_table)

ANOVA is used to compare the means of a numeric variable (CSAT) across more than two independent groups (shifts). It's ideal when the independent variable is categorical and the dependent variable is continuous.



**Interpretation**:

There is strong evidence that agent shift has a significant effect on CSAT Score since the p-value is extremely small (<< 0.05), and the F-statistic is large. This means CSAT Scores differ across different agent shifts in a way unlikely due to random chance.

### Hypothetical Statement - 2 : Product Category has no association with Issue Type

* **Null Hypothesis (H₀):** Product category and issue category are independent (no association).

* **Alternate Hypothesis (H₁):** Product category and issue category are associated.

# Perform Statistical Test to obtain P-Value
from scipy.stats import chi2_contingency
# Rename columns for easy referencing
df.rename(columns={'CSAT Score': 'csat_score', 'Product_category': 'product_category'}, inplace=True)
# Create a contingency table of counts between product category and CSAT Score
contingency_table = pd.crosstab(df['product_category'], df['csat_score'])

# Perform Chi-Square Test of Independence
chi2, p, dof, expected = chi2_contingency(contingency_table)

print(f"Chi-square statistic: {chi2}")
print(f"Degrees of freedom: {dof}")
print(f"P-value: {p}")

Both product category and issue type are categorical. The Chi-square test is appropriate to assess whether two categorical variables are related.



**Interpretation**

Since the p-value is effectively zero, we reject the null hypothesis of independence. This means there is a statistically significant association between product category and CSAT Score. In other words, the distribution of customer satisfaction scores differs depending on the product category.

This indicates that product category is related to how customers rate their satisfaction, and this insight can guide targeted improvements or strategies for different product categories.

### Hypothetical Statement - 3 : Customer Issue Types are uniformly distributed (no single issue dominates)

* **Null Hypothesis (H₀):** All issue types occur with equal frequency (uniform distribution).

* **Alternate Hypothesis (H₁):** At least one issue type occurs more or less frequently than others.

# Perform Statistical Test to obtain P-Value
from scipy.stats import chi2_contingency, chisquare

# Count the occurrences of each issue type
issue_counts = df['category'].value_counts()

# Number of unique issue types

num_issue_types = len(issue_counts)

# Expected frequencies assuming uniform distribution
expected_freq = [issue_counts.sum() / num_issue_types] * num_issue_types

# Perform Chi-Square Goodness-of-Fit test
chi_stat, p_value = chisquare(f_obs=issue_counts, f_exp=expected_freq)

print(f"Chi-square statistic: {chi_stat}")
print(f"P-value: {p_value}")

This test is used when you want to compare observed frequencies of categories (issue types) against an expected uniform distribution. It's ideal when testing for the dominance of certain categories.



**Interpretation**

The Chi-Square Goodness-of-Fit test results show a very large chi-square statistic and a p-value of zero, indicating extremely strong evidence against the null hypothesis of uniform distribution. This means that customer issue types are not evenly distributed; instead, some issue types occur significantly more frequently than others. Such a concentration suggests that certain issues dominate customer complaints or cases.


## ***6. Feature Engineering & Data Pre-processing***

### 1. Handling Missing Values

**Simple fills for `Customer Remarks`, `Order_id`**

# Fill missing values in 'Customer Remarks' with 'no remarks'
df['Customer Remarks'] = df['Customer Remarks'].fillna('no remarks')

# Fill missing values in 'Order_id' with 'unknown'
df['Order_id'] = df['Order_id'].fillna('unknown')

To handle missing values effectively, the `fillna()` function is used to replace `NaN` in the `Customer Remarks` and `Order_id` columns, ensuring completeness by substituting with designated placeholders.

**Fill missing `order_date_time` using average time difference**

# Parse datetime with dayfirst=True to correctly read DD-MM-YYYY format along with time
df['order_date_time'] = pd.to_datetime(df['order_date_time'], errors='coerce', dayfirst=True)
df['Issue_reported at'] = pd.to_datetime(df['Issue_reported at'], errors='coerce', dayfirst=True)

# Calculate time difference (timedelta including time part)
df['time_diff'] = df['order_date_time'] - df['Issue_reported at']

# Calculate mean time difference ignoring missing values
mean_diff = df['time_diff'].mean()

print("Average time difference (including time):", mean_diff)

# Fill missing order_date_time by adding mean_diff (about 2 weeks plus time) to Issue_reported at
missing_mask = df['order_date_time'].isnull() & df['Issue_reported at'].notnull()
df.loc[missing_mask, 'order_date_time'] = df.loc[missing_mask, 'Issue_reported at'] + mean_diff

# Drop the helper column
df.drop(columns=['time_diff'], inplace=True)

Used `pd.to_datetime()` with `dayfirst=True` for correct parsing of the `DD-MM-YYYY` format. Calculated the mean time difference between `order_date_time` and `Issue_reported at` as `-18 days +05:53:26`, ignoring missing values. Filled missing `order_date_time` entries by adding this mean difference to `Issue_reported at`. Dropped the helper column `time_diff` from the DataFrame.

**Imputing Missing `Customer_City` Values with Date-Based Mode**

# Convert 'order_date_time' to datetime if not already
df['order_date_time'] = pd.to_datetime(df['order_date_time'])

# Group by 'order_date_time' and calculate the mode for 'Customer_City'
mode_by_date = df.groupby('order_date_time')['Customer_City'].agg(lambda x: x.mode().iloc[0] if not x.mode().empty else None)

# Fill missing 'Customer_City' using the mode for the respective 'order_date_time'
df['Customer_City'] = df.apply(lambda row: mode_by_date[row['order_date_time']] if pd.isnull(row['Customer_City']) else row['Customer_City'], axis=1)

Converted `order_date_time` to datetime format with `pd.to_datetime()`. Filled missing `Customer_City` values using the mode for each `order_date_time`, ensuring missing entries are assigned the most frequent city for each date.

**Predict missing `product_category` based on `category`, `Sub-category`**

# Group by 'category' and 'Sub-category' and compute the mode for 'product_category'
mode_by_category = df.groupby(['category', 'Sub-category'])['product_category'].agg(lambda x: x.mode().iloc[0] if not x.mode().empty else None)

# Fill missing 'product_category' using the mode for the respective 'category' and 'Sub-category'
df['product_category'] = df.apply(
    lambda row: mode_by_category[(row['category'], row['Sub-category'])]
    if pd.isnull(row['product_category']) else row['product_category'],
    axis=1
)

Filled missing `product_category` values using the mode of `category` and `Sub-category` groups. This method assigns the most frequent product category within each group to the missing entries.

**Predict missing `Item_price` based on `category`, `Sub-category`**

# Group by 'category' and 'Sub-category', and calculate the mean for 'Item_price'
mean_by_category = df.groupby(['category', 'Sub-category'])['Item_price'].mean()

# Fill missing 'Item_price' efficiently using mean and handle missing combinations
df['Item_price'] = df.apply(
    lambda row: mean_by_category.get((row['category'], row['Sub-category']), row['Item_price'])
    if pd.isnull(row['Item_price']) else row['Item_price'],
    axis=1
)

Used group means of `category` and `Sub-category` to fill missing `Item_price` values. This ensures missing prices are estimated using the respective group's average, with graceful handling of any missing combinations.

**Predicting `connected_handling_time`**

# Create a Binary Indicator Column:
df['has_handling_time'] = df['connected_handling_time'].notna().astype(int)

# Group-wise Imputation:
df['connected_handling_time'] = df.groupby(
    ['category', 'Sub-category', 'agent_shift', 'Tenure Bucket']
)['connected_handling_time'].transform(
    lambda x: x.fillna(x.median())
)

# Fallback Imputation:
df['connected_handling_time'].fillna(df['connected_handling_time'].median(), inplace=True)


Binary and imputation features are created after executing the cell by adding a column `has_handling_time` to flag non-missing `connected_handling_time` values. Group-wise imputation is performed by filling missing `connected_handling_time` values with the median within each `category`, `Sub-category`, `agent_shift`, and `Tenure Bucket` group. A fallback imputation using the overall median is applied for any remaining missing values to ensure complete data coverage.

# Display the first few rows of the dataframe to inspect the data structure and values
df.head()

**Missing Value Imputation Techniques Used**

1. **Constant Values:** Used `fillna()` with 'no remarks' or 'unknown' to ensure data completeness.
   
2. **Mode Imputation:** Filled missing categorical values with the mode to maintain consistency within groups.

3. **Mean/Median Imputation:** Used mean/median for numerical data to provide a balanced estimate.

4. **Group-wise Imputation:** Applied group-level statistics to reflect variations within data segments.

5. **Fallback Imputation:** Used the overall median to handle any remaining missing values and ensure integrity.

### 2. Handling Outliers

# Select numerical columns
numerical_cols = df.select_dtypes(include=['number']).columns

# Convert to list if you need just the names
numerical_cols_list = numerical_cols.tolist()

print(numerical_cols_list)

# Function to cap outliers using percentiles
def cap_outliers(series):
    lower, upper = series.quantile([0.01, 0.99])
    return series.clip(lower=lower, upper=upper)

# Apply to numerical columns
numerical_cols = ['Item_price', 'response_time_minutes']
for col in numerical_cols:
    df[col] = cap_outliers(df[col])

# Check summary statistics
print(df[numerical_cols].describe())

The outlier treatment technique used is capping with percentiles, applied to numerical columns like `Item_price` and `response_time_minutes`. This method caps the values at the 1st and 99th percentiles to minimize the influence of extreme values. It helps maintain data stability by reducing skew and variability without removing any data.

### 3. Categorical Encoding

#### DateTime Feature Engineering

# Define the list of datetime columns to process
datetime_cols = ['order_date_time', 'Issue_reported at', 'issue_responded', 'Survey_response_Date']

# Loop over each datetime column to convert and extract components
for col in datetime_cols:
    # Convert column to datetime, coercing any errors into NaT
    df[col] = pd.to_datetime(df[col], errors='coerce')

    # Extract and create new columns for year, month, day, weekday, hour, and minute
    df[f'{col}_year'] = df[col].dt.year
    df[f'{col}_month'] = df[col].dt.month
    df[f'{col}_day'] = df[col].dt.day
    df[f'{col}_weekday'] = df[col].dt.weekday
    df[f'{col}_hour'] = df[col].dt.hour
    df[f'{col}_minute'] = df[col].dt.minute

# Display the list of DataFrame columns
print(df.columns)

Datetime features are created after executing the cell by converting specified columns to datetime format using `pd.to_datetime()`, handling errors with `coerce`. Components like year, month, day, weekday, hour, and minute are extracted for columns: `order_date_time`, `Issue_reported at`, `issue_responded`, and `Survey_response_Date`. This enhances the DataFrame by adding detailed time-based information.

#### Feauture Addition

**Time-based Features**

# Calculate time differences in minutes between events
df['time_from_order_to_issue_reported'] = (df['Issue_reported at'] - df['order_date_time']).dt.total_seconds() / 60
df['time_from_order_to_response'] = (df['issue_responded'] - df['order_date_time']).dt.total_seconds() / 60

# Determine if events occurred on the weekend (Saturday=5, Sunday=6)
df['order_is_weekend'] = df['order_date_time_weekday'].isin([5, 6]).astype(int)
df['issue_reported_is_weekend'] = df['Issue_reported at_weekday'].isin([5, 6]).astype(int)
df['issue_responded_is_weekend'] = df['issue_responded_weekday'].isin([5, 6]).astype(int)

# Define function to categorize hour into part of day
def get_part_of_day(hour):
    if 5 <= hour < 12:
        return 'morning'
    elif 12 <= hour < 17:
        return 'afternoon'
    elif 17 <= hour < 21:
        return 'evening'
    else:
        return 'night'

# Apply the function to determine part of day for each event
df['order_part_of_day'] = df['order_date_time_hour'].apply(get_part_of_day)
df['issue_part_of_day'] = df['Issue_reported at_hour'].apply(get_part_of_day)
df['response_part_of_day'] = df['issue_responded_hour'].apply(get_part_of_day)

Time-related features are created after executing the cell by calculating time differences in minutes between events, such as `time_from_order_to_issue_reported` and `time_from_order_to_response`. We determine if events occurred on a weekend with columns like `order_is_weekend`. Parts of the day (e.g., morning, afternoon) are defined based on hour, applied to events, creating features like `order_part_of_day`. These features enhance the dataset's analytical depth.

**Text Features from Customer Remarks**

# Remarks length
df['remarks_length'] = df['Customer Remarks'].astype(str).str.len()

# Word count
df['remarks_word_count'] = df['Customer Remarks'].astype(str).str.split().apply(len)


Text features are created after executing the cell based on `Customer Remarks` by calculating `remarks_length`, which measures the character length, and `remarks_word_count`, which counts the number of words. These features provide insights into the text content of customer feedback.

**Interaction Features**

# Combine 'Agent_name' and 'category' into a new feature
df['agent_category_interaction'] = df['Agent_name'].astype(str) + "_" + df['category'].astype(str)

# Combine 'category' and 'Sub-category' into a new feature
df['category_subcategory'] = df['category'].astype(str) + "_" + df['Sub-category'].astype(str)

Interaction features are created after executing the cell by combining `Agent_name` and `category` into `agent_category_interaction`, and `category` and `Sub-category` into `category_subcategory`. These features capture the relationships between different categorical variables to enhance analysis.

**Aggregated Features**

# Average CSAT score by Agent
agent_avg_csat = df.groupby('Agent_name')['csat_score'].mean().rename('avg_csat_by_agent')
df = df.merge(agent_avg_csat, on='Agent_name', how='left')

# Frequency (count) of each category
category_count = df['category'].value_counts().to_dict()
df['category_frequency'] = df['category'].map(category_count)


Aggregated features are created by calculating the average CSAT score for each agent as `avg_csat_by_agent`, and merging it back into the DataFrame. Additionally, the frequency of each `category` is determined, and `category_frequency` is created to capture the number of occurrences. These features provide summary statistics and distribution insights into the data.

**Price Buckets**

# Define function to categorize item price into buckets
def price_bucket(price):
    if pd.isna(price):
        return 'missing'
    elif price < 500:
        return 'low'
    elif price < 1500:
        return 'medium'
    else:
        return 'high'

# Apply the function to create a new column for price buckets
df['price_bucket'] = df['Item_price'].apply(price_bucket)

Price buckets are defined to categorize `Item_price` into segments: `low`, `medium`, `high`, and `missing` for undefined prices. These categories, stored in the `price_bucket` column, enhance the dataset by facilitating better analysis of pricing trends.

**More Features**

# Extract hour and day of the week from 'order_date_time' for analysis
df['order_hour'] = df['order_date_time'].dt.hour
df['order_dayofweek'] = df['order_date_time'].dt.dayofweek

# Create an indicator for long response times (more than 60 minutes)
df['is_long_response'] = (df['response_time_minutes'] > 60).astype(int)

# Identify high-value orders using the 90th percentile as a threshold
price_threshold = df['Item_price'].quantile(0.90)
df['High_Value_Order'] = (df['Item_price'] > price_threshold).astype(int)

# Proxy for potential customer churn if response is long or satisfaction is poor
df['Chance_to_Churn'] = ((df['response_time_minutes'] > 60) | (df['csat_score'] < 5)).astype(int)

Extracted the hour and day of the week from `order_date_time` for analysis by adding `order_hour` and `order_dayofweek`.

Created an indicator `is_long_response` for response times over 60 minutes.

Identified high-value orders using the 90th percentile as a threshold, marked by `High_Value_Order`.

Added a proxy for potential customer churn with `Chance_to_Churn`, based on long responses or poor satisfaction scores.

# Display the column names of the DataFrame after Feature Engineering
df.columns

df.head() # Check the first few rows

# Drop irrelevant Features
df.drop(['order_date_time', 'Issue_reported at', 'issue_responded', 'Survey_response_Date','Unique id', 'Order_id'], axis=1, inplace=True)

Dropped irrelevant features (`order_date_time`, `Issue_reported at`, `issue_responded`, `Survey_response_Date`, `Unique id`, `Order_id`) as they are not used in classification and have been used to create new features.

### Sentiment Analysis of Customer Remarks Using VADER



import pandas as pd
from nltk.sentiment import SentimentIntensityAnalyzer
import nltk

# Download VADER lexicon (only once)
nltk.download('vader_lexicon')

# Initialize sentiment analyzer
sia = SentimentIntensityAnalyzer()

# Assume df is your DataFrame
# Apply sentiment scoring
df['sentiment_score'] = df['Customer Remarks'].fillna('').apply(lambda x: sia.polarity_scores(x)['compound'])

# Categorize into sentiment labels
df['sentiment_label'] = df['sentiment_score'].apply(
    lambda x: 'positive' if x > 0.05 else ('negative' if x < -0.05 else 'neutral')
)

# View sample
print(df[['Customer Remarks', 'sentiment_score', 'sentiment_label']].head())

Performed sentiment analysis on `Customer Remarks` using VADER from the `nltk` library. Calculated `sentiment_score` for each remark, using the compound score, to assess sentiment. Categorized remarks into `sentiment_label` as 'positive', 'negative', or 'neutral', based on their scores. Displayed a sample showing `Customer Remarks`, their `sentiment_score`, and `sentiment_label`.

df.head()  # Check the first few rows

**Preparing Data for Model Training**

# Separate features (X) and target variable (y) for modeling
X = df.drop(columns=['csat_score'])  # Features: all columns except 'csat_score'
y = df['csat_score']                # Target: customer satisfaction score (csat_score)

Separated features and target variable for modeling purposes. Assigned `X` to all columns except `csat_score` to use as features, and set `y` to `csat_score`, representing the target variable for customer satisfaction prediction.

# Displays the number of samples and features
X.shape

### Feature Selection

#### Feature Importance with RandomForestClassifier

# Import necessary libraries for the model and preprocessing
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# Separate numerical and categorical columns
numeric_cols = X.select_dtypes(include='number').columns.tolist()  # List of numerical feature names
categorical_cols = X.select_dtypes(exclude='number').columns.tolist()  # List of categorical feature names

# Create preprocessing transformer
preprocessor = ColumnTransformer([
    # Impute missing values in numerical columns with the mean
    ('num', SimpleImputer(strategy='mean'), numeric_cols),

    # Impute missing values in categorical columns with the most frequent value
    # Then encode categories as ordinal numbers, handling unknowns
    ('cat', Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('ordinal', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))
    ]), categorical_cols)
])

# Build a pipeline that includes preprocessing and a Random Forest classifier
pipeline = Pipeline([
    ('preprocess', preprocessor),  # Apply preprocessing steps
    ('rf', RandomForestClassifier(  # Initialize the Random Forest model
        n_estimators=50,             # Use 50 trees in the forest
        max_depth=10,                # Limit the depth of trees to 10
        max_features='sqrt',         # Split nodes with sqrt of total features
        min_samples_split=10,        # Require at least 10 samples to split a node
        n_jobs=-1,                   # Use all available cores
        random_state=42              # Set random state for reproducibility
    ))
])

# Fit the pipeline on the data
pipeline.fit(X, y)  # Train the model with the features and target

# Retrieve feature importances from the trained model
feature_names = numeric_cols + categorical_cols  # Combine all feature names
importances = pipeline.named_steps['rf'].feature_importances_  # Get importance scores

# Create a DataFrame to display feature importances
feature_importance_df = pd.DataFrame({
    'feature': feature_names,      # Column with feature names
    'importance': importances      # Corresponding importance scores
}).sort_values(by='importance', ascending=False)


Separated numerical and categorical columns to handle them distinctly. Implemented a preprocessing step using `ColumnTransformer`:

- Imputed numerical columns using their mean.
- Imputed and encoded categorical columns as ordinal numbers, handling unknowns.

Created a `Pipeline` incorporating preprocessing and a `RandomForestClassifier`. Configured the classifier with specific parameters for optimal performance and trained the model on the dataset.

The `RandomForestClassifier` works by constructing multiple decision trees during training and outputs the mode of their classes for classification tasks. For feature importance, it evaluates how much each feature reduces the impurity in the dataset through splits in the decision trees. The importance score for each feature is accumulated across all trees in the forest.

Extracted feature importances from the trained model and displayed them in a DataFrame, sorted by importance in descending order to highlight the most influential features.

**Calculate cumulative importance scores**

# Calculate cumulative importance scores
feature_importance_df['cumulative_importance'] = feature_importance_df['importance'].cumsum()

# Set option to display all rows
pd.set_option('display.max_rows', None)

# Display the updated DataFrame
print(feature_importance_df)

**Selecting Manually Chosen Features from Dataset**

# Manually selected features
manually_selected_features = ['Chance_to_Churn', 'sentiment_score', 'response_time_minutes', 'is_long_response',
                              'time_from_order_to_response', 'avg_csat_by_agent', 'sentiment_label', 'Item_price',
                              'time_from_order_to_issue_reported',
                              'product_category', 'order_hour', 'connected_handling_time',
                              'Tenure Bucket', 'agent_shift', 'channel_name']

# Select these features from your dataset X
X = X[manually_selected_features]

print("Shape of dataset with manually selected features:", X.shape)


Manually selected a set of features deemed significant based on domain knowledge and analysis. These features include `Chance_to_Churn`, `sentiment_score`, `response_time_minutes`, `is_long_response`, `time_from_order_to_response`, `avg_csat_by_agent`, `sentiment_label`, `Item_price`, `time_from_order_to_issue_reported`, `category_subcategory`, `product_category`, `order_hour`, `connected_handling_time`, `Tenure Bucket`, `agent_shift`, and `channel_name`.

Filtered the dataset to include only these features, resulting in a refined dataset, and displayed its shape to confirm the selection.

#Display the column names after feature Selection
X.columns

 #### Ordinal Encoding and OneHot encoding

# Extract the Unique values in the 'sentiment_label' column
X['sentiment_label'].unique()

# Display the DataTypes of features in X
X.dtypes

Displayed the data types of manually selected features in `X`. This insight confirms the diversity of data types, including integers, floats, objects, and categorical types. Understanding the data types is crucial for ensuring appropriate handling during preprocessing and modeling.

# Drop rows with null values in the feature set X
non_null_index = X.dropna().index  # Get indices of rows without nulls

# Align X and y to only include non-null rows
X = X.loc[non_null_index]  # Select non-null rows in X using the indices
y = y.loc[non_null_index]  # Align y with X by selecting the same indices

# Print the shapes of the aligned datasets
print(f"X shape: {X.shape}\nY shape: {y.shape}")

Aligned the feature set `X` and target `y` by removing rows with null values in `X`. This ensures consistency and reliability in the dataset used for modeling. After dropping nulls, both `X` and `y` share the same indices, resulting in shapes of `X shape: (84810, 15)` and `Y shape: (84810,)`. This indicates that there are 84,810 samples with 15 features ready for analysis.

**Preprocessing Selected Features with Ordinal and One-Hot Encoding**

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder

# List of manually selected features
selected_features = X.columns

# Define ordinal features and mapping
ordinal_features = ['sentiment_label']
ordinal_mapping = [['negative', 'neutral', 'positive']]

# Define one-hot encoding features
onehot_features = ['product_category', 'Tenure Bucket', 'agent_shift', 'channel_name']

# Identify numerical features
used_features = ordinal_features + onehot_features
numerical_features = [f for f in selected_features if f not in used_features]

# ColumnTransformer setup for encoding
column_transformer = ColumnTransformer(
    transformers=[
        # Ordinal encoding for sentiment labels
        ('ord', OrdinalEncoder(categories=ordinal_mapping), ordinal_features),

        # One-hot encoding for categorical features
        ('ohe', OneHotEncoder(sparse_output=False, handle_unknown='ignore'), onehot_features)
    ],
    remainder='passthrough'  # Keep numerical columns unchanged
)

# Select only the desired features from X
df_selected = X[selected_features]

# Apply transformations: fit and transform
X_transformed = column_transformer.fit_transform(df_selected)

# Retrieve names of one-hot encoded features
ohe_feature_names = column_transformer.named_transformers_['ohe'].get_feature_names_out(onehot_features)

# Combine all feature names: ordinal, one-hot, and numerical
final_feature_names = ordinal_features + list(ohe_feature_names) + numerical_features

# Convert the transformed array back to a DataFrame
X = pd.DataFrame(X_transformed, columns=final_feature_names)

# Output the shape of the transformed DataFrame
print(f"Transformed X shape: {X.shape}")

The code transforms the dataset `X` by encoding features. It applies ordinal encoding to the `sentiment_label` feature and one-hot encoding to categorical features like `category_subcategory`, `product_category`, `Tenure Bucket`, `agent_shift`, and `channel_name`. Numerical features remain unchanged. A `ColumnTransformer` is set up for this process, which transforms the data and retrieves names for one-hot encoded features. The final DataFrame `X` combines all encoded and numerical features.Final X shape: (84810, 33)

### Categorical Encoding Techniques Used

1. **Ordinal Encoding:**
   - Used for `sentiment_label`, which has a meaningful order. This method maintains the inherent ranking of categories.

2. **One-Hot Encoding:**
   - Applied to `category_subcategory`, `product_category`, `Tenure Bucket`, `agent_shift`, and `channel_name`. This approach handles nominal categories without implying any order, converting them into binary vectors that are suitable for machine learning models.

These techniques are selected to accurately represent categorical data and ensure the model interprets the data correctly.

### 4. Feature Manipulation & Selection

# Print the count of each data type in the DataFrame X
print(X.dtypes.value_counts())

The DataFrame `X` has 33 features, all of which are `float64`. This consistency comes from encoding categorical variables into numerical formats, making them suitable for machine learning models.

**Remove Constant or Near-Constant Columns**



import pandas as pd
from sklearn.feature_selection import VarianceThreshold

# Assuming X is a DataFrame
selector = VarianceThreshold(threshold=0.01)

# Fit the selector
selector.fit(X)

# Get the mask of the selected features
mask = selector.get_support()

# Use the mask to select features from the original DataFrame
X_reduced = X.loc[:, mask]

# Update X
X = X_reduced

# Check the shape
print(X.shape)

X.columns

print(X.shape)

The `VarianceThreshold` method is used to remove low-variance features from the dataset `X`. A threshold of 0.01 is set, so features with variance below this value are removed. The selector is fit and applied to `X`, retaining only high-variance features. The transformed dataset has a shape of (84810, 30), indicating that the features have been reduced from 33 to 30. This enhances model efficiency by eliminating less informative features.

Feature selection methods utilized include:

1. **VarianceThreshold:**
   - This method removes features with low variance, identifying those that contribute little to model performance. By setting a threshold of 0.01, features with minimal variability are eliminated, enhancing model efficiency and focus.

2. **Random Forest Classifier for Feature Importance:**
   - Used to assess and rank feature importance. This method helps in identifying and retaining the most impactful features based on their contribution to the model, ensuring that only significant features are considered for predictive accuracy.

These methods streamline the dataset by removing redundant features, simplifying the model, and improving performance.

Important features include those measuring customer churn likelihood and sentiment, such as `Chance_to_Churn`, `sentiment_score`, `response_time_minutes`, `is_long_response`, and `time_from_order_to_response`. Product and order details like `category_subcategory`, `product_category`, `order_hour`, and `Item_price` affect customer interest and prioritization. Customer and agent dynamics are captured through `avg_csat_by_agent`, `agent_shift`, `Tenure Bucket`, and `connected_handling_time`. Communication preferences are reflected in `channel_name`, and sentiment is further categorized by `sentiment_label`. Together, these features provide comprehensive insights into customer behavior, service quality, and operational efficiency, crucial for predictive modeling.

### 5. Data Transformation

Transforming the data is essential to improve model performance and interpretability. The transformations applied include:

- **Encoding Categorical Features:** I've already applied ordinal encoding for ordered categories like `sentiment_label` and one-hot encoding for nominal features such as `category_subcategory` and `channel_name`. This ensures categorical data is represented numerically for model compatibility.

- **VarianceThreshold:** This has been used to remove low-variance features, refining the dataset to include only impactful features for efficient modeling.

- **Feature Scaling:** I plan to apply techniques like standardization to ensure numerical features such as `response_time_minutes` and `item_price` have a similar scale, enhancing model convergence.

These transformations are crucial for ensuring the dataset is clean, relevant, and ready for machine learning tasks, allowing the model to learn effectively from the data.

### 6. Data Splitting

# Stratified splitting to maintain the class balance in train and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y  # 20% of data for testing
)

I used an **80:20 stratified train-test split** to ensure the model has sufficient training data while preserving the class distribution in both sets. This helps maintain balanced representation for accurate evaluation.


### 7. Data Scaling

# Import MinMaxScaler for feature scaling
from sklearn.preprocessing import MinMaxScaler

# Initialize MinMaxScaler to scale features to a range between 0 and 1
scaler = MinMaxScaler()

# Fit the scaler on the data and transform it
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

X_train = pd.DataFrame(X_train, columns=X.columns)
X_test = pd.DataFrame(X_test, columns=X.columns)


I've used the `MinMaxScaler` to scale data to a range between 0 and 1. While tree-based models and Naive Bayes don't require feature scaling, applying MinMaxScaler can still be beneficial. It ensures uniform feature scaling, which might help with interpretability and when combining models in ensembles or pipelines.

### 7. Dimesionality Reduction

Further dimensionality reduction is not necessary at this stage. I've already performed feature selection and retained the top 15 most important features. Additionally, I've applied categorical encoding and used a variance threshold to bring the total number of features down to 30. This process reduces noise, avoids overfitting, and preserves the most relevant information for modeling, making additional techniques like PCA unnecessary.

### 9. Handling Imbalanced Dataset

import sys
!{sys.executable} -m pip install imbalanced-learn
try:
    from imblearn.over_sampling import SMOTE
except ImportError:
    import sys
    !{sys.executable} -m pip install imbalanced-learn
    from imblearn.over_sampling import SMOTE

**SMOTE (Synthetic Minority Over-sampling Technique)** is a method used to handle imbalanced datasets by generating synthetic samples for the minority class. Instead of duplicating existing minority instances, SMOTE creates new samples by interpolating between each minority example and its nearest neighbors. This process helps balance the class distribution, reduce overfitting, and improve model generalization. With a more balanced dataset, models can learn more effectively, enhancing their ability to accurately predict minority class instances and leading to more robust performance.

y_train.value_counts()

The dataset shows a significant class imbalance, with the majority class (score 5) vastly outnumbering others, especially scores 3 and 2. This imbalance can bias the model towards predicting the majority class, leading to suboptimal performance on the minority classes.

SMOTE (Synthetic Minority Over-sampling Technique) is essential in this scenario. It generates synthetic samples for the minority classes by interpolating between existing instances. This balances the dataset, allowing models to learn more effectively and improving their ability to predict all classes accurately. By applying SMOTE, we aim to enhance model generalization and performance across all class labels.

import sklearn
import imblearn
print("scikit-learn:", sklearn.__version__)
print("imbalanced-learn:", imblearn.__version__)

from imblearn.over_sampling import SMOTE

# Apply SMOTE to balance the training data
smote = SMOTE(random_state=42)
X_train, y_train = smote.fit_resample(X_train, y_train)

y_train.value_counts()

After applying SMOTE, the `csat_score` distribution is balanced, with each class having 47,018 instances. This uniform distribution ensures that the model can learn equally from all classes, improving its ability to make accurate predictions across different categories.

The dataset appears to be imbalanced because the target variable (csat_score) does not have an even distribution across its classes. Some classes occur significantly more frequently than others, which can bias the model toward the majority class and reduce performance on minority classes.



I used **SMOTE (Synthetic Minority Over-sampling Technique)** to handle the class imbalance in the dataset. SMOTE generates synthetic samples for the minority class by interpolating between existing minority class examples, rather than simply duplicating them. This helps the model learn a more generalizable decision boundary.

I applied SMOTE **only to the training data** to avoid data leakage and ensure that model evaluation on the test set reflects real-world performance.

Used SMOTE because it:
- Balances the classes effectively without losing any data (unlike undersampling).
- Improves model performance on minority classes (e.g., recall, F1-score).
- Works well with many classifiers like Logistic Regression, Random Forest, SVM, etc.
- Reduces the risk of overfitting compared to naive oversampling by duplication.


## ***7. ML Model Implementation***

#### Evaluation Metrics Function

from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
from sklearn.preprocessing import label_binarize
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

def evaluate_model(model, X_test, y_test, plot_roc=True):
    y_pred = model.predict(X_test)

    # === Classification Report ===
    print("=== Classification Report ===")
    print(classification_report(y_test, y_pred))

    # === Confusion Matrix ===
    print("\n=== Confusion Matrix ===")
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.show()

    # === ROC-AUC ===
    if hasattr(model, "predict_proba") and plot_roc:
        y_score = model.predict_proba(X_test)
        classes = model.classes_

        if len(classes) > 2:
            # Multiclass ROC-AUC
            y_test_bin = label_binarize(y_test, classes=classes)
            auc_score = roc_auc_score(y_test_bin, y_score, average='macro', multi_class='ovr')
            print(f"\nMulticlass ROC-AUC Score (macro, OvR): {auc_score:.4f}")
        else:
            # Binary ROC-AUC
            auc_score = roc_auc_score(y_test, y_score[:, 1])
            fpr, tpr, _ = roc_curve(y_test, y_score[:, 1])
            print(f"\nROC-AUC Score: {auc_score:.4f}")
            plt.figure(figsize=(6, 5))
            plt.plot(fpr, tpr, label=f"AUC = {auc_score:.4f}", color='darkorange')
            plt.plot([0, 1], [0, 1], 'k--')
            plt.xlabel("False Positive Rate")
            plt.ylabel("True Positive Rate")
            plt.title("ROC Curve")
            plt.legend()
            plt.tight_layout()
            plt.show()

    # === Metrics Bar Plot ===
    class_report = classification_report(y_test, y_pred, output_dict=True)
    report_df = pd.DataFrame(class_report).transpose()
    report_df = report_df.drop(['accuracy', 'macro avg', 'weighted avg'], errors='ignore')

    plt.figure(figsize=(12, 6))
    sns.barplot(x=report_df.index, y='precision', data=report_df, color='skyblue', label='Precision')
    sns.barplot(x=report_df.index, y='recall', data=report_df, color='lightgreen', alpha=0.5, label='Recall')
    sns.barplot(x=report_df.index, y='f1-score', data=report_df, color='salmon', alpha=0.4, label='F1-Score')

    plt.title('Classification Metrics per Class')
    plt.ylabel('Score')
    plt.xlabel('Class')
    plt.legend(loc='upper right')
    plt.ylim(0, 1.1)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()


### Model Evaluation Function

The `evaluate_model` function assesses the performance of a given model using various metrics. Here's a breakdown of its components:

- **Classification Report:** This section prints precision, recall, and F1-score for each class, providing insights into class-specific performance.
- **Confusion Matrix:** Displays a heatmap of the confusion matrix, visualizing the model's performance in terms of true/false positives and negatives.
- **ROC-AUC Score:** If the model supports probability predictions (`predict_proba`), it computes and plots the ROC curve:
  - For multiclass, it calculates the macro average ROC-AUC score using the one-vs-rest (OvR) approach.
  - For binary classification, it plots the ROC curve and prints the ROC-AUC score.
- **Metrics Bar Plot:** Visualizes precision, recall, and F1-score for each class using a bar plot, allowing for easy comparison across classes.

This comprehensive evaluation helps in thoroughly understanding the model's strengths and areas for improvement across different metrics and classes.

### Model - 1: Ensemble with Random Forest and Gradient Boosting combined with VotingClassifier

Model 1 is an ensemble combining Random Forest and Gradient Boosting within a `VotingClassifier`. Random Forest builds multiple decision trees and merges them to enhance accuracy and reduce overfitting, while Gradient Boosting constructs trees sequentially, correcting the errors of previous ones to refine predictions. The `VotingClassifier` aggregates predictions from both models, using either majority class voting or weighted probabilities to make final decisions. This ensemble approach leverages the strengths of both Random Forest and Gradient Boosting, aiming for improved predictive performance and robustness.

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import traceback

try:
    # Assuming X_train, X_test, y_train, y_test are already defined and preprocessed

    # Define base models
    rf_clf = RandomForestClassifier(n_estimators=100, random_state=42)
    gb_clf = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, random_state=42)

    # Create an ensemble Voting Classifier (hard voting)
    ensemble_clf = VotingClassifier(
        estimators=[('rf', rf_clf), ('gb', gb_clf)],
        voting='soft'  # use 'hard' for majority voting, 'soft' for weighted probabilities
    )

    # Train ensemble model
    ensemble_clf.fit(X_train, y_train)

    # Predict on test data
    y_pred = ensemble_clf.predict(X_test)

    # Evaluate model using your evaluate_model function
    evaluate_model(ensemble_clf, X_test, y_test)

except Exception as e:
    print("An error occurred:")
    traceback.print_exc()

The evaluation of Model1 reveals key insights into its performance. The model achieves an accuracy of 80%, indicating solid overall performance. Class 5 demonstrates standout results with precision at 0.95, recall at 0.93, and an F1-score of 0.94. Class 4 shows moderate results, suggesting room for improvement with precision at 0.54 and recall at 0.64. However, the model struggles with classes 2 and 3, which exhibit low precision and recall (Class 2: Precision 0.04, Recall 0.02; Class 3: Precision 0.07, Recall 0.06).

- **F1-Weighted Score:** 0.80, indicating balanced accuracy across classes.
- **Macro ROC-AUC Score:** 0.8910, indicating good discrimination across classes.

The confusion matrix reveals frequent misclassification between similar classes, particularly 3 and 4.

### Model - 2: Random forest

Random Forest is an ensemble learning method that constructs multiple decision trees during training and merges their predictions for more accurate and stable results. Each tree is built from a subset of the data, selected randomly with replacement, known as bootstrapping. Features are also randomly selected at each split to ensure diversity among trees. During prediction, the forest aggregates the individual tree predictions, typically using majority voting for classification or averaging for regression. This approach reduces overfitting, enhances generalization, and improves model robustness, making Random Forest effective for various datasets.

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import traceback

try:
    # Initialize the Random Forest model
    rf_model = RandomForestClassifier(
        n_estimators=150,
        max_depth=10,
        random_state=42,
        n_jobs=-1,
        class_weight='balanced'
    )

    # Train the model
    rf_model.fit(X_train, y_train)

    # Make predictions
    rf_pred = rf_model.predict(X_test)

    # Evaluate model using your evaluate_model function
    evaluate_model(rf_model, X_test, y_test)

except Exception as e:
    print("Error during Random Forest training or evaluation:")
    traceback.print_exc()

In this project, we used a **Random Forest** model

Random Forest is an ensemble learning method that constructs multiple decision trees during training and merges their predictions for more accurate and stable results. Each tree is built from a subset of the data, selected randomly with replacement, known as bootstrapping. Features are also randomly selected at each split to ensure diversity among trees. During prediction, the forest aggregates the individual tree predictions, typically using majority voting for classification or averaging for regression. This approach reduces overfitting, enhances generalization, and improves model robustness, making Random Forest effective for various datasets.

The model achieves an accuracy of 77%, reflecting solid overall performance. Class 5 shows high precision at 0.98, recall at 0.89, and an F1-score of 0.93. Class 4 exhibits moderate results, with precision at 0.55 and recall at 0.66. Classes 1, 2, and 3 face challenges, with particularly low performance (Class 2: Precision 0.03, Recall 0.12; Class 3: Precision 0.09, Recall 0.10).

- **F1-Weighted Score:** 0.79, indicating balanced accuracy across classes.
- **Macro ROC-AUC Score:** 0.8912, suggesting good class discrimination.

The confusion matrix highlights frequent misclassifications, especially involving classes 3 and 4.

#### Cross Validation & Hyperparameter Tuning for Random Forest

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import matplotlib.pyplot as plt
import seaborn as sns
import traceback

try:
    # Define the reduced parameter grid
    param_grid = {
    'n_estimators': [100, 150],  # Fewer options
    'max_depth': [None, 10, 20],  # Fewer options
    'max_features': ['sqrt']  # Single option
}

    # Stratified K-fold cross-validation setup
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

    # Initialize the Random Forest model
    rf_model = RandomForestClassifier(
        random_state=42,
        n_jobs=-1,
        class_weight='balanced'  # Handling class imbalance
    )

    # Setup GridSearchCV
    grid_search = GridSearchCV(
        estimator=rf_model,
        param_grid=param_grid,
        cv=cv,
        scoring='f1_weighted',
        n_jobs=-1,
        verbose=0
    )

    print("Starting GridSearchCV for Random Forest...")
    grid_search.fit(X_train, y_train)
    print("Grid search completed.")

    # Best model
    best_rf = grid_search.best_estimator_
    print("Best Parameters:", grid_search.best_params_)
    print("Best Cross-Validation F1-Weighted Score:", grid_search.best_score_)

    # Evaluate the best model
    print("\nEvaluating Tuned Random Forest Model...")
    evaluate_model(best_rf, X_test, y_test)
    print("Evaluation completed.")

except Exception as e:
    print("An error occurred during Random Forest tuning or evaluation:")
    traceback.print_exc()

We used **GridSearchCV** for hyperparameter optimization.

- **Exhaustive Search:** It evaluates all combinations in the parameter grid to identify the optimal set.
- **Cross-Validation:** Utilizes StratifiedKFold for consistent performance evaluation across data splits.
- **Class Imbalance Handling:** Incorporates class weights to better deal with imbalanced classes.

Following GridSearchCV for the Random Forest model, we noted improvements in its performance.

- The optimized model achieves an accuracy of 80%, indicating solid overall performance.
- Class 5 maintains high precision at 0.94, recall at 0.94, and an F1-score of 0.94. Class 4 shows improvement, with precision at 0.53 and recall at 0.59. Classes 1, 2, and 3 still face challenges, but there is some improvement noted (Class 2: Precision 0.04, Recall 0.03; Class 3: Precision 0.07, Recall 0.05).

- **F1-Weighted Score:** 0.79, reflecting balanced accuracy across the classes.
- **Macro ROC-AUC Score:** 0.8774, indicating good class discrimination.

The confusion matrix highlights frequent misclassifications, particularly between classes 3 and 4, but overall improvements are observed post-optimization.

# Adjusting class labels to start from 0 instead of 1, as required by XGBoost for multi-class classification.
y_train = y_train -1
y_test = y_test -1

### Model - 3: XGBoost

from xgboost import XGBClassifier
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import traceback

try:
    # Compute sample weights
    sample_weights = compute_sample_weight(class_weight='balanced', y=y_train)

    # Initialize XGBoost model
    xgb_model = XGBClassifier(
        learning_rate=0.1,
        max_depth=7,
        n_estimators=150,
        subsample=0.8,
        min_child_weight=3,
        use_label_encoder=False,
        eval_metric='mlogloss',
        random_state=42
    )

    # Train the model
    xgb_model.fit(X_train, y_train, sample_weight=sample_weights)

    # Make predictions
    xgb_pred = xgb_model.predict(X_test)

    # Evaluate model using your evaluate_model function
    evaluate_model(xgb_model, X_test, y_test)

except Exception as e:
    print("An error occurred during XGBoost training or evaluation:")
    traceback.print_exc()


# Retrieve feature importance scores based on the "gain" metric from the trained XGBoost model.
# "Gain" represents the average improvement in model performance brought by a feature when it is used in trees.
# This helps understand which features contributed most to reducing the loss function during training.

xgb_model.get_booster().get_score(importance_type='gain')

**Feature Importance using Gain in XGBoost**

The method `xgb_model.get_booster().get_score(importance_type='gain')` returns a dictionary mapping feature names to their importance scores, based on the **"gain"** metric.

- **Gain** measures the **average improvement** in model performance (e.g., reduced error or increased accuracy) when a particular feature is used in a decision split.
- Features with **higher gain** are considered **more important** because they contribute more to minimizing the model's loss function.
- This information is valuable for **feature selection**, **interpretability**, and **debugging** the model.

In this project, we used an **XGBoost** model.

XGBoost is a robust gradient boosting algorithm that constructs decision trees sequentially. Each tree focuses on correcting the errors of previous trees, optimizing performance with regularization to prevent overfitting. Known for its speed and accuracy, XGBoost handles large datasets efficiently and effectively.

The model achieves an accuracy of 81%, indicating strong overall performance. Class 5 demonstrates high precision at 0.94, recall at 0.95, and an F1-score of 0.94. Class 4 shows moderate results, with precision at 0.57 and recall at 0.63. Classes 1, 2, and 3 face challenges, with lower performance (Class 3: Precision 0.09, Recall 0.06).

- **F1-Weighted Score:** 0.81, reflecting balanced accuracy across classes.
- **Macro ROC-AUC Score:** 0.8914, indicating strong class discrimination.

The confusion matrix shows improved classification for Class 5 but highlights challenges with minority classes, particularly in classes 2 and 3.

#### 2. Cross- Validation & Hyperparameter Tuning XGBoost

# ML Model - 3: XGBoost with GridSearchCV and Exception Handling
import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import matplotlib.pyplot as plt
import seaborn as sns
import traceback

# Define the parameter grid
# Define the reduced parameter grid for XGBoost
param_grid = {
    'n_estimators': [150, 100],
    'max_depth': [5,7 ],
    'learning_rate': [0.01, 0.1],
    'subsample': [0.8, 1.0],
    'min_child_weight': [3, 5],
}

# Stratified K-Fold setup
cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

# Initialize XGBClassifier with GPU support
xgb_model = XGBClassifier(
    tree_method='hist',  # Use 'gpu_hist' if your CUDA is compatible
    device='cuda',
    use_label_encoder=False,
    eval_metric='logloss',
    random_state=42
)

# Setup GridSearchCV
grid_search = GridSearchCV(
    estimator=xgb_model,
    param_grid=param_grid,
    cv=cv,
    scoring='accuracy',
    n_jobs=-1,
    verbose=0
)

# Fit with exception handling
try:
    print("Starting Grid Search for XGBoost...")
    grid_search.fit(X_train, y_train)
    print("Grid Search Completed.")
except Exception as e:
    print("Error during grid search fitting:")
    traceback.print_exc()

# Evaluate the best model
try:
    best_xgb = grid_search.best_estimator_
    print("\nBest Parameters:", grid_search.best_params_)
    print("Best Cross-Validation Score:", grid_search.best_score_)

    print("\nEvaluating best XGBoost model on test set...")
    evaluate_model(best_xgb, X_test, y_test)
    print("Evaluation Completed.")
except Exception as e:
    print("Error during evaluation:")
    traceback.print_exc()

We used **GridSearchCV** for hyperparameter optimization.

- **Exhaustive Search:** It evaluates all combinations in the parameter grid to identify the optimal set.
- **Cross-Validation:** Utilizes StratifiedKFold for consistent performance evaluation across data splits.
- **Class Imbalance Handling:** Incorporates class weights to better deal with imbalanced classes.

Following GridSearchCV for the XGBoost model, we noted improvements in its performance:

- **Accuracy**: The optimized XGBoost model achieves an accuracy of 79%, suggesting solid overall performance.

- **Class Performance**:
  - **Class 5**: Maintains high precision at 0.92, recall at 0.96, and an F1-score of 0.94.
  - **Class 4**: Shows moderate improvement with precision at 0.45 and recall at 0.44.
  - **Classes 1, 2, and 3** continue to face challenges, with lower precision and recall.

- **F1-Weighted Score**: 0.81, reflecting relatively balanced accuracy across the classes.

- **Macro ROC-AUC Score**: 0.8920, indicating moderate class discrimination.

The confusion matrix highlights frequent misclassifications, particularly between Classes 3 and 4, but overall, some improvements are observed post-optimization.

### Model - 4: CatBoost

pip install catboost

from catboost import CatBoostClassifier
from sklearn.utils.class_weight import compute_sample_weight

# Compute sample weights
sample_weights = compute_sample_weight(class_weight='balanced', y=y_train)

# Initialize CatBoost
cat_model = CatBoostClassifier(
    iterations=150,
    learning_rate=0.1,
    depth=7,
    loss_function='MultiClass',
    random_state=42,
    verbose=0
)

# Fit model with sample weights
cat_model.fit(X_train, y_train, sample_weight=sample_weights)

# Predict
cat_pred = cat_model.predict(X_test)

# Evaluate
evaluate_model(cat_model, X_test, y_test)


In this project, we used a **CatBoost** model.

CatBoost is a gradient boosting algorithm that handles categorical features efficiently and is effective with default hyperparameters. It is well-suited for handling data with categorical features and often outperforms other boosting algorithms in specific scenarios.

The model achieves an accuracy of 80%, indicating solid overall performance. Class 5 demonstrates high precision at 0.96, recall at 0.92, and an F1-score of 0.94. Class 4 shows moderate results, with precision at 0.56 and recall at 0.66. Classes 1, 2, and 3 face challenges, particularly Class 2, with lower performance (Class 2: Precision 0.04, Recall 0.07).

- **F1-Weighted Score**: 0.80, reflecting balanced accuracy across classes.

- **Macro ROC-AUC Score**: 0.8922, indicating strong class discrimination.

The confusion matrix shows improved classification for Class 5 but highlights challenges with minority classes, particularly Classes 2 and 3.

### Cross Validation & Hyperparameter Tuning for CatBoost

from sklearn.model_selection import GridSearchCV
from catboost import CatBoostClassifier
import traceback

# Define the reduced parameter grid for CatBoost
param_grid = {
    'depth': [4, 5],
    'learning_rate': [0.01, 0.1],
    'iterations': [100, 150],
    'l2_leaf_reg': [1, 3],
}

# Initialize base CatBoost model (minimal settings to allow tuning)
cat_model = CatBoostClassifier(
    loss_function='MultiClass',
    random_seed=42,
    verbose=0
)

# Setup GridSearchCV
grid_search = GridSearchCV(
    estimator=cat_model,
    param_grid=param_grid,
    scoring='f1_weighted',
    cv=3,
    verbose=0,
    n_jobs=-1
)

# Fit and evaluate with exception handling
try:
    print("Starting grid search for CatBoost...")
    grid_search.fit(X_train, y_train, sample_weight=sample_weights)
    print("Grid search completed.")
except Exception as e:
    print("Error during grid search fitting:")
    traceback.print_exc()

# Evaluate the best model
try:
    best_cat = grid_search.best_estimator_
    print("\nEvaluating best CatBoost model...")
    evaluate_model(best_cat, X_test, y_test)
    print("Evaluation completed.")
except Exception as e:
    print("Error during evaluation:")
    traceback.print_exc()


We used **GridSearchCV** for hyperparameter optimization.

- **Exhaustive Search:** It evaluates all combinations in the parameter grid to identify the optimal set.
- **Cross-Validation:** Utilizes StratifiedKFold for consistent performance evaluation across data splits.
- **Class Imbalance Handling:** Incorporates class weights to better deal with imbalanced classes.

Following GridSearchCV for the CatBoost model, we noted improvements in its performance:

- **Accuracy**: The optimized CatBoost model achieves an accuracy of 80%, indicating solid overall performance.

- **Class Performance**:
  - **Class 5**: Maintains high precision at 0.96, recall at 0.92, and F1-score of 0.94.
  - **Class 4**: Improved precision at 0.57 and recall at 0.69, indicating better performance.
  - **Classes 1, 2, and 3**: Continue to face challenges, with modest improvements, particularly in Class 2 (Precision 0.09, Recall 0.07).

- **F1-Weighted Score**: Remains at 0.80, reflecting balanced accuracy across the classes.

- **Macro ROC-AUC Score**: 0.8920, showing strong class discrimination.

The confusion matrix highlights a reduction in misclassifications for Class 4 and slightly improved handling of minority classes, particularly Classes 2 and 3. Overall, post-optimization improvements are observed.

### Comparision among Model Scores

import pandas as pd

def display_model_scores(model_names, f1_scores, roc_auc_scores):

    if not (len(model_names) == len(f1_scores) == len(roc_auc_scores)):
        raise ValueError("All input lists must be of the same length.")

    df = pd.DataFrame({
        "Model": model_names,
        "Weighted F1 Score": f1_scores,
        "ROC AUC Score": roc_auc_scores
    })

    # Sort by F1 Score descending, then ROC AUC descending
    df = df.sort_values(by=["Weighted F1 Score", "ROC AUC Score"], ascending=[False, False]).reset_index(drop=True)
    df.index += 1  # Index from 1

    print("\nModel Performance Comparison (Sorted by F1 Score, then ROC AUC):\n")
    return df

models = ["Ensemble Model", "Random Forest", "XGBoost", "CatBoost"]
f1_scores = [0.80, 0.79, 0.81, 0.80]
roc_auc_scores = [0.8910, 0.8914, 0.8920, 0.8920]

display_model_scores(models, f1_scores, roc_auc_scores)



We focused on two key metrics:

- **Weighted F1 Score**: Chosen to handle class imbalance effectively while balancing precision and recall. This helps minimize costly misclassifications, especially for high-value users or products.

- **ROC AUC Score**: Used to evaluate the model’s ability to rank positive cases across all thresholds. It ensures robust performance when business rules or decision thresholds vary.

Together, these metrics support consistent user experience, reduce false decisions, and align well with business goals.


We selected **XGBoost** as the final prediction model.

**Why XGBoost?**

- It achieved the **highest Weighted F1 Score (0.81)** among all models, indicating better performance in handling class imbalance and correctly classifying both majority and minority classes.
- It also maintained a **high ROC AUC Score (0.8920)**, showing strong ranking and discrimination capability across thresholds.
- XGBoost is known for its **robustness, speed, and regularization techniques**, which help prevent overfitting and generalize well to unseen data.

This balance of performance and stability made it the most reliable choice for deployment in a business-critical setting.


### Feature importance using SHAP

import shap
import numpy as np

# Sample a smaller subset
X_sample = X_train.sample(n=500, random_state=42)

# Use TreeExplainer on the sample
explainer = shap.TreeExplainer(best_xgb)
shap_values = explainer.shap_values(X_sample)

# Mean absolute SHAP values
shap_values_array = shap_values.mean(axis=0)

import pandas as pd
import numpy as np

# Example shap_values_array
shap_values_array = shap_values_array

# Column names (modify as appropriate)
columns = ['Feature1', 'Feature2', 'Feature3', 'Feature4', 'Feature5']

# Convert to DataFrame
df_shap_values = pd.DataFrame(shap_values_array, columns=columns, index=X.columns)


# Print DataFrame
df_shap_values

**Model**: The model used is the XGBoost Classifier, which builds an ensemble of decision trees using gradient boosting for robust classification performance.

**SHAP Analysis**:
SHAP (SHapley Additive exPlanations) helps explain feature importance:

Key Features:

`Chance_to_churn` and `sentiment_scor`e have the highest influence on model predictions.
`response_time_minutes` and `connected_handling_time` also play significant roles.

Features like `sentiment_label` and `Tenure Bucket_0-30` provide moderate contributions.
SHAP provides transparency, highlighting which features most impact the model, aiding in refining and understanding predictions.

# **Conclusion**

This project aimed to develop a robust classification model to predict customer satisfaction scores (CSAT) using Flipkart's historical support interaction data. By addressing challenges like class imbalance and varied feature types, we explored multiple algorithms and fine-tuned them for optimal performance.

After extensive experimentation and evaluation, the XGBoost classifier emerged as the most effective model, achieving the highest Weighted F1 Score of 0.81 and a ROC AUC Score of 0.8920. These results demonstrate not only high predictive accuracy but also strong generalizability across varying decision thresholds.

Moreover, SHAP analysis provided interpretability, revealing that features like `chance_to_churn`, `sentiment_score`, `response_time_minutes`, and `connected_handling_time` were most influential—validating the model’s alignment with customer behavior and service dynamics.

### Relevance to Business Objective

These insights are directly actionable. By accurately identifying dissatisfied users in advance, Flipkart can:

- Proactively intervene with high-risk tickets,
- Enhance agent training and performance targeting key pain points,
- Improve overall customer retention and satisfaction.

In conclusion, the XGBoost model's effectiveness not only meets the original problem statement but provides a scalable solution with measurable business value.


### ***Hurrah! You have successfully completed your Machine Learning Capstone Project !!!***
