print("Code is running...")
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

# Load dataset
data = pd.read_csv("Sample - Superstore.csv", encoding='latin1')

# Convert date
data['Order Date'] = pd.to_datetime(data['Order Date'])

# Select needed columns
sales_data = data[['Order Date', 'Sales']]

# Group by date
sales_data = sales_data.groupby('Order Date').sum().reset_index()

# Create time features
sales_data['year'] = sales_data['Order Date'].dt.year
sales_data['month'] = sales_data['Order Date'].dt.month
sales_data['day'] = sales_data['Order Date'].dt.day
sales_data['weekday'] = sales_data['Order Date'].dt.weekday

# Plot sales trend
plt.figure()
plt.plot(sales_data['Order Date'], sales_data['Sales'])
plt.title("Sales Over Time")
plt.show()

# Prepare data
X = sales_data[['year','month','day','weekday']]
y = sales_data['Sales']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict
predictions = model.predict(X_test)

# Evaluate
print("Error:", mean_absolute_error(y_test, predictions))

# Plot predictions
plt.figure()
plt.plot(y_test.values, label="Actual")
plt.plot(predictions, label="Predicted")
plt.legend()
plt.show()

# Future prediction
future = [[2018, 1, 15, 1]]
print("Future Sales:", model.predict(future))