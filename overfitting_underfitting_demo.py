"""
Overfitting and Underfitting Demonstration
BY: Samuel Duodu Sampson
Date: October 2025
Description:
This script demonstrates the difference between underfitting, good fitting, 
and overfitting using polynomial regression models with different degrees.
"""

# Import required libraries
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures

#  Generate synthetic data
np.random.seed(0)
X = np.linspace(-3, 3, 30)
y = 0.5 * X**3 - X**2 + X + np.random.randn(30) * 3
X = X.reshape(-1, 1)

#  Try different polynomial degrees
degrees = [1, 3, 15]  # 1 = underfit, 3 = good fit, 15 = overfit

plt.figure(figsize=(12, 4))
for i, d in enumerate(degrees):
    # Transform features to polynomial form
    poly = PolynomialFeatures(degree=d)
    X_poly = poly.fit_transform(X)

    # Train a linear regression model
    model = LinearRegression()
    model.fit(X_poly, y)

    # Predict values
    X_fit = np.linspace(-3, 3, 100).reshape(-1, 1)
    y_fit = model.predict(poly.transform(X_fit))

    # Plot results
    plt.subplot(1, 3, i + 1)
    plt.scatter(X, y, color='blue', label='Training Data')
    plt.plot(X_fit, y_fit, color='red', label=f'Degree = {d}')
    plt.title(f'Polynomial Degree {d}')
    plt.legend()

plt.suptitle("Underfitting vs. Good Fit vs. Overfitting", fontsize=16)
plt.tight_layout()
plt.show()
