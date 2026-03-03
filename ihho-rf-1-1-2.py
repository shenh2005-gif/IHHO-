import numpy as np
import time
import matplotlib.pyplot as plt
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

def hho(N, T, lb, ub, dim, fobj):
    print("HHO is now tackling your problem")
    start_time = time.time()

    # Initialize the location and energy of the rabbit
    Rabbit_Location = np.zeros(dim)
    Rabbit_Energy = float("inf")

    # Initialize the locations of Harris' hawks
    X = np.random.uniform(low=lb, high=ub, size=(N, dim))  # 潜在改进点-1-佳点集初始化

    CNVG = np.zeros(T)

    t = 0  # Loop counter
    while t < T:
        for i in range(N):
            # Check boundaries
            X[i, :] = np.clip(X[i, :], lb, ub)

            # Fitness of locations
            fitness = fobj(X[i, :])

            # Update the location of Rabbit                               #潜在改进点-2-变惯性权重
            if fitness < Rabbit_Energy:
                Rabbit_Energy = fitness
                Rabbit_Location = X[i, :].copy()

        E1 = 2 * (1 - (t / T))  # Factor to show decreasing energy of rabbit         #潜在改进点-3-迭代能量策略

        # Update the location of Harris' hawks
        for i in range(N):
            E0 = 2 * np.random.rand() - 1  # -1 < E0 < 1 (initial energy of prey)
            Escaping_Energy = E1 * E0  # Escaping energy of rabbit

            if abs(Escaping_Energy) >= 1:  # Exploration phase
                q = np.random.rand()
                rand_Hawk_index = np.random.randint(N)
                X_rand = X[rand_Hawk_index, :]

                if q < 0.5:
                    # Perch based on other family members
                    X[i, :] = X_rand - np.random.rand() * np.abs(X_rand - 2 * np.random.rand() * X[i, :])
                else:
                    # Perch on a random tall tree (random site inside group's home range)
                    X[i, :] = Rabbit_Location - np.mean(X, axis=0) - np.random.rand() * (
                                (ub - lb) * np.random.rand() + lb)

            elif abs(Escaping_Energy) < 1:  # Exploitation phase
                r = np.random.rand()
                Jump_strength = 2 * (1 - np.random.rand())

                if r >= 0.5 and abs(Escaping_Energy) < 0.5:  # Hard besiege
                    X[i, :] = Rabbit_Location - Escaping_Energy * np.abs(Rabbit_Location - X[i, :])
                elif r >= 0.5 and abs(Escaping_Energy) >= 0.5:  # Soft besiege
                    X[i, :] = (Rabbit_Location - X[i, :]) - Escaping_Energy * np.abs(
                        Jump_strength * Rabbit_Location - X[i, :])
                elif r < 0.5 and abs(Escaping_Energy) >= 0.5:  # Soft besiege with zigzag deceptive motion
                    X1 = Rabbit_Location - Escaping_Energy * np.abs(Jump_strength * Rabbit_Location - X[i, :])
                    if fobj(X1) < fobj(X[i, :]):
                        X[i, :] = X1
                    else:
                        X2 = Rabbit_Location - Escaping_Energy * np.abs(
                            Jump_strength * Rabbit_Location - X[i, :]) + np.random.rand(dim) * levy(dim)
                        if fobj(X2) < fobj(X[i, :]):
                            X[i, :] = X2
                elif r < 0.5 and abs(Escaping_Energy) < 0.5:  # Hard besiege with zigzag deceptive motion
                    X1 = Rabbit_Location - Escaping_Energy * np.abs(
                        Jump_strength * Rabbit_Location - np.mean(X, axis=0))
                    if fobj(X1) < fobj(X[i, :]):
                        X[i, :] = X1
                    else:
                        X2 = Rabbit_Location - Escaping_Energy * np.abs(
                            Jump_strength * Rabbit_Location - np.mean(X, axis=0)) + np.random.rand(dim) * levy(dim)
                        if fobj(X2) < fobj(X[i, :]):
                            X[i, :] = X2

        t += 1
        CNVG[t - 1] = Rabbit_Energy

    print(f"Elapsed time: {time.time() - start_time} seconds")
    return Rabbit_Energy, Rabbit_Location, CNVG


def levy(dim, beta=1.5):
    sigma = (np.math.gamma(1 + beta) * np.sin(np.pi * beta / 2) / (
                np.math.gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2))) ** (1 / beta)
    u = np.random.randn(dim) * sigma
    v = np.random.randn(dim)
    step = u / np.abs(v) ** (1 / beta)
    return step

def initialization_with_good_points(N, dim, lb, ub):
    """
    Generate a good point set initialization for Harris' hawks.
    Each element is calculated using the formula exp(j) * (i + 1).

    Parameters:
    N -- Number of individuals (hawks)
    dim -- Number of dimensions
    lb -- Lower bounds for scaling
    ub -- Upper bounds for scaling

    Returns:
    X -- Initialized N x dim matrix within [lb, ub]
    """
    r = np.zeros((N, dim))

    for i in range(N):
        for j in range(dim):
            r[i, j] = np.exp(j) * (i + 1)  # Use (i + 1) to match MATLAB's 1-based indexing

    r = r - np.floor(r)  # Ensure values are between 0 and 1
    X = lb + r * (ub - lb)  # Scale values to be within [lb, ub]

    return X

def ihho(N, T, lb, ub, dim, fobj):
    print("IHHO is now tackling your problem")
    start_time = time.time()

    # Initialize the location and energy of the rabbit
    Rabbit_Location = np.zeros(dim)
    Rabbit_Energy = float("inf")

    # Generate Good Point Set initialization
    X = initialization_with_good_points(N, dim, lb, ub)
    CNVG = np.zeros(T)

    t = 0  # Loop counter
    while t < T:
        for i in range(N):
            # Check boundaries
            X[i, :] = np.clip(X[i, :], lb, ub)

            # Fitness of locations
            fitness = fobj(X[i, :])

            # Update the location of Rabbit
            w = np.sin(0.5 * np.pi * t / T + np.pi) + 1

            if fitness < Rabbit_Energy:
                Rabbit_Energy = fitness
                Rabbit_Location = w * X[i, :].copy()

        # Update energy factor
        E1 = 2 * np.random.rand() * np.exp(-((np.pi / 2) * (t / T)))

        # Update the location of Harris' hawks
        for i in range(N):
            E0 = 2 * np.random.rand() - 1  # -1 < E0 < 1 (initial energy of prey)
            Escaping_Energy = E1 * E0  # Escaping energy of rabbit

            if abs(Escaping_Energy) >= 1:  # Exploration phase
                q = np.random.rand()
                rand_Hawk_index = np.random.randint(N)
                X_rand = X[rand_Hawk_index, :]

                if q < 0.5:
                    # Perch based on other family members
                    X[i, :] = X_rand - np.random.rand() * np.abs(X_rand - 2 * np.random.rand() * X[i, :])
                else:
                    # Perch on a random tall tree (random site inside group's home range)
                    X[i, :] = Rabbit_Location - np.mean(X, axis=0) - np.random.rand() * (
                            (ub - lb) * np.random.rand() + lb)

            elif abs(Escaping_Energy) < 1:  # Exploitation phase
                r = np.random.rand()
                Jump_strength = 2 * (1 - np.random.rand())

                if r >= 0.5 and abs(Escaping_Energy) < 0.5:  # Hard besiege
                    X[i, :] = Rabbit_Location - Escaping_Energy * np.abs(Rabbit_Location - X[i, :])
                elif r >= 0.5 and abs(Escaping_Energy) >= 0.5:  # Soft besiege
                    X[i, :] = (Rabbit_Location - X[i, :]) - Escaping_Energy * np.abs(
                        Jump_strength * Rabbit_Location - X[i, :])
                elif r < 0.5 and abs(Escaping_Energy) >= 0.5:  # Soft besiege with zigzag deceptive motion
                    X1 = Rabbit_Location - Escaping_Energy * np.abs(Jump_strength * Rabbit_Location - X[i, :])
                    if fobj(X1) < fobj(X[i, :]):
                        X[i, :] = X1
                    else:
                        X2 = Rabbit_Location - Escaping_Energy * np.abs(
                            Jump_strength * Rabbit_Location - X[i, :]) + np.random.rand(dim) * levy(dim)
                        if fobj(X2) < fobj(X[i, :]):
                            X[i, :] = X2
                elif r < 0.5 and abs(Escaping_Energy) < 0.5:  # Hard besiege with zigzag deceptive motion
                    X1 = Rabbit_Location - Escaping_Energy * np.abs(
                        Jump_strength * Rabbit_Location - np.mean(X, axis=0))
                    if fobj(X1) < fobj(X[i, :]):
                        X[i, :] = X1
                    else:
                        X2 = Rabbit_Location - Escaping_Energy * np.abs(
                            Jump_strength * Rabbit_Location - np.mean(X, axis=0)) + np.random.rand(dim) * levy(dim)
                        if fobj(X2) < fobj(X[i, :]):
                            X[i, :] = X2

        t += 1
        CNVG[t - 1] = Rabbit_Energy

    print(f"Elapsed time: {time.time() - start_time} seconds")
    return Rabbit_Energy, Rabbit_Location, CNVG

def levy(dim, beta=1.5):
    sigma = (np.math.gamma(1 + beta) * np.sin(np.pi * beta / 2) /
             (np.math.gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2))) ** (1 / beta)
    u = np.random.randn(dim) * sigma
    v = np.random.randn(dim)
    step = u / np.abs(v) ** (1 / beta)
    return step





# Load the dataset
file_path = r'1-1-1.xlsx'
data = pd.read_excel(file_path)

# Prepare features and target
X = data.iloc[:, :-1].values  # Features
y = data.iloc[:, -1].values    # Target variable

# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Define the objective function for HHO and IHHO optimization
def fobj(params):
    n_estimators = max(1, int(round(params[0])))  # n_estimators (at least 1)
    max_depth = max(1, int(round(params[1])))  # max_depth (at least 1)
    max_features = min(max(1, int(round(params[2]))), X.shape[1])  # max_features should not exceed number of features

    rf = RandomForestRegressor(n_estimators=n_estimators, max_depth=max_depth, max_features=max_features,
                               random_state=42)
    rf.fit(X_train, y_train)

    # Predict and calculate mean squared error
    y_pred = rf.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    return mse

# Set parameter ranges
lb = np.array([10, 1, 1])  # n_estimators, max_depth, max_features (minimum)
ub = np.array([200, 20, X.shape[1]])  # Upper bound for max_features should be the number of features
dim = len(lb)

# Call HHO algorithm
N = 5  # Population size
T = 30  # Number of iterations

# Assuming hho and ihho functions are defined elsewhere
best_energy_hho, best_location_hho, convergence_hho = hho(N, T, lb, ub, dim, fobj)
print("HHO Best Energy (MSE):", best_energy_hho)

# Call IHHO algorithm
best_energy_ihho, best_location_ihho, convergence_ihho = ihho(N, T, lb, ub, dim, fobj)
print("IHHO Best Energy (MSE):", best_energy_ihho)

# Using numpy's log1p function to avoid log of zero
log_convergence_hho = np.log1p(convergence_hho)  # log1p can handle zero values
log_convergence_ihho = np.log1p(convergence_ihho)

# Create a square plot
plt.figure(figsize=(9, 5))  # Set the figure size
plt.plot(log_convergence_hho, label='HHO-RF', color='blue')
plt.plot(log_convergence_ihho, label='IHHO-RF', color='red')
plt.xlabel('Iteration')
plt.ylabel('Mean Squared Error (log scale)')
plt.legend()
plt.grid()
plt.show()

# Extract optimal parameters for HHO
optimal_n_estimators_hho = max(1, int(round(best_location_hho[0])))
optimal_max_depth_hho = max(1, int(round(best_location_hho[1])))
optimal_max_features_hho = min(max(1, int(round(best_location_hho[2]))), X.shape[1])

print("Optimal parameters (HHO):")
print("n_estimators:", optimal_n_estimators_hho)
print("max_depth:", optimal_max_depth_hho)
print("max_features:", optimal_max_features_hho)

# Fit the Random Forest model with optimal parameters from HHO
rf_hho = RandomForestRegressor(n_estimators=optimal_n_estimators_hho,
                               max_depth=optimal_max_depth_hho,
                               max_features=optimal_max_features_hho,
                               random_state=42)
rf_hho.fit(X_train, y_train)

# Predict using the HHO optimized model
y_pred_hho = rf_hho.predict(X_test)

# Fit the Random Forest model with optimal parameters from IHHO
optimal_n_estimators_ihho = max(1, int(round(best_location_ihho[0])))
optimal_max_depth_ihho = max(1, int(round(best_location_ihho[1])))
optimal_max_features_ihho = min(max(1, int(round(best_location_ihho[2]))), X.shape[1])

print("Optimal parameters (IHHO):")
print("n_estimators:", optimal_n_estimators_ihho)
print("max_depth:", optimal_max_depth_ihho)
print("max_features:", optimal_max_features_ihho)

# Fit the model for IHHO optimized parameters
rf_ihho = RandomForestRegressor(n_estimators=optimal_n_estimators_ihho,
                                max_depth=optimal_max_depth_ihho,
                                max_features=optimal_max_features_ihho,
                                random_state=42)
rf_ihho.fit(X_train, y_train)

# Predict using the IHHO optimized model
y_pred_ihho = rf_ihho.predict(X_test)

# Create a DataFrame for predictions
predictions_df = pd.DataFrame({
    'Actual': y_test,
    'Predicted_HHO': y_pred_hho,
    'Predicted_IHHO': y_pred_ihho
})

# Save predictions to an Excel file
output_file_path = 'mathpredictions.xlsx'
predictions_df.to_excel(output_file_path, index=False)

print("Predictions saved to:", output_file_path)














