import csv as CSV
import tensorflow as TF
import numpy as NP
from Kalman import Kalman

X = []
Y = []

with open("Data.csv") as File:
    First = True
    Previous = None
    for Row in CSV.reader(File, delimiter=","):
        if First:
            First = False
            continue
        if Previous is not None:
            X.append(
                [float(Previous[2]) / 1000.0, float(Previous[3]) / 1000.0]
            )  # We're using the "Open" and "High" values of the Previous day to make a prediction of those values on the next day. There's some basic normalization.
            Y.append([float(Row[2]) / 1000.0, float(Row[3]) / 1000.0])
        Previous = Row

X = NP.array(X, dtype=NP.float64)
Y = NP.array(Y, dtype=NP.float64)

Model = TF.keras.models.load_model("Model.keras")

K = Kalman(
    Starting_State=X[0],
    Starting_Error=NP.array([[0.01, 0.0], [0.0, 0.01]]),
    Transition=Model,
    Control=NP.zeros((2, 2)),
    Observation=NP.eye(2),
    Process_Noise=NP.array([[0.01, 0.0], [0.0, 0.01]]),
    Measurement_Noise=NP.array([[0.01, 0.0], [0.0, 0.01]]),
)

print("Predicted:", K.Predict(NP.zeros(2)) * 1000.0)

print("Updated:", K.Update(X[1]) * 1000.0)
