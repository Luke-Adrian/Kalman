import csv
import tensorflow as TF
import numpy as NP

X = []
Y = []

with open("Data.csv") as File:
    First = True
    Previous = None
    for Row in csv.reader(File, delimiter=","):
        if First:
            First = False
            continue
        if Previous is not None:
            X.append(
                [float(Previous[2]) / 1000.0, float(Previous[3]) / 1000.0]
            )  # We're using the "Open" and "High" values of the Previous day to make a prediction of those values on the next day.
            Y.append([float(Row[2]) / 1000.0, float(Row[3]) / 1000.0])
        Previous = Row

X = NP.array(X, dtype=NP.float64)
Y = NP.array(Y, dtype=NP.float64)

Model = TF.keras.Sequential(  # This is a simple feed-forward NN with a dropout layer.
    [
        TF.keras.layers.Dense(10, activation="tanh", input_shape=(2,)),
        TF.keras.layers.Dense(10, activation="tanh"),
        TF.keras.layers.Dropout(rate=0.05),
        TF.keras.layers.Dense(2),
    ]
)

Model.compile(
    optimizer=TF.keras.optimizers.Adam(learning_rate=0.1),
    loss=TF.keras.losses.MeanSquaredError(),
    metrics=[TF.keras.metrics.MeanSquaredError()],
)

Model.fit(X, Y, batch_size=64, epochs=1000, validation_split=0.2)
Model.save("Model.keras")
