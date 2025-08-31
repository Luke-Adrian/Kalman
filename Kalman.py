import tensorflow as TF
import numpy as NP


class Kalman:
    def __init__(
        Self,
        Starting_State,
        Starting_Error,
        Transition,
        Control,
        Observation,
        Process_Noise,
        Measurement_Noise,
    ):
        Self.State = Starting_State
        Self.Error = Starting_Error
        Self.Transition = Transition
        Self.Control = Control
        Self.Observation = Observation
        Self.Process_Noise = Process_Noise
        Self.Measurement_Noise = Measurement_Noise
        Self.R = []

    def Predict(Self, Control):
        T = TF.convert_to_tensor(Self.State, dtype=TF.float64)
        with TF.GradientTape() as Tape:
            Tape.watch(T)
            Output = Self.Transition(TF.expand_dims(T, axis=0))
        J = TF.reshape(
            Tape.jacobian(Output, T),
            (Output.shape[-1], T.shape[-1]),
        ).numpy()
        Self.State = Output.numpy().flatten() + Self.Control @ Control
        Self.Error = J @ Self.Error @ J.T + Self.Process_Noise
        Self.Error = 0.5 * (Self.Error + Self.Error.T)
        return Self.State

    def Update(Self, Measurement):
        Residual = Measurement - Self.Observation @ Self.State
        Self.R.append(Residual)
        Average = NP.mean(Self.R, axis=0)
        Self.Measurement_Noise += (
            (Residual - Average)[:, None] @ (Residual - Average)[None, :]
        ) / len(Self.R)
        Gain = (
            Self.Error
            @ Self.Observation.T
            @ NP.linalg.inv(
                Self.Observation @ Self.Error @ Self.Observation.T
                + Self.Measurement_Noise
            )
        )
        Self.State += Gain @ Residual
        I = NP.eye(Self.Error.shape[0])
        Self.Error = (I - Gain @ Self.Observation) @ Self.Error @ (
            I - Gain @ Self.Observation
        ).T + Gain @ Self.Measurement_Noise @ Gain.T
        Self.Error = 0.5 * (Self.Error + Self.Error.T)
        return Self.State

    def Reset(Self):
        Self.R = []
