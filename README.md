# Kalman Filters
This is a small implementation of Kalman filters, applied to a common financial dataset. The dataset in question can be found [here](https://www.kaggle.com/datasets/imranbukhari/comprehensive-ethusd-1d-data).

This implementation of Kalman filters uses the Jacobian of a TF function to approximate the linear component while recalculating the error. We use a simple feed-forward neural network as a predictor (transition matrix) to serve as a proof of concept.
