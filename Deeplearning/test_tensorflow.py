
import tensorflow as tf

# Create a simple neural network
model = tf.keras.Sequential([
    tf.keras.layers.Dense(
        1,
        input_shape=(1,)
    )
])

# Compile model
model.compile(
    optimizer="sgd",
    loss="mean_squared_error"
)

# Training data: y = 2x
X = tf.constant([1., 2., 3., 4.])
Y = tf.constant([2., 4., 6., 8.])

# Train model
model.fit(X, Y, epochs=100, verbose=0)

# Prediction
prediction = model.predict(
    tf.constant([5.]),
    verbose=0
)

print("Prediction for input 5:", prediction[0][0])

