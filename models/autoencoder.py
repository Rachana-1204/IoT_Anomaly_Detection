from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense
from tensorflow.keras.optimizers import Adam


def build_autoencoder(input_dim):
    """
    Builds an Autoencoder model to learn normal IoT traffic patterns.
    High reconstruction error indicates possible DDoS attack.
    """

    # Encoder
    input_layer = Input(shape=(input_dim,))
    encoded = Dense(64, activation='relu')(input_layer)
    encoded = Dense(32, activation='relu')(encoded)
    encoded = Dense(16, activation='relu')(encoded)

    # Decoder
    decoded = Dense(32, activation='relu')(encoded)
    decoded = Dense(64, activation='relu')(decoded)
    output_layer = Dense(input_dim, activation='linear')(decoded)

    # Autoencoder Model
    autoencoder = Model(inputs=input_layer, outputs=output_layer)

    autoencoder.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='mse'
    )

    return autoencoder
