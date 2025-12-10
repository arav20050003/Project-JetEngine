import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from math import sqrt
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib
import warnings
warnings.filterwarnings("ignore")

print("\n" + "="*60)
print("RUL Prediction for Aircraft Engines")
print("="*60)

try:
    import tensorflow as tf
    print(f"TensorFlow: {tf.__version__}")

    gpu_devices = tf.config.list_physical_devices('GPU')
    if gpu_devices:
        print(f"Found GPU: {len(gpu_devices)}")
        for gpu in gpu_devices:
            tf.config.experimental.set_memory_growth(gpu, True)
    else:
        print("Using CPU")

    tf.config.threading.set_inter_op_parallelism_threads(4)
    tf.config.thre  ading.set_intra_op_parallelism_threads(8)

    TF_AVAILABLE = True

    from tensorflow.keras.models import Model
    from tensorflow.keras.layers import (
        Input, LSTM, GRU, Dense, Dropout, Conv1D, MaxPooling1D,
        Bidirectional, LayerNormalization, BatchNormalization,
        MultiHeadAttention, Add, GlobalAveragePooling1D,
        Concatenate, Flatten, SpatialDropout1D, Multiply, Reshape,
        Activation, RepeatVector, Permute
    )
    from tensorflow.keras.optimizers import Adam
    from tensorflow.keras.losses import Huber
    from tensorflow.keras.callbacks import (
        EarlyStopping, ReduceLROnPlateau, ModelCheckpoint, LearningRateScheduler
    )

except ImportError as e:
    print(f"No TensorFlow: {e}")
    TF_AVAILABLE = False

try:
    import xgboost as xgb
    XGB_AVAILABLE = True
except ImportError:
    print("No XGBoost")
    XGB_AVAILABLE = False

# settings
DATA_FOLDER = r"/Users/apple/Documents/Data/CMAPSSData"
RESULTS_FOLDER = "my_results"
os.makedirs(RESULTS_FOLDER, exist_ok=True)
os.makedirs(os.path.join(RESULTS_FOLDER, 'models'), exist_ok=True)

SEQ_LEN = 30
EPOCHS_COUNT = 100
BATCH_SIZE = 128
SEED = 42
MAX_RUL = 125

np.random.seed(SEED)
if TF_AVAILABLE:
    tf.random.set_seed(SEED)

def load_data(fd_number, folder_path=DATA_FOLDER):
    filename = os.path.join(folder_path, f"train_{fd_number}.txt")
    data = pd.read_csv(filename, sep=' ', header=None)
    data = data.dropna(axis=1, how='all')
    columns = ['engine_id', 'cycle', 'setting1', 'setting2', 'setting3']
    columns += [f'sensor_{i}' for i in range(1, 22)]
    data.columns = columns[:data.shape[1]]
    return data

def add_rul_column(df):
    max_cycles = df.groupby('engine_id')['cycle'].max().reset_index()
    max_cycles.columns = ['engine_id', 'last_cycle']
    df = df.merge(max_cycles, on='engine_id', how='left')
    df['RUL'] = df['last_cycle'] - df['cycle']
    df.drop('last_cycle', axis=1, inplace=True)
    return df

def remove_bad_features(df, feature_list, var_threshold=0.01):
    variances = df[feature_list].var()
    good_features = variances[variances > var_threshold].index.tolist()
    bad_count = len(feature_list) - len(good_features)
    print(f"Removed {bad_count} bad features")
    return good_features

def create_sequences(data_df, features, seq_size=30, test_ratio=0.2, random_seed=42):
    engines = data_df['engine_id'].unique()
    np.random.seed(random_seed)
    np.random.shuffle(engines)

    test_count = int(len(engines) * test_ratio)
    test_engines = engines[:test_count]
    train_engines = engines[test_count:]

    print(f"Engines: {len(train_engines)} train, {len(test_engines)} test")

    def make_engine_seqs(engine_list):
        seq_data = []
        seq_labels = []
        for engine_id in engine_list:
            engine_data = data_df[data_df['engine_id'] == engine_id].sort_values('cycle')
            values = engine_data[features].values.astype(np.float32)
            rul_values = engine_data['RUL'].values.astype(np.float32)

            if len(values) <= seq_size:
                continue

            for i in range(len(values) - seq_size + 1):
                seq_data.append(values[i:i+seq_size])
                seq_labels.append(rul_values[i+seq_size-1])

        return np.array(seq_data, dtype=np.float32), np.array(seq_labels, dtype=np.float32)

    X_train, y_train = make_engine_seqs(train_engines)
    X_test, y_test = make_engine_seqs(test_engines)

    print(f"Sequences: train {X_train.shape}, test {X_test.shape}")
    return X_train, X_test, y_train, y_test

def calculate_nasa_score(actual, predicted):
    diff = predicted - actual
    total_score = 0.0
    for d in diff:
        if d < 0:
            total_score += (np.exp(-d/13) - 1)
        else:
            total_score += (np.exp(d/10) - 1)
    return total_score

def check_model_performance(actual, predicted, model_name):
    rmse_val = sqrt(mean_squared_error(actual, predicted))
    mae_val = mean_absolute_error(actual, predicted)
    r2_val = r2_score(actual, predicted)
    nasa_val = calculate_nasa_score(actual, predicted)

    print(f"\n{model_name}:")
    print(f"  RMSE: {rmse_val:.3f}, MAE: {mae_val:.3f}, R²: {r2_val:.3f}, NASA: {nasa_val:.1f}")

    return {'rmse': rmse_val, 'mae': mae_val, 'r2': r2_val, 'nasa': nasa_val}

def plot_predictions(actual, predicted, title, file_path, r2_score):
    plt.figure(figsize=(8, 6))
    plt.scatter(actual, predicted, alpha=0.5, s=10)
    min_val = min(actual.min(), predicted.min())
    max_val = max(actual.max(), predicted.max())
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2)
    plt.xlabel("True RUL")
    plt.ylabel("Predicted RUL")
    plt.title(f"{title}\nR² = {r2_score:.3f}")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(file_path, dpi=300, bbox_inches='tight')
    plt.close()

def plot_training(history, file_path, title):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(history.history['loss'], label='Training')
    if 'val_loss' in history.history:
        ax1.plot(history.history['val_loss'], label='Validation')
    ax1.set_title(f"{title} - Loss")
    ax1.set_xlabel("Epoch")
    ax1.legend()
    ax1.grid(alpha=0.3)

    if 'mae' in history.history:
        ax2.plot(history.history['mae'], label='Training')
    if 'val_mae' in history.history:
        ax2.plot(history.history['val_mae'], label='Validation')
    ax2.set_title(f"{title} - MAE")
    ax2.set_xlabel("Epoch")
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(file_path, dpi=300, bbox_inches='tight')
    plt.close()

def build_transformer_model(sequence_length, num_features):
    inputs = Input(shape=(sequence_length, num_features))
    x = Dense(128)(inputs)

    for _ in range(3):
        attention_out = MultiHeadAttention(num_heads=4, key_dim=32, dropout=0.2)(x, x)
        x = Add()([x, attention_out])
        x = LayerNormalization()(x)

        ff = Dense(128, activation='relu')(x)
        ff = Dropout(0.2)(ff)
        ff = Dense(128)(ff)

        x = Add()([x, ff])
        x = LayerNormalization()(x)

    x = GlobalAveragePooling1D()(x)
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.2)(x)
    x = Dense(64, activation='relu')(x)
    outputs = Dense(1)(x)

    return Model(inputs, outputs, name='Transformer')

def build_tcn_model(sequence_length, num_features):
    inputs = Input(shape=(sequence_length, num_features))

    x = Conv1D(64, 3, dilation_rate=1, padding='causal', activation='relu')(inputs)
    x = BatchNormalization()(x)
    x = SpatialDropout1D(0.3)(x)

    x = Conv1D(64, 3, dilation_rate=2, padding='causal', activation='relu')(x)
    x = BatchNormalization()(x)
    x = SpatialDropout1D(0.3)(x)

    x = Conv1D(128, 3, dilation_rate=4, padding='causal', activation='relu')(x)
    x = BatchNormalization()(x)

    attention_out = MultiHeadAttention(num_heads=4, key_dim=32, dropout=0.3)(x, x)
    x = Add()([x, attention_out])
    x = LayerNormalization()(x)

    x = GlobalAveragePooling1D()(x)
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.3)(x)
    x = Dense(64, activation='relu')(x)
    outputs = Dense(1)(x)

    return Model(inputs, outputs, name='TCN_Attention')

def build_lstm_attention_model(sequence_length, num_features):
    inputs = Input(shape=(sequence_length, num_features))

    x = Bidirectional(LSTM(128, return_sequences=True))(inputs)
    x = LayerNormalization()(x)
    x = Dropout(0.25)(x)

    lstm_output = Bidirectional(LSTM(64, return_sequences=True))(x)
    lstm_output = LayerNormalization()(lstm_output)

    attention_weights = Dense(1, activation='tanh')(lstm_output)
    attention_weights = Flatten()(attention_weights)
    attention_weights = Activation('softmax')(attention_weights)
    attention_weights = RepeatVector(128)(attention_weights)
    attention_weights = Permute([2, 1])(attention_weights)

    weighted_output = Multiply()([lstm_output, attention_weights])
    x = GlobalAveragePooling1D()(weighted_output)

    x = Dense(64, activation='relu')(x)
    x = Dropout(0.25)(x)
    outputs = Dense(1)(x)

    return Model(inputs, outputs, name='Attention_BiLSTM')

def build_cnn_gru_model(sequence_length, num_features):
    inputs = Input(shape=(sequence_length, num_features))

    conv3 = Conv1D(64, 3, padding='same', activation='relu')(inputs)
    conv3 = BatchNormalization()(conv3)

    conv5 = Conv1D(64, 5, padding='same', activation='relu')(inputs)
    conv5 = BatchNormalization()(conv5)

    conv7 = Conv1D(64, 7, padding='same', activation='relu')(inputs)
    conv7 = BatchNormalization()(conv7)

    x = Concatenate()([conv3, conv5, conv7])

    se = GlobalAveragePooling1D()(x)
    se = Dense(96, activation='relu')(se)
    se = Dense(192, activation='sigmoid')(se)
    se = Reshape((1, 192))(se)
    x = Multiply()([x, se])

    x = MaxPooling1D(2)(x)
    x = SpatialDropout1D(0.25)(x)

    x = Bidirectional(GRU(64, return_sequences=True))(x)
    x = LayerNormalization()(x)
    x = Dropout(0.25)(x)

    x = Bidirectional(GRU(32))(x)
    x = Dense(64, activation='relu')(x)
    x = Dropout(0.25)(x)
    outputs = Dense(1)(x)

    return Model(inputs, outputs, name='CNN_GRU_SE')

def learning_rate_schedule(epoch):
    return 1e-7 + (1e-4 - 1e-7) * (1 + np.cos(np.pi * epoch / 100)) / 2

def train_dl_model(model, X_train, y_train, X_test, y_test, model_name, epochs=100, batch=128):
    print(f"\n{'='*60}")
    print(f"Training {model_name}")
    print(f"Parameters: {model.count_params():,}")
    print(f"{'='*60}")

    model.compile(
        optimizer=Adam(learning_rate=1e-4, clipnorm=1.0),
        loss=Huber(delta=1.0),
        metrics=['mae']
    )

    model_path = os.path.join(RESULTS_FOLDER, 'models', f'{model_name}.keras')
    callbacks_list = [
        EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True, verbose=1),
        LearningRateScheduler(learning_rate_schedule, verbose=0),
        ModelCheckpoint(model_path, monitor='val_loss', save_best_only=True, verbose=0)
    ]

    y_scaler = StandardScaler()
    y_train_scaled = y_scaler.fit_transform(y_train.reshape(-1, 1)).ravel()

    history = model.fit(
        X_train, y_train_scaled,
        validation_split=0.15,
        epochs=epochs,
        batch_size=batch,
        callbacks=callbacks_list,
        verbose=1
    )

    model.load_weights(model_path)
    y_pred_scaled = model.predict(X_test, batch_size=batch, verbose=0).ravel()
    y_pred = y_scaler.inverse_transform(y_pred_scaled.reshape(-1, 1)).ravel()

    performance = check_model_performance(y_test, y_pred, model_name)

    plot_predictions(y_test, y_pred, model_name,
                    os.path.join(RESULTS_FOLDER, f'{model_name}_predictions.png'), performance['r2'])
    plot_training(history, os.path.join(RESULTS_FOLDER, f'{model_name}_training.png'), model_name)

    return performance

def main():
    print("\n" + "="*60)
    print("Starting FD001 Analysis")
    print("="*60)

    print("\nLoading data...")
    df = load_data('FD001')
    df = add_rul_column(df)
    df['RUL'] = df['RUL'].clip(upper=MAX_RUL)
    print(f"Data: {len(df)} rows, {df['engine_id'].nunique()} engines")

    print("\nPreprocessing...")
    exclude_cols = ['engine_id', 'cycle', 'RUL']
    all_features = [col for col in df.columns if col not in exclude_cols]
    selected_features = remove_bad_features(df, all_features)
    print(f"Using {len(selected_features)} features")

    feature_scaler = MinMaxScaler()
    df[selected_features] = feature_scaler.fit_transform(df[selected_features])

    print("\n" + "="*60)
    print("Traditional Models")
    print("="*60)

    engines = df['engine_id'].unique()
    np.random.shuffle(engines)
    test_engine_count = int(len(engines) * 0.2)
    test_engines, train_engines = engines[:test_engine_count], engines[test_engine_count:]

    train_data = df[df['engine_id'].isin(train_engines)]
    test_data = df[df['engine_id'].isin(test_engines)]

    X_train_flat = train_data[selected_features].values
    y_train_flat = train_data['RUL'].values
    X_test_flat = test_data[selected_features].values
    y_test_flat = test_data['RUL'].values

    print("\nTraining Random Forest...")
    rf_model = RandomForestRegressor(n_estimators=300, max_depth=15, n_jobs=-1, random_state=SEED)
    rf_model.fit(X_train_flat, y_train_flat)
    rf_predictions = rf_model.predict(X_test_flat)
    rf_results = check_model_performance(y_test_flat, rf_predictions, "Random Forest")
    plot_predictions(y_test_flat, rf_predictions, "Random Forest",
                    os.path.join(RESULTS_FOLDER, 'RF_predictions.png'), rf_results['r2'])

    if XGB_AVAILABLE:
        print("\nTraining XGBoost...")
        xgb_model = xgb.XGBRegressor(n_estimators=200, max_depth=6, learning_rate=0.1,
                                     random_state=SEED, n_jobs=-1)
        xgb_model.fit(X_train_flat, y_train_flat, eval_set=[(X_test_flat, y_test_flat)], verbose=False)
        xgb_predictions = xgb_model.predict(X_test_flat)
        xgb_results = check_model_performance(y_test_flat, xgb_predictions, "XGBoost")
        plot_predictions(y_test_flat, xgb_predictions, "XGBoost",
                        os.path.join(RESULTS_FOLDER, 'XGB_predictions.png'), xgb_results['r2'])

    if not TF_AVAILABLE:
        print("\nSkipping deep learning - TensorFlow not available")
        return

    print("\n" + "="*60)
    print("Deep Learning Models")
    print("="*60)

    X_train_seq, X_test_seq, y_train_seq, y_test_seq = create_sequences(df, selected_features, SEQ_LEN, 0.2, SEED)

    all_results = {}

    models = [
        ('Transformer', lambda: build_transformer_model(SEQ_LEN, len(selected_features))),
        ('TCN_Attention', lambda: build_tcn_model(SEQ_LEN, len(selected_features))),
        ('Attention_BiLSTM', lambda: build_lstm_attention_model(SEQ_LEN, len(selected_features))),
        ('CNN_GRU_SE', lambda: build_cnn_gru_model(SEQ_LEN, len(selected_features)))
    ]

    for name, builder in models:
        model = builder()
        results = train_dl_model(model, X_train_seq, y_train_seq, X_test_seq, y_test_seq, name, EPOCHS_COUNT, BATCH_SIZE)
        all_results[name] = results

    print("\n" + "="*60)
    print("Final Comparison")
    print("="*60)
    print(f"\n{'Model':<20} {'RMSE':<8} {'MAE':<8} {'R²':<8}")
    print("="*60)
    print(f"{'Random Forest':<20} {rf_results['rmse']:<8.3f} {rf_results['mae']:<8.3f} {rf_results['r2']:<8.3f}")
    if XGB_AVAILABLE:
        print(f"{'XGBoost':<20} {xgb_results['rmse']:<8.3f} {xgb_results['mae']:<8.3f} {xgb_results['r2']:<8.3f}")

    for model_name, metrics in sorted(all_results.items(), key=lambda x: x[1]['rmse']):
        print(f"{model_name:<20} {metrics['rmse']:<8.3f} {metrics['mae']:<8.3f} {metrics['r2']:<8.3f}")

    print("="*60)
    print(f"\nAll results saved in: {RESULTS_FOLDER}/")

if __name__ == "__main__":
    main()