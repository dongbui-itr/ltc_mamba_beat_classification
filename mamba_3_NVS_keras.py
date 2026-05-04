import os
import random
import numpy as np
import wfdb
import tensorflow as tf
from scipy.signal import resample, butter, sosfiltfilt
from sklearn.metrics import confusion_matrix
from tqdm import tqdm

# ==========================================
# 1. CẤU HÌNH HỆ THỐNG
# ==========================================

CFG = {
    'root_dir': '/media/Project_3/ECG/PhysionetData/mitdb',
    'fs_original': 360,
    'fs': 128,
    'seg_len': 1280,           # 10s tại 128Hz
    'd_model': 128,
    # --- Optimizer ---
    'lr_max': 0.001,
    'lr_min': 1e-6,
    'weight_decay': 1e-4,
    # --- Training ---
    'min_epochs': 30,
    'max_epochs': 200,
    'patience': 15,
    'convergence_window': 5,
    'convergence_threshold': 1e-4,
    # --- AAMI Beat Detection ---
    'sigma': 4,
    'aami_tolerance_ms': 150,
    'beat_weight': 5.0,
    'fp_penalty': 2.0,
    'fn_penalty': 3.0,
}

CFG['aami_tolerance_samples'] = int(CFG['aami_tolerance_ms'] * CFG['fs'] / 1000)
CFG['min_peak_distance'] = int(0.3 * CFG['fs'])

BEAT_MAPPING = {
    'N': ['N', 'L', 'R', 'j', 'F', 'f', 'Q'],
    'S': ['A', 'a', 'J', 'S'],
    'V': ['V', 'E', 'e']
}
BEAT_CLASS_MAP = {sym: class_name for class_name, syms in BEAT_MAPPING.items() for sym in syms}
VALID_BEAT_SYMBOLS = set(BEAT_CLASS_MAP.keys())

def get_beat_class(symbol):
    return BEAT_CLASS_MAP.get(symbol, None)

def beat_class_to_idx(beat_class):
    class_names = ['N', 'S', 'V']
    return class_names.index(beat_class) if beat_class in class_names else -1

def is_valid_beat(symbol):
    return symbol in VALID_BEAT_SYMBOLS

# ==========================================
# 1.5. NOTABEAT CLASS & GAUSSIAN DISTRIBUTION
# ==========================================
class NotaBeat:
    """Beat representation with reward/penalty mechanisms."""
    def __init__(self, position, class_idx, confidence=1.0):
        self.position = int(position)
        self.class_idx = int(class_idx)
        self.confidence = float(confidence)

    def get_reward(self, pred_class, pred_confidence):
        """Calculate reward if prediction matches true class."""
        if pred_class == self.class_idx:
            return self.confidence * pred_confidence
        return 0.0

    def get_penalty(self, pred_class, pred_confidence):
        """Calculate penalty if prediction is wrong."""
        if pred_class != self.class_idx:
            return (1.0 - pred_confidence) * (1.0 - self.confidence)
        return 0.0

    def __repr__(self):
        return f"NotaBeat(pos={self.position}, class={self.class_idx}, conf={self.confidence:.2f})"

def create_gaussian_targets(beat_data, seg_len, sigma=4.0,
                           beat_weight=5.0, fp_penalty=2.0, fn_penalty=3.0):
    """
    Create weighted target distribution with Gaussian around beat positions.
    4-way classification: [NotaBeat, N, S, V]

    beat_data: list of (beat_pos, beat_class) tuples where beat_class in [0=N, 1=S, 2=V]
    Returns:
      - class_targets (seg_len,) class indices [0=NotaBeat, 1=N, 2=S, 3=V]
      - position_weights (seg_len,) Gaussian-weighted importance
    """
    # Initialize all positions as NotaBeat (class 0)
    class_targets = np.zeros(seg_len, dtype=np.int32)
    position_weights = np.zeros(seg_len, dtype=np.float32)

    for beat_pos, beat_class in beat_data:
        beat_pos = int(beat_pos)
        # Map beat_class [0=N, 1=S, 2=V] -> output_class [1=N, 2=S, 3=V]
        output_class = beat_class + 1
        class_targets[beat_pos] = output_class

        # Create Gaussian distribution around beat
        distances = np.abs(np.arange(seg_len) - beat_pos)
        gaussian_weights = np.exp(-distances**2 / (2 * sigma**2))

        # Combine with beat weight
        position_weights += gaussian_weights * beat_weight

    # Clip weights to reasonable range
    position_weights = np.clip(position_weights, 0.0, 1.0 + beat_weight)

    return class_targets, position_weights

# ==========================================
# 2. DATASET (10s, overlap 1s, per-record ordered)
# ==========================================
class MITBIH_BeatDetect_Dataset:
    """Dataset: 10s segments, 1s overlap, per-beat class labels."""
    def __init__(self, record_ids, cfg, mode='train'):
        self.samples = []
        self.beat_labels = []  # List of (beat_position, class_idx) tuples per segment
        self.record_ids = []
        self._record_segment_map = {}  # record_id -> [segment indices]

        win = cfg['seg_len']
        overlap = cfg['fs']          # 1s = 128 samples
        step = win - overlap         # 1152
        fs_orig = cfg['fs_original']
        fs_target = cfg['fs']

        for rid in record_ids:
            path = os.path.join(cfg['root_dir'], rid)
            record = wfdb.rdrecord(path)
            ann = wfdb.rdann(path, 'atr')
            sig = record.p_signal[:, 0]

            n_target = int(len(sig) * fs_target / fs_orig)
            sig = resample(sig, n_target)
            sos = butter(4, [0.5, 30], btype='bandpass', fs=fs_target, output='sos')
            sig = sosfiltfilt(sos, sig)
            sig = (sig - np.mean(sig)) / np.std(sig)

            ann_samples_128 = np.round(ann.sample * fs_target / fs_orig).astype(int)
            all_beats = []  # List of NotaBeat objects
            for idx, sym in zip(ann_samples_128, ann.symbol):
                if is_valid_beat(sym) and 0 <= idx < len(sig):
                    beat_class = get_beat_class(sym)
                    class_idx = beat_class_to_idx(beat_class)
                    if class_idx >= 0:
                        all_beats.append(NotaBeat(idx, class_idx, confidence=1.0))

            seg_indices = []
            for s in range(0, len(sig) - win + 1, step):
                idx_in_dataset = len(self.samples)
                seg_end = s + win
                self.samples.append(sig[s:seg_end].astype(np.float32))
                self.record_ids.append(rid)

                # Get beats that fall in this segment
                seg_beats = [NotaBeat(beat.position - s, beat.class_idx, beat.confidence)
                             for beat in all_beats if s <= beat.position < seg_end]
                self.beat_labels.append(seg_beats)
                seg_indices.append(idx_in_dataset)

            self._record_segment_map[rid] = seg_indices

        total_beats = sum(len(bl) for bl in self.beat_labels)
        avg_beats = total_beats / max(1, len(self.samples))
        print(f"  [{mode.upper()}] {len(self.samples)} segs, "
              f"{total_beats} beats, avg {avg_beats:.1f} beats/seg, "
              f"{len(self._record_segment_map)} records")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        """Return (signal, beat_labels). signal shape: (1, L, 1)
        beat_labels: list of NotaBeat objects
        """
        signal = np.expand_dims(self.samples[i], axis=-1) # (L, 1)
        signal = np.expand_dims(signal, axis=0) # (1, L, 1)
        beat_info = self.beat_labels[i]
        return signal, beat_info

    def get_record_ids(self):
        return list(self._record_segment_map.keys())

    def get_record_segments(self, record_id):
        return self._record_segment_map[record_id]

# ==========================================
# 3. STATEFUL MAMBA-3 (Conv State Carry) - KERAS
# ==========================================

class SelectiveSSMLayer(tf.keras.layers.Layer):
    """Keras implementation of Selective State Space Model (S6)"""
    def __init__(self, d_model, d_state=16, **kwargs):
        super().__init__(**kwargs)
        self.d_model = d_model
        self.d_state = d_state
        
    def build(self, input_shape):
        self.x_proj = tf.keras.layers.Dense(self.d_model + 2 * self.d_state, use_bias=False)
        self.dt_proj = tf.keras.layers.Dense(self.d_model, use_bias=True)
        
        A = np.arange(1, self.d_state + 1, dtype=np.float32)
        A = np.tile(np.expand_dims(A, 0), [self.d_model, 1])
        self.A_log = self.add_weight(name='A_log', shape=(self.d_model, self.d_state),
                                     initializer=tf.keras.initializers.Constant(np.log(A)),
                                     trainable=True)
        self.D = self.add_weight(name='D', shape=(self.d_model,),
                                 initializer='ones', trainable=True)
        super().build(input_shape)
        
    def call(self, x, h_prev=None):
        B_batch = tf.shape(x)[0]
        L = tf.shape(x)[1]
        D = self.d_model
        N = self.d_state
        
        x_proj = self.x_proj(x)
        delta, B_proj, C_proj = tf.split(x_proj, [self.d_model, N, N], axis=-1)
        
        delta = tf.math.softplus(self.dt_proj(delta)) # (B, L, D)
        
        A = -tf.exp(self.A_log) # (D, N)
        dA = tf.exp(tf.expand_dims(delta, -1) * A) # (B, L, D, N)
        dB = tf.expand_dims(delta, -1) * tf.expand_dims(B_proj, -2) # (B, L, D, N)
        
        if h_prev is None:
            h = tf.zeros((B_batch, D, N), dtype=x.dtype)
        else:
            h = h_prev
            
        dA_t = tf.transpose(dA, [1, 0, 2, 3]) # (L, B, D, N)
        dB_t = tf.transpose(dB, [1, 0, 2, 3]) # (L, B, D, N)
        x_t = tf.transpose(x, [1, 0, 2]) # (L, B, D)
        x_t = tf.expand_dims(x_t, -1) # (L, B, D, 1)
        
        def step(h_t_minus_1, elems):
            dA_elem, dB_elem, x_elem = elems
            return dA_elem * h_t_minus_1 + dB_elem * x_elem
            
        h_seq = tf.scan(step, (dA_t, dB_t, x_t), initializer=h) # (L, B, D, N)
        h_last = h_seq[-1]
        
        h_seq = tf.transpose(h_seq, [1, 0, 2, 3]) # (B, L, D, N)
        
        Ct = tf.expand_dims(C_proj, 2) # (B, L, 1, N)
        yt = tf.reduce_sum(h_seq * Ct, axis=-1) # (B, L, D)
        
        y = yt + x * self.D
        return y, h_last

class MambaBlock(tf.keras.layers.Layer):
    """Mamba block với conv state và SSM state carry giữa các segments."""
    def __init__(self, d_model, d_state=16, **kwargs):
        super().__init__(**kwargs)
        self.d_model = d_model
        self.d_state = d_state
        self.state_size = 2 # kernel_size - 1
        
    def build(self, input_shape):
        self.ln = tf.keras.layers.LayerNormalization(epsilon=1e-5)
        self.in_proj = tf.keras.layers.Dense(self.d_model * 2)
        # DepthwiseConv1D for Causal convolution
        self.conv = tf.keras.layers.DepthwiseConv1D(kernel_size=3, padding='valid')
        self.ssm = SelectiveSSMLayer(self.d_model, self.d_state)
        self.out_proj = tf.keras.layers.Dense(self.d_model)
        super().build(input_shape)
        
    def call(self, x, state=None):
        """
        x: (B, L, D)
        state: Tuple (conv_state, ssm_state)
        """
        if state is None:
            conv_state, ssm_state = None, None
        else:
            conv_state, ssm_state = state
            
        shortcut = x
        x = self.ln(x)
        x_proj = self.in_proj(x)
        x_proj, gate = tf.split(x_proj, 2, axis=-1)
        
        # Causal conv state handling
        if conv_state is not None:
            x_padded = tf.concat([conv_state, x_proj], axis=1) # (B, 2+L, D)
        else:
            paddings = tf.constant([[0, 0], [self.state_size, 0], [0, 0]])
            x_padded = tf.pad(x_proj, paddings)
            
        # Lưu conv_state mới = 2 frames cuối
        new_conv_state = x_padded[:, -self.state_size:, :]
        
        x_conv = self.conv(x_padded)
        x_conv = tf.keras.activations.swish(x_conv) # SiLU
        
        # Selective SSM
        x_ssm, new_ssm_state = self.ssm(x_conv, ssm_state)
        
        # Gating
        x_out = x_ssm * tf.keras.activations.swish(gate)
        
        out = self.out_proj(x_out) + shortcut
        return out, (new_conv_state, new_ssm_state)

class Mamba3BeatClassifier(tf.keras.Model):
    """Stateful Mamba beat classifier (NotaBeat, N, S, V) với Selective SSM."""
    def __init__(self, cfg, num_classes=4, **kwargs):
        super().__init__(**kwargs)
        self.cfg = cfg
        self.num_classes = num_classes  # 4: [NotaBeat, N, S, V]
        self.class_names = ['NotaBeat', 'N', 'S', 'V']
        self.embedding = tf.keras.layers.Dense(cfg['d_model'])
        self.blocks = [MambaBlock(cfg['d_model']) for _ in range(2)]
        # Single output head for 4-way classification
        self.head = tf.keras.layers.Dense(num_classes)
        self.n_blocks = len(self.blocks)

    def call(self, x, states=None):
        """
        x: (B, L, 1) - ECG signal
        states: list of tuples
        Returns: logits (B, L, 4), new_states
          logits[:,:,0] = NotaBeat (no beat)
          logits[:,:,1] = N (normal beat)
          logits[:,:,2] = S (supraventricular beat)
          logits[:,:,3] = V (ventricular beat)
        """
        x = self.embedding(x)

        if states is None:
            states = [None] * self.n_blocks

        new_states = []
        for i, block in enumerate(self.blocks):
            x, state = block(x, states[i])
            new_states.append(state)

        # 4-way classification output
        logits = self.head(x)  # (B, L, 4)
        return logits, new_states

    def get_state_zero(self, batch_size):
        """Khởi tạo state bằng zeros thay vì None để hỗ trợ tf.function nếu cần."""
        return [
            (tf.zeros((batch_size, 2, self.cfg['d_model']), dtype=tf.float32),
             tf.zeros((batch_size, self.cfg['d_model'], 16), dtype=tf.float32))
            for _ in range(self.n_blocks)
        ]

# ==========================================
# 4. CONVERGENCE TRACKER
# ==========================================
class ConvergenceTracker:
    def __init__(self, min_epochs, max_epochs, patience, window, threshold):
        self.min_epochs = min_epochs
        self.max_epochs = max_epochs
        self.patience = patience
        self.window = window
        self.threshold = threshold
        self.losses = []
        self.best_loss = float('inf')
        self.epochs_no_improve = 0

    def update(self, loss):
        self.losses.append(loss)
        if loss < self.best_loss - self.threshold:
            self.best_loss = loss
            self.epochs_no_improve = 0
        else:
            self.epochs_no_improve += 1

    def should_continue(self, epoch):
        if epoch < self.min_epochs:
            return True
        if epoch >= self.max_epochs:
            return False
        if len(self.losses) >= self.window:
            recent = self.losses[-self.window:]
            avg_improvement = (recent[0] - recent[-1]) / self.window
            if avg_improvement > self.threshold:
                return True
        if self.epochs_no_improve >= self.patience:
            return False
        return True

    def status(self):
        if len(self.losses) >= self.window:
            recent = self.losses[-self.window:]
            trend = (recent[0] - recent[-1]) / self.window
            return f"trend={trend:.6f}/ep, no_improve={self.epochs_no_improve}/{self.patience}"
        return f"no_improve={self.epochs_no_improve}/{self.patience}"

# ==========================================
# 5. EVALUATION
# ==========================================
DS1 = ['101', '106', '108', '109', '112', '114', '115', '116', '118', '119',
       '122', '124', '201', '203', '205', '207', '208', '209', '215', '220',
       '223', '230']
DS2 = ['100', '103', '105', '111', '113', '117', '121', '123', '200', '202',
       '210', '212', '213', '214', '217', '219', '221', '222', '228', '231',
       '232', '233', '234']

def evaluate_dataset(model, dataset, cfg, dataset_name="Dataset"):
    all_preds = []
    all_targets = []

    @tf.function(jit_compile=True)
    def test_step(sig, state):
        return model(sig, state, training=False)

    with tf.device('/GPU:0'):
        for rid in dataset.get_record_ids():
            seg_indices = dataset.get_record_segments(rid)
            state = model.get_state_zero(1)

            for idx in seg_indices:
                sig, beat_labels = dataset[idx]
                sig_tf = tf.convert_to_tensor(sig, dtype=tf.float32)

                logits, state = test_step(sig_tf, state)
                logits_np = logits.numpy()  # (1, L, 4)

                for beat in beat_labels:
                    pos = beat.position
                    true_class = beat.class_idx + 1  # Map [0=N, 1=S, 2=V] -> [1=N, 2=S, 3=V]

                    # 4-way classification logits
                    pred_logits = logits_np[0, pos, :]  # (4,)
                    pred_class = np.argmax(pred_logits)

                    all_preds.append(pred_class)
                    all_targets.append(true_class)

    if len(all_preds) == 0:
        print(f"  {dataset_name}: No beats found")
        return {'accuracy': 0, 'f1': 0}

    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)

    # Only evaluate on beat classes [1, 2, 3] - ignore NotaBeat (class 0) in evaluation
    valid_idx = (all_targets > 0)
    if valid_idx.sum() == 0:
        print(f"  {dataset_name}: No labeled beats found")
        return {'accuracy': 0, 'f1': 0}

    eval_preds = all_preds[valid_idx]
    eval_targets = all_targets[valid_idx]
    accuracy = (eval_preds == eval_targets).mean()

    class_names = ['NotaBeat', 'N', 'S', 'V']
    beat_class_names = ['N', 'S', 'V']

    print(f"\n{'=' * 60}")
    print(f"  {dataset_name} — 4-Way Classification @ {cfg['fs']}Hz")
    print(f"{'=' * 60}")
    print(f"  Total labeled beats: {len(eval_targets)}")
    print(f"  Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")

    from sklearn.metrics import precision_recall_fscore_support
    prec, rec, f1s, _ = precision_recall_fscore_support(eval_targets, eval_preds,
                                                         labels=[1, 2, 3],
                                                         zero_division=0)

    print(f"\n  Per-class metrics:")
    for i, (name, p, r, f) in enumerate(zip(beat_class_names, prec, rec, f1s)):
        print(f"    {name}: P={p:.3f}  R={r:.3f}  F1={f:.3f}")

    f1_macro = f1s.mean()
    print(f"\n  F1 (macro): {f1_macro:.4f}")

    cm = confusion_matrix(eval_targets, eval_preds, labels=[1, 2, 3])
    print(f"\n  Confusion Matrix:")
    print(f"    {'':3} {' '.join(f'{name:>4}' for name in beat_class_names)}")
    for i, name in enumerate(beat_class_names):
        print(f"    {name:3} {' '.join(f'{cm[i,j]:>4}' for j in range(3))}")
    print()

    return {'accuracy': accuracy, 'f1': f1_macro}

# ==========================================
# 6. MAIN — STATEFUL TRAINING
# ==========================================
def run_project():
    print(f"Loading data (resample {CFG['fs_original']}Hz -> {CFG['fs']}Hz)...")
    print("Loading DS1 (Train)...")
    train_ds = MITBIH_BeatDetect_Dataset(DS1, CFG, mode='train')
    print("Loading DS2 (Test)...")
    test_ds = MITBIH_BeatDetect_Dataset(DS2, CFG, mode='test')

    # Model
    with tf.device('/GPU:0'):
        model = Mamba3BeatClassifier(CFG, num_classes=4)
        
        # Initialize model weights by doing a dummy forward pass
        dummy_input = tf.zeros((1, CFG['seg_len'], 1), dtype=tf.float32)
        dummy_state = model.get_state_zero(1)
        model(dummy_input, dummy_state)
        
    model.summary()
    
    total_params = np.sum([np.prod(v.shape) for v in model.trainable_variables])
    print(f"Model params: {total_params:,}")

    # Optimizer + Scheduler
    steps_per_epoch = len(train_ds)
    total_steps = steps_per_epoch * CFG['max_epochs']
    warmup_steps = int(0.1 * total_steps)

    lr_schedule = tf.keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=CFG['lr_max'] / 25.0,
        decay_steps=total_steps - warmup_steps,
        alpha=CFG['lr_min'] / CFG['lr_max'],
        warmup_target=CFG['lr_max'],
        warmup_steps=warmup_steps
    )
    optimizer = tf.keras.optimizers.AdamW(learning_rate=lr_schedule, weight_decay=CFG['weight_decay'])

    tracker = ConvergenceTracker(
        min_epochs=CFG['min_epochs'], max_epochs=CFG['max_epochs'],
        patience=CFG['patience'], window=CFG['convergence_window'],
        threshold=CFG['convergence_threshold']
    )

    best_f1, best_acc = 0.0, 0.0
    ckpt_dir = os.path.join('src', 'checkpoint_keras')
    os.makedirs(ckpt_dir, exist_ok=True)

    def save_ckpt(model, name, metrics):
        path = os.path.join(ckpt_dir, f"mamba_classifier_{name}.weights.h5")
        model.save_weights(path)
        print(f"  ✓ Saved: {path}")

    print(f"\n{'=' * 60}")
    print(f"  Stateful Beat Classification (N, S, V) Keras Training")
    print(f"{'=' * 60}")

    record_ids = train_ds.get_record_ids()
    
    cce_loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(
        from_logits=True, reduction=tf.keras.losses.Reduction.NONE
    )

    @tf.function(jit_compile=True)
    def train_step(sig_tf, class_targets_tf, beat_mask_tf, state):
        """
        4-way classification training: [NotaBeat, N, S, V]
        class_targets_tf: (B, L) class indices [0=NotaBeat, 1=N, 2=S, 3=V]
        beat_mask_tf: (B, L) position weights
        """
        with tf.GradientTape() as tape:
            logits, new_state = model(sig_tf, state, training=True)

            # 4-way classification loss
            loss_seq = cce_loss_fn(class_targets_tf, logits)  # (B, L)

            # Apply mask weighting
            beat_mask_float = tf.cast(beat_mask_tf, tf.float32)
            loss_sum = tf.reduce_sum(loss_seq * beat_mask_float)
            num_beats = tf.reduce_sum(beat_mask_float)
            loss = tf.math.divide_no_nan(loss_sum, num_beats)

            # Ensure gradient is not None
            loss += 0.0 * tf.reduce_sum(logits)

        gradients = tape.gradient(loss, model.trainable_variables)
        gradients_clipped, _ = tf.clip_by_global_norm(gradients, 1.0)
        optimizer.apply_gradients(zip(gradients_clipped, model.trainable_variables))

        return loss, new_state
    
    epoch = 0
    while True:
        epoch += 1
        l_sum = 0
        n_steps = 0
        epoch_completed = False

        random.shuffle(record_ids)

        try:
            with tf.device('/GPU:0'):
                with tqdm(total=len(train_ds), desc=f"Epoch {epoch:3d}", unit="seg") as pbar:
                    for i_rid, rid in enumerate(record_ids):
                        seg_indices = train_ds.get_record_segments(rid)
                        state = model.get_state_zero(1)

                        for idx in seg_indices:
                            sig, beat_labels = train_ds[idx]
                            sig_tf = tf.convert_to_tensor(sig, dtype=tf.float32)

                            # Convert NotaBeat objects to (pos, class) tuples for Gaussian generation
                            beat_data = [(beat.position, beat.class_idx) for beat in beat_labels]

                            # Create 4-way classification targets
                            class_targets, mask = create_gaussian_targets(
                                beat_data,
                                CFG['seg_len'],
                                sigma=CFG['sigma'],
                                beat_weight=CFG['beat_weight'],
                                fp_penalty=CFG['fp_penalty'],
                                fn_penalty=CFG['fn_penalty']
                            )

                            # Add batch dimension: (L,) -> (1, L)
                            class_tf = tf.constant(np.expand_dims(class_targets, 0), dtype=tf.int32)
                            mask_tf = tf.constant(np.expand_dims(mask, 0), dtype=tf.float32)

                            loss_tf, state = train_step(sig_tf, class_tf, mask_tf, state)

                            loss_val = loss_tf.numpy()
                            if len(beat_labels) > 0:
                                l_sum += loss_val

                            n_steps += 1

                            # Cập nhật thanh tiến trình liên tục
                            avg_loss_so_far = l_sum / max(1, n_steps)
                            pbar.set_postfix(record=rid, loss=f"{avg_loss_so_far:.4f}")
                            pbar.update(1)
            epoch_completed = True
        except Exception as e:
            print(f"\n⚠ Error in Epoch {epoch}: {e}")
            import traceback
            traceback.print_exc()
            if not epoch_completed:
                print(f"  → Epoch {epoch} incomplete ({n_steps}/{len(train_ds)} segments)")
                continue

        avg_loss = l_sum / max(1, n_steps)
        current_lr = lr_schedule(optimizer.iterations).numpy()
        tracker.update(avg_loss)

        print(f"Epoch {epoch:3d} | Loss: {avg_loss:.6f} | "
              f"LR: {current_lr:.2e} | {tracker.status()} | ✓ Complete")
        
        # Periodic eval
        if epoch >= 10 and epoch % 5 == 0:
            print(f"\n--- Eval @ Epoch {epoch} ---")
            metrics = evaluate_dataset(model, test_ds, CFG, f"DS2 (Epoch {epoch})")
            if metrics['f1'] > best_f1:
                best_f1 = metrics['f1']
                save_ckpt(model, 'best_f1', metrics)
                print(f"  ★ New best F1: {best_f1:.4f}")
            if metrics['accuracy'] > best_acc:
                best_acc = metrics['accuracy']
                save_ckpt(model, 'best_acc', metrics)
                print(f"  ★ New best Accuracy: {best_acc:.4f}")
        
        if not tracker.should_continue(epoch):
            reason = "patience" if tracker.epochs_no_improve >= CFG['patience'] else "max epochs"
            print(f"\n-> Stop @ epoch {epoch}: {reason}")
            print(f"  Best loss: {tracker.best_loss:.6f} | F1: {best_f1:.4f} | Accuracy: {best_acc:.4f}")
            break

    # Final evaluation
    print("\n" + "=" * 60)
    print("  FINAL EVALUATION")
    print("=" * 60)
    evaluate_dataset(model, train_ds, CFG, "DS1 (Train)")
    evaluate_dataset(model, test_ds, CFG, "DS2 (Test)")


if __name__ == "__main__":
    # Configure TF to limit GPU memory growth
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError as e:
            print(e)
            
    run_project()
