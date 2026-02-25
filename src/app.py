"""
Streamlit Web Dashboard for EEG Blink-to-Text Communication System

Run with: streamlit run src/app.py
"""

import sys
import os
import time
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.preprocessing import CHANNEL_NAMES, SAMPLING_RATE
from src.blink_detector import BlinkDetector, BlinkEvent, BlinkThresholds
from src.morse_decoder import MorseDecoder, MORSE_TABLE, CHAR_TO_MORSE
from src.text_to_speech import TTSEngine
from src.pipeline import BCIPipeline, PipelineConfig


# ── Page Config ────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="EEG Blink-to-Text BCI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ── Data Loading (cached) ─────────────────────────────────────────────────

@st.cache_data
def load_eeg_data():
    """Load and cache the EEG dataset."""
    from ucimlrepo import fetch_ucirepo
    eeg = fetch_ucirepo(id=264)
    X = eeg.data.features.values
    y = eeg.data.targets.values.ravel()
    return X, y


@st.cache_resource
def load_pipeline(model_type: str, thresholds: dict) -> BCIPipeline:
    """Load pipeline with selected model."""
    thresh = BlinkThresholds(**thresholds)
    config = PipelineConfig(
        model_type=model_type,
        tts_enabled=False,
        blink_thresholds=thresh
    )
    pipeline = BCIPipeline(config)
    pipeline.load_models()
    return pipeline


# ── Sidebar ────────────────────────────────────────────────────────────────

def render_sidebar():
    st.sidebar.title("Settings")

    st.sidebar.subheader("Model Selection")
    model_type = st.sidebar.selectbox(
        "Classifier Model",
        ['rf', 'svm', 'cnn'],
        format_func=lambda x: {'rf': 'Random Forest', 'svm': 'SVM (RBF)', 'cnn': '1D-CNN (PyTorch)'}[x],
        index=2
    )

    st.sidebar.subheader("Blink Thresholds (ms)")
    min_blink = st.sidebar.slider("Min blink duration", 50, 300, 150, 10)
    short_max = st.sidebar.slider("Short blink max (DOT)", 200, 600, 400, 10)
    long_max = st.sidebar.slider("Long blink max (DASH)", 400, 1500, 1000, 50)
    word_sep = st.sidebar.slider("Word separator", 1000, 3000, 1500, 50)
    letter_gap = st.sidebar.slider("Letter gap (open)", 400, 1500, 800, 50)

    st.sidebar.subheader("Playback")
    speed = st.sidebar.slider("Speed multiplier", 1, 50, 10, 1)
    window_seconds = st.sidebar.slider("Display window (s)", 2, 20, 5, 1)

    st.sidebar.subheader("Morse Code Reference")
    with st.sidebar.expander("Show Morse Table"):
        cols = st.sidebar.columns(2)
        items = sorted(CHAR_TO_MORSE.items())
        half = len(items) // 2
        for i, (char, code) in enumerate(items):
            col = cols[0] if i < half else cols[1]
            col.text(f"{char} : {code}")

    thresholds = {
        'min_blink_ms': float(min_blink),
        'short_max_ms': float(short_max),
        'long_max_ms': float(long_max),
        'word_sep_ms': float(word_sep),
        'letter_gap_ms': float(letter_gap),
    }

    return model_type, thresholds, speed, window_seconds


# ── EEG Signal Plot ────────────────────────────────────────────────────────

def create_eeg_plot(eeg_data, labels, start_idx, window_samples, channels_to_show):
    """Create a real-time scrolling EEG waveform plot."""
    end_idx = min(start_idx + window_samples, len(eeg_data))
    segment = eeg_data[start_idx:end_idx]
    seg_labels = labels[start_idx:end_idx] if labels is not None else None
    time_axis = np.arange(len(segment)) / SAMPLING_RATE + start_idx / SAMPLING_RATE

    n_ch = len(channels_to_show)
    fig = make_subplots(
        rows=n_ch, cols=1, shared_xaxes=True,
        vertical_spacing=0.02,
        subplot_titles=[CHANNEL_NAMES[ch] for ch in channels_to_show]
    )

    for i, ch_idx in enumerate(channels_to_show):
        fig.add_trace(
            go.Scatter(
                x=time_axis, y=segment[:, ch_idx],
                mode='lines', line=dict(width=1, color='#2c3e50'),
                name=CHANNEL_NAMES[ch_idx], showlegend=False
            ),
            row=i + 1, col=1
        )

        # Shade closed-eye regions
        if seg_labels is not None:
            closed_starts = []
            in_closed = False
            for j in range(len(seg_labels)):
                if seg_labels[j] == 1 and not in_closed:
                    closed_starts.append(j)
                    in_closed = True
                elif seg_labels[j] == 0 and in_closed:
                    t_start = time_axis[closed_starts[-1]]
                    t_end = time_axis[j]
                    fig.add_vrect(
                        x0=t_start, x1=t_end,
                        fillcolor="red", opacity=0.1, line_width=0,
                        row=i + 1, col=1
                    )
                    in_closed = False
            if in_closed:
                fig.add_vrect(
                    x0=time_axis[closed_starts[-1]], x1=time_axis[-1],
                    fillcolor="red", opacity=0.1, line_width=0,
                    row=i + 1, col=1
                )

    fig.update_layout(
        height=80 * n_ch + 50,
        margin=dict(l=50, r=20, t=30, b=30),
        template='plotly_white',
    )
    fig.update_xaxes(title_text="Time (s)", row=n_ch, col=1)

    return fig


# ── Manual Input Mode ──────────────────────────────────────────────────────

def manual_input_mode():
    """Let users click buttons to test the Morse decoder independently."""
    st.subheader("Manual Blink Input")
    st.caption("Click buttons to simulate blinks and test the decoder")

    if 'manual_decoder' not in st.session_state:
        st.session_state.manual_decoder = MorseDecoder()
        st.session_state.manual_log = []

    dec = st.session_state.manual_decoder

    cols = st.columns(6)
    if cols[0].button("DOT (.)", use_container_width=True):
        dec.feed(BlinkEvent.DOT)
        st.session_state.manual_log.append(".")
    if cols[1].button("DASH (-)", use_container_width=True):
        dec.feed(BlinkEvent.DASH)
        st.session_state.manual_log.append("-")
    if cols[2].button("Letter Sep", use_container_width=True):
        dec.feed(BlinkEvent.LETTER_SEP)
        st.session_state.manual_log.append(" | ")
    if cols[3].button("Word Sep", use_container_width=True):
        dec.feed(BlinkEvent.WORD_SEP)
        st.session_state.manual_log.append(" [SPACE] ")
    if cols[4].button("Backspace", use_container_width=True):
        for _ in range(8):
            dec.feed(BlinkEvent.DOT)
        dec.feed(BlinkEvent.LETTER_SEP)
        st.session_state.manual_log.append(" [BS] ")
    if cols[5].button("Clear", use_container_width=True):
        dec.feed(BlinkEvent.CLEAR)
        st.session_state.manual_log = []

    st.markdown(f"**Morse Buffer:** `{dec.buffer if dec.buffer else '(empty)'}`")
    st.markdown(f"### Decoded: {dec.text if dec.text else '...'}")
    if st.session_state.manual_log:
        st.caption("Input: " + "".join(st.session_state.manual_log))


# ── Demo Mode ─────────────────────────────────────────────────────────────

def demo_mode():
    """Pre-loaded demo that spells example words."""
    st.subheader("Demo Mode")

    demo_text = st.text_input("Text to spell:", value="HELLO")
    if st.button("Run Demo"):
        pipeline = BCIPipeline(PipelineConfig(tts_enabled=False))
        state = pipeline.run_demo(demo_text.upper())
        st.success(f"Decoded: **{state.decoded_text}**")

        with st.expander("Event log"):
            for ev in state.events_log:
                st.text(ev['event'])


# ── Main EEG Processing Mode ──────────────────────────────────────────────

def eeg_processing_mode(model_type, thresholds, speed, window_seconds):
    """Main mode: process real EEG data through the full pipeline."""
    X, y = load_eeg_data()
    total_samples = len(X)
    total_seconds = total_samples / SAMPLING_RATE

    st.caption(f"Dataset: {total_samples} samples, {total_seconds:.1f}s, 14 channels @ {SAMPLING_RATE} Hz")

    # Channel selection
    channels_to_show = st.multiselect(
        "Channels to display",
        list(range(14)),
        default=[6, 7],  # O1, O2
        format_func=lambda x: CHANNEL_NAMES[x]
    )
    if not channels_to_show:
        channels_to_show = [6, 7]

    window_samples = int(window_seconds * SAMPLING_RATE)

    # Processing controls
    col1, col2, col3 = st.columns([1, 1, 2])
    start_btn = col1.button("Start Processing", type="primary")
    stop_btn = col2.button("Stop")

    if 'processing' not in st.session_state:
        st.session_state.processing = False
        st.session_state.sample_idx = 0

    if start_btn:
        st.session_state.processing = True
        st.session_state.sample_idx = 0
    if stop_btn:
        st.session_state.processing = False

    # Display areas
    status_cols = st.columns([1, 1, 2])
    eye_state_placeholder = status_cols[0].empty()
    event_placeholder = status_cols[1].empty()
    morse_placeholder = status_cols[2].empty()

    eeg_plot_placeholder = st.empty()
    text_placeholder = st.empty()
    progress_placeholder = st.empty()

    if st.session_state.processing:
        thresh_obj = BlinkThresholds(**thresholds)
        config = PipelineConfig(
            model_type=model_type,
            tts_enabled=False,
            blink_thresholds=thresh_obj
        )
        pipeline = BCIPipeline(config)
        pipeline.load_models()

        # Process in chunks for Streamlit updates
        chunk_size = max(1, int(speed * 2))
        blink_det = pipeline.blink_detector
        morse_dec = pipeline.morse_decoder
        scaler = pipeline.scaler

        normalized = scaler.transform(X.astype(np.float64))
        ctx = config.cnn_context
        predictions = []

        for i in range(0, total_samples, chunk_size):
            if not st.session_state.processing:
                break

            end_i = min(i + chunk_size, total_samples)

            # Classify chunk
            for j in range(i, end_i):
                if model_type == 'cnn':
                    if j < ctx or j >= total_samples - ctx:
                        pred = 0
                    else:
                        window = normalized[j - ctx:j + ctx + 1].T
                        pred = pipeline.predict_with_context(window)
                else:
                    pred = pipeline.predict_sample(normalized[j])
                predictions.append(pred)

                ts = j * 1000.0 / SAMPLING_RATE
                events = blink_det.feed(pred, ts)
                for ev in events:
                    morse_dec.feed(ev)

            current_idx = end_i - 1
            st.session_state.sample_idx = current_idx

            # Update UI
            last_pred = predictions[-1] if predictions else 0

            # Eye state indicator
            if last_pred == 1:
                eye_state_placeholder.markdown(
                    '<div style="background:#e74c3c;color:white;padding:20px;border-radius:10px;text-align:center;font-size:24px;">EYES CLOSED</div>',
                    unsafe_allow_html=True
                )
            else:
                eye_state_placeholder.markdown(
                    '<div style="background:#2ecc71;color:white;padding:20px;border-radius:10px;text-align:center;font-size:24px;">EYES OPEN</div>',
                    unsafe_allow_html=True
                )

            # Current event
            event_placeholder.markdown(f"**Last Event:** {blink_det._current_state}")

            # Morse buffer
            morse_placeholder.markdown(
                f"**Morse Buffer:** `{morse_dec.buffer if morse_dec.buffer else '(empty)'}`"
            )

            # EEG plot
            plot_start = max(0, current_idx - window_samples)
            fig = create_eeg_plot(X, y, plot_start, window_samples, channels_to_show)
            # Add current position line
            current_time = current_idx / SAMPLING_RATE
            for ch_i in range(len(channels_to_show)):
                fig.add_vline(x=current_time, line_dash="dash", line_color="blue",
                              row=ch_i + 1, col=1)
            eeg_plot_placeholder.plotly_chart(fig, use_container_width=True, key=f"eeg_{i}")

            # Decoded text
            text_placeholder.markdown(
                f'<div style="background:#f8f9fa;padding:20px;border-radius:10px;border:2px solid #dee2e6;font-size:28px;min-height:80px;">{morse_dec.text if morse_dec.text else "..."}</div>',
                unsafe_allow_html=True
            )

            # Progress
            progress = current_idx / total_samples
            progress_placeholder.progress(progress, text=f"Sample {current_idx}/{total_samples} ({current_idx/SAMPLING_RATE:.1f}s / {total_seconds:.1f}s)")

            time.sleep(0.05)  # UI update rate

        st.session_state.processing = False
        st.success("Processing complete!")

    else:
        # Static view
        plot_start = st.slider(
            "Navigate (seconds)",
            0.0, total_seconds - window_seconds,
            0.0, 0.5
        )
        plot_start_idx = int(plot_start * SAMPLING_RATE)
        fig = create_eeg_plot(X, y, plot_start_idx, window_samples, channels_to_show)
        eeg_plot_placeholder.plotly_chart(fig, use_container_width=True)


# ── Evaluation & Metrics ───────────────────────────────────────────────────

@st.cache_data
def run_all_evaluations():
    """Train/evaluate all models and cache results."""
    from src.classifier import (
        train_all_models, block_shuffle_split, evaluate_model,
        create_context_samples, EEGNet1D
    )
    from sklearn.preprocessing import StandardScaler
    import torch

    X, y = load_eeg_data()
    data = X.astype(np.float64)

    # Block-shuffle split
    X_tr, y_tr, X_va, y_va, X_te, y_te = block_shuffle_split(data, y, block_size=10)
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_va_s = scaler.transform(X_va)
    X_te_s = scaler.transform(X_te)

    results = {}

    # SVM
    from src.classifier import train_svm
    svm_model, svm_val = train_svm(X_tr_s, y_tr, X_va_s, y_va)
    y_pred = svm_model.predict(X_te_s)
    y_prob = svm_model.predict_proba(X_te_s)[:, 1]
    results['SVM'] = evaluate_model(y_te, y_pred, y_prob)
    results['SVM']['y_true'] = y_te
    results['SVM']['y_pred'] = y_pred
    results['SVM']['y_prob'] = y_prob

    # RF
    from src.classifier import train_random_forest
    rf_model, rf_val = train_random_forest(X_tr_s, y_tr, X_va_s, y_va)
    y_pred = rf_model.predict(X_te_s)
    y_prob = rf_model.predict_proba(X_te_s)[:, 1]
    results['Random Forest'] = evaluate_model(y_te, y_pred, y_prob)
    results['Random Forest']['y_true'] = y_te
    results['Random Forest']['y_pred'] = y_pred
    results['Random Forest']['y_prob'] = y_prob

    # CNN
    from src.classifier import train_cnn
    ctx = 7
    ctx_tr, cl_tr = create_context_samples(X_tr_s, y_tr, context=ctx)
    ctx_va, cl_va = create_context_samples(X_va_s, y_va, context=ctx)
    ctx_te, cl_te = create_context_samples(X_te_s, y_te, context=ctx)
    cnn_model, cnn_val = train_cnn(ctx_tr, cl_tr, ctx_va, cl_va)
    cnn_model.eval()
    device = next(cnn_model.parameters()).device
    with torch.no_grad():
        logits = cnn_model(torch.FloatTensor(ctx_te).to(device)).cpu().numpy()
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -50, 50)))
        preds = (probs > 0.5).astype(int)
    results['1D-CNN'] = evaluate_model(cl_te.astype(int), preds, probs)
    results['1D-CNN']['y_true'] = cl_te.astype(int)
    results['1D-CNN']['y_pred'] = preds
    results['1D-CNN']['y_prob'] = probs

    return results


def evaluation_mode():
    """Evaluation & Metrics dashboard."""
    st.subheader("Model Evaluation & Metrics")

    if st.button("Run Full Evaluation (trains all 3 models)", type="primary"):
        with st.spinner("Training and evaluating all models..."):
            results = run_all_evaluations()
        st.session_state.eval_results = results

    if 'eval_results' not in st.session_state:
        st.info("Click the button above to run the full evaluation pipeline.")
        return

    results = st.session_state.eval_results

    # ── Comparison Table ──
    st.markdown("### Model Comparison")
    comparison = []
    for name, metrics in results.items():
        comparison.append({
            'Model': name,
            'Accuracy': f"{metrics['accuracy']:.4f}",
            'Precision': f"{metrics['precision']:.4f}",
            'Recall': f"{metrics['recall']:.4f}",
            'F1 Score': f"{metrics['f1']:.4f}",
            'ROC-AUC': f"{metrics.get('roc_auc', 0):.4f}",
        })
    st.dataframe(pd.DataFrame(comparison), use_container_width=True, hide_index=True)

    # ── Confusion Matrices ──
    st.markdown("### Confusion Matrices")
    cols = st.columns(3)
    for i, (name, metrics) in enumerate(results.items()):
        with cols[i]:
            st.markdown(f"**{name}**")
            cm = metrics['confusion_matrix']
            fig = go.Figure(data=go.Heatmap(
                z=cm, x=['Pred Open', 'Pred Closed'], y=['True Open', 'True Closed'],
                text=cm, texttemplate="%{text}",
                colorscale='Blues', showscale=False
            ))
            fig.update_layout(height=300, margin=dict(l=20, r=20, t=20, b=20))
            st.plotly_chart(fig, use_container_width=True)

    # ── ROC Curves ──
    st.markdown("### ROC Curves")
    from sklearn.metrics import roc_curve
    fig = go.Figure()
    colors = {'SVM': '#e74c3c', 'Random Forest': '#2ecc71', '1D-CNN': '#3498db'}
    for name, metrics in results.items():
        if 'y_prob' in metrics:
            fpr, tpr, _ = roc_curve(metrics['y_true'], metrics['y_prob'])
            auc = metrics.get('roc_auc', 0)
            fig.add_trace(go.Scatter(
                x=fpr, y=tpr, name=f"{name} (AUC={auc:.3f})",
                line=dict(color=colors.get(name, '#999'))
            ))
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1], name='Random',
        line=dict(dash='dash', color='gray'), showlegend=False
    ))
    fig.update_layout(
        xaxis_title='False Positive Rate', yaxis_title='True Positive Rate',
        height=400, template='plotly_white'
    )
    st.plotly_chart(fig, use_container_width=True)

    # ── Classification Reports ──
    st.markdown("### Detailed Classification Reports")
    for name, metrics in results.items():
        with st.expander(f"{name} Report"):
            st.text(metrics['report'])


# ── Main App ───────────────────────────────────────────────────────────────

def main():
    st.title("EEG Blink-to-Text Communication System")
    st.caption("Brain-Computer Interface using Morse Code encoding via eye blinks")

    model_type, thresholds, speed, window_seconds = render_sidebar()

    tab1, tab2, tab3, tab4 = st.tabs(["EEG Processing", "Manual Input", "Demo", "Evaluation"])

    with tab1:
        eeg_processing_mode(model_type, thresholds, speed, window_seconds)

    with tab2:
        manual_input_mode()

    with tab3:
        demo_mode()

    with tab4:
        evaluation_mode()


if __name__ == "__main__":
    main()
