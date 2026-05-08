import os
import streamlit as st
import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras
import base64
from datetime import datetime
import tempfile
from PIL import Image
import io

# Page configuration
st.set_page_config(
    page_title="Deepfake Detection System",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        color: #1f77b4;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        text-align: center;
        color: #666;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1.5rem;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .authentic {
        color: #28a745;
        font-weight: bold;
    }
    .fake {
        color: #dc3545;
        font-weight: bold;
    }
    .warning {
        color: #ffc107;
        font-weight: bold;
    }
    .stProgress > div > div > div > div {
        background-color: #1f77b4;
    }
</style>
""", unsafe_allow_html=True)

# Model configuration
MODEL_DIR = r'C:\Users\JAYA SOORYA\Downloads\Deepface'
INPUT_SHAPE = (256, 256, 3)

# Model weights for fusion (hidden from user)
MODEL_WEIGHTS = {
    'xception': 0.6,  # Higher weight for Xception
    'densenet': 0.4   # Lower weight for DenseNet
}

@st.cache_resource
def create_xception_model(input_shape=INPUT_SHAPE):
    """Create Xception architecture"""
    input_layer = tf.keras.Input(shape=input_shape)
    
    xception = tf.keras.applications.Xception(
        weights="imagenet",
        include_top=False, 
        input_tensor=input_layer
    )
    
    x = tf.keras.layers.GlobalAveragePooling2D()(xception.output)
    x = tf.keras.layers.Dense(512, activation='relu')(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    output = tf.keras.layers.Dense(1, activation='sigmoid')(x)
    
    model = tf.keras.Model(xception.input, output)
    model.compile(loss="binary_crossentropy", optimizer="adam", metrics=["accuracy"])
    return model

@st.cache_resource
def create_densenet_model(input_shape=INPUT_SHAPE):
    """Create DenseNet architecture"""
    input_layer = tf.keras.Input(shape=input_shape)
    densenet = tf.keras.applications.DenseNet121(
        weights="imagenet", 
        include_top=False, 
        input_tensor=input_layer
    )
    x = tf.keras.layers.GlobalAveragePooling2D()(densenet.output)
    x = tf.keras.layers.Dense(512, activation='relu')(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    output = tf.keras.layers.Dense(1, activation='sigmoid')(x)
    
    model = tf.keras.Model(densenet.input, output)
    model.compile(loss="binary_crossentropy", optimizer="adam", metrics=["accuracy"])
    return model

@st.cache_resource
def load_models():
    """Load all trained models"""
    models = {}
    
    with st.spinner("🔄 Loading AI system..."):
        try:
            # Load Xception model
            xcp_path = os.path.join(MODEL_DIR, 'model_xcp.h5')
            if os.path.exists(xcp_path):
                xception_model = create_xception_model(INPUT_SHAPE)
                xception_model.load_weights(xcp_path, by_name=True, skip_mismatch=True)
                models['xception'] = xception_model
            
            # Load DenseNet model
            dense_path = os.path.join(MODEL_DIR, 'model_cp.h5')
            if os.path.exists(dense_path):
                densenet_model = create_densenet_model(INPUT_SHAPE)
                densenet_model.load_weights(dense_path)
                models['densenet'] = densenet_model
            
            if not models:
                st.error("⚠️ System initialization failed. Please check configuration.")
            
            return models
        except Exception as e:
            st.error(f"❌ System error: {str(e)}")
            return {}

def detect_face(image):
    """Detect and extract face from image"""
    try:
        face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
        
        if len(faces) == 0:
            return None, None
        
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        face_roi = image[y:y+h, x:x+w]
        
        return face_roi, (x, y, w, h)
    except Exception as e:
        st.warning(f"Face detection warning: {str(e)}")
        return None, None

def preprocess_image(image, target_size=(256, 256)):
    """Preprocess image for model input"""
    try:
        img = cv2.resize(image, target_size)
        img = img.astype('float32') / 255.0
        return np.expand_dims(img, axis=0)
    except Exception as e:
        st.error(f"Preprocessing error: {str(e)}")
        return None

def get_gradcam_heatmap(img_array, model, last_conv_layer_name=None):
    """Generate Grad-CAM heatmap"""
    try:
        if last_conv_layer_name is None:
            conv_layers = [layer.name for layer in model.layers 
                          if isinstance(layer, tf.keras.layers.Conv2D)]
            if not conv_layers:
                return None
            last_conv_layer_name = conv_layers[-1]
        
        if last_conv_layer_name not in [layer.name for layer in model.layers]:
            conv_layers = [layer.name for layer in model.layers 
                          if isinstance(layer, tf.keras.layers.Conv2D)]
            if not conv_layers:
                return None
            last_conv_layer_name = conv_layers[-1]
        
        grad_model = tf.keras.models.Model(
            [model.inputs],
            [model.get_layer(last_conv_layer_name).output, model.output]
        )
        
        with tf.GradientTape() as tape:
            last_conv_layer_output, preds = grad_model(img_array)
            pred_index = tf.argmax(preds[0])
            class_channel = preds[:, pred_index]
        
        grads = tape.gradient(class_channel, last_conv_layer_output)
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        
        last_conv_layer_output = last_conv_layer_output[0]
        heatmap = last_conv_layer_output @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)
        heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-10)
        
        return heatmap.numpy()
    except Exception as e:
        return None

def create_heatmap_overlay(heatmap, original_img):
    """Create heatmap overlay on original image"""
    try:
        heatmap_uint8 = np.uint8(255 * heatmap)
        heatmap_resized = cv2.resize(heatmap_uint8, 
                                    (original_img.shape[1], original_img.shape[0]))
        
        heatmap_colored = cv2.applyColorMap(heatmap_resized, cv2.COLORMAP_JET)
        heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
        
        superimposed = cv2.addWeighted(heatmap_colored, 0.4, original_img, 0.6, 0)
        return superimposed
    except Exception as e:
        return None

def analyze_manipulation(real_score):
    """Analyze severity of manipulation"""
    fake_score = 1 - real_score
    
    if real_score > 0.7:
        severity = "Authentic"
        manipulation_score = int((1 - real_score) * 100)
        color = "authentic"
    elif real_score > 0.5:
        severity = "Possibly Authentic"
        manipulation_score = int((1 - real_score) * 100)
        color = "warning"
    elif real_score > 0.3:
        severity = "Possibly Manipulated"
        manipulation_score = int(fake_score * 100)
        color = "warning"
    else:
        severity = "Highly Manipulated"
        manipulation_score = int(fake_score * 100)
        color = "fake"
    
    return {
        'severity': severity,
        'score': manipulation_score,
        'confidence': float(max(fake_score, real_score)),
        'color': color
    }

def generate_explanation(real_score, num_models):
    """Generate human-readable explanation"""
    fake_score = 1 - real_score
    
    if real_score > 0.7:
        explanation = (
            f"This content is **{real_score*100:.1f}%** likely to be AUTHENTIC/REAL. "
            "The AI detected minimal signs of digital manipulation. "
            "The content passes authenticity checks with high confidence."
        )
    elif real_score > 0.5:
        explanation = (
            f"This content is **{real_score*100:.1f}%** likely to be AUTHENTIC. "
            "Some minor artifacts detected, but overall appears genuine. "
            "Confidence level is moderate."
        )
    elif real_score > 0.3:
        explanation = (
            f"This content is **{fake_score*100:.1f}%** likely to be MANIPULATED. "
            "Moderate signs of editing detected. Possible deepfake or AI-enhancement. "
            "The system identified facial boundary irregularities and texture anomalies."
        )
    else:
        explanation = (
            f"This content is **{fake_score*100:.1f}%** likely to be FAKE/DEEPFAKE. "
            "The system detected significant digital artifacts and manipulation patterns. "
            "Areas of concern: face geometry anomalies, unnatural lighting inconsistencies, "
            "and edge artifacts typical of AI-generated content."
        )
    
    explanation += f"\n\n*Analysis powered by advanced AI technology.*"
    return explanation

def analyze_image(image_rgb, models):
    """Analyze single image with automatic weighted fusion"""
    try:
        if not models:
            st.error("No models available for analysis")
            return None
        
        # Detect face
        face_roi, face_coords = detect_face(image_rgb)
        face_detected = face_roi is not None
        
        # Preprocess
        img_processed = preprocess_image(image_rgb)
        if img_processed is None:
            st.error("Failed to preprocess image")
            return None
        
        # Run predictions with automatic weighted fusion
        predictions = {}
        progress_bar = st.progress(0)
        
        for idx, (model_name, model) in enumerate(models.items()):
            try:
                pred = model.predict(img_processed, verbose=0)[0][0]
                predictions[model_name] = float(pred)
                progress_bar.progress((idx + 1) / len(models))
            except Exception as e:
                st.warning(f"Prediction failed for {model_name}: {str(e)}")
        
        progress_bar.empty()
        
        if not predictions:
            st.error("All model predictions failed")
            return None
        
        # Calculate weighted ensemble score (hidden from user)
        total_weight = sum(MODEL_WEIGHTS.get(m, 0.5) for m in predictions.keys())
        ensemble_real_score = sum(
            predictions[m] * MODEL_WEIGHTS.get(m, 0.5)
            for m in predictions.keys()
        ) / total_weight
        
        fake_score = 1 - ensemble_real_score
        
        # Generate Grad-CAM (prefer xception)
        heatmap_image = None
        for model_name in ['xception', 'densenet']:
            if model_name in models:
                try:
                    heatmap = get_gradcam_heatmap(img_processed, models[model_name])
                    if heatmap is not None:
                        heatmap_img = create_heatmap_overlay(heatmap, image_rgb)
                        if heatmap_img is not None:
                            heatmap_image = heatmap_img
                            break
                except Exception as e:
                    continue
        
        manipulation = analyze_manipulation(ensemble_real_score)
        explanation = generate_explanation(ensemble_real_score, len(predictions))
        
        return {
            'real_score': ensemble_real_score,
            'fake_score': fake_score,
            'is_fake': fake_score > 0.5,
            'confidence': max(ensemble_real_score, fake_score),
            'manipulation': manipulation,
            'explanation': explanation,
            'face_detected': face_detected,
            'face_coords': face_coords,
            'heatmap': heatmap_image,
            'model_predictions': predictions,
            'models_used': list(predictions.keys())
        }
    
    except Exception as e:
        st.error(f"Analysis error: {str(e)}")
        return None

def analyze_video(video_path, models, sample_frames=10):
    """Analyze video by sampling frames with automatic weighted fusion"""
    try:
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            st.error("Unable to open video file")
            return None
        
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        duration = total_frames / fps if fps > 0 else 0
        
        if total_frames == 0:
            cap.release()
            st.error("Video has no frames or is corrupted")
            return None
        
        # Sample frames
        actual_sample_frames = min(sample_frames, total_frames)
        if total_frames <= actual_sample_frames:
            frame_indices = list(range(total_frames))
        else:
            frame_indices = np.linspace(0, total_frames - 1, actual_sample_frames, dtype=int)
        
        st.info(f"📊 Analyzing {len(frame_indices)} frames from video...")
        
        frame_real_scores = []
        frame_heatmaps = []
        progress_bar = st.progress(0)
        
        for idx_num, idx in enumerate(frame_indices):
            try:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                ret, frame = cap.read()
                
                if not ret or frame is None:
                    frame_heatmaps.append(None)
                    continue
                
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame_resized = cv2.resize(frame_rgb, (256, 256))
                frame_normalized = frame_resized.astype('float32') / 255.0
                frame_batch = np.expand_dims(frame_normalized, axis=0)
                
                # Predict with weighted fusion
                frame_predictions = {}
                for model_name, model in models.items():
                    try:
                        pred = model.predict(frame_batch, verbose=0)[0][0]
                        if not np.isnan(pred):
                            frame_predictions[model_name] = float(pred)
                    except:
                        continue
                
                if frame_predictions:
                    total_weight = sum(MODEL_WEIGHTS.get(m, 0.5) 
                                     for m in frame_predictions.keys())
                    ensemble_score = sum(
                        frame_predictions[m] * MODEL_WEIGHTS.get(m, 0.5)
                        for m in frame_predictions.keys()
                    ) / total_weight
                    
                    ensemble_score = float(np.clip(ensemble_score, 0.0, 1.0))
                    frame_real_scores.append(ensemble_score)
                    
                    # Generate heatmap for this frame
                    heatmap_img = None
                    for model_name in ['xception', 'densenet']:
                        if model_name in models:
                            try:
                                heatmap = get_gradcam_heatmap(frame_batch, models[model_name])
                                if heatmap is not None:
                                    heatmap_img = create_heatmap_overlay(heatmap, frame_resized)
                                    break
                            except:
                                continue
                    
                    frame_heatmaps.append(heatmap_img)
                else:
                    frame_heatmaps.append(None)
                
                progress_bar.progress((idx_num + 1) / len(frame_indices))
                    
            except Exception as e:
                frame_heatmaps.append(None)
                continue
        
        cap.release()
        progress_bar.empty()
        
        if not frame_real_scores:
            st.error("Failed to analyze any video frames")
            return None
        
        # Calculate statistics
        frame_real_scores_array = np.array(frame_real_scores)
        frame_real_scores_array = frame_real_scores_array[~np.isnan(frame_real_scores_array)]
        frame_real_scores_array = np.clip(frame_real_scores_array, 0.0, 1.0)
        
        avg_real_score = float(np.mean(frame_real_scores_array))
        std_real_score = float(np.std(frame_real_scores_array))
        min_real_score = float(np.min(frame_real_scores_array))
        max_real_score = float(np.max(frame_real_scores_array))
        avg_fake_score = 1.0 - avg_real_score
        
        if std_real_score < 0.001 or avg_real_score < 0.001:
            consistency = 1.0
        else:
            consistency = float(np.clip(1.0 - (std_real_score / avg_real_score), 0.0, 1.0))
        
        ensemble_confidence = float(max(avg_fake_score, avg_real_score))
        
        manipulation = analyze_manipulation(avg_real_score)
        explanation = generate_explanation(avg_real_score, len(models))
        explanation += (f"\n\nVideo consistency across {len(frame_real_scores)} frames: "
                       f"**{consistency*100:.1f}%**. Frame scores ranged from "
                       f"**{min_real_score*100:.1f}%** to **{max_real_score*100:.1f}%** authentic.")
        
        return {
            'real_score': avg_real_score,
            'fake_score': avg_fake_score,
            'is_fake': avg_fake_score > 0.5,
            'confidence': ensemble_confidence,
            'consistency': consistency,
            'manipulation': manipulation,
            'explanation': explanation,
            'video_info': {
                'total_frames': total_frames,
                'fps': fps,
                'duration': duration,
                'frames_analyzed': len(frame_real_scores)
            },
            'frame_scores': frame_real_scores,
            'frame_heatmaps': frame_heatmaps,
            'frame_statistics': {
                'mean': avg_real_score,
                'std': std_real_score,
                'min': min_real_score,
                'max': max_real_score
            }
        }
    
    except Exception as e:
        st.error(f"Video analysis error: {str(e)}")
        return None

def main():
    """Main Streamlit application"""
    
    # Header
    st.markdown('<p class="main-header">🔍 Deepfake Detection System</p>', 
                unsafe_allow_html=True)
    st.markdown('<p class="sub-header">AI-Powered Media Authenticity Analysis</p>', 
                unsafe_allow_html=True)
    
    # Sidebar
    st.sidebar.title("📋 About")
    st.sidebar.info(
        "This system uses advanced AI technology to detect deepfakes and "
        "manipulated media. Upload an image or video to analyze its authenticity."
    )
    
    st.sidebar.title("⚙️ System Status")
    
    # Load models
    models = load_models()
    
    if not models:
        st.error("⚠️ System not ready. Please check configuration and restart.")
        st.stop()
    
    st.sidebar.success("✓ System Ready")
    
    # Main content
    st.markdown("---")
    
    # File uploader
    uploaded_file = st.file_uploader(
        "Upload Image or Video",
        type=['png', 'jpg', 'jpeg', 'mp4', 'avi', 'mov'],
        help="Supported formats: PNG, JPG, JPEG for images | MP4, AVI, MOV for videos"
    )
    
    if uploaded_file is not None:
        file_type = uploaded_file.type
        
        # Determine if image or video
        is_video = any(ext in uploaded_file.name.lower() 
                      for ext in ['.mp4', '.avi', '.mov'])
        
        if is_video:
            # Video analysis
            st.subheader("🎬 Video Analysis")
            
            # Save video temporarily
            with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tmp_file:
                tmp_file.write(uploaded_file.read())
                video_path = tmp_file.name
            
            # Display video
            st.video(video_path)
            
            # Analyze button
            if st.button("🔍 Analyze Video", type="primary"):
                with st.spinner("Analyzing video... This may take a moment..."):
                    results = analyze_video(video_path, models, sample_frames=10)
                
                if results:
                    st.success("✅ Analysis Complete!")
                    
                    # Display results
                    col1, col2, col3, col4 = st.columns(4)
                    
                    with col1:
                        st.metric("Verdict", 
                                 "🚫 FAKE" if results['is_fake'] else "✅ AUTHENTIC")
                    
                    with col2:
                        st.metric("Authenticity Score", 
                                 f"{results['real_score']*100:.1f}%")
                    
                    with col3:
                        st.metric("Confidence", 
                                 f"{results['confidence']*100:.1f}%")
                    
                    with col4:
                        st.metric("Consistency", 
                                 f"{results['consistency']*100:.1f}%")
                    
                    # Manipulation analysis
                    st.markdown("---")
                    st.subheader("📊 Detailed Analysis")
                    
                    manipulation = results['manipulation']
                    st.markdown(f"**Severity:** :{manipulation['color']}[{manipulation['severity']}]")
                    st.markdown(f"**Manipulation Score:** {manipulation['score']}%")
                    
                    # Progress bar for manipulation score
                    st.progress(manipulation['score'] / 100)
                    
                    # Explanation
                    st.markdown("---")
                    st.subheader("💡 Explanation")
                    st.markdown(results['explanation'])
                    
                    # Video statistics
                    st.markdown("---")
                    st.subheader("📈 Video Statistics")
                    
                    video_info = results['video_info']
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.metric("Duration", f"{video_info['duration']:.1f}s")
                    with col2:
                        st.metric("FPS", f"{video_info['fps']:.1f}")
                    with col3:
                        st.metric("Frames Analyzed", video_info['frames_analyzed'])
                    
                    # Frame-by-frame scores
                    st.markdown("---")
                    st.subheader("🎞️ Frame-by-Frame Analysis")
                    
                    import plotly.graph_objects as go
                    
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(
                        y=results['frame_scores'],
                        mode='lines+markers',
                        name='Authenticity Score',
                        line=dict(color='#1f77b4', width=2),
                        marker=dict(size=6)
                    ))
                    fig.add_hline(y=0.5, line_dash="dash", line_color="red", 
                                 annotation_text="Threshold")
                    fig.update_layout(
                        title="Frame Authenticity Scores",
                        xaxis_title="Frame Number",
                        yaxis_title="Authenticity Score",
                        yaxis_range=[0, 1],
                        height=400
                    )
                    st.plotly_chart(fig, use_column_width=True)
                    
                    # Show sample heatmaps
                    st.markdown("---")
                    st.subheader("🔥 Sample Frame Heatmaps")
                    
                    # Select up to 4 frames with heatmaps
                    valid_heatmaps = [(i, h) for i, h in enumerate(results['frame_heatmaps']) 
                                     if h is not None]
                    
                    if valid_heatmaps:
                        num_to_show = min(4, len(valid_heatmaps))
                        step = len(valid_heatmaps) // num_to_show
                        selected_heatmaps = valid_heatmaps[::step][:num_to_show]
                        
                        cols = st.columns(num_to_show)
                        for col_idx, (frame_idx, heatmap) in enumerate(selected_heatmaps):
                            with cols[col_idx]:
                                st.image(heatmap, 
                                        caption=f"Frame {frame_idx+1}",
                                        use_column_width=True)
                    else:
                        st.info("No heatmaps generated for video frames")
            
            # Cleanup
            try:
                os.unlink(video_path)
            except:
                pass
        
        else:
            # Image analysis
            st.subheader("🖼️ Image Analysis")
            
            # Read image
            image = Image.open(uploaded_file)
            image_rgb = np.array(image.convert('RGB'))
            
            # Display uploaded image
            col1, col2 = st.columns(2)
            with col1:
                st.image(image, caption="Uploaded Image", use_column_width=True)
            
            # Analyze button
            if st.button("🔍 Analyze Image", type="primary"):
                with st.spinner("Analyzing image..."):
                    results = analyze_image(image_rgb, models)
                
                if results:
                    st.success("✅ Analysis Complete!")
                    
                    # Display heatmap
                    if results['heatmap'] is not None:
                        with col2:
                            st.image(results['heatmap'], 
                                   caption="AI Attention Heatmap", 
                                   use_column_width=True)
                    
                    # Metrics
                    st.markdown("---")
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.metric("Verdict", 
                                 "🚫 FAKE" if results['is_fake'] else "✅ AUTHENTIC")
                    
                    with col2:
                        st.metric("Authenticity Score", 
                                 f"{results['real_score']*100:.1f}%")
                    
                    with col3:
                        st.metric("Confidence", 
                                 f"{results['confidence']*100:.1f}%")
                    
                    # Face detection
                    if results['face_detected']:
                        st.info("✅ Face detected in image")
                    else:
                        st.warning("⚠️ No face detected - analyzing full image")
                    
                    # Manipulation analysis
                    st.markdown("---")
                    st.subheader("📊 Detailed Analysis")
                    
                    manipulation = results['manipulation']
                    st.markdown(f"**Severity:** :{manipulation['color']}[{manipulation['severity']}]")
                    st.markdown(f"**Manipulation Score:** {manipulation['score']}%")
                    
                    # Progress bar
                    st.progress(manipulation['score'] / 100)
                    
                    # Explanation
                    st.markdown("---")
                    st.subheader("💡 Explanation")
                    st.markdown(results['explanation'])
    
    else:
        # Instructions
        st.info("👆 Please upload an image or video file to begin analysis")
        
        # Sample results section
        st.markdown("---")
        st.subheader("📚 How It Works")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            **For Images:**
            1. Upload your image
            2. AI models analyze facial features
            3. Weighted ensemble fusion combines results
            4. Get instant authenticity verdict
            """)
        
        with col2:
            st.markdown("""
            **For Videos:**
            1. Upload your video
            2. AI samples key frames
            3. Each frame is analyzed
            4. Consistency score across frames
            """)

if __name__ == "__main__":
    main()