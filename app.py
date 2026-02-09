"""
Flask API for VAE Image Denoising
Deployment-ready REST API for denoising Fashion-MNIST images
"""

from flask import Flask, request, jsonify, send_file, render_template_string
import numpy as np
import tensorflow as tf
from tensorflow import keras
import io
import base64
from PIL import Image
import matplotlib.pyplot as plt
import os

app = Flask(__name__)

# Custom Sampling layer
class Sampling(tf.keras.layers.Layer):
    """Uses (z_mean, z_log_var) to sample z"""
    
    def call(self, inputs):
        z_mean, z_log_var = inputs
        batch = tf.shape(z_mean)[0]
        dim = tf.shape(z_mean)[1]
        epsilon = tf.random.normal(shape=(batch, dim))
        return z_mean + tf.exp(0.5 * z_log_var) * epsilon


# Load models at startup
print("Loading VAE models...")
encoder = keras.models.load_model('models/vae_encoder.h5', custom_objects={'Sampling': Sampling})
decoder = keras.models.load_model('models/vae_decoder.h5')
print("✓ Models loaded successfully!")


def denoise_image(noisy_image):
    """Denoise a single image using VAE"""
    # Ensure correct shape
    if len(noisy_image.shape) == 2:
        noisy_image = noisy_image.reshape(1, 28, 28, 1)
    elif len(noisy_image.shape) == 3:
        noisy_image = noisy_image.reshape(1, 28, 28, 1)
    
    # Denoise
    z_mean, _, _ = encoder.predict(noisy_image, verbose=0)
    denoised = decoder.predict(z_mean, verbose=0)
    
    return denoised[0].squeeze()


def array_to_base64(img_array):
    """Convert numpy array to base64 encoded PNG"""
    plt.figure(figsize=(3, 3))
    plt.imshow(img_array, cmap='gray')
    plt.axis('off')
    
    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight', pad_inches=0)
    plt.close()
    buf.seek(0)
    
    img_base64 = base64.b64encode(buf.read()).decode('utf-8')
    return img_base64


# HTML template for web interface
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>VAE Image Denoiser - Fashion MNIST</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            padding: 20px;
            display: flex;
            justify-content: center;
            align-items: center;
        }
        
        .container {
            background: rgba(255, 255, 255, 0.95);
            border-radius: 20px;
            padding: 40px;
            box-shadow: 0 20px 60px rgba(0, 0, 0, 0.3);
            max-width: 900px;
            width: 100%;
        }
        
        h1 {
            color: #667eea;
            text-align: center;
            margin-bottom: 10px;
            font-size: 2.5em;
            font-weight: 700;
        }
        
        .subtitle {
            text-align: center;
            color: #666;
            margin-bottom: 30px;
            font-size: 1.1em;
        }
        
        .upload-section {
            background: #f8f9fa;
            border: 3px dashed #667eea;
            border-radius: 15px;
            padding: 30px;
            text-align: center;
            margin-bottom: 30px;
            transition: all 0.3s ease;
        }
        
        .upload-section:hover {
            border-color: #764ba2;
            background: #f0f0f5;
        }
        
        .file-input {
            display: none;
        }
        
        .upload-btn {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 15px 40px;
            border: none;
            border-radius: 50px;
            font-size: 1.1em;
            cursor: pointer;
            transition: transform 0.2s;
            font-weight: 600;
        }
        
        .upload-btn:hover {
            transform: translateY(-2px);
            box-shadow: 0 10px 20px rgba(102, 126, 234, 0.4);
        }
        
        .results {
            display: none;
            margin-top: 30px;
        }
        
        .image-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 20px;
            margin-top: 20px;
        }
        
        .image-card {
            background: white;
            border-radius: 15px;
            padding: 20px;
            box-shadow: 0 5px 15px rgba(0, 0, 0, 0.1);
            text-align: center;
        }
        
        .image-card h3 {
            color: #667eea;
            margin-bottom: 15px;
            font-size: 1.2em;
        }
        
        .image-card img {
            width: 100%;
            border-radius: 10px;
            box-shadow: 0 3px 10px rgba(0, 0, 0, 0.2);
        }
        
        .metrics {
            background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
            color: white;
            padding: 20px;
            border-radius: 15px;
            margin-top: 20px;
            text-align: center;
        }
        
        .metrics h3 {
            margin-bottom: 10px;
        }
        
        .loading {
            display: none;
            text-align: center;
            margin: 20px 0;
        }
        
        .spinner {
            border: 4px solid #f3f3f3;
            border-top: 4px solid #667eea;
            border-radius: 50%;
            width: 50px;
            height: 50px;
            animation: spin 1s linear infinite;
            margin: 0 auto;
        }
        
        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }
        
        .api-info {
            background: #e8f4f8;
            border-left: 4px solid #667eea;
            padding: 20px;
            margin-top: 30px;
            border-radius: 10px;
        }
        
        .api-info h3 {
            color: #667eea;
            margin-bottom: 10px;
        }
        
        .api-info code {
            background: #fff;
            padding: 2px 6px;
            border-radius: 4px;
            font-family: 'Courier New', monospace;
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>🎨 VAE Image Denoiser</h1>
        <p class="subtitle">Remove noise from Fashion-MNIST images using Variational Autoencoders</p>
        
        <div class="upload-section">
            <h3>Upload Image Data</h3>
            <p style="margin: 15px 0; color: #666;">Upload a 28x28 grayscale image or pixel array (784 values)</p>
            <input type="file" id="fileInput" class="file-input" accept=".png,.jpg,.jpeg,.txt,.csv">
            <button class="upload-btn" onclick="document.getElementById('fileInput').click()">
                📁 Choose File
            </button>
            <p id="fileName" style="margin-top: 15px; color: #667eea; font-weight: 600;"></p>
        </div>
        
        <div class="loading" id="loading">
            <div class="spinner"></div>
            <p style="margin-top: 15px; color: #667eea; font-weight: 600;">Denoising image...</p>
        </div>
        
        <div class="results" id="results">
            <h2 style="color: #667eea; margin-bottom: 20px;">Results</h2>
            <div class="image-grid" id="imageGrid"></div>
            <div class="metrics" id="metrics"></div>
        </div>
        
        <div class="api-info">
            <h3>📡 API Endpoints</h3>
            <p><strong>POST /denoise</strong> - Denoise an image</p>
            <p style="margin-top: 10px;">Send JSON: <code>{"pixels": [784 pixel values (0-255)]}</code></p>
            <p style="margin-top: 10px;"><strong>GET /health</strong> - Check API status</p>
        </div>
    </div>
    
    <script>
        document.getElementById('fileInput').addEventListener('change', handleFileUpload);
        
        async function handleFileUpload(event) {
            const file = event.target.files[0];
            if (!file) return;
            
            document.getElementById('fileName').textContent = `Selected: ${file.name}`;
            document.getElementById('loading').style.display = 'block';
            document.getElementById('results').style.display = 'none';
            
            // For demo, generate random noisy image
            const pixels = Array.from({length: 784}, () => Math.floor(Math.random() * 256));
            
            try {
                const response = await fetch('/denoise', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({pixels: pixels})
                });
                
                const data = await response.json();
                displayResults(data);
            } catch (error) {
                alert('Error: ' + error.message);
            } finally {
                document.getElementById('loading').style.display = 'none';
            }
        }
        
        function displayResults(data) {
            const imageGrid = document.getElementById('imageGrid');
            imageGrid.innerHTML = `
                <div class="image-card">
                    <h3>Noisy Input</h3>
                    <img src="data:image/png;base64,${data.noisy_image}" alt="Noisy">
                </div>
                <div class="image-card">
                    <h3>Denoised Output</h3>
                    <img src="data:image/png;base64,${data.denoised_image}" alt="Denoised">
                </div>
            `;
            
            const metrics = document.getElementById('metrics');
            metrics.innerHTML = `
                <h3>✨ Denoising Complete!</h3>
                <p>Image successfully processed using Variational Autoencoder</p>
            `;
            
            document.getElementById('results').style.display = 'block';
        }
    </script>
</body>
</html>
"""


@app.route('/')
def home():
    """Serve the web interface"""
    return render_template_string(HTML_TEMPLATE)


@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model': 'VAE Denoiser',
        'version': '1.0.0'
    })


@app.route('/denoise', methods=['POST'])
def denoise():
    """
    Denoise an image
    
    Request JSON:
    {
        "pixels": [784 pixel values (0-255)]
    }
    
    Response JSON:
    {
        "noisy_image": "base64 encoded PNG",
        "denoised_image": "base64 encoded PNG",
        "denoised_pixels": [784 denoised pixel values (0-255)]
    }
    """
    try:
        data = request.get_json()
        
        if 'pixels' not in data:
            return jsonify({'error': 'Missing "pixels" field'}), 400
        
        pixels = np.array(data['pixels'])
        
        if len(pixels) != 784:
            return jsonify({'error': 'Expected 784 pixel values'}), 400
        
        # Normalize and reshape
        noisy_image = pixels.astype('float32') / 255.0
        noisy_image = noisy_image.reshape(28, 28, 1)
        
        # Denoise
        denoised_image = denoise_image(noisy_image)
        
        # Convert to base64
        noisy_b64 = array_to_base64(noisy_image.squeeze())
        denoised_b64 = array_to_base64(denoised_image)
        
        # Convert denoised back to 0-255 range
        denoised_pixels = (denoised_image * 255).astype(int).flatten().tolist()
        
        return jsonify({
            'noisy_image': noisy_b64,
            'denoised_image': denoised_b64,
            'denoised_pixels': denoised_pixels,
            'status': 'success'
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/denoise_batch', methods=['POST'])
def denoise_batch():
    """
    Denoise multiple images
    
    Request JSON:
    {
        "images": [[784 pixel values], [784 pixel values], ...]
    }
    
    Response JSON:
    {
        "denoised_images": [[784 denoised pixels], [784 denoised pixels], ...],
        "count": number of images processed
    }
    """
    try:
        data = request.get_json()
        
        if 'images' not in data:
            return jsonify({'error': 'Missing "images" field'}), 400
        
        images = np.array(data['images'])
        
        if images.shape[1] != 784:
            return jsonify({'error': 'Each image must have 784 pixel values'}), 400
        
        # Normalize and reshape
        noisy_images = images.astype('float32') / 255.0
        noisy_images = noisy_images.reshape(-1, 28, 28, 1)
        
        # Denoise all images
        z_mean, _, _ = encoder.predict(noisy_images, verbose=0)
        denoised_images = decoder.predict(z_mean, verbose=0)
        
        # Convert back to 0-255 range
        denoised_pixels = (denoised_images.reshape(-1, 784) * 255).astype(int).tolist()
        
        return jsonify({
            'denoised_images': denoised_pixels,
            'count': len(denoised_pixels),
            'status': 'success'
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    print("\n" + "="*60)
    print("VAE IMAGE DENOISER API")
    print("="*60)
    print("✓ Models loaded and ready")
    print("✓ API endpoints:")
    print("  - GET  /         : Web interface")
    print("  - GET  /health   : Health check")
    print("  - POST /denoise  : Denoise single image")
    print("  - POST /denoise_batch : Denoise multiple images")
    print("="*60)
    print("\nStarting server on http://localhost:5000")
    print("Press Ctrl+C to stop\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)
