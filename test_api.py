"""
Quick test script to verify the API is working
"""

import requests
import numpy as np
import json

# Test data - random noisy image
test_pixels = np.random.randint(0, 256, 784).tolist()

print("Testing VAE Denoiser API...")
print("="*60)

# Test health endpoint
print("\n1. Testing /health endpoint...")
try:
    response = requests.get('http://localhost:5000/health')
    print(f"   Status: {response.status_code}")
    print(f"   Response: {response.json()}")
except Exception as e:
    print(f"   Error: {e}")

# Test denoise endpoint
print("\n2. Testing /denoise endpoint...")
try:
    response = requests.post(
        'http://localhost:5000/denoise',
        json={'pixels': test_pixels}
    )
    print(f"   Status: {response.status_code}")
    result = response.json()
    if 'denoised_pixels' in result:
        print(f"   ✓ Successfully denoised image!")
        print(f"   Denoised pixels shape: {len(result['denoised_pixels'])}")
    else:
        print(f"   Response: {result}")
except Exception as e:
    print(f"   Error: {e}")

# Test batch endpoint
print("\n3. Testing /denoise_batch endpoint...")
try:
    batch_images = [np.random.randint(0, 256, 784).tolist() for _ in range(5)]
    response = requests.post(
        'http://localhost:5000/denoise_batch',
        json={'images': batch_images}
    )
    print(f"   Status: {response.status_code}")
    result = response.json()
    if 'count' in result:
        print(f"   ✓ Successfully denoised {result['count']} images!")
    else:
        print(f"   Response: {result}")
except Exception as e:
    print(f"   Error: {e}")

print("\n" + "="*60)
print("Testing complete!")
