#!/usr/bin/env python3
"""
Test Azure Upload Only - Standalone Test
"""

import os
import json
import requests
from datetime import datetime

# Load environment variables
def load_env_variables():
    if os.path.exists('.env'):
        with open('.env', 'r') as f:
            for line in f:
                if '=' in line and not line.strip().startswith('#'):
                    key, value = line.strip().split('=', 1)
                    os.environ[key] = value.strip('"')

# Load env
load_env_variables()

# Azure config
AZURE_BLOB_URL = "https://sakarguard.blob.core.windows.net/unauthoriseddetectionfile/detection_logs/"
AZURE_CONNECTION_STRING = os.getenv('AZURE_STORAGE_CONNECTION_STRING', '')
AZURE_SAS_TOKEN = os.getenv('AZURE_SAS_TOKEN', '')
AZURE_ACCOUNT_KEY = os.getenv('AZURE_ACCOUNT_KEY', '')

def test_azure_upload():
    print("🧪 Testing Azure Upload with Dummy Licence Plate Data")
    print("="*55)
    
    # Create dummy data
    current_time = datetime.now()
    dummy_data = {
        'licence_plate_detection': {
            'session_info': {
                'date': current_time.strftime('%Y-%m-%d'),
                'timestamp': current_time.isoformat(),
                'total_predictions': 2,
                'test_mode': True
            },
            'detections': [
                {
                    'type': 'plate_detection',
                    'timestamp': current_time.isoformat(),
                    'track_id': 1,
                    'plate_number': 'TEST1234',
                    'bbox': [100, 100, 200, 150],
                    'is_authorized': True,
                    'final_status': 'AUTHORIZED'
                }
            ],
            'track_states': {
                '1': {
                    'final_plate_number': 'TEST1234',
                    'final_status': 'AUTHORIZED'
                }
            }
        }
    }
    
    # Save to file
    test_filename = f"azure_test_{current_time.strftime('%Y%m%d_%H%M%S')}.json"
    with open(test_filename, 'w') as f:
        json.dump(dummy_data, f, indent=2)
    
    print(f"📝 Created test file: {test_filename}")
    
    # Try upload
    blob_name = f"test_detection_log_{current_time.strftime('%Y%m%d_%H%M%S')}.json"
    
    try:
        # Method 1: Try Azure SDK if available
        try:
            from azure.storage.blob import BlobServiceClient
            if AZURE_CONNECTION_STRING:
                client = BlobServiceClient.from_connection_string(AZURE_CONNECTION_STRING)
                blob_client = client.get_blob_client(container="unauthoriseddetectionfile", blob=f"detection_logs/{blob_name}")
                
                with open(test_filename, 'rb') as data:
                    blob_client.upload_blob(data, overwrite=True)
                
                azure_url = f"{AZURE_BLOB_URL}{blob_name}"
                print(f"✅ Azure SDK upload successful!")
                print(f"🌐 URL: {azure_url}")
                success = True
            else:
                raise Exception("No connection string")
                
        except Exception as sdk_error:
            print(f"⚠️ Azure SDK failed: {sdk_error}")
            
            # Method 2: Try HTTP upload
            print("🔄 Trying HTTP upload...")
            
            blob_url = f"{AZURE_BLOB_URL}{blob_name}"
            if AZURE_SAS_TOKEN:
                blob_url += f"?{AZURE_SAS_TOKEN}"
            
            with open(test_filename, 'rb') as f:
                file_data = f.read()
            
            headers = {
                'x-ms-blob-type': 'BlockBlob',
                'Content-Type': 'application/json'
            }
            
            response = requests.put(blob_url, data=file_data, headers=headers, timeout=30)
            
            if response.status_code in [201, 200]:
                print(f"✅ HTTP upload successful!")
                print(f"🌐 URL: {blob_url.split('?')[0]}")
                success = True
            else:
                print(f"❌ HTTP upload failed: {response.status_code}")
                print(f"Response: {response.text}")
                success = False
    
    except Exception as e:
        print(f"❌ Upload failed: {e}")
        success = False
    
    # Cleanup
    if os.path.exists(test_filename):
        os.remove(test_filename)
        print(f"🗑️ Cleaned up test file")
    
    if success:
        print("\n🎉 Azure integration is working!")
        print("✅ Ready to run main ANPR system with Azure uploads")
    else:
        print("\n❌ Azure integration failed")
        print("💡 Check your credentials in .env file")
        print("💡 Run: python3 setup_azure_credentials.py")
    
    return success

if __name__ == "__main__":
    test_azure_upload()