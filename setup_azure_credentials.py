#!/usr/bin/env python3
"""
Simple Azure Credentials Setup for ANPR System
"""

import os

def setup_azure_credentials():
    print("🔧 Azure Storage Setup for ANPR Licence Plate Detection")
    print("="*60)
    print("Target Container: sakarguard/unauthoriseddetectionfile/detection_logs/")
    print("URL Format: https://sakarguard.blob.core.windows.net/unauthoriseddetectionfile/detection_logs/")
    print()
    
    # Check if .env exists
    env_file = ".env"
    existing_content = []
    
    if os.path.exists(env_file):
        print("📁 Found existing .env file")
        with open(env_file, 'r') as f:
            existing_content = f.readlines()
    
    print("🔑 Choose Azure authentication method:")
    print("1. Connection String (Recommended)")
    print("2. SAS Token")
    print("3. Account Key")
    print("4. Skip Azure setup (local-only mode)")
    
    choice = input("\nEnter choice (1-4): ").strip()
    
    # Keep non-Azure lines from existing .env
    new_lines = []
    for line in existing_content:
        if not any(key in line for key in ['AZURE_STORAGE_CONNECTION_STRING', 'AZURE_SAS_TOKEN', 'AZURE_ACCOUNT_KEY']):
            new_lines.append(line.rstrip())
    
    if choice == "1":
        print("\n📋 Get Connection String from:")
        print("   Azure Portal → Storage Accounts → sakarguard → Access keys")
        conn_str = input("\nPaste Connection String: ").strip()
        if conn_str:
            new_lines.extend([
                f'AZURE_STORAGE_CONNECTION_STRING="{conn_str}"',
                'AZURE_SAS_TOKEN=""',
                'AZURE_ACCOUNT_KEY=""'
            ])
    elif choice == "2":
        print("\n📋 Get SAS Token from:")
        print("   Azure Portal → Storage Accounts → sakarguard → Shared access signature")
        sas_token = input("\nPaste SAS Token (without '?'): ").strip()
        if sas_token.startswith('?'):
            sas_token = sas_token[1:]
        if sas_token:
            new_lines.extend([
                'AZURE_STORAGE_CONNECTION_STRING=""',
                f'AZURE_SAS_TOKEN="{sas_token}"',
                'AZURE_ACCOUNT_KEY=""'
            ])
    elif choice == "3":
        print("\n📋 Get Account Key from:")
        print("   Azure Portal → Storage Accounts → sakarguard → Access keys")
        account_key = input("\nPaste Account Key: ").strip()
        if account_key:
            new_lines.extend([
                'AZURE_STORAGE_CONNECTION_STRING=""',
                'AZURE_SAS_TOKEN=""',
                f'AZURE_ACCOUNT_KEY="{account_key}"'
            ])
    else:
        print("⚠️ Skipping Azure setup - will run in local-only mode")
        new_lines.extend([
            'AZURE_STORAGE_CONNECTION_STRING=""',
            'AZURE_SAS_TOKEN=""',
            'AZURE_ACCOUNT_KEY=""'
        ])
    
    # Add fixed settings
    new_lines.extend([
        'AZURE_STORAGE_ACCOUNT="sakarguard"',
        'AZURE_CONTAINER_NAME="unauthoriseddetectionfile"'
    ])
    
    # Write .env file
    try:
        with open(env_file, 'w') as f:
            for line in new_lines:
                f.write(line + '\n')
        
        print(f"\n✅ Configuration saved to {env_file}")
        print("\n🚀 Ready to run: python3 test2.py")
        print("   The system will test Azure connection with dummy data first")
        return True
        
    except Exception as e:
        print(f"❌ Error saving configuration: {e}")
        return False

if __name__ == "__main__":
    setup_azure_credentials()