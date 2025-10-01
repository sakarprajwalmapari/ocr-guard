#!/usr/bin/env python3
"""
Azure Blob Storage Setup for ANPR System
"""
import os

def setup_azure_credentials():
    """Setup Azure credentials interactively"""
    print("🔧 Azure Blob Storage Setup")
    print("="*40)
    
    # Method 1: Connection String (Recommended)
    print("\n📋 Method 1: Connection String (Recommended)")
    print("Get from Azure Portal -> Storage Account -> Access Keys")
    conn_string = input("Enter Azure Storage Connection String (or press Enter to skip): ").strip()
    
    if conn_string:
        with open('.env', 'w') as f:
            f.write(f'AZURE_STORAGE_CONNECTION_STRING="{conn_string}"\n')
        print("✅ Connection string saved to .env file")
        return
    
    # Method 2: SAS Token
    print("\n📋 Method 2: SAS Token")
    print("Generate from Azure Portal -> Storage Account -> Shared access signature")
    sas_token = input("Enter SAS Token (or press Enter to skip): ").strip()
    
    if sas_token:
        with open('.env', 'w') as f:
            f.write(f'AZURE_SAS_TOKEN="{sas_token}"\n')
        print("✅ SAS token saved to .env file")
        return
    
    # Method 3: Account Key
    print("\n📋 Method 3: Account Key")
    account_key = input("Enter Account Key (or press Enter to skip): ").strip()
    
    if account_key:
        with open('.env', 'w') as f:
            f.write(f'AZURE_ACCOUNT_KEY="{account_key}"\n')
        print("✅ Account key saved to .env file")
        return
    
    print("\n⚠️ No credentials provided. Azure upload will be disabled.")
    print("   You can run this script again to configure Azure.")

def install_azure_sdk():
    """Install Azure SDK if needed"""
    try:
        import azure.storage.blob
        print("✅ Azure SDK already installed")
    except ImportError:
        print("📦 Installing Azure SDK...")
        os.system("pip install azure-storage-blob")
        print("✅ Azure SDK installed")

def test_azure_connection():
    """Test Azure connection"""
    try:
        # Load environment variables
        if os.path.exists('.env'):
            with open('.env', 'r') as f:
                for line in f:
                    key, value = line.strip().split('=', 1)
                    os.environ[key] = value.strip('"')
        
        from azure.storage.blob import BlobServiceClient
        
        conn_string = os.getenv('AZURE_STORAGE_CONNECTION_STRING')
        if conn_string:
            client = BlobServiceClient.from_connection_string(conn_string)
            # Test connection by listing containers
            containers = list(client.list_containers())
            print(f"✅ Connection successful! Found {len(containers)} containers")
            return True
        else:
            print("⚠️ No connection string found")
            return False
            
    except Exception as e:
        print(f"❌ Connection test failed: {e}")
        return False

def main():
    print("🚀 ANPR Azure Setup")
    
    # Install SDK
    install_azure_sdk()
    
    # Setup credentials
    setup_azure_credentials()
    
    # Test connection
    if os.path.exists('.env'):
        print("\n🧪 Testing connection...")
        test_azure_connection()
    
    print("\n✅ Setup complete!")
    print("\n📋 Next steps:")
    print("1. Run: source /home/jetson/anpr-env/bin/activate")
    print("2. Run: python3 test2.py")
    print("3. Check Azure Portal for uploaded files")

if __name__ == "__main__":
    main()