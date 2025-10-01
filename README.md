# OCR Guard - Advanced License Plate Recognition System

An advanced Automatic Number Plate Recognition (ANPR) system with Azure cloud integration, real-time processing, and high-performance detection capabilities.

## 🚀 Features

- **Real-time License Plate Detection**: YOLO-based object detection with EasyOCR text recognition
- **Azure Cloud Integration**: Automatic upload of vehicle images and detection logs to Azure Blob Storage
- **Live IP Camera Support**: RTSP stream processing with optimized performance
- **Authorization Management**: Real-time fetching of authorized plates from Azure
- **Headless Operation**: Background processing without GUI for production deployment
- **High Performance**: Multi-threaded processing with 25-30 FPS capability
- **JSON Logging**: Structured detection logs with daily file rotation
- **Vehicle Tracking**: Multiple hypothesis tracking for consistent plate recognition

## 🏗️ Architecture

- **Detection Engine**: YOLOv8 for license plate detection
- **OCR Engine**: EasyOCR for text extraction
- **Cloud Storage**: Azure Blob Storage for data persistence
- **Real-time Processing**: Threading-based architecture for optimal performance
- **Authorization**: Dynamic authorized plates list from Azure

## 📋 Requirements

### Hardware
- NVIDIA Jetson (recommended) or compatible system
- IP Camera with RTSP support
- Minimum 4GB RAM

### Software Dependencies
```bash
pip install opencv-python
pip install ultralytics
pip install easyocr
pip install azure-storage-blob
pip install requests
pip install python-dotenv
```

## ⚙️ Configuration

### Environment Variables
Create a `.env` file with your Azure credentials:

```env
AZURE_STORAGE_CONNECTION_STRING="your_connection_string_here"
AZURE_STORAGE_ACCOUNT="your_storage_account"
AZURE_CONTAINER_NAME="your_container_name"
```

### IP Camera Settings
Update the RTSP URL in the configuration:
```python
IP_CAMERA_URLS = [
    "rtsp://admin:password@192.168.1.45:554/Streaming/Channels/102",
    "rtsp://admin:password@192.168.1.45:554/Streaming/Channels/101"
]
```

## 🚀 Usage

### Production Mode (Headless)
```bash
python3 test2.py
```

### Development Mode (with GUI)
Set `HEADLESS_MODE = False` in the configuration and run:
```bash
python3 test2.py
```

### Video File Testing
Set `USE_IP_CAMERA = False` and specify video file path:
```bash
python3 test2.py
```

## 📊 System Performance

- **Processing Speed**: 25-30 FPS
- **Detection Accuracy**: Optimized YOLO confidence thresholds
- **OCR Accuracy**: Multi-angle correction and preprocessing
- **Real-time Upload**: Immediate Azure sync for detections
- **Memory Efficient**: Optimized frame buffering and threading

## 🔧 Key Files

- `test2.py` - Main ANPR system with full Azure integration
- `main_integrated.py` - Alternative main system
- `best.pt` - Trained YOLO model weights
- `.env` - Environment configuration (not tracked)

## 🌐 Azure Integration

### Containers Used
- `unauthorisedvehicledetection/vehicle/` - Vehicle images
- `unauthorisedvehicledetection/detection_logs/` - JSON detection logs
- `authorisedfile/authorisedplates/` - Authorized plates list

### Data Flow
1. Live camera feed → License plate detection
2. OCR text extraction → Validation and correction
3. Authorization check → Azure authorized plates
4. Vehicle image upload → Azure storage
5. Detection logging → Daily JSON files

## 🔐 Security Features

- Secure Azure authentication via connection strings
- Environment variable configuration
- Real-time authorized plates synchronization
- Encrypted data transmission to cloud storage

## 📈 Monitoring

The system provides real-time statistics:
- FPS monitoring
- Detection counts
- Authorization status
- Azure upload status
- System health metrics

## 🛠️ Troubleshooting

### Common Issues
1. **Camera Connection**: Check RTSP URL and network connectivity
2. **Azure Upload**: Verify connection string and container permissions
3. **Performance**: Adjust processing intervals and buffer sizes
4. **OCR Accuracy**: Fine-tune preprocessing parameters

### Debug Mode
Enable debug logging by setting:
```python
DEBUG_DETECTIONS = True
```

## 📝 License

This project is proprietary software developed for security and surveillance applications.

## 👥 Contributing

This is a private repository. Contact the repository owner for contribution guidelines.

## 📞 Support

For technical support and inquiries, please contact the development team.

---

**Built with ❤️ for advanced security surveillance systems**