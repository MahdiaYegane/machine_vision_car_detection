# machine_vision_car_detection
# 🚗 مدل تشخیص خودرو YOLO مبتنی بر ResNet50

یک پیاده‌سازی پیشرفته از **YOLO (You Only Look Once)** برای تشخیص خودرو، کامیون و ون در شرایط نوری مختلف (روز و شب). این پروژه از معماری **ResNet50** به عنوان backbone و تکنیک‌های پیشرفته افزایش داده استفاده می‌کند.

## ✨ قابلیت‌ها

### مدل و معماری
- ✅ **Backbone قدرتمند**: ResNet50 پیش‌آموزش‌دیده روی ImageNet
- ✅ **معماری FPN**: استخراج ویژگی در ۳ مقیاس مختلف (۸، ۱۶، ۳۲)
- ✅ **۳ کادر لنگر** در هر سلول شبکه
- ✅ **پشتیبانی از ۳ کلاس**: خودرو (car)، کامیون (truck)، ون (van)

### افزایش داده (Data Augmentation)
- 🔄 **Mosaic Augmentation**: ترکیب ۴ تصویر در یک تصویر
- 🌙 **شبیه‌سازی شب**: کاهش روشنایی، افزایش نویز، CLAHE
- 🎨 **تغییر رنگ HSV**: تصادفی در Hue، Saturation، Value
- 🔄 **چرخش تصادفی**: تا ۱۵ درجه
- ↔️ **آینه‌کاری افقی**
- 🔀 **MixUp**: ترکیب دو تصویر با وزن تصادفی

### تکنیک‌های بهینه‌سازی
- 📊 **محاسبه خودکار لنگرها** با K-Means روی دیتاست
- 🎯 **Loss Function ترکیبی**: Focal Loss + CIoU Loss
- ⚡ **AMP (Automatic Mixed Precision)** برای آموزش سریع‌تر
- 🔧 **OneCycleLR** برای نرخ یادگیری تطبیقی
- 🛑 **Early Stopping** با patience=20

### پس‌پردازش
- 🧹 **Pre-NMS Filtering** حذف باکس‌های هم‌پوشان
- 📉 **Soft-NMS** به جای NMS معمولی
- 🎨 **CLAHE** بهبود کنتراست برای تصاویر شب

## 📋 پیش‌نیازها

```bash
pip install torch torchvision opencv-python numpy scikit-learn pandas pyyaml pillow matplotlib
